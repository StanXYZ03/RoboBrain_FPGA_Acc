`timescale 1ns/1ps
// Private tile arithmetic candidate. Previous row state is an explicit input;
// query ownership, cancellation, P-scale, Pcache and PV are external.
// Exactly one score_exp_stream (32 physical lookup lanes) serves both score
// distances and alpha/beta packets. Score packets retain all 32 local values.
module sequential_feedback_norm_diag_r1 #(
 parameter integer F=8,SOURCE_RADIX_KIND=1,
 parameter[15:0]INITIAL_SCORE_TAG=16'hfff0,INITIAL_EXP_TAG=16'hffe0
)(input wire clk,input wire rst,input wire query_end,
 input wire begin_valid,output wire begin_ready,input wire[187:0]begin_meta,
 input wire[1199:0]begin_local_maxima,input wire[29:0]begin_group_mask,
 input wire[399:0]begin_previous_maxima,input wire[9:0]begin_has_previous,
 input wire[4:0]begin_source_error_flags,
 input wire input_valid,output wire input_ready,input wire[187:0]input_meta,
 input wire[3:0]input_row,input wire[2:0]input_block,
 input wire[1279:0]input_scores,input wire[31:0]input_mask,
 output wire prefix_valid,input wire prefix_ready,output wire[187:0]prefix_meta,
 output wire[399:0]prefix_maxima,output wire[9:0]prefix_mask,
 output wire output_valid,input wire output_ready,output wire[187:0]output_meta,
 output wire[3:0]output_row,output wire[2:0]output_block,
 output wire[255:0]output_codes,output wire[20:0]output_mass,
 output wire[15:0]output_private_tag,
 output wire coefficient_payload_present,output wire coefficient_valid,input wire coefficient_ready,
 output wire[187:0]coefficient_meta,output wire[2:0]coefficient_block,
 output wire[511:0]coefficient_values,output wire[31:0]coefficient_mask,
 output wire[15:0]coefficient_private_tag,
 output reg fatal_error=0,output reg[7:0]fatal_code=0,
 output reg[187:0]fatal_meta=0,output reg[15:0]fatal_private_tag=0,
 output wire[5:0]debug_score_pending,output wire[5:0]debug_exp_pending);
 function automatic[39:0]maximum40(input[39:0]a,input[39:0]b);
 begin maximum40=$signed(a)>$signed(b)?a:b;end endfunction
 function automatic[47:0]distance40(input[39:0]a,input[39:0]b);
 begin distance40=$signed({{8{a[39]}},a})-$signed({{8{b[39]}},b});end endfunction
 function automatic descriptor_legal(input[187:0]h);
 reg[16:0]qe,ke;begin
 qe={1'b0,h[82:67]}+{13'b0,h[18:15]};ke={1'b0,h[66:51]}+{10'b0,h[14:8]};
 descriptor_legal=h[187:180]==2&&h[179]&&h[98:91]<24&&h[90:83]<16&&h[18:15]>=1&&h[18:15]<=10&&
 (h[14:8]==32||h[14:8]==64||h[14:8]==96)&&h[50:35]>=1&&h[50:35]<=352&&qe<=h[50:35]&&
 h[34:19]>=32&&h[34:19]<=352&&h[23:19]==0&&
 (h[66:51]==0||h[66:51]==96||h[66:51]==192||h[66:51]==288)&&ke<=h[34:19]&&(h[14:8]==96||ke==h[34:19]);
 end endfunction
 wire[187:0]forward_begin_meta;wire signed[8:0]begin_exponent;wire[4:0]begin_format_error;
 qk_score_header_to_exponent_r1 header_contract(SOURCE_RADIX_KIND[1:0],begin_meta,forward_begin_meta,begin_exponent,begin_format_error);
 wire[29:0]expected_begin_mask;
 genvar g;
 generate for(g=0;g<30;g=g+1)begin:BM
  assign expected_begin_mask[g]=(g/3)<begin_meta[18:15]&&(g%3)<begin_meta[14:13];
 end endgenerate
 // One immutable 4-entry tile-owner table per live query. Entries cannot
 // be reused until query_end proves every arithmetic/output ticket is drained.
 (* ram_style="distributed" *)reg[187:0]tile_metadata[0:3];
 (* ram_style="distributed" *)reg[1:0]score_tile_refs[0:31],exp_tile_refs[0:31];
 reg[3:0]tile_metadata_valid=0;reg[187:0]query_context_meta=0;
 function automatic[123:0]query_owner(input[187:0]h);
 begin query_owner={h[178:131],h[98:67],h[50:15],h[7:0]};end endfunction
 function automatic[1:0]tile_reference(input[187:0]h);
 begin case(h[66:51])0:tile_reference=0;96:tile_reference=1;192:tile_reference=2;default:tile_reference=3;endcase end endfunction
 function automatic[187:0]score_owner(input[4:0]index);
 begin score_owner=tile_metadata[score_tile_refs[index]];end endfunction
 function automatic[187:0]exp_owner(input[4:0]index);
 begin exp_owner=tile_metadata[exp_tile_refs[index]];end endfunction
 wire owner_context_bad=tile_metadata_valid!=0&&query_owner(begin_meta)!=query_owner(query_context_meta);
 wire tile_reference_reused=tile_metadata_valid[tile_reference(begin_meta)];
 wire bad_begin=owner_context_bad||tile_reference_reused||(|begin_format_error)||!descriptor_legal(begin_meta)||
   (|begin_source_error_flags)||begin_group_mask!=expected_begin_mask;
 reg tile_active=0;reg[187:0]current_meta=0;reg signed[8:0]current_exponent=0;
 reg[1199:0]local_maxima;reg[3:0]rows=0;reg[1:0]groups=0;
 reg[9:0]previous_valid=0;reg[29:0]seen=0;reg[5:0]seen_count=0;
 reg[39:0]work_max[0:9];reg[9:0]row_pending=0;
 reg[3:0]expected_input_row=0;reg[1:0]expected_input_group=0;
 reg[1535:0]coefficient_packet=0;reg[31:0]coefficient_packet_zero=0;
 reg coefficient_packet_ready=0;reg[1:0]coefficient_next=0;
 reg summary_valid=0,summary_seen=0;reg[399:0]summary_maxima;
 wire[5:0]total_frames=rows*groups;
 assign begin_ready=!rst&&!fatal_error&&!tile_active;
 wire begin_accept=begin_valid&&begin_ready;
 // Full metadata payload can be speculatively captured while unowned.
 // On the first accepted good begin this always captures that exact header
 // on the same edge as the original valid-bit commit. No data-copy port,
 // extra storage, weakened owner check, or normal service cycle is added.
 wire query_context_capture=!rst&&!fatal_error&&tile_metadata_valid==0;
 always @(posedge clk)if(query_context_capture)query_context_meta<=begin_meta;
 assign prefix_valid=!rst&&!fatal_error&&summary_valid;
 assign prefix_meta=current_meta;assign prefix_maxima=summary_maxima;
 generate for(g=0;g<10;g=g+1)begin:PM assign prefix_mask[g]=g<rows;end endgenerate
 wire summary_pop=prefix_valid&&prefix_ready;

 // Metadata ownership spans the 2+4+5 arithmetic stages and arbitrary stalls.

 reg[6:0]score_addresses[0:31];reg[15:0]score_tags[0:31];
 reg signed[8:0]score_exponents[0:31];reg[39:0]score_local[0:31];
 reg[31:0]score_owned=0;reg[5:0]score_count=0;
 reg[15:0]score_submit=INITIAL_SCORE_TAG,score_expand=INITIAL_SCORE_TAG,score_head=INITIAL_SCORE_TAG;
 wire[4:0]score_tail_index=score_submit[4:0],score_head_index=score_head[4:0];
 wire[5:0]input_index=input_row*3+input_block;
 wire input_coordinate_good=input_row<rows&&input_row<10&&input_block<groups&&input_block<3;
 wire input_packet_good=input_coordinate_good&&input_row==expected_input_row&&input_block=={1'b0,expected_input_group}&&input_meta==current_meta&&input_mask==32'hffffffff&&!seen[input_index];
 wire[39:0]selected_local=input_row<10&&input_block<3?local_maxima[(input_row*3+input_block)*40+:40]:40'd0;
 wire frame_input_ready,frame_output_valid,frame_output_ready,frame_failed;
 wire[15:0]frame_tag,frame_failed_tag;wire[12:0]frame_meta,frame_failed_meta;
 wire[31:0]frame_mask;wire[1535:0]frame_distances;
 wire[47:0]frame_alpha,frame_beta;wire signed[47:0]frame_maximum;
 wire frame_has;wire signed[8:0]frame_exponent;wire[4:0]frame_failed_code;
 // A row can advance when its preceding accepted frame feeds the real EXP
 // path. Same-cycle forwarding preserves II1 across a ready row revisit.
 wire[3:0]feedback_row=frame_meta[6:3];wire[2:0]feedback_group=frame_meta[2:0];
 wire score_expand_fire;
 wire feedback_bypass=score_expand_fire&&feedback_row==input_row;
 wire input_hazard_clear=!input_coordinate_good||!row_pending[input_row]||feedback_bypass;
 wire[39:0]input_previous_max=input_row<10?(feedback_bypass?frame_maximum[39:0]:work_max[input_row]):40'd0;
 wire input_previous_valid=input_row<10&&(feedback_bypass||previous_valid[input_row]);
 assign input_ready=!rst&&!fatal_error&&tile_active&&score_count<32&&frame_input_ready&&input_hazard_clear;
 wire input_accept=input_valid&&input_ready;
 wire score_push=input_accept&&input_packet_good;
 owned_score_frame_diag_r1 score_distances(
  .clk(clk),.rst(rst),.input_valid(input_valid&&tile_active&&score_count<32&&input_packet_good&&input_hazard_clear&&!fatal_error&&!rst),.input_ready(frame_input_ready),
  .input_tag(score_submit),.input_meta({6'd0,input_row,input_block}),.input_mask(input_mask),
  .input_scores(input_scores),.input_local_max($signed(selected_local)),.input_current_shift(4'd0),.input_previous_shift(4'd0),
  .input_has_previous(input_previous_valid),.input_previous($signed({{8{input_previous_max[39]}},input_previous_max})),.input_exponent(current_exponent),
  .output_valid(frame_output_valid),.output_ready(frame_output_ready),.output_tag(frame_tag),.output_meta(frame_meta),.output_mask(frame_mask),
  .output_distances(frame_distances),.output_alpha_distance(frame_alpha),.output_beta_distance(frame_beta),
  .output_maximum(frame_maximum),.output_has_previous(frame_has),.output_exponent(frame_exponent),
  .failed(frame_failed),.failed_tag(frame_failed_tag),.failed_meta(frame_failed_meta),.failed_code(frame_failed_code));
 wire frame_owner_good=score_count!=0&&score_owned[frame_tag[4:0]]&&
  score_tags[frame_tag[4:0]]==frame_tag&&frame_tag==score_expand&&frame_meta=={6'd0,score_addresses[frame_tag[4:0]]};

 // One physical exponential path; coefficients use its startup slots.

 reg exp_kind[0:31];reg[2:0]exp_blocks[0:31];reg[31:0]exp_zero[0:31],exp_masks[0:31];
 reg[15:0]exp_tags[0:31],exp_score_tags[0:31];reg[31:0]exp_owned=0;
 reg[5:0]exp_count=0;reg[15:0]exp_submit=INITIAL_EXP_TAG,exp_head=INITIAL_EXP_TAG;
 wire[4:0]exp_tail_index=exp_submit[4:0],exp_head_index=exp_head[4:0];
 wire coefficient_candidate=tile_active&&coefficient_next<groups&&coefficient_next<3&&coefficient_packet_ready;
 wire choose_coefficient=coefficient_candidate;
 wire[1535:0]selected_coefficient=coefficient_packet;
 wire[31:0]selected_zero=coefficient_packet_zero;
 wire[31:0]coefficient_input_mask;
 generate for(g=0;g<32;g=g+1)begin:CM assign coefficient_input_mask[g]=(g/2)<rows;end endgenerate
 wire exp_input_ready,exp_output_valid,exp_output_ready,exp_failed;
 wire[15:0]exp_output_tag,exp_failed_tag;wire[31:0]exp_output_mask;wire[511:0]exp_values;
 wire exp_input_valid=!rst&&!fatal_error&&exp_count<32&&
  (choose_coefficient||(frame_output_valid&&frame_owner_good));
 wire[31:0]exp_input_mask=choose_coefficient?coefficient_input_mask:frame_mask;
 wire signed[8:0]exp_input_exponent=choose_coefficient?current_exponent:frame_exponent;
 wire exp_push=exp_input_valid&&exp_input_ready;
 assign score_expand_fire=exp_push&&!choose_coefficient;
 wire coefficient_expand_fire=exp_push&&choose_coefficient;
 assign frame_output_ready=exp_count<32&&!choose_coefficient&&frame_owner_good&&exp_input_ready;
 owned_score_exp_r1 #(.F(F))shared_exp(
  .clk(clk),.rst(rst),.input_valid(exp_input_valid),.input_ready(exp_input_ready),.input_tag(exp_submit),
  .input_mask(exp_input_mask),.input_exponent(exp_input_exponent),.input_distances(choose_coefficient?selected_coefficient:frame_distances),
  .output_valid(exp_output_valid),.output_ready(exp_output_ready),.output_tag(exp_output_tag),.output_mask(exp_output_mask),
  .output_values(exp_values),.failed(exp_failed),.failed_tag(exp_failed_tag));
 wire exp_owner_good=exp_count!=0&&exp_owned[exp_head_index]&&exp_tags[exp_head_index]==exp_output_tag&&
  exp_head==exp_output_tag&&exp_masks[exp_head_index]==exp_output_mask;
 wire exp_is_coefficient=exp_kind[exp_head_index];
 wire[15:0]quantizer_score_tag=exp_score_tags[exp_head_index];
 wire exp_score_owner_good=score_owned[quantizer_score_tag[4:0]]&&score_tags[quantizer_score_tag[4:0]]==quantizer_score_tag;
 wire quantizer_input_ready,quantizer_output_valid;
 wire[15:0]quantizer_tag;wire[12:0]quantizer_meta;wire[31:0]quantizer_mask;
 assign exp_output_ready=exp_owner_good&&
  (exp_is_coefficient?coefficient_ready:(quantizer_input_ready&&exp_score_owner_good));
 wire exp_pop=exp_output_valid&&exp_output_ready;
 owned_probability_code_r1 score_codes(
  .clk(clk),.rst(rst),.input_valid(exp_output_valid&&exp_owner_good&&!exp_is_coefficient&&exp_score_owner_good&&!fatal_error&&!rst),
  .input_ready(quantizer_input_ready),.input_tag(quantizer_score_tag),.input_meta({6'd0,score_addresses[quantizer_score_tag[4:0]]}),
  .input_mask(exp_output_mask),.input_exp(exp_values),.output_valid(quantizer_output_valid),
  .output_ready(output_ready),.output_tag(quantizer_tag),.output_meta(quantizer_meta),
  .output_mask(quantizer_mask),.output_codes(output_codes),.output_mass(output_mass));
 wire score_output_owner_good=score_count!=0&&score_owned[score_head_index]&&score_tags[score_head_index]==quantizer_tag&&
  score_head==quantizer_tag&&quantizer_meta=={6'd0,score_addresses[score_head_index]}&&quantizer_mask==32'hffffffff;
 assign output_valid=!rst&&!fatal_error&&quantizer_output_valid&&score_output_owner_good;
 wire score_pop=output_valid&&output_ready;
 assign output_meta=tile_metadata[score_tile_refs[score_head_index]];assign output_row=score_addresses[score_head_index][6:3];
 assign output_block=score_addresses[score_head_index][2:0];assign output_private_tag=quantizer_tag;
 // Payload hint only; never substitutes for the complete owner checks.
 assign coefficient_payload_present=exp_output_valid&&exp_is_coefficient;
 assign coefficient_valid=!rst&&!fatal_error&&exp_output_valid&&exp_owner_good&&exp_is_coefficient;
 assign coefficient_meta=tile_metadata[exp_tile_refs[exp_head_index]];assign coefficient_block=exp_blocks[exp_head_index];
 assign coefficient_private_tag=exp_output_tag;assign coefficient_mask=exp_output_mask;
 generate for(g=0;g<32;g=g+1)begin:CV
  assign coefficient_values[g*16+:16]=exp_zero[exp_head_index][g]?16'd0:exp_values[g*16+:16];
 end endgenerate
 assign debug_score_pending=score_count;assign debug_exp_pending=exp_count;

 wire query_end_safe=!tile_active&&score_count==0&&exp_count==0&&!summary_valid&&!frame_output_valid&&!exp_output_valid&&!quantizer_output_valid;
 integer r;
 always @(posedge clk)begin
  if(rst)begin
   tile_metadata_valid<=0;/* Invalid query metadata payload need not be cleared. */
   tile_active<=0;rows<=0;groups<=0;current_meta<=0;current_exponent<=0;seen<=0;seen_count<=0;
   previous_valid<=0;row_pending<=0;expected_input_row<=0;expected_input_group<=0;
   /* Payload is invalid until all row writes set ready; do not clear it. *//* Zero selectors are payload too: current row writes precede ready. */coefficient_packet_ready<=0;coefficient_next<=0;summary_valid<=0;summary_seen<=0;
   score_owned<=0;score_count<=0;score_submit<=INITIAL_SCORE_TAG;score_expand<=INITIAL_SCORE_TAG;score_head<=INITIAL_SCORE_TAG;
   exp_owned<=0;exp_count<=0;exp_submit<=INITIAL_EXP_TAG;exp_head<=INITIAL_EXP_TAG;
   fatal_error<=0;fatal_code<=0;fatal_meta<=0;fatal_private_tag<=0;
  end else if(!fatal_error)begin
   if(query_end&&query_end_safe)begin tile_metadata_valid<=0;/* Invalid query metadata payload need not be cleared. */end
    if(score_expand_fire)begin
     // Distances remain local-max minus score. Only these scalar outputs
     // contain previous-row feedback; the original P8 values are unchanged.
     work_max[feedback_row]<=frame_maximum[39:0];previous_valid[feedback_row]<=1;
     row_pending[feedback_row]<=0;
     coefficient_packet[(2*feedback_row)*48+:48]<=frame_alpha;
     coefficient_packet[(2*feedback_row+1)*48+:48]<=frame_beta;
     coefficient_packet_zero[2*feedback_row]<=!frame_has;
     coefficient_packet_zero[2*feedback_row+1]<=0;
     if(feedback_row+1==rows)begin
      coefficient_packet_ready<=1;
      if(feedback_group+1==groups)begin
       for(r=0;r<10;r=r+1)summary_maxima[r*40+:40]<=r<rows?(r==feedback_row?frame_maximum[39:0]:work_max[r]):40'd0;
       summary_valid<=1;
      end
     end
    end
   if(summary_pop)begin summary_valid<=0;summary_seen<=1;end
   if(coefficient_expand_fire)begin coefficient_next<=coefficient_next+1'b1;coefficient_packet_ready<=0;end
   if(tile_active&&seen_count==total_frames&&coefficient_next==groups&&summary_seen)tile_active<=0;
   if(begin_accept&&!bad_begin)begin
    tile_metadata[tile_reference(begin_meta)]<=begin_meta;tile_metadata_valid[tile_reference(begin_meta)]<=1;
    // Full owner was captured on this edge while its valid mask was zero.
    tile_active<=1;current_meta<=forward_begin_meta;current_exponent<=begin_exponent;
    rows<=begin_meta[18:15];groups<=begin_meta[14:13];local_maxima<=begin_local_maxima;
    previous_valid<=begin_has_previous;seen<=0;seen_count<=0;
    for(r=0;r<10;r=r+1)work_max[r]<=begin_previous_maxima[r*40+:40];
    row_pending<=0;expected_input_row<=0;expected_input_group<=0;/* Payload is invalid until all row writes set ready; do not clear it. *//* Zero selectors are payload too: current row writes precede ready. */coefficient_packet_ready<=0;coefficient_next<=0;
    summary_valid<=0;summary_seen<=0;
   end
    if(score_push)begin
     row_pending[input_row]<=1;
     if(input_row+1==rows)begin expected_input_row<=0;expected_input_group<=expected_input_group+1'b1;end
     else expected_input_row<=expected_input_row+1'b1;
    score_owned[score_tail_index]<=1;score_tile_refs[score_tail_index]<=tile_reference(input_meta);score_addresses[score_tail_index]<={input_row,input_block};
    score_tags[score_tail_index]<=score_submit;score_exponents[score_tail_index]<=current_exponent;score_local[score_tail_index]<=selected_local;
    score_submit<=score_submit+1'b1;seen[input_index]<=1;seen_count<=seen_count+1'b1;
   end
   if(score_expand_fire)score_expand<=score_expand+1'b1;
   if(score_pop)begin score_owned[score_head_index]<=0;score_head<=score_head+1'b1;end
   case({score_push,score_pop})2'b10:score_count<=score_count+1'b1;2'b01:score_count<=score_count-1'b1;default:;endcase
   if(exp_push)begin
    exp_owned[exp_tail_index]<=1;exp_tags[exp_tail_index]<=exp_submit;exp_submit<=exp_submit+1'b1;
    exp_kind[exp_tail_index]<=choose_coefficient;exp_masks[exp_tail_index]<=exp_input_mask;
    exp_tile_refs[exp_tail_index]<=choose_coefficient?tile_reference(current_meta):score_tile_refs[frame_tag[4:0]];
    exp_blocks[exp_tail_index]<=choose_coefficient?{1'b0,coefficient_next}:score_addresses[frame_tag[4:0]][2:0];
    exp_zero[exp_tail_index]<=choose_coefficient?selected_zero:32'd0;exp_score_tags[exp_tail_index]<=frame_tag;
   end
   if(exp_pop)begin exp_owned[exp_head_index]<=0;exp_head<=exp_head+1'b1;end
   case({exp_push,exp_pop})2'b10:exp_count<=exp_count+1'b1;2'b01:exp_count<=exp_count-1'b1;default:;endcase
   // Any arithmetic/protocol fault poisons uncommitted work until reset.
   if(query_end&&!query_end_safe)begin
    fatal_error<=1;fatal_code<=8'he1;fatal_meta<=(tile_metadata_valid!=0)?query_context_meta:188'd0;fatal_private_tag<=score_head;
   end else if(frame_failed)begin
    fatal_error<=1;fatal_code<={3'b100,frame_failed_code};fatal_private_tag<=frame_failed_tag;
    fatal_meta<=score_owned[frame_failed_tag[4:0]]&&score_tags[frame_failed_tag[4:0]]==frame_failed_tag?score_owner(frame_failed_tag[4:0]):188'd0;
   end else if(exp_failed)begin
    fatal_error<=1;fatal_code<=8'hd0;fatal_private_tag<=exp_failed_tag;fatal_meta<=exp_count!=0?exp_owner(exp_head_index):current_meta;
   end else if(frame_output_valid&&!frame_owner_good)begin
    fatal_error<=1;fatal_code<=8'hfc;fatal_private_tag<=frame_tag;fatal_meta<=score_owner(score_expand[4:0]);
   end else if(exp_output_valid&&(!exp_owner_good||(!exp_is_coefficient&&!exp_score_owner_good)))begin
    fatal_error<=1;fatal_code<=8'hfd;fatal_private_tag<=exp_output_tag;fatal_meta<=exp_count!=0?exp_owner(exp_head_index):188'd0;
   end else if(quantizer_output_valid&&!score_output_owner_good)begin
    fatal_error<=1;fatal_code<=8'hfe;fatal_private_tag<=quantizer_tag;fatal_meta<=score_count!=0?score_owner(score_head_index):188'd0;
   end else if(begin_accept&&bad_begin)begin
    fatal_error<=1;fatal_code<=(|begin_format_error)?{3'b001,begin_format_error}:8'h60;fatal_meta<=begin_meta;fatal_private_tag<=exp_submit;
   end else if(input_accept&&!input_packet_good)begin
    fatal_error<=1;fatal_code<=input_mask!=32'hffffffff ? 8'h62 : 8'h63;fatal_meta<=input_meta;fatal_private_tag<=score_submit;
   end
  end
 end
 `ifndef SYNTHESIS
   reg[31:0]sim_has=0;reg[39:0]sim_previous[0:31],sim_max[0:31];
  always @(posedge clk)if(!rst&&score_push)begin
   sim_has[score_tail_index]<=input_previous_valid;sim_previous[score_tail_index]<=input_previous_max;
   sim_max[score_tail_index]<=input_previous_valid?maximum40(input_previous_max,selected_local):selected_local;
  end
  reg ph=0,ch=0,mh=0;reg[187+4+3+256+21+16:0]pheld;reg[187+3+512+32+16:0]cheld;reg[187+400+10:0]mheld;
 always @(posedge clk)begin
  if(rst||fatal_error)begin ph<=0;ch<=0;mh<=0;end
  else begin
   if(query_end&&!query_end_safe)$fatal(1,"compact owner query retired while tickets still live");
   if(query_end&&begin_accept)$fatal(1,"compact owner release/reuse same edge");
   if(score_push&&!tile_metadata_valid[tile_reference(input_meta)])$fatal(1,"compact score reference not owned");
   if(exp_push&&choose_coefficient&&!tile_metadata_valid[tile_reference(current_meta)])$fatal(1,"compact coefficient reference not owned");
   if(score_count>32||exp_count>32)$fatal(1,"prefix metadata capacity");
   if(score_push&&score_owned[score_tail_index])$fatal(1,"prefix score owner overwrite");
   if(exp_push&&exp_owned[exp_tail_index])$fatal(1,"prefix exp owner overwrite");
   if(score_expand_fire&&(frame_mask!=32'hffffffff||frame_exponent!==score_exponents[frame_tag[4:0]]||frame_maximum[47:40]!={8{frame_maximum[39]}}||coefficient_packet_ready||feedback_group!={1'b0,coefficient_next}))$fatal(1,"feedback score/packet contract");
   if(score_expand_fire&&(frame_has!==sim_has[frame_tag[4:0]]||frame_maximum[39:0]!==sim_max[frame_tag[4:0]]||frame_alpha!==(sim_has[frame_tag[4:0]]?distance40(sim_max[frame_tag[4:0]],sim_previous[frame_tag[4:0]]):48'd0)||frame_beta!==distance40(sim_max[frame_tag[4:0]],score_local[frame_tag[4:0]])))$fatal(1,"feedback alpha beta maximum reference");
   if(ph&&(!output_valid||{output_meta,output_row,output_block,output_codes,output_mass,output_private_tag}!==pheld))$fatal(1,"held score output changed");
   if(ch&&(!coefficient_valid||{coefficient_meta,coefficient_block,coefficient_values,coefficient_mask,coefficient_private_tag}!==cheld))$fatal(1,"held coefficient output changed");
   if(mh&&(!prefix_valid||{prefix_meta,prefix_maxima,prefix_mask}!==mheld))$fatal(1,"held prefix summary changed");
   ph<=output_valid&&!output_ready;ch<=coefficient_valid&&!coefficient_ready;mh<=prefix_valid&&!prefix_ready;
   if(output_valid&&!output_ready)pheld<={output_meta,output_row,output_block,output_codes,output_mass,output_private_tag};
   if(coefficient_valid&&!coefficient_ready)cheld<={coefficient_meta,coefficient_block,coefficient_values,coefficient_mask,coefficient_private_tag};
   if(prefix_valid&&!prefix_ready)mheld<={prefix_meta,prefix_maxima,prefix_mask};
  end
 end
 `endif
endmodule
