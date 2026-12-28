`timescale 1ns/1ps
// Private replacement candidate: original native RAM/reader/two packets;
// one shared EXP path for P8 and U16 coefficients. No QK or prescan here.
module native_read_capacity_retire_r1 #(parameter integer F=8,SOURCE_RADIX_KIND=1)(
 input wire clk,input wire rst,input wire begin_valid,output wire begin_ready,input wire[15:0]begin_tag,input wire[187:0]begin_meta,
 input wire tile_begin_valid,output wire tile_begin_ready,input wire[187:0]tile_begin_meta,
 input wire[4799:0]in_data,input wire in_valid,output wire in_ready,input wire[2:0]in_phase,
 input wire[31:0]in_request_id,input wire[15:0]in_epoch,input wire[31:0]in_tile_id,input wire in_last,input wire in_error,
 input wire cancel_valid,input wire[15:0]cancel_tag,
 output wire output_valid,input wire output_ready,output wire[15:0]output_tag,output wire[187:0]output_native_meta,
 output wire[12:0]output_meta,output wire[31:0]output_mask,output wire[255:0]output_codes,output wire[20:0]output_mass,
 output wire signed[8:0]output_exponent,output wire[15:0]output_private_tag,
 output wire coefficient_payload_present,output wire coefficient_valid,input wire coefficient_ready,output wire[15:0]coefficient_tag,output wire[187:0]coefficient_native_meta,
 output wire[2:0]coefficient_group,output wire[511:0]coefficient_values,output wire[31:0]coefficient_mask,output wire[15:0]coefficient_private_tag,
 output wire prefix_commit_valid,output wire[187:0]prefix_commit_meta,output wire[399:0]prefix_commit_maxima,output wire[9:0]prefix_commit_mask,
 output reg active=0,output reg done=0,output reg[15:0]done_tag=0,
 output reg failed=0,output reg[15:0]failed_tag=0,output reg[7:0]failed_code=0,output reg failure_discards_owner=0,
 output reg source_failed=0,
 input wire downstream_retire_ready
);
 reg [15:0]owner_tag;
 reg clear_source=0;
 reg [4:0]issued=0,delivered=0;
 reg [3:0]issue_row=0;
 reg [1:0]issue_group=0;
 reg front_slot=0;
 wire native_rst;
 wire front_valid;
 wire [187:0]front_meta;
 wire [1199:0]front_group_maxima;
 wire [29:0]front_group_mask;
 wire [4:0]front_error_flags;
 wire source_fatal,native_begin_ready,native_in_ready;
 wire read_valid,read_ready,response_valid,response_ready,response_error;
 wire [187:0]response_meta;
 wire [1279:0]response_data;
 wire [31:0]response_mask;
 wire [3:0]response_row;
 wire [2:0]response_block;
 wire release_valid,release_ready;
 wire [3:0]front_rows;
 wire [1:0]front_groups;
 wire [4:0]packet_count;
 wire [5:0]maximum_index;
 wire signed [39:0]local_max;
 wire source_fault;
 wire matched_cancel;
 wire source_enabled;
 wire row_input_ready;
 reg [1547:0]packets[0:1];
 reg packet_head=0,packet_tail=0;
 reg [1:0]packet_count_live=0;
 wire [187:0]row_native_meta;
 wire row_slot;
 wire [3:0]row_number;
 wire [2:0]row_group;
 wire [31:0]row_mask;
 wire [1279:0]row_scores;
 wire signed [39:0]row_local_max;
 wire row_packet_valid;
 wire packet_push;
 wire packet_pop;
 wire row_cancel_valid;
 wire [15:0]row_cancel_tag;
 reg[187:0]context_meta=0,last_norm_meta=0;
 reg[6:0]total_outputs=0,retired_outputs=0;
 reg[3:0]total_coefficients=0,retired_coefficients=0;
 reg[2:0]expected_tiles=0,tile_headers_accepted=0,native_tiles_released=0;
 reg[3:0]tile_slots=0;
 reg front_norm_started=0,retire_sent=0;
 wire norm_begin_valid,norm_begin_ready,row_state_input_ready;
 wire[187:0]norm_begin_meta;
 wire[1199:0]norm_begin_maxima;
 wire[29:0]norm_begin_mask;
 wire[399:0]norm_previous;
 wire[9:0]norm_has_previous;
 wire[4:0]norm_source_flags;
 wire norm_prefix_valid,norm_prefix_ready;
 wire[187:0]norm_prefix_meta;
 wire[399:0]norm_prefix_maxima;
 wire[9:0]norm_prefix_mask;
 wire norm_output_valid,norm_coefficient_valid,norm_fatal;
 wire[187:0]norm_output_meta,norm_coefficient_meta,norm_fatal_meta;
 wire[3:0]norm_output_row;
 wire[2:0]norm_output_group,norm_coefficient_group;
 wire[15:0]norm_score_tag,norm_coefficient_tag,norm_fatal_tag;
 wire[7:0]norm_fatal_code;
 wire[5:0]norm_score_pending,norm_exp_pending;
 wire row_active,row_waiting,row_poisoned;
 wire[187:0]row_poison_meta;
 wire[16:0]row_expected_key;
 wire row_reject_valid;
 wire[3:0]row_reject_code;
 wire[187:0]row_reject_meta;
 wire retire_ready,retire_response_valid;
 wire[1:0]retire_response_action;
 wire[3:0]retire_response_code;
 wire[187:0]retire_response_meta;
 wire retire_valid;
 wire fatal_event;
 wire first_native_bad;
 wire native_owner_bad;
 wire begin_bad;
 wire pipeline_rst;
 wire[1:0]output_tile;
 wire[12:0]row_private_meta;
 wire[187:0]output_meta_forward;
 wire[4:0]output_meta_format_error;
 function automatic[1:0]tile_index(input[15:0]key_start);
  begin case(key_start)0:tile_index=0;96:tile_index=1;192:tile_index=2;default:tile_index=3;endcase end
 endfunction

 assign native_rst=rst||clear_source;
 assign front_rows=front_meta[18:15];
 assign front_groups=front_meta[14:13];
 assign packet_count=front_rows*front_groups;
 assign maximum_index={2'd0,response_row}+{1'd0,response_row,1'b0}+response_block;
 assign local_max=front_group_maxima[maximum_index*40+:40];
 assign source_fault=source_fatal||first_native_bad||native_owner_bad||(front_valid&&front_error_flags!=0)||
   (response_valid&&(response_error||response_block>=3||response_row>=10||
                    !front_group_mask[maximum_index]||response_meta!=front_meta));
 assign matched_cancel=active&&cancel_valid&&cancel_tag==owner_tag;
 assign source_enabled=active&&!rst&&!clear_source&&!fatal_event&&!matched_cancel;
 assign tile_begin_ready=source_enabled&&native_begin_ready&&tile_headers_accepted<expected_tiles;
 assign in_ready=source_enabled&&native_in_ready;
 assign read_valid=source_enabled&&front_valid&&front_norm_started&&issued<packet_count;
 assign release_valid=source_enabled&&front_valid&&issued==packet_count&&
   delivered==packet_count&&!response_valid;
 // Two owned packets break the native RAM -> row-state combinational ready path.
 assign {row_native_meta,row_slot,row_number,row_group,row_mask,row_scores,row_local_max}=packets[packet_head];
 assign row_packet_valid=packet_count_live!=0&&source_enabled;
 // Private RAM response capacity is independent of current-owner poison.
 // Any response consumed while poison is present is discarded below.
 assign response_ready=packet_count_live<2;
 assign packet_push=response_valid&&response_ready&&source_enabled;
 assign packet_pop=row_packet_valid&&row_input_ready;
 assign row_cancel_valid=cancel_valid||source_fault;
 assign row_cancel_tag=source_fault?owner_tag:cancel_tag;
 // Replaces the old row/probability arithmetic, while keeping the sealed native
 // endpoint, valid-only group-major reader and two owned packets unchanged.
 assign retire_valid=downstream_retire_ready&&active&&!retire_sent&&retired_outputs==total_outputs&&
  retired_coefficients==total_coefficients&&native_tiles_released==expected_tiles&&
  packet_count_live==0&&!front_valid&&!response_valid&&norm_begin_ready&&
  norm_score_pending==0&&norm_exp_pending==0&&!norm_prefix_valid;
 assign fatal_event=source_fault||norm_fatal||row_poisoned||row_reject_valid||
  (retire_response_valid&&retire_response_code!=0);
 assign first_native_bad=front_valid&&front_meta[66:51]==0&&front_meta!=context_meta;
 assign native_owner_bad=front_valid&&
  {front_meta[187:131],front_meta[98:67],front_meta[50:15],front_meta[7:0]}!=
  {context_meta[187:131],context_meta[98:67],context_meta[50:15],context_meta[7:0]};
 assign begin_bad=begin_meta[187:180]!=2||!begin_meta[179]||begin_meta[98:91]>=24||begin_meta[90:83]>=16||
  begin_meta[18:15]==0||begin_meta[18:15]>10||begin_meta[50:35]==0||begin_meta[50:35]>352||
  ({1'b0,begin_meta[82:67]}+begin_meta[18:15])>{1'b0,begin_meta[50:35]}||
  begin_meta[66:51]!=0||begin_meta[14:8]!=96||
  !(begin_meta[34:19]==128||begin_meta[34:19]==320||begin_meta[34:19]==352)||
  !(SOURCE_RADIX_KIND==1||SOURCE_RADIX_KIND==2)||
  (SOURCE_RADIX_KIND==2&&$signed(begin_meta[7:0])>124);
 assign begin_ready=!active&&!rst&&!clear_source&&!failure_discards_owner;
 assign pipeline_rst=rst||clear_source;
 row_maximum_state_typed_r1 #(.SOURCE_RADIX_KIND(SOURCE_RADIX_KIND))row_state(
  .clk(clk),.rst(pipeline_rst),.input_valid(source_enabled&&front_valid&&!front_norm_started),.input_ready(row_state_input_ready),
  .input_meta(front_meta),.input_maxima(front_group_maxima),.input_group_mask(front_group_mask),.input_error_flags(front_error_flags),
  .begin_valid(norm_begin_valid),.begin_ready(norm_begin_ready),.begin_meta(norm_begin_meta),.begin_local_maxima(norm_begin_maxima),.begin_group_mask(norm_begin_mask),.begin_previous_maxima(norm_previous),.begin_has_previous(norm_has_previous),.begin_source_error_flags(norm_source_flags),
  .prefix_valid(norm_prefix_valid),.prefix_ready(norm_prefix_ready),.prefix_meta(norm_prefix_meta),.prefix_maxima(norm_prefix_maxima),.prefix_mask(norm_prefix_mask),
  .arithmetic_fatal(norm_fatal),.arithmetic_fatal_meta(norm_fatal_meta),.score_pending(norm_score_pending),.exp_pending(norm_exp_pending),
  .control_valid(retire_valid),.control_ready(retire_ready),.control_action(2'd2),.control_meta(last_norm_meta),
  .control_response_valid(retire_response_valid),.control_response_ready(1'b1),.control_response_action(retire_response_action),.control_response_code(retire_response_code),.control_response_meta(retire_response_meta),
  .reject_valid(row_reject_valid),.reject_ready(1'b1),.reject_code(row_reject_code),.reject_meta(row_reject_meta),.flush_norm(),
  .active(row_active),.waiting_summary(row_waiting),.poisoned(row_poisoned),.poison_meta(row_poison_meta),.expected_key_start(row_expected_key),.debug_maxima(),.debug_has_previous(),.owner_meta());
 sequential_feedback_norm_diag_r1 #(.F(F),.SOURCE_RADIX_KIND(SOURCE_RADIX_KIND))norm(
  .clk(clk),.rst(pipeline_rst),.query_end(retire_response_valid&&retire_response_code==0),.begin_valid(norm_begin_valid&&source_enabled),.begin_ready(norm_begin_ready),
  .begin_meta(norm_begin_meta),.begin_local_maxima(norm_begin_maxima),.begin_group_mask(norm_begin_mask),.begin_previous_maxima(norm_previous),.begin_has_previous(norm_has_previous),.begin_source_error_flags(norm_source_flags),
  .input_valid(row_packet_valid),.input_ready(row_input_ready),.input_meta(row_native_meta),.input_row(row_number),.input_block(row_group),.input_scores(row_scores),.input_mask(row_mask),
  .prefix_valid(norm_prefix_valid),.prefix_ready(norm_prefix_ready),.prefix_meta(norm_prefix_meta),.prefix_maxima(norm_prefix_maxima),.prefix_mask(norm_prefix_mask),
  .output_valid(norm_output_valid),.output_ready(output_ready),.output_meta(norm_output_meta),.output_row(norm_output_row),.output_block(norm_output_group),.output_codes(output_codes),.output_mass(output_mass),.output_private_tag(norm_score_tag),
  .coefficient_payload_present(coefficient_payload_present),.coefficient_valid(norm_coefficient_valid),.coefficient_ready(coefficient_ready),.coefficient_meta(norm_coefficient_meta),.coefficient_block(norm_coefficient_group),.coefficient_values(coefficient_values),.coefficient_mask(coefficient_mask),.coefficient_private_tag(norm_coefficient_tag),
  .fatal_error(norm_fatal),.fatal_code(norm_fatal_code),.fatal_meta(norm_fatal_meta),.fatal_private_tag(norm_fatal_tag),.debug_score_pending(norm_score_pending),.debug_exp_pending(norm_exp_pending));
 assign output_tile=tile_index(norm_output_meta[66:51]);
 assign row_private_meta={row_slot,row_native_meta[86:83],tile_index(row_native_meta[66:51]),row_number,row_group[1:0]};
 qk_score_header_to_exponent_r1 output_contract(SOURCE_RADIX_KIND[1:0],norm_output_meta,output_meta_forward,output_exponent,output_meta_format_error);
 assign output_valid=norm_output_valid&&source_enabled;
 assign output_tag=owner_tag;assign output_native_meta=norm_output_meta;
 assign output_meta={tile_slots[output_tile],norm_output_meta[86:83],output_tile,norm_output_row,norm_output_group[1:0]};
 assign output_mask=32'hffffffff;assign output_private_tag=norm_score_tag;
 assign coefficient_valid=norm_coefficient_valid&&source_enabled;
 assign coefficient_tag=owner_tag;assign coefficient_native_meta=norm_coefficient_meta;
 assign coefficient_group=norm_coefficient_group;assign coefficient_private_tag=norm_coefficient_tag;
 assign prefix_commit_valid=norm_prefix_valid&&norm_prefix_ready&&source_enabled;
 assign prefix_commit_meta=norm_prefix_meta;assign prefix_commit_maxima=norm_prefix_maxima;assign prefix_commit_mask=norm_prefix_mask;
 always @(posedge clk)begin
  done<=0;failed<=0;failure_discards_owner<=0;
  if(rst)begin
   active<=0;context_meta<=0;last_norm_meta<=0;total_outputs<=0;retired_outputs<=0;
   total_coefficients<=0;retired_coefficients<=0;expected_tiles<=0;tile_headers_accepted<=0;
   native_tiles_released<=0;tile_slots<=0;front_norm_started<=0;retire_sent<=0;
  end else begin
   if(clear_source)begin front_norm_started<=0;end
   else begin
    if(norm_begin_valid&&norm_begin_ready&&source_enabled)begin
     front_norm_started<=1;last_norm_meta<=front_meta;tile_slots[tile_index(front_meta[66:51])]<=front_slot;
    end
    if(release_valid&&release_ready)front_norm_started<=0;
   end
   if(cancel_valid&&(!active||cancel_tag!=owner_tag))begin failed<=1;failed_tag<=cancel_tag;failed_code<=8'h01;end
   if(matched_cancel)begin
    active<=0;failed<=1;failed_tag<=owner_tag;failed_code<=8'h04;failure_discards_owner<=1;
   end else if(active&&fatal_event)begin
    active<=0;failed<=1;failed_tag<=owner_tag;failure_discards_owner<=1;
    failed_code<=source_fault?8'h20:norm_fatal?norm_fatal_code:row_reject_valid?{4'h6,row_reject_code}:8'h70;
   end else begin
    if(begin_valid&&begin_ready)begin
     if(begin_bad)begin failed<=1;failed_tag<=begin_tag;failed_code<=8'h03;end
     else begin
      active<=1;context_meta<=begin_meta;retired_outputs<=0;retired_coefficients<=0;
      // key_total is 16 bits; division by G32 is a bit slice, max 11.
      total_outputs<=begin_meta[18:15]*begin_meta[27:24];
      total_coefficients<=begin_meta[27:24];
      expected_tiles<=begin_meta[34:19]==128?3'd2:3'd4;
      tile_headers_accepted<=0;native_tiles_released<=0;front_norm_started<=0;retire_sent<=0;tile_slots<=0;
     end
    end
    if(active)begin
     if(tile_begin_valid&&tile_begin_ready)tile_headers_accepted<=tile_headers_accepted+1'b1;
     if(release_valid&&release_ready)native_tiles_released<=native_tiles_released+1'b1;
     if(output_valid&&output_ready)retired_outputs<=retired_outputs+1'b1;
     if(coefficient_valid&&coefficient_ready)retired_coefficients<=retired_coefficients+1'b1;
     if(retire_valid&&retire_ready)retire_sent<=1;
     if(retire_response_valid&&retire_response_code==0)begin active<=0;done<=1;done_tag<=owner_tag;end
    end
   end
  end
 end
 // synthesis translate_off
 always @(posedge clk)if(!rst&&active&&!clear_source&&!matched_cancel&&!fatal_event)begin
  if(output_valid&&(output_meta_format_error!=0||retired_outputs>=total_outputs))$fatal(1,"native shared output ownership/count");
  if(coefficient_valid&&retired_coefficients>=total_coefficients)$fatal(1,"native shared coefficient count");
  if(done&&(norm_score_pending||norm_exp_pending||packet_count_live||front_valid||response_valid))$fatal(1,"native shared done before drain");
 end
 // synthesis translate_on

 score_endpoint32 endpoint(
   .clk(clk),.rst(native_rst),.begin_valid(tile_begin_valid&&source_enabled&&tile_headers_accepted<expected_tiles),.begin_ready(native_begin_ready),
   .begin_version(tile_begin_meta[187:180]),.begin_final_score(tile_begin_meta[179]),
   .begin_request_id(tile_begin_meta[178:147]),.begin_epoch(tile_begin_meta[146:131]),
   .begin_tile_id(tile_begin_meta[130:99]),.begin_layer(tile_begin_meta[98:91]),.begin_head(tile_begin_meta[90:83]),
   .begin_query_start(tile_begin_meta[82:67]),.begin_key_start(tile_begin_meta[66:51]),
   .begin_query_total(tile_begin_meta[50:35]),.begin_key_total(tile_begin_meta[34:19]),
   .begin_rows(tile_begin_meta[18:15]),.begin_keys(tile_begin_meta[14:8]),.begin_radix(tile_begin_meta[7:0]),
   .in_data(in_data),.in_valid(in_valid&&source_enabled),.in_ready(native_in_ready),.in_phase(in_phase),
   .in_request_id(in_request_id),.in_epoch(in_epoch),.in_tile_id(in_tile_id),.in_last(in_last),.in_error(in_error),
   .front_valid(front_valid),.front_meta(front_meta),.front_group_maxima(front_group_maxima),
   .front_group_mask(front_group_mask),.front_error_flags(front_error_flags),
   .read_valid(read_valid),.read_ready(read_ready),.read_row(issue_row),.read_block({1'b0,issue_group}),
   .response_valid(response_valid),.response_ready(response_ready),.response_meta(response_meta),
   .response_data(response_data),.response_mask(response_mask),.response_row(response_row),
   .response_block(response_block),.response_error(response_error),
   .release_valid(release_valid),.release_ready(release_ready),.fatal_error(source_fatal));
 always @(posedge clk)begin
   clear_source<=0;source_failed<=0;
   if(rst)begin clear_source<=0;issued<=0;delivered<=0;issue_row<=0;issue_group<=0;front_slot<=0;end
   else begin
     if(begin_valid&&begin_ready)owner_tag<=begin_tag;
     if(source_fault)source_failed<=1;
     if(source_fault||matched_cancel||(failed&&failure_discards_owner))clear_source<=1;
     if(clear_source)begin issued<=0;delivered<=0;issue_row<=0;issue_group<=0;front_slot<=0;end
     else if(release_valid&&release_ready)begin
       issued<=0;delivered<=0;issue_row<=0;issue_group<=0;front_slot<=!front_slot;
     end else begin
       if(read_valid&&read_ready)begin
         issued<=issued+1'b1;
         if(issue_row+1'b1==front_rows)begin issue_row<=0;issue_group<=issue_group+1'b1;end
         else issue_row<=issue_row+1'b1;
       end
       if(packet_push)delivered<=delivered+1'b1;
     end
   end
 end
 always @(posedge clk)begin
   if(rst||clear_source)begin packet_head<=0;packet_tail<=0;packet_count_live<=0;end
   else begin
     if(packet_push)begin
       packets[packet_tail]<={response_meta,front_slot,response_row,response_block,response_mask,response_data,local_max};
       packet_tail<=!packet_tail;
     end
     if(packet_pop)packet_head<=!packet_head;
     case({packet_push,packet_pop})
       2'b10:packet_count_live<=packet_count_live+1'b1;
       2'b01:packet_count_live<=packet_count_live-1'b1;
       default:packet_count_live<=packet_count_live;
     endcase
   end
 end
 // synthesis translate_off
 always @(posedge clk)if(!rst&&!clear_source&&source_enabled)begin
   if(issued>packet_count&&front_valid)$fatal(1,"issued padded group");
   if(delivered>issued)$fatal(1,"response without issued group");
   if(read_valid&&(issue_row>=front_rows||issue_group>=front_groups))$fatal(1,"invalid-only read");
   if(packet_count_live>2)$fatal(1,"native row packet overflow");
 end
 // synthesis translate_on
`ifndef SYNTHESIS
 always @(posedge clk)if(!rst&&response_valid&&response_ready&&!source_enabled)begin
  if(packet_push)$fatal(1,"poisoned private RAM response enqueued");
  if(active&&!clear_source&&!fatal_event&&!matched_cancel)$fatal(1,"private response discarded without owner barrier");
 end
`endif
endmodule
