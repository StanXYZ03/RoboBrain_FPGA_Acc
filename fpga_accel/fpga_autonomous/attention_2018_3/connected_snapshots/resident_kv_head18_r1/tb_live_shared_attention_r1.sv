`timescale 1ns/1ps
module tb_live_shared_attention_r1;
reg qk_load_begin_valid=0;
wire qk_load_begin_ready;
reg [187:0]qk_load_begin_owner=0;
reg [15:0]qk_load_begin_tag=0;
reg [1:0]qk_load_K_mode=0;
reg [219:0]qk_load_K_id=0,qk_retire_K_id=0;
reg qk_retire_K_valid=0;
wire qk_retire_K_ready,qk_resident_K_valid;

reg qk_load_valid=0;
wire qk_load_ready;
reg [187:0]qk_load_owner=0;
reg [15:0]qk_load_tag=0;
reg qk_load_is_K=0;
reg [9:0]qk_load_index=0;
reg [287:0]qk_load_data=0;
reg qk_load_last=0;
reg qk_load_cancel_valid=0;
reg [187:0]qk_load_cancel_owner=0;
reg [15:0]qk_load_cancel_tag=0;
wire qk_ignored_cancel;
reg qk_release_valid=0;
wire qk_release_ready;
reg [187:0]qk_release_owner=0;
reg [15:0]qk_release_tag=0;
wire qk_ignored_release;
wire qk_bank_valid;
wire qk_bank_loaded;
wire [187:0]qk_bank_owner;
wire [15:0]qk_bank_tag;
wire signed[9:0]qk_bank_minimum_R;
wire qk_load_failed;
wire [7:0]qk_load_failed_code;
wire [187:0]qk_load_failed_owner;
wire [15:0]qk_load_failed_tag;
reg begin_valid;
wire begin_ready;
reg [15:0]begin_tag;
reg [187:0]begin_meta;
wire output_valid;
reg output_ready;
wire [15:0]output_tag;
wire [187:0]output_native_meta;
wire [12:0]output_meta;
wire [31:0]output_mask;
wire [255:0]output_codes;
wire [20:0]output_mass;
wire signed[8:0]output_exponent;
wire [15:0]output_private_tag;
wire coefficient_valid;
reg coefficient_ready;
wire [15:0]coefficient_tag;
wire [187:0]coefficient_native_meta;
wire [2:0]coefficient_group;
wire [511:0]coefficient_values;
wire [31:0]coefficient_mask;
wire [15:0]coefficient_private_tag;
wire prefix_commit_valid;
wire [187:0]prefix_commit_meta;
wire [399:0]prefix_commit_maxima;
wire [9:0]prefix_commit_mask;
wire active;
wire done;
wire [15:0]done_tag;
wire failed;
wire [15:0]failed_tag;
wire [7:0]failed_code;
wire failure_discards_owner;
wire source_failed;
wire scale_valid;
reg scale_ready;
wire [15:0]scale_owner_tag;
wire [187:0]scale_native_meta;
wire [159:0]scale_gamma;
wire [959:0]scale_values;
wire [479:0]scale_weights;
wire [9:0]scale_row_mask;
wire [29:0]scale_group_mask;
wire context_valid;
wire context_ready;
wire [2888:0]context_data;
wire [187:0]context_native_meta;
wire [15:0]context_owner_tag;
wire [1:0]context_group;
wire [159:0]context_gamma;
wire [9:0]context_row_mask;
wire context_group_valid;
wire context_gamma_valid;
wire [249:0]context_mass_values;
wire context_mass_valid;
wire context_mass_final;
wire [7:0]debug_mass_failure_code;
wire cache_failed;
wire [3:0]cache_error_code;
wire [3:0]debug_cache_slot_states;
wire [2:0]debug_retired_tiles;
wire debug_binding_fault;
wire [7:0]debug_binding_fault_reason;
reg v_load_begin_valid;
wire v_load_begin_ready;
reg [15:0]v_load_begin_tag;
reg [187:0]v_load_begin_owner;
reg [15:0]v_load_begin_generation;
reg [15:0]v_load_key_count;
reg v_load_valid;
wire v_load_ready;
reg [15:0]v_load_tag;
reg [187:0]v_load_owner;
reg [15:0]v_load_generation;
reg [9:0]v_load_index;
reg [271:0]v_load_data;
reg v_load_last;
wire v_bank_valid;
wire v_bank_loaded;
wire [15:0]v_bank_tag;
wire [187:0]v_bank_owner;
wire [15:0]v_bank_generation;
wire [15:0]v_bank_key_count;
wire [9:0]v_bank_block_count;
wire signed[7:0]v_bank_radix;
wire v_bank_zero_head;
reg v_acquire_valid;
wire v_acquire_ready;
reg [15:0]v_acquire_V_tag;
reg [187:0]v_acquire_V_owner;
reg [15:0]v_acquire_V_generation;
reg [15:0]v_acquire_query_tag;
reg [187:0]v_acquire_query_owner;
wire v_lease_valid;
wire v_output_valid;

wire [15:0]v_output_query_tag;
wire [187:0]v_output_query_owner;
wire [15:0]v_output_V_tag;
wire [187:0]v_output_V_owner;
wire [15:0]v_output_V_generation;
wire [9:0]v_output_index;
wire v_output_last;
reg v_release_valid;
wire v_release_ready;
reg [15:0]v_release_query_tag;
reg [187:0]v_release_query_owner;
reg [15:0]v_release_V_tag;
reg [187:0]v_release_V_owner;
reg [15:0]v_release_V_generation;
wire v_lease_released;
reg v_retire_valid;
wire v_retire_ready;
reg [15:0]v_retire_tag;
reg [187:0]v_retire_owner;
reg [15:0]v_retire_generation;
wire v_bank_retired;
reg v_cancel_valid;
reg v_cancel_is_query;
reg [15:0]v_cancel_tag;
reg [187:0]v_cancel_owner;
reg [15:0]v_cancel_generation;
wire v_ignored_cancel;
wire v_failed;
wire [7:0]v_failed_code;
wire [15:0]v_failed_V_tag;
wire [187:0]v_failed_V_owner;
wire [15:0]v_failed_V_generation;
wire v_failed_query_valid;
wire [15:0]v_failed_query_tag;
wire [187:0]v_failed_query_owner;
wire join_ready;
wire join_valid;
wire join_first_column;
wire join_last_column;
wire signed[7:0]join_radix;
wire join_zero_head;
wire [187:0]failed_query_owner;
reg qk_begin_valid;
wire qk_begin_ready;
reg [187:0]qk_begin_meta;
reg [15:0]qk_begin_tag;
reg [8:0]qk_begin_groups;
reg qk_context_valid;
wire qk_context_ready;
reg [28998:0]qk_context_data;
reg [187:0]qk_context_meta;
reg [15:0]qk_context_tag;
reg [8:0]qk_context_group;
reg query_cancel_valid;
reg [187:0]query_cancel_owner;
reg [15:0]query_cancel_tag;
reg [187:0]query_cancel_V_owner;
reg [15:0]query_cancel_V_tag;
reg [15:0]query_cancel_V_generation;
wire ignored_query_cancel;
wire final_valid;
reg final_ready;
wire [127:0]final_data;
wire [9:0]final_offset;
wire [187:0]final_owner;
wire [15:0]final_tag;
wire [187:0]final_V_owner;
wire [15:0]final_V_tag;
wire [15:0]final_V_generation;
wire [187:0]event_V_owner;
wire [15:0]event_V_tag;
wire [15:0]event_V_generation;
initial begin_valid=0;
initial begin_tag=0;
initial begin_meta=0;
initial output_ready=0;
initial coefficient_ready=0;
initial scale_ready=0;
initial v_load_begin_valid=0;
initial v_load_begin_tag=0;
initial v_load_begin_owner=0;
initial v_load_begin_generation=0;
initial v_load_key_count=0;
initial v_load_valid=0;
initial v_load_tag=0;
initial v_load_owner=0;
initial v_load_generation=0;
initial v_load_index=0;
initial v_load_data=0;
initial v_load_last=0;
initial v_acquire_valid=0;
initial v_acquire_V_tag=0;
initial v_acquire_V_owner=0;
initial v_acquire_V_generation=0;
initial v_acquire_query_tag=0;
initial v_acquire_query_owner=0;
initial v_release_valid=0;
initial v_release_query_tag=0;
initial v_release_query_owner=0;
initial v_release_V_tag=0;
initial v_release_V_owner=0;
initial v_release_V_generation=0;
initial v_retire_valid=0;
initial v_retire_tag=0;
initial v_retire_owner=0;
initial v_retire_generation=0;
initial v_cancel_valid=0;
initial v_cancel_is_query=0;
initial v_cancel_tag=0;
initial v_cancel_owner=0;
initial v_cancel_generation=0;
initial qk_begin_valid=0;
initial qk_begin_meta=0;
initial qk_begin_tag=0;
initial qk_begin_groups=0;
initial qk_context_valid=0;
initial qk_context_data=0;
initial qk_context_meta=0;
initial qk_context_tag=0;
initial qk_context_group=0;
initial query_cancel_valid=0;
initial query_cancel_owner=0;
initial query_cancel_tag=0;
initial query_cancel_V_owner=0;
initial query_cancel_V_tag=0;
initial query_cancel_V_generation=0;
initial final_ready=0;
 integer nRet=0,nCommit=0,nFinal=0,nState=0,op=-1,op_fixture=0,op_pv=0,nPair=0,nRaw=0,nRetOp=0,fd_math;
 reg[39:0]PV_gold[0:115199],state_gold[0:76799];reg[31:0]final_gold[0:19199];
 initial begin $readmemh("PV_outputs.mem",PV_gold);$readmemh("state_gold.mem",state_gold);$readmemh("final_gold.mem",final_gold);end
 reg clk=0,rst=1;always #2.5 clk=~clk;
 localparam[187:0]ROOT_TEMPLATE=188'h02ffffffffffffb800000000020000000000b000b0560e6;
 reg[187:0]root,vobject;reg[15:0]tag,generation;reg[15:0]object_tag;integer head_slice=0,fd_head;integer which=0,rows=0,mode=0,load_count=0,keys=0;
 reg[28998:0]QK_contexts[0:1];reg[39:0]QK_scores[0:959];reg[255:0]P8_rows[0:109];reg[24:0]mass_rows[0:109],snapshot_rows[0:49];
 reg[31:0]coefficient_rows[0:109],scale_rows[0:109],shape_scales[0:3599];
 reg[15:0]shape_weights[0:3599],shape_gammas[0:1199];reg[24:0]shape_snapshots[0:1199];reg[15:0]weight_rows[0:109],gamma_rows[0:39];reg[271:0]V_blocks[0:703];
 integer cycle=0,fd,nW=0,nP=0,nC=0,nS=0,nX=0,nJ=0,nD=0,nE=0,nQ=0,nF=0,completed=0,errors=0,context_first=0,V_first=0;
 integer ag,ti,gg,rr;reg[7:0]last_error;
 function automatic[187:0]tile_meta(input integer t);reg[187:0]h;
  begin h=root;if(t!=0)begin h[130:99]=root[130:99]+t;h[66:51]=16'(t*96);h[14:8]=7'((keys-t*96)<96?(keys-t*96):96);end tile_meta=h;end
 endfunction
 function automatic integer tile_count;begin tile_count=(keys+95)/96;end endfunction
 function automatic integer group_count(input integer t);begin group_count=((keys-t*96)<96?(keys-t*96):96)/32;end endfunction
 function automatic integer abs_group(input integer t,input integer g);begin abs_group=t*3+g;end endfunction
 function automatic[249:0]mass_pack(input integer t);reg[249:0]v;
  begin v=0;for(integer k=0;k<rows;k=k+1)v[k*25+:25]=shape_snapshots[((which-400)*4+t)*10+k];mass_pack=v;end
 endfunction
 function automatic[159:0]gamma_pack(input integer t);reg[159:0]v;
  begin v=0;for(integer k=0;k<rows;k=k+1)v[k*16+:16]=shape_gammas[((which-400)*4+t)*10+k];gamma_pack=v;end
 endfunction
 function automatic[959:0]scales_pack(input integer t);reg[959:0]v;
  begin v=0;for(integer r=0;r<rows;r=r+1)for(integer g=0;g<group_count(t);g=g+1)v[(r*3+g)*32+:32]=shape_scales[((which-400)*4+t)*30+r*3+g];scales_pack=v;end
 endfunction
 function automatic[479:0]weights_pack(input integer t);reg[479:0]v;
  begin v=0;for(integer r=0;r<rows;r=r+1)for(integer g=0;g<group_count(t);g=g+1)v[(r*3+g)*16+:16]=shape_weights[((which-400)*4+t)*30+r*3+g];weights_pack=v;end
 endfunction
 function automatic[29:0]groups_pack(input integer t);reg[29:0]v;
  begin v=0;for(integer r=0;r<rows;r=r+1)for(integer g=0;g<group_count(t);g=g+1)v[r*3+g]=1;groups_pack=v;end
 endfunction
  function automatic integer sample_cycle;
   begin sample_cycle=$rtoi(($realtime+2.5)/5.0);end
  endfunction
  live_shared_attention_r1 #(.RESIDENT_K(1)) dut(.*);
 always @(posedge clk)if(!rst)begin
  if(qk_load_failed&&(qk_load_failed_owner!==root||qk_load_failed_tag!==tag))$fatal(1,"QK load failure lost root identity");
  if(qk_load_valid&&qk_load_ready)$fdisplay(fd,"QI %0d %0d %047h %0d %0d %0d %h",sample_cycle(),which,qk_load_owner,qk_load_tag,qk_load_is_K,qk_load_index,qk_load_data);
  if(qk_load_begin_valid&&qk_load_begin_ready)$fdisplay(fd,"KR %0d %0d %047h %0d %0d %055h",sample_cycle(),which,qk_load_begin_owner,qk_load_begin_tag,qk_load_K_mode,qk_load_K_id);
  if(qk_load_begin_valid&&qk_load_begin_ready)$fdisplay(fd,"QH %0d %0d %047h %0d",sample_cycle(),which,qk_load_begin_owner,qk_load_begin_tag);
 end

 always @(posedge clk)if(!rst)begin
   if(v_load_begin_valid&&v_load_begin_ready)$fdisplay(fd_head,"VH %0d %047h %0d %0d %0d",sample_cycle(),v_load_begin_owner,v_load_begin_tag,v_load_begin_generation,v_load_key_count);
   if(v_load_valid&&v_load_ready)$fdisplay(fd_head,"VD %0d %0d %h",sample_cycle(),v_load_index,v_load_data);
   if(v_acquire_valid&&v_acquire_ready)$fdisplay(fd_head,"A %0d %0d %047h %0d %047h %0d %0d",sample_cycle(),head_slice,v_acquire_query_owner,v_acquire_query_tag,v_acquire_V_owner,v_acquire_V_tag,v_acquire_V_generation);
   if(begin_valid&&begin_ready)$fdisplay(fd_head,"B %0d %0d %047h %0d",sample_cycle(),head_slice,begin_meta,begin_tag);
   if(done)$fdisplay(fd_head,"D %0d %0d %047h %0d",sample_cycle(),head_slice,root,done_tag);
   if(v_release_valid&&v_release_ready)$fdisplay(fd_head,"R %0d %0d %047h %0d %047h %0d %0d",sample_cycle(),head_slice,v_release_query_owner,v_release_query_tag,v_release_V_owner,v_release_V_tag,v_release_V_generation);
   if(v_retire_valid&&v_retire_ready)$fdisplay(fd_head,"VR %0d %047h %0d %0d",sample_cycle(),v_retire_owner,v_retire_tag,v_retire_generation);
 end
 always @(negedge clk)begin
   output_ready=1;coefficient_ready=1;scale_ready=1;
   final_ready=1;

 end
 always @(posedge clk)begin
  cycle=$rtoi(($realtime+2.5)/5.0);if(cycle>200000)$fatal(1,"live connected watchdog");
  if(!rst)begin
   if(cycle%1000==0)$display("DIAG c%0d phase%0d tile%0d QK%0d PV%0d RAM%0d FP%0d payload%0d join%0d loader%0d",sample_cycle(),dut.phase,dut.tile_index,nW,nRet,nState,nFinal,dut.n_context_payload_valid,join_valid,dut.loader.phase);
   if(dut.native.public_context_fire&&!dut.native.current_is_padding&&!dut.native.last_column_acked&&!dut.native.joined_last_fire)context_first=context_first+1;
   if(dut.native.joined_last_fire&&!dut.native.context_acked&&!dut.native.public_context_fire)V_first=V_first+1;
   if(failed)begin
    $fdisplay(fd,"E %0d %0d %047h %0d %02h %0d",sample_cycle(),which,failed_query_owner,failed_tag,failed_code,failure_discards_owner);
    if(failed_query_owner!==root||failed_tag!==tag||!failure_discards_owner)$fatal(1,"fatal root binding code%02h",failed_code);
    nE=nE+1;errors=errors+1;last_error=failed_code;
   end
   if(qk_context_valid&&qk_context_ready)begin nQ=nQ+1;$fdisplay(fd,"Q %0d %0d %047h %0d %0d",sample_cycle(),which,qk_context_meta,qk_context_tag,qk_context_group);end
   if(qk_begin_valid&&qk_begin_ready)begin
    if(qk_begin_meta!==tile_meta(nF)||qk_begin_tag!==tag)$fatal(1,"QK frame binding");
    nF=nF+1;$fdisplay(fd,"F %0d %0d %047h %0d",sample_cycle(),which,qk_begin_meta,qk_begin_tag);
   end
   if(dut.t_score_valid&&dut.t_score_ready)begin
    if(mode||dut.t_score_owner!==tile_meta(nW/8)||dut.t_score_tag!==tag||dut.t_score_phase!==3'(nW%8)||dut.t_score_last!==(nW%8==7))$fatal(1,"W40 complete identity/order");
    for(integer k=0;k<120;k=k+1)begin
     if(((nW%8)*120+k)/96<rows&&((nW%8)*120+k)%96<((keys-(nW/8)*96>=96)?96:keys-(nW/8)*96))begin
      if(dut.t_score_data[k*40+:40]!==QK_scores[(nW%8)*120+k])$fatal(1,"real valid integer matrix score");
     end else if(dut.t_score_data[k*40+:40]!==40'd0)$fatal(1,"real RAM masked row/column score not zero");
    end
    $fdisplay(fd,"W %0d %0d %047h %0d %0d %h",sample_cycle(),which,dut.t_score_owner,dut.t_score_tag,dut.t_score_phase,dut.t_score_data);nW=nW+1;
   end
   if(output_valid&&output_ready)begin
    ag=nP/rows;ti=ag/3;gg=ag%3;rr=nP%rows;
    if(mode||output_native_meta!==tile_meta(ti)||output_tag!==tag||output_meta[5:2]!==4'(rr)||output_meta[1:0]!==2'(gg)||output_mask!==32'hffffffff||output_exponent!==-9'sd29||output_codes!==P8_rows[ag*10+rr]||output_mass!==mass_rows[ag*10+rr])$fatal(1,"native P8 code/local mass ag%0d row%0d",ag,rr);
    $fdisplay(fd,"P %0d %0d %047h %0d %0d %0d %064h %0d %0d",sample_cycle(),which,output_native_meta,output_tag,rr,gg,output_codes,output_mass,$signed(output_exponent));nP=nP+1;
   end
   if(coefficient_valid&&coefficient_ready)begin
    ti=nC/3;gg=nC%3;
    if(mode||coefficient_native_meta!==tile_meta(ti)||coefficient_tag!==tag||coefficient_group!==3'(gg)||coefficient_mask!==((32'd1<<(2*rows))-1))$fatal(1,"coefficient binding");
    for(integer k=0;k<16;k=k+1)if(coefficient_values[k*32+:32]!==((k<rows)?coefficient_rows[nC*10+k]:32'd0))$fatal(1,"U16 alpha beta numerical");
    $fdisplay(fd,"C %0d %0d %047h %0d %0d %h %h",sample_cycle(),which,coefficient_native_meta,coefficient_tag,gg,coefficient_values,coefficient_mask);nC=nC+1;
   end
   if(scale_valid&&scale_ready)begin
    if(mode||scale_native_meta!==tile_meta(nS)||scale_owner_tag!==tag||scale_gamma!==gamma_pack(nS)||scale_row_mask!==((10'd1<<rows)-1)||scale_group_mask!==groups_pack(nS)||scale_values!==scales_pack(nS)||scale_weights!==weights_pack(nS))$fatal(1,"actual folded U16/two-round FP32 scales tile%0d",nS);
    $fdisplay(fd,"S %0d %0d %047h %0d %h %h %h",sample_cycle(),which,scale_native_meta,scale_owner_tag,scale_values,scale_weights,scale_gamma);nS=nS+1;
   end
   if(context_valid&&context_ready)begin
    ti=nX/4;gg=nX%4;
    if(mode||context_native_meta!==tile_meta(ti)||context_owner_tag!==tag||context_group!==2'(gg)||context_group_valid!==(gg<group_count(ti))||context_mass_valid!==(gg==0)||context_mass_final!==(gg==0&&ti==tile_count()-1)||context_mass_values!==mass_pack(ti))$fatal(1,"N96 context mass/final/sequence");
    $fdisplay(fd,"X %0d %0d %047h %0d %0d %h",sample_cycle(),which,context_native_meta,context_owner_tag,gg,context_mass_values);nX=nX+1;
   end
   if(join_valid&&join_ready)begin
    ag=nJ;ti=ag/3;gg=ag%3;
    if(mode||context_native_meta!==tile_meta(ti)||context_owner_tag!==tag||context_group!==2'(gg)||!context_group_valid||context_gamma_valid!==(gg==0)||context_gamma!==gamma_pack(ti)||context_mass_values!==mass_pack(ti)||context_mass_valid!==(gg==0)||context_mass_final!==(gg==0&&ti==tile_count()-1)||v_output_query_owner!==root||v_output_query_tag!==tag||v_output_V_owner!==vobject||v_output_V_tag!==object_tag||v_output_V_generation!==generation||v_output_index!==10'(nJ*64+63)||join_radix!==(keys==320?-8'sd26:-8'sd26)||join_zero_head||!join_first_column||!join_last_column)$fatal(1,"joined P8 V full owner mass/column %0d",nJ);
    for(integer k=0;k<10;k=k+1)if(context_data[k*256+:256]!==((k<rows)?P8_rows[ag*10+k]:256'd0)||context_data[2560+k*32+:32]!==((k<rows)?shape_scales[((which-400)*4+ti)*30+k*3+gg]:32'd0))$fatal(1,"joined codes/P-scale %0d",nJ);
    if(context_data[2888:2880]!=0)$fatal(1,"reserved context bits");
    $fdisplay(fd,"JG %0d %0d %047h %0d %0d %h %h",sample_cycle(),which,context_native_meta,context_owner_tag,nJ,context_data,context_mass_values);nJ=nJ+1;
   end
   if(begin_valid&&begin_ready)$fdisplay(fd,"QB %0d %0d %047h %0d",sample_cycle(),which,begin_meta,begin_tag);
   if(dut.t_begin_valid&&dut.t_begin_ready)begin
    op=op+1;op_fixture=(which-400)*4+dut.tile_index;op_pv=dut.t_begin_is_PV;nPair=0;nRaw=0;nRetOp=0;
    $fdisplay(fd_math,"B %0d %0d %0d %0d %0d %047h %0d %0d %047h %0d %0d",sample_cycle(),op,op_fixture,op_pv,op_pv,dut.t_begin_owner,dut.t_begin_tag,$signed(dut.t_begin_radix),dut.t_begin_V_owner,dut.t_begin_V_tag,dut.t_begin_V_generation);
   end
   if(dut.t_context_valid&&dut.t_context_ready)$fdisplay(fd_math,"C %0d %0d %0d",sample_cycle(),op,dut.t_context_group);
   if(dut.t_load_begin_valid&&dut.t_load_begin_ready)$fdisplay(fd_math,"L %0d %0d %0d",sample_cycle(),op,dut.t_load_group);
   if(dut.t_column_valid||dut.t_column_ready)$fatal(1,"per-column V stream used in resident path");
   if(dut.matrix_state.engine.backend_pair_valid&&dut.matrix_state.engine.backend_pair_ready)begin
    $fdisplay(fd_math,"P %0d %0d %0d %0d %h",sample_cycle(),op,nPair/8,nPair%8,dut.matrix_state.engine.backend_pairs);nPair=nPair+1;
   end
   if(dut.matrix_state.engine.raw_valid&&dut.matrix_state.engine.raw_ready)begin
    $fdisplay(fd_math,"W %0d %0d %0d %h",sample_cycle(),op,nRaw,dut.matrix_state.engine.raw_data);nRaw=nRaw+1;
   end
   if(dut.t_score_valid&&dut.t_score_ready)$fdisplay(fd_math,"S %0d %0d %0d %047h %0d %h",sample_cycle(),op,dut.t_score_phase,dut.t_score_owner,dut.t_score_tag,dut.t_score_data);
   if(dut.t_retire_valid&&dut.matrix_state.retire_ready)begin
    if(dut.t_retire_owner!==tile_meta(nCommit)||dut.t_retire_tag!==tag||dut.t_retire_radix!==-8'sd26||
     dut.t_retire_V_owner!==vobject||dut.t_retire_V_tag!==object_tag||dut.t_retire_V_generation!==generation||
     dut.t_retire_offset!==10'(nRetOp*16)||dut.t_retire_last!==(nRetOp==rows*4-1))$fatal(1,"live PV retirement full scope/order");
    for(integer k=0;k<16;k=k+1)if(dut.t_retire_data[k*40+:40]!==PV_gold[op_fixture*960+(nRetOp/4)*96+(nRetOp%4)*16+k])$fatal(1,"live PV W40 mismatch");
    $fdisplay(fd,"T %0d %0d %0d %0d %h",sample_cycle(),which,op_fixture,dut.t_retire_offset,dut.t_retire_data);
    $fdisplay(fd_math,"T %0d %0d %0d %047h %0d %0d %047h %0d %0d %h",sample_cycle(),op,dut.t_retire_offset,dut.t_retire_owner,dut.t_retire_tag,$signed(dut.t_retire_radix),dut.t_retire_V_owner,dut.t_retire_V_tag,dut.t_retire_V_generation,dut.t_retire_data);
    nRet=nRet+1;nRetOp=nRetOp+1;
   end
   if(dut.matrix_state.owner_state.state.write_pop)begin
    if(dut.matrix_state.owner_state.state.write_tag!==tag)$fatal(1,"live state tag");
    for(integer k=0;k<16;k=k+1)if(dut.matrix_state.owner_state.state.write_values[k*40+:40]!==state_gold[((which-400)*4+nCommit)*640+dut.matrix_state.owner_state.state.write_offset+k])$fatal(1,"live physical state");
    $fdisplay(fd,"M %0d %0d %0d %0d %h",sample_cycle(),which,(which-400)*4+nCommit,dut.matrix_state.owner_state.state.write_offset,dut.matrix_state.owner_state.state.write_values);nState=nState+16;
   end
   if(dut.t_tile_committed)begin
    if(dut.t_committed_owner!==tile_meta(nCommit)||nRetOp!=rows*4)$fatal(1,"live state commit");
    $fdisplay(fd,"K %0d %0d %0d",sample_cycle(),which,nCommit);nCommit=nCommit+1;
   end
   if(final_valid&&final_ready)begin
    if(final_owner!==root||final_tag!==tag||final_V_owner!==vobject||final_V_tag!==object_tag||final_V_generation!==generation||final_offset!==10'(nFinal*4))$fatal(1,"live final identity");
    for(integer k=0;k<4;k=k+1)if(final_data[k*32+:32]!==final_gold[(which-400)*640+nFinal*4+k])$fatal(1,"live FP32 final offset%0d",nFinal*4+k);
    $fdisplay(fd,"O %0d %0d %0d %h",sample_cycle(),which,final_offset,final_data);nFinal=nFinal+1;
   end
   if(dut.t_done)begin
    if(nRaw!=8||nPair!=(op_pv?group_count(dut.tile_index):2)*8)$fatal(1,"actual op contribution coverage");
    $fdisplay(fd_math,"D %0d %0d",sample_cycle(),op);$fdisplay(fd_math,"E %0d %0d",sample_cycle(),op);
   end
   if(active&&(v_release_ready||v_retire_ready))$fatal(1,"lease can be prematurely released while whole root active");
   if(done)begin if(mode||nJ!=keys/32||nX!=tile_count()*4||done_tag!==tag)$fatal(1,"done before full query retirement");nD=nD+1;$fdisplay(fd,"D %0d %0d",sample_cycle(),which);end
  end
 end

 integer native_V_reads=0,native_V_writes=0;
 reg capture_V=0,half_V;
 reg[1:0]beat_V;
 reg[3:0]group_V;
 always @(posedge clk)begin:PHYSICAL_V_SCOREBOARD
  reg[271:0]word_V;
  reg[67:0]expected_V;
  integer column_V;
  if(rst)capture_V<=0;
  else begin
    if(dut.v_backing_valid)begin
      if(!dut.v_backing_ready||dut.v_backing_address!==5'(8+native_V_writes/64)||
         dut.v_backing_column!==7'(native_V_writes%64)||dut.v_backing_payload!==V_blocks[native_V_writes])
        $fatal(1,"V backing write mismatch");
      native_V_writes<=native_V_writes+1;
    end
    if(capture_V)begin
      if(!dut.matrix_state.engine.array.ram_read_valid)$fatal(1,"resident V read did not reach physical banks");
      for(integer bank=0;bank<48;bank=bank+1)begin
        column_V=(half_V?48:0)+bank;
        word_V=column_V<64?V_blocks[group_V*64+column_V]:272'd0;
        expected_V={word_V[256+beat_V*4+:4],word_V[beat_V*64+:64]};
        if(dut.matrix_state.engine.array.ram_columns[bank*68+:68]!==expected_V)
          $fatal(1,"resident V read mismatch group%0d column%0d beat%0d",group_V,column_V,beat_V);
      end
      $fdisplay(fd_math,"RV %0d %0d %0d %0d %0d",sample_cycle(),op,group_V,half_V,beat_V);
      native_V_reads<=native_V_reads+1;
    end
    capture_V<=dut.matrix_state.engine.array.w_read&&
      (dut.matrix_state.engine.array.first_read?dut.matrix_state.engine.array.pv_start:dut.matrix_state.engine.array.active_is_pv);
    half_V<=dut.matrix_state.engine.array.w_half;
    beat_V<=dut.matrix_state.engine.array.w_beat;
    group_V<=dut.matrix_state.engine.array.first_read?dut.matrix_state.engine.array.pending_v_group:dut.matrix_state.engine.array.active_v_group;
  end
 end

 task setup(input integer q,input integer nr,input integer m);
  begin
   @(negedge clk);which=q;rows=nr;mode=0;keys=352;load_count=704;
   root=ROOT_TEMPLATE;root[178:147]=32'hfe883520;root[146:131]=16'hfffe;root[130:99]=32'h71000000+head_slice*4;
   root[82:67]=16'(head_slice*10);root[50:35]=16'(keys);root[34:19]=16'(keys);root[18:15]=4'(nr);root[14:8]=96;
   tag=16'(65520+head_slice);generation=16'h91ac;object_tag=16'hffff;vobject=root;vobject[130:99]=32'h6badffff;vobject[82:67]=0;vobject[18:15]=10;begin_meta=root;begin_tag=tag;
   nRet=0;nCommit=0;nFinal=0;nState=0;nPair=0;nRaw=0;nRetOp=0;
   nW=0;nP=0;nC=0;nS=0;nX=0;nJ=0;nD=0;nE=0;nQ=0;nF=0;
   $fdisplay(fd,"VB %0d %0d %047h %0d %0d %0d %0d",sample_cycle(),which,root,tag,generation,rows,mode);
   $fdisplay(fd,"VO %0d %0d %047h %0d %0d",sample_cycle(),which,vobject,object_tag,generation);
   $fdisplay(fd_head,"H %0d %0d %0d %047h %0d %047h %0d %0d",sample_cycle(),head_slice,rows,root,tag,vobject,object_tag,generation);
   if(head_slice==0)begin
   wait(v_load_begin_ready);v_load_begin_valid=1;v_load_begin_tag=object_tag;v_load_begin_owner=vobject;v_load_begin_generation=generation;v_load_key_count=16'(keys);
   do @(posedge clk);while(!v_load_begin_ready);@(negedge clk);v_load_begin_valid=0;
   for(integer k=0;k<load_count;k=k+1)begin
    v_load_valid=1;v_load_tag=object_tag;v_load_owner=vobject;v_load_generation=generation;v_load_index=10'(k);v_load_data=V_blocks[k];v_load_last=k+1==load_count;
    do @(posedge clk);while(!v_load_ready);@(negedge clk);v_load_valid=0;
   end
   wait(v_bank_valid);@(negedge clk);if(v_bank_radix!==(keys==320?-8'sd26:-8'sd26))$fatal(1,"max shape V prescan");
   end else if(!v_bank_valid||v_bank_tag!==object_tag||v_bank_owner!==vobject||v_bank_generation!==generation||v_lease_valid)$fatal(1,"retained V object changed or still leased");
   v_acquire_valid=1;v_acquire_V_tag=object_tag;v_acquire_V_owner=vobject;v_acquire_V_generation=generation;v_acquire_query_tag=tag;v_acquire_query_owner=root;
   do @(posedge clk);while(!v_acquire_ready);@(negedge clk);v_acquire_valid=0;if(!v_lease_valid)$fatal(1,"max shape V acquire");$fdisplay(fd,"VA %0d %0d",sample_cycle(),which);
   load_real_QK();
  end
 endtask
 task load_real_QK;
  begin
   @(negedge clk);qk_load_begin_valid=1;qk_load_begin_owner=root;qk_load_begin_tag=tag;
   qk_load_K_mode=head_slice==0?2'd1:2'd2;
   qk_load_K_id={vobject,16'h89ed,16'hfffe};
   do @(posedge clk);while(!qk_load_begin_ready);@(negedge clk);qk_load_begin_valid=0;
   for(integer r=0;r<rows;r=r+1)for(integer g=0;g<2;g=g+1)begin
    qk_load_valid=1;qk_load_owner=root;qk_load_tag=tag;qk_load_is_K=0;qk_load_index=10'(r*2+g);qk_load_last=0;qk_load_data={QK_contexts[g][27136+r*32+:32],QK_contexts[g][r*256+:256]};
    do @(posedge clk);while(!qk_load_ready);@(negedge clk);qk_load_valid=0;
   end
   if(head_slice==0)for(integer k=0;k<keys;k=k+1)for(integer g=0;g<2;g=g+1)begin
    qk_load_valid=1;qk_load_owner=root;qk_load_tag=tag;qk_load_is_K=1;qk_load_index=10'(k*2+g);qk_load_last=(k==keys-1&&g==1);
    qk_load_data={16'd0,QK_contexts[g][27456+(k%96)*16+:16],QK_contexts[g][(10+k%96)*256+:256]};
    do @(posedge clk);while(!qk_load_ready);@(negedge clk);qk_load_valid=0;
   end
   wait(qk_bank_loaded);@(negedge clk);
   if(!qk_resident_K_valid||qk_bank_owner!==root||qk_bank_tag!==tag||qk_bank_minimum_R!==-10'sd27)$fatal(1,"live real QK load and point prescan binding");
   $fdisplay(fd,"QL %0d %0d %047h %0d %0d %0d",sample_cycle(),which,qk_bank_owner,qk_bank_tag,rows*2,keys*2);
  end
 endtask

 task begin_root(input integer poison);
  begin @(negedge clk);begin_valid=1;begin_meta=poison?(root^(188'd1<<147)):root;do @(posedge clk);while(!begin_ready);@(negedge clk);begin_valid=0;begin_meta=root;end
 endtask
 task header(input integer t);
  begin @(negedge clk);qk_begin_valid=1;qk_begin_meta=tile_meta(t);qk_begin_tag=tag;qk_begin_groups=2;do @(posedge clk);while(!qk_begin_ready);@(negedge clk);qk_begin_valid=0;end
 endtask
 task data_context(input integer t,input integer g);
  begin @(negedge clk);qk_context_valid=1;qk_context_meta=tile_meta(t);qk_context_tag=tag;qk_context_group=9'(g);qk_context_data=QK_contexts[g];do @(posedge clk);while(!qk_context_ready);@(negedge clk);qk_context_valid=0;end
 endtask
 task compute;
  begin for(integer t=0;t<tile_count();t=t+1)begin header(t);data_context(t,0);data_context(t,1);end end
 endtask
 task finish_good;
  begin
   wait(nD==1);repeat(3)@(negedge clk);
   if(nFinal!=rows*16||nCommit!=tile_count()||nRet!=tile_count()*rows*4||nState!=tile_count()*rows*64||nW!=tile_count()*8||nP!=rows*(keys/32)||nC!=keys/32||nS!=tile_count()||nX!=tile_count()*4||nJ!=keys/32||nQ!=tile_count()*2||nF!=tile_count()||nE)$fatal(1,"combined success coverage");
   v_release_valid=1;v_release_query_tag=tag;v_release_query_owner=root;v_release_V_tag=object_tag;v_release_V_owner=vobject;v_release_V_generation=generation;
   do @(posedge clk);while(!v_release_ready);@(negedge clk);v_release_valid=0;
   // Retain the one readonly V object between all 36 query leases.
   qk_release_valid=1;qk_release_owner=root;qk_release_tag=tag;do @(posedge clk);while(!qk_release_ready);@(negedge clk);qk_release_valid=0;
   repeat(8)@(negedge clk);if(active||!v_bank_valid||v_bank_tag!==object_tag||v_bank_owner!==vobject||v_bank_generation!==generation||v_lease_valid||dut.t_busy||dut.t_query_busy||dut.l_busy||dut.n_active)$fatal(1,"retained V lifetime/release incorrect");
   if(qk_bank_valid||qk_bank_loaded)$fatal(1,"normal QK owner leaked");
   completed=completed+1;$fdisplay(fd,"VE %0d %0d",sample_cycle(),which);
  end
 endtask
 task finish_error(input[7:0]code,input integer qcontexts);
  begin wait(nE>=1);repeat(20)@(negedge clk);
   if(nE!=1||last_error!==code||nQ!=qcontexts||nW||nP||nC||nS||nX||nJ||nD||active||v_bank_valid||v_lease_valid||dut.t_busy||dut.t_query_busy||dut.l_busy||dut.n_active)$fatal(1,"fatal dedup/scope release expected%02h got%02h errors%0d",code,last_error,nE);
   $fdisplay(fd,"ABORTED %0d %0d",sample_cycle(),which);
  end
 endtask
 initial begin
  fd=$fopen("transactions.tsv","w");fd_head=$fopen("head_lifetimes.tsv","w");fd_math=$fopen("typed_math.tsv","w");$readmemh("QK_contexts.mem",QK_contexts);$readmemh("QK_scores.mem",QK_scores);$readmemh("P8_rows.mem",P8_rows);$readmemh("mass_rows.mem",mass_rows);$readmemh("coefficient_rows.mem",coefficient_rows);$readmemh("snapshot_rows.mem",snapshot_rows);$readmemh("gamma_rows.mem",gamma_rows);$readmemh("weight_rows.mem",weight_rows);$readmemh("scale_rows.mem",scale_rows);$readmemh("V_blocks.mem",V_blocks);$readmemh("shape_scales.mem",shape_scales);$readmemh("shape_weights.mem",shape_weights);$readmemh("shape_gammas.mem",shape_gammas);$readmemh("shape_snapshots.mem",shape_snapshots);
  repeat(30)@(negedge clk);rst=0;

  for(head_slice=0;head_slice<36;head_slice=head_slice+1)begin
   setup(head_slice==35?421:429,head_slice==35?2:10,0);begin_root(0);compute();finish_good();
  end
  @(negedge clk);qk_retire_K_valid=1;qk_retire_K_id=qk_load_K_id;
  if(!qk_resident_K_valid)$fatal(1,"resident K missing at whole-head close");
  v_retire_valid=1;v_retire_tag=object_tag;v_retire_owner=vobject;v_retire_generation=generation;
  @(posedge clk);if(!v_retire_ready||!qk_retire_K_ready)$fatal(1,"unexpected terminal retirement stall");
  @(negedge clk);v_retire_valid=0;qk_retire_K_valid=0;
  repeat(4)@(negedge clk);if(v_bank_valid||v_lease_valid||active||qk_bank_valid||qk_resident_K_valid)$fatal(1,"whole head terminal owner leak");
  if(completed!=36||errors||context_first!=0||V_first!=396)$fatal(1,"max shape coverage complete%0d errors%0d ack%0d/%0d",completed,errors,context_first,V_first);
  $fdisplay(fd,"HEAD352_V_REUSE_COVERAGE %0d %0d %0d %0d",completed,errors,context_first,V_first);
  if(native_V_writes!=704||native_V_reads!=8*V_first)$fatal(1,"V backing lifetime coverage");
  $display("RESIDENT_KV_PHYSICAL writes%0d reads%0d",native_V_writes,native_V_reads);
  $display("PASS live_r12_head352_unpaused_36_slices_one_V_object_independent_tags");$fclose(fd);$fclose(fd_math);$fclose(fd_head);$finish;
 end
endmodule
