`timescale 1ns/1ps
// One physical INT8 array and one original W40 backend. Private operator
// scope: QK RAW (two G32) or PV (one to three G32), never concurrent frames.
// Query lifetime, actual Q/K RAM/planning and PV state/final live outside.
module typed_shared_matrix_r1(
 input wire clk,input wire rst,
 input wire begin_valid,output wire begin_ready,input wire begin_is_PV,
 input wire[187:0]begin_owner,input wire[15:0]begin_tag,input wire signed[7:0]begin_radix,input wire[8:0]begin_groups,
 input wire[187:0]begin_V_owner,input wire[15:0]begin_V_tag,input wire[15:0]begin_V_generation,
 input wire context_valid,output wire context_ready,input wire context_is_PV,
 input wire[28998:0]context_data,input wire[187:0]context_owner,input wire[15:0]context_tag,input wire[8:0]context_group,
 input wire[187:0]context_V_owner,input wire[15:0]context_V_tag,input wire[15:0]context_V_generation,
 input wire load_begin_valid,output wire load_begin_ready,input wire[2879:0]load_rows,
 input wire[187:0]load_owner,input wire[15:0]load_tag,input wire[8:0]load_group,
 input wire[187:0]load_V_owner,input wire[15:0]load_V_tag,input wire[15:0]load_V_generation,
 input wire column_valid,output wire column_ready,input wire[5:0]column_index,input wire[271:0]column_data,input wire column_last,
 input wire[187:0]column_owner,input wire[15:0]column_tag,input wire[8:0]column_group,
 input wire[187:0]column_V_owner,input wire[15:0]column_V_tag,input wire[15:0]column_V_generation,
 output wire score_valid,input wire score_ready,output wire[4799:0]score_data,output wire[2:0]score_phase,output wire score_last,
 output wire[187:0]score_owner,output wire[15:0]score_tag,
 output wire retire_valid,input wire retire_ready,output wire[639:0]retire_data,output wire[9:0]retire_offset,output wire retire_last,
 output wire[187:0]retire_owner,output wire[15:0]retire_tag,output wire signed[7:0]retire_radix,
 output wire[187:0]retire_V_owner,output wire[15:0]retire_V_tag,output wire[15:0]retire_V_generation,
 input wire cancel_valid,input wire cancel_is_PV,input wire[187:0]cancel_owner,input wire[15:0]cancel_tag,
 input wire[187:0]cancel_V_owner,input wire[15:0]cancel_V_tag,input wire[15:0]cancel_V_generation,
 output wire ignored_cancel,output wire busy,
 output reg done=0,output reg failed=0,output reg[7:0]failed_code=0,
 output reg event_is_PV=0,output reg[187:0]event_owner=0,output reg[15:0]event_tag=0,
 output reg[187:0]event_V_owner=0,output reg[15:0]event_V_tag=0,output reg[15:0]event_V_generation=0
,
 input wire operand_reset,
 input wire preload_clear,input wire preload_x_valid,input wire[3:0]preload_x_bank,input wire preload_x_group,input wire[287:0]preload_x_data,
 input wire preload_w_valid,input wire[6:0]preload_w_bank,input wire[4:0]preload_w_address,input wire[271:0]preload_w_data,
 output wire preload_ready,output wire zero_initialized,output wire preload_w_idle
);
 reg active=0,mode=0,flush=0,loading=0;
 reg[187:0]owner=0,V_owner=0;reg[15:0]tag=0,V_tag=0,V_generation=0;
 reg signed[7:0]radix=0;reg[8:0]groups=0,loaded=0;reg[5:0]expected_column=0;
 wire pipeline_reset=rst||flush;
 wire backend_ready,adapter_ready,array_context_ready,array_load_ready,array_column_ready,array_fault;
 wire[7139:0]array_pairs,backend_pairs;wire array_pair_valid,array_pair_ready,backend_pair_valid,backend_pair_ready;
 wire raw_valid,raw_ready,raw_last,raw_error;wire[4799:0]raw_data;wire[2:0]raw_phase;
 wire adapter_valid,adapter_done,adapter_failed,adapter_input_ready;wire[639:0]adapter_data;wire[9:0]adapter_offset;wire adapter_last;
 wire[187:0]adapter_owner,adapter_event_owner;wire[15:0]adapter_tag,adapter_event_tag;wire signed[7:0]adapter_radix;
 wire[16:0]query_end={1'b0,begin_owner[82:67]}+{13'd0,begin_owner[18:15]};
 wire[16:0]key_end={1'b0,begin_owner[66:51]}+{10'd0,begin_owner[14:8]};
 wire header_shape=begin_owner[187:180]==2&&begin_owner[179]&&begin_owner[98:91]<24&&begin_owner[90:83]<16&&
  begin_owner[18:15]>=1&&begin_owner[18:15]<=10&&
  (begin_owner[14:8]==32||begin_owner[14:8]==64||begin_owner[14:8]==96)&&
  begin_owner[50:35]>=1&&begin_owner[50:35]<=352&&begin_owner[34:19]>=32&&begin_owner[34:19]<=352&&begin_owner[23:19]==0&&
  (begin_owner[66:51]==0||begin_owner[66:51]==96||begin_owner[66:51]==192||begin_owner[66:51]==288)&&
  query_end<={1'b0,begin_owner[50:35]}&&key_end<={1'b0,begin_owner[34:19]}&&
  (begin_owner[14:8]==96||key_end=={1'b0,begin_owner[34:19]});
 wire header_good=header_shape&&(begin_is_PV?
  (begin_groups=={7'd0,begin_owner[14:13]}):
  (begin_groups==2&&begin_radix==$signed(begin_owner[7:0])));
 // keys are 32/64/96: bits[14:13] are exactly keys/32. The caller
 // supplies an already qualified V lease; its object owner is opaque and
 // may differ from the query/frame owner. Every later V field must match.
 assign begin_ready=!rst&&!flush&&!active&&backend_ready&&adapter_ready;
 wire begin_take=begin_valid&&begin_ready;
 wire launch=begin_take&&header_good;
 wire cancel_hit=active&&cancel_valid&&cancel_owner==owner&&cancel_tag==tag&&cancel_is_PV==mode&&
  (!mode||(cancel_V_owner==V_owner&&cancel_V_tag==V_tag&&cancel_V_generation==V_generation));
 assign ignored_cancel=!rst&&cancel_valid&&!cancel_hit;
 wire context_binding=context_owner==owner&&context_tag==tag&&context_is_PV==mode&&context_group==loaded&&
  (!mode||(context_V_owner==V_owner&&context_V_tag==V_tag&&context_V_generation==V_generation));
 wire[10:0]resident_group=owner[66:56]+{2'd0,load_group};
 wire load_binding=resident_group<11&&load_owner==owner&&load_tag==tag&&load_group==loaded&&load_V_owner==V_owner&&load_V_tag==V_tag&&load_V_generation==V_generation;
 wire column_binding=column_owner==owner&&column_tag==tag&&column_group==loaded&&
  column_V_owner==V_owner&&column_V_tag==V_tag&&column_V_generation==V_generation&&
  column_index==expected_column&&column_last==(expected_column==63);
 wire context_bad=active&&context_valid&&(mode||loading||!context_binding||loaded>=groups);
 wire load_bad=active&&load_begin_valid&&(!mode||loading||!load_binding||loaded>=groups);
 wire column_bad=active&&column_valid&&(!mode||!loading||!column_binding);
 wire arithmetic_bad=active&&raw_valid&&raw_error;
 wire fault_now=context_bad||load_bad||column_bad||arithmetic_bad||(active&&(array_fault||adapter_failed));
 wire stop=cancel_hit||fault_now;
 assign busy=active||flush;
 wire wide_feed=active&&!loading&&!stop&&context_binding&&loaded<groups;
 assign context_ready=!rst&&!flush&&wide_feed&&array_context_ready;
 wire context_take=context_valid&&context_ready;
 wire narrow_feed=active&&mode&&!loading&&!stop&&!context_valid&&load_binding&&loaded<groups;
 assign load_begin_ready=!rst&&!flush&&narrow_feed&&array_load_ready;
 wire load_take=load_begin_valid&&load_begin_ready;
 assign column_ready=!rst&&!flush&&active&&mode&&loading&&!stop&&column_binding&&array_column_ready;
 wire column_take=column_valid&&column_ready;
 wire[1:0]banked_qk_tile=owner[66:51]==288?2'd3:owner[66:51]==192?2'd2:owner[66:51]==96?2'd1:2'd0;
 banked_dot_array_live_r1 #(.TM(10),.TN(96),.KL(4),.RB(7))array(
 .clk(clk),.rst(pipeline_reset),.operand_reset(operand_reset),
 .qk_read_valid(context_valid&&wide_feed),.qk_read_ready(array_context_ready),.qk_read_tile(banked_qk_tile),.qk_read_group(context_group[0]),.qk_read_rows(owner[18:15]),.qk_read_columns(owner[14:8]),
 .pair_data(array_pairs),.pair_valid(array_pair_valid),.pair_ready(array_pair_ready),
 .pv_begin_valid(load_begin_valid&&narrow_feed),.pv_begin_ready(array_load_ready),.pv_rows(load_rows),.pv_read_rows(owner[18:15]),.pv_use_resident(1'b1),.pv_resident_group(resident_group[3:0]),
 .pv_column_valid(column_valid&&active&&mode&&loading&&!stop&&column_binding),.pv_column_ready(array_column_ready),.pv_column_index(column_index),.pv_column_data(column_data),.pv_column_last(column_last),.pv_fault(array_fault),
 .preload_clear(preload_clear),.preload_x_valid(preload_x_valid),.preload_x_bank(preload_x_bank),.preload_x_group(preload_x_group),.preload_x_data(preload_x_data),.preload_w_valid(preload_w_valid),.preload_w_bank(preload_w_bank),.preload_w_address(preload_w_address),.preload_w_data(preload_w_data),.preload_ready(preload_ready),.zero_initialized(zero_initialized),.preload_w_idle(preload_w_idle));
 pair_elastic_register_r1 pair_cut(.clk(clk),.rst(pipeline_reset),.input_valid(array_pair_valid),.input_ready(array_pair_ready),.input_data(array_pairs),
  .output_valid(backend_pair_valid),.output_ready(backend_pair_ready),.output_data(backend_pairs));
 grouped_w40_folded60_r1 #(.DIRECT_FEEDBACK(0),.SCALE_IMPL(1))backend(
  .clk(clk),.rst(pipeline_reset),.begin_valid(launch),.begin_ready(backend_ready),.begin_groups(begin_groups),.begin_radix(begin_radix),
  .pair_data(backend_pairs),.pair_valid(backend_pair_valid),.pair_ready(backend_pair_ready),
  .out_data(raw_data),.out_valid(raw_valid),.out_ready(raw_ready),.out_phase(raw_phase),.out_last(raw_last),.out_error(raw_error));
 assign score_valid=!rst&&active&&!mode&&!stop&&raw_valid;
 assign score_data=raw_data;assign score_phase=raw_phase;assign score_last=raw_last;assign score_owner=owner;assign score_tag=tag;
 assign raw_ready=!rst&&active&&!stop&&(mode?adapter_input_ready:score_ready);
 pv_w40_retire16_r1 retire(
  .clk(clk),.rst(pipeline_reset),.begin_valid(launch&&begin_is_PV),.begin_ready(adapter_ready),
  .begin_owner(begin_owner),.begin_tag(begin_tag),.begin_radix(begin_radix),
  .input_valid(active&&mode&&!stop&&raw_valid),.input_ready(adapter_input_ready),.input_data(raw_data),
  .input_owner(owner),.input_tag(tag),.input_radix(radix),.input_phase(raw_phase),.input_last(raw_last),.input_error(raw_error),
  .output_valid(adapter_valid),.output_ready(retire_ready&&active&&mode&&!stop),.output_data(adapter_data),.output_owner(adapter_owner),.output_tag(adapter_tag),
  .output_radix(adapter_radix),.output_offset(adapter_offset),.output_last(adapter_last),
  .cancel_valid(active&&mode&&stop),.cancel_owner(owner),.cancel_tag(tag),.ignored_cancel(),.busy(),
  .done(adapter_done),.failed(adapter_failed),.failed_code(),.retired_owner(adapter_event_owner),.retired_tag(adapter_event_tag));
 assign retire_valid=!rst&&active&&mode&&!stop&&adapter_valid;
 assign retire_data=adapter_data;assign retire_offset=adapter_offset;assign retire_last=adapter_last;assign retire_owner=adapter_owner;assign retire_tag=adapter_tag;assign retire_radix=adapter_radix;
 assign retire_V_owner=V_owner;assign retire_V_tag=V_tag;assign retire_V_generation=V_generation;
 wire finished=active&&(mode?adapter_done:(score_valid&&score_ready&&raw_last));
 always @(posedge clk)begin
  done<=0;failed<=0;flush<=0;
  if(rst)begin active<=0;loading<=0;loaded<=0;groups<=0;expected_column<=0;end
  else if(active&&stop)begin
   active<=0;loading<=0;flush<=1;failed<=1;
   failed_code<=cancel_hit?8'h04:context_bad?8'hb1:load_bad?8'hb2:column_bad?8'hb3:arithmetic_bad||array_fault?8'hb4:8'hb5;
   event_owner<=owner;event_tag<=tag;event_is_PV<=mode;event_V_owner<=V_owner;event_V_tag<=V_tag;event_V_generation<=V_generation;
  end else if(begin_take)begin
   if(!header_good)begin
    failed<=1;failed_code<=8'hb0;event_owner<=begin_owner;event_tag<=begin_tag;event_is_PV<=begin_is_PV;
    event_V_owner<=begin_is_PV?begin_V_owner:188'd0;event_V_tag<=begin_is_PV?begin_V_tag:16'd0;event_V_generation<=begin_is_PV?begin_V_generation:16'd0;
   end else begin
    active<=1;mode<=begin_is_PV;owner<=begin_owner;tag<=begin_tag;radix<=begin_radix;groups<=begin_groups;loaded<=0;loading<=0;expected_column<=0;
    V_owner<=begin_is_PV?begin_V_owner:188'd0;V_tag<=begin_is_PV?begin_V_tag:16'd0;V_generation<=begin_is_PV?begin_V_generation:16'd0;
   end
  end else if(active)begin
   if(context_take)loaded<=loaded+1'b1;
   if(load_take)loaded<=loaded+1'b1;
   if(column_take)begin
    if(column_last)begin loading<=0;loaded<=loaded+1'b1;end
    else expected_column<=expected_column+1'b1;
   end
   if(finished)begin
    active<=0;event_owner<=owner;event_tag<=tag;event_is_PV<=mode;event_V_owner<=V_owner;event_V_tag<=V_tag;event_V_generation<=V_generation;
    if(loaded==groups&&!loading)done<=1;
    else begin failed<=1;failed_code<=8'hb6;flush<=1;end
   end
  end
 end
 `ifndef SYNTHESIS
 reg held_score=0,held_retire=0;reg[5007:0]held_score_word;reg[1082:0]held_retire_word;
 always @(posedge clk)begin
  if(rst||flush||stop||!active)begin held_score<=0;held_retire<=0;end
  else begin
   if(held_score&&(!score_valid||{score_owner,score_tag,score_phase,score_last,score_data}!==held_score_word))$fatal(1,"shared QK output changed while held");
   if(held_retire&&(!retire_valid||{retire_owner,retire_tag,retire_radix,retire_offset,retire_last,retire_data,retire_V_owner,retire_V_tag,retire_V_generation}!==held_retire_word))$fatal(1,"shared PV output changed while held");
   held_score<=score_valid&&!score_ready;held_retire<=retire_valid&&!retire_ready;
   if(score_valid&&!score_ready)held_score_word<={score_owner,score_tag,score_phase,score_last,score_data};
   if(retire_valid&&!retire_ready)held_retire_word<={retire_owner,retire_tag,retire_radix,retire_offset,retire_last,retire_data,retire_V_owner,retire_V_tag,retire_V_generation};
  end
 end
 always @(posedge clk)if(!rst)begin
  if(context_take&&load_take)$fatal(1,"two matrix input claimants");
  if(active&&loaded>groups)$fatal(1,"matrix group overrun");
  if(retire_valid&&(!mode||retire_owner!==owner||retire_tag!==tag||retire_radix!==radix))$fatal(1,"PV output full operation binding");
  if(finished&&mode&&(adapter_event_owner!==owner||adapter_event_tag!==tag))$fatal(1,"PV finish binding");
 end
 `endif
endmodule
