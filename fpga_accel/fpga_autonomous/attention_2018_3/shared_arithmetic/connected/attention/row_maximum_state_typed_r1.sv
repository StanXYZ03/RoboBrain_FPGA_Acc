`timescale 1ns/1ps
// Private one-query maximum state. The arithmetic path owns all speculative
// score/coefficient outputs; a matched cancel synchronously flushes that path.
// Already accepted external outputs must be discarded by their complete owner.
// No P-scale, mass/PV state or public ABI is provided by this controller.
module row_maximum_state_typed_r1 #(parameter integer SOURCE_RADIX_KIND=1)(
 input wire clk,input wire rst,
 input wire input_valid,output wire input_ready,input wire[187:0]input_meta,
 input wire[1199:0]input_maxima,input wire[29:0]input_group_mask,input wire[4:0]input_error_flags,
 output wire begin_valid,input wire begin_ready,output wire[187:0]begin_meta,
 output wire[1199:0]begin_local_maxima,output wire[29:0]begin_group_mask,
 output wire[399:0]begin_previous_maxima,output wire[9:0]begin_has_previous,
 output wire[4:0]begin_source_error_flags,
 input wire prefix_valid,output wire prefix_ready,input wire[187:0]prefix_meta,
 input wire[399:0]prefix_maxima,input wire[9:0]prefix_mask,
 input wire arithmetic_fatal,input wire[187:0]arithmetic_fatal_meta,
 input wire[5:0]score_pending,input wire[5:0]exp_pending,
 input wire control_valid,output wire control_ready,input wire[1:0]control_action,input wire[187:0]control_meta,
 output reg control_response_valid=0,input wire control_response_ready,
 output reg[1:0]control_response_action=0,output reg[3:0]control_response_code=0,output reg[187:0]control_response_meta=0,
 output reg reject_valid=0,input wire reject_ready,output reg[3:0]reject_code=0,output reg[187:0]reject_meta=0,
 output wire flush_norm,output reg active=0,output reg waiting_summary=0,
 output reg poisoned=0,output reg[187:0]poison_meta=0,output reg[16:0]expected_key_start=0,
 output wire[399:0]debug_maxima,output wire[9:0]debug_has_previous,
 output reg[187:0]owner_meta=0);
 function automatic[123:0]owner(input[187:0]m);
 begin owner={m[178:131],m[98:67],m[50:15],m[7:0]};end endfunction
 function automatic legal(input[187:0]m);
 reg[16:0]qe,ke;begin
 qe={1'b0,m[82:67]}+{13'b0,m[18:15]};ke={1'b0,m[66:51]}+{10'b0,m[14:8]};
 legal=m[187:180]==2&&m[179]&&m[98:91]<24&&m[90:83]<16&&m[18:15]>=1&&m[18:15]<=10&&
 (m[14:8]==32||m[14:8]==64||m[14:8]==96)&&m[50:35]>=1&&m[50:35]<=352&&qe<=m[50:35]&&
 m[34:19]>=32&&m[34:19]<=352&&m[23:19]==0&&
 (m[66:51]==0||m[66:51]==96||m[66:51]==192||m[66:51]==288)&&ke<=m[34:19]&&(m[14:8]==96||ke==m[34:19])&&(SOURCE_RADIX_KIND==1||(SOURCE_RADIX_KIND==2&&$signed(m[7:0])<=124));
 end endfunction
 reg[399:0]maximum_state=0;reg[9:0]has_previous=0;
 reg final_seen=0,drain_after_flush=0;reg[187:0]summary_owner=0;
 wire[29:0]expected_group_mask;
 genvar g;generate for(g=0;g<30;g=g+1)begin:GM
  assign expected_group_mask[g]=(g/3)<input_meta[18:15]&&(g%3)<input_meta[14:13];
 end endgenerate
 wire owner_match=active&&owner(input_meta)==owner(owner_meta);
 wire bad_format=!legal(input_meta)||input_error_flags!=0||input_group_mask!=expected_group_mask;
 wire wrong_owner=active&&!owner_match;
 wire wrong_order={1'b0,input_meta[66:51]}!=(active?expected_key_start:17'd0);
 wire invalid_command=bad_format||wrong_owner||wrong_order||final_seen||poisoned;
 wire control_owner_match=active&&owner(control_meta)==owner(owner_meta);
 assign control_ready=!rst&&(!control_response_valid||control_response_ready);
 wire control_accept=control_valid&&control_ready;
 assign flush_norm=!rst&&control_accept&&control_action==1&&control_owner_match;
 wire can_retire=active&&!poisoned&&final_seen&&!waiting_summary&&begin_ready&&score_pending==0&&exp_pending==0&&!prefix_valid;
 wire retire_success=control_accept&&control_action==2&&control_owner_match&&can_retire;
 wire reject_room=!reject_valid||reject_ready;
 wire blocked=rst||drain_after_flush||waiting_summary||flush_norm||retire_success;
 assign input_ready=!blocked&&reject_room&&(invalid_command||begin_ready);
 assign begin_valid=!blocked&&reject_room&&input_valid&&!invalid_command;
 wire begin_accept=begin_valid&&begin_ready;
 assign begin_meta=input_meta;assign begin_local_maxima=input_maxima;assign begin_group_mask=input_group_mask;
 assign begin_previous_maxima=maximum_state;assign begin_has_previous=active?has_previous:10'd0;
 assign begin_source_error_flags=input_error_flags;
 assign prefix_ready=!rst&&!flush_norm&&!poisoned&&waiting_summary;
 wire prefix_accept=prefix_valid&&prefix_ready;
 wire[9:0]expected_prefix_mask=(10'd1<<summary_owner[18:15])-1'b1;
 assign debug_maxima=maximum_state;assign debug_has_previous=has_previous;
 integer i;
 always @(posedge clk)begin
  if(rst)begin
   active<=0;waiting_summary<=0;poisoned<=0;poison_meta<=0;expected_key_start<=0;owner_meta<=0;
   maximum_state<=0;has_previous<=0;final_seen<=0;drain_after_flush<=0;summary_owner<=0;
   reject_valid<=0;reject_code<=0;reject_meta<=0;control_response_valid<=0;control_response_action<=0;control_response_code<=0;control_response_meta<=0;
  end else begin
   if(reject_valid&&reject_ready)reject_valid<=0;
   if(control_response_valid&&control_response_ready)control_response_valid<=0;
   if(drain_after_flush&&begin_ready&&score_pending==0&&exp_pending==0&&!prefix_valid)drain_after_flush<=0;
   if(input_valid&&input_ready&&invalid_command)begin
    reject_valid<=1;reject_meta<=input_meta;
    reject_code<=bad_format?4'd1:wrong_owner?4'd2:wrong_order?4'd3:final_seen?4'd4:4'd5;
   end
   if(begin_accept)begin
    active<=1;owner_meta<=input_meta;summary_owner<=input_meta;waiting_summary<=1;
    expected_key_start<={1'b0,input_meta[66:51]}+{10'd0,input_meta[14:8]};
    final_seen<=({1'b0,input_meta[66:51]}+{10'd0,input_meta[14:8]})=={1'b0,input_meta[34:19]};
   end
   if(prefix_accept)begin
    if(prefix_meta!==summary_owner||prefix_mask!==expected_prefix_mask)begin poisoned<=1;poison_meta<=prefix_meta;end
    else begin maximum_state<=prefix_maxima;has_previous<=prefix_mask;waiting_summary<=0;end
   end
   if((prefix_valid&&!waiting_summary)||arithmetic_fatal)begin poisoned<=1;poison_meta<=arithmetic_fatal?arithmetic_fatal_meta:prefix_meta;end
   if(control_accept)begin
    control_response_valid<=1;control_response_action<=control_action;control_response_meta<=control_meta;
    control_response_code<=!control_owner_match?4'd1:(control_action!=1&&control_action!=2)?4'd3:control_action==2&&!can_retire?(poisoned?4'd4:4'd2):4'd0;
   end
   if(flush_norm||retire_success)begin
    active<=0;waiting_summary<=0;poisoned<=0;poison_meta<=0;expected_key_start<=0;owner_meta<=0;
    maximum_state<=0;has_previous<=0;final_seen<=0;summary_owner<=0;
    if(flush_norm)drain_after_flush<=1;
   end
  end
 end
 `ifndef SYNTHESIS
 reg previous_reject_held=0,previous_control_held=0;reg[191:0]held_reject;reg[193:0]held_control;
 always @(posedge clk)begin
  if(rst)begin previous_reject_held<=0;previous_control_held<=0;end
  else begin
   if(previous_reject_held&&(!reject_valid||{reject_code,reject_meta}!==held_reject))$fatal(1,"held row-state rejection changed");
   if(previous_control_held&&(!control_response_valid||{control_response_action,control_response_code,control_response_meta}!==held_control))$fatal(1,"held row-state control response changed");
   previous_reject_held<=reject_valid&&!reject_ready;previous_control_held<=control_response_valid&&!control_response_ready;
   if(reject_valid&&!reject_ready)held_reject<={reject_code,reject_meta};
   if(control_response_valid&&!control_response_ready)held_control<={control_response_action,control_response_code,control_response_meta};
   if(begin_accept&&waiting_summary)$fatal(1,"maximum feedback used before ownership commit");
   if(begin_accept&&active&&(!owner_match||wrong_order))$fatal(1,"row-state owner/ordinal accepted incorrectly");
  end
 end
 `endif
endmodule
