`timescale 1ns/1ps
// Private one-query W40 state consumer. The producer must retain its qualified
// V lease through query_done or query_failed. All output remains speculative.
// Numeric state/final modules are frozen; this wrapper adds full ownership.
module pv_query_state40_r1(
 input wire clk,input wire rst,
 input wire query_valid,output wire query_ready,input wire[187:0]query_owner,input wire[15:0]query_tag,
 input wire[187:0]query_V_owner,input wire[15:0]query_V_tag,input wire[15:0]query_V_generation,
 input wire tile_valid,output wire tile_ready,input wire[187:0]tile_owner,input wire[15:0]tile_tag,
 input wire[187:0]tile_V_owner,input wire[15:0]tile_V_tag,input wire[15:0]tile_V_generation,
 input wire signed[7:0]tile_radix,input wire[8:0]tile_groups,input wire[159:0]tile_gamma,
 input wire[249:0]tile_masses,input wire tile_mass_final,
 input wire input_valid,output wire input_ready,input wire[639:0]input_data,input wire[9:0]input_offset,input wire input_last,
 input wire[187:0]input_owner,input wire[15:0]input_tag,input wire signed[7:0]input_radix,
 input wire[187:0]input_V_owner,input wire[15:0]input_V_tag,input wire[15:0]input_V_generation,
 input wire producer_done,input wire[187:0]producer_owner,input wire[15:0]producer_tag,
 input wire[187:0]producer_V_owner,input wire[15:0]producer_V_tag,input wire[15:0]producer_V_generation,
 input wire producer_failed,
 input wire cancel_valid,input wire[187:0]cancel_owner,input wire[15:0]cancel_tag,
 input wire[187:0]cancel_V_owner,input wire[15:0]cancel_V_tag,input wire[15:0]cancel_V_generation,
 output wire ignored_cancel,output wire busy,output wire flush_pipeline,
 output wire output_valid,input wire output_ready,output wire[127:0]output_data,output wire[9:0]output_offset,
 output wire[187:0]output_owner,output wire[15:0]output_tag,
 output wire[187:0]output_V_owner,output wire[15:0]output_V_tag,output wire[15:0]output_V_generation,
 output reg tile_committed=0,output reg[187:0]committed_owner=0,
 output reg query_done=0,output reg query_failed=0,output reg[7:0]failed_code=0,
 output reg[187:0]event_owner=0,output reg[15:0]event_tag=0,
 output reg[187:0]event_V_owner=0,output reg[15:0]event_V_tag=0,output reg[15:0]event_V_generation=0
);
 reg active=0,flush=0,tile_active=0,export_pending=0,export_active=0,commit_seen=0,producer_seen=0,radix_valid=0,update_pending=0;
 reg[187:0]root=0,Vroot=0,frame=0;reg[15:0]tag=0,Vtag=0,Vgen=0;
 reg signed[7:0]radix=0;reg[1:0]step=0;reg[9:0]accepted=0;
 reg[159:0]gammas=0;reg[249:0]masses=0;
 // Full-identity one-packet registered qualification boundary. Arithmetic
 // may finish private speculative work on the failure edge; no public commit
 // escapes and the next registered flush invalidates the complete owner.
 wire[9:0]words;
 reg packet_valid=0;
 reg[639:0]packet_data;reg[9:0]packet_offset;reg packet_last;
 reg[187:0]packet_owner,packet_V_owner;reg[15:0]packet_tag,packet_V_tag,packet_V_generation,packet_gamma;
 reg signed[7:0]packet_radix;
 wire packet_identity_bad=active&&packet_valid&&(packet_owner!=frame||packet_tag!=tag||packet_radix!=radix||
  packet_V_owner!=Vroot||packet_V_tag!=Vtag||packet_V_generation!=Vgen||packet_last!=(packet_offset+16==words));

 assign words={root[18:15],6'd0};
 reg[187:0]expected_frame;
 reg[15:0]remaining;
 always @*begin
  remaining=root[34:19]-{7'd0,step,5'd0}-{6'd0,step,6'd0};
  expected_frame=root;
  expected_frame[130:99]=root[130:99]+{30'd0,step};
  expected_frame[66:51]={7'd0,step,5'd0}+{6'd0,step,6'd0};
  expected_frame[14:8]=remaining>=96?7'd96:remaining[6:0];
 end
 wire frame_final=({1'b0,expected_frame[66:51]}+expected_frame[14:8])=={1'b0,root[34:19]};
 wire root_good=query_owner[187:180]==2&&query_owner[179]&&query_owner[98:91]<24&&query_owner[90:83]<16&&
  query_owner[18:15]>=1&&query_owner[18:15]<=10&&query_owner[50:35]>=1&&query_owner[50:35]<=352&&
  ({1'b0,query_owner[82:67]}+query_owner[18:15])<={1'b0,query_owner[50:35]}&&query_owner[66:51]==0&&query_owner[14:8]==96&&
  (query_owner[34:19]==128||query_owner[34:19]==320||query_owner[34:19]==352);
 wire tile_good=tile_owner==expected_frame&&tile_tag==tag&&tile_V_owner==Vroot&&tile_V_tag==Vtag&&tile_V_generation==Vgen&&
  tile_groups=={7'd0,expected_frame[14:13]}&&tile_mass_final==frame_final&&
  (!radix_valid||tile_radix==radix)&&$signed(tile_radix)>=-96&&$signed(tile_radix)<=64;
 wire bound_input=input_owner==frame&&input_tag==tag&&input_radix==radix&&
  input_V_owner==Vroot&&input_V_tag==Vtag&&input_V_generation==Vgen;
 wire input_bad=active&&input_valid&&(!tile_active||!bound_input||input_offset!=accepted||accepted>=words||
  input_last!=(accepted+16==words));
 wire producer_good=tile_active&&producer_owner==frame&&producer_tag==tag&&
  producer_V_owner==Vroot&&producer_V_tag==Vtag&&producer_V_generation==Vgen&&accepted==words;
 wire producer_bad=active&&producer_done&&!producer_good;
 wire cancel_hit=active&&cancel_valid&&cancel_owner==root&&cancel_tag==tag&&
  cancel_V_owner==Vroot&&cancel_V_tag==Vtag&&cancel_V_generation==Vgen;
 assign ignored_cancel=cancel_valid&&!cancel_hit&&!rst;
 wire state_ready,state_input_ready,state_valid,state_done,state_commit,state_failed,state_busy;
 wire[127:0]state_values;wire[15:0]state_tag;wire[9:0]state_offset;wire[3:0]state_error;
 wire query_take=query_valid&&query_ready;
 wire tile_offer=tile_valid&&active&&!tile_active&&!export_pending&&!export_active&&state_ready&&!flush&&!rst;
 wire fatal;
 wire tile_take=tile_offer&&!fatal;
 assign fatal=active&&(cancel_hit||producer_failed||input_bad||producer_bad||state_failed||packet_identity_bad||(tile_offer&&!tile_good));
 wire update_start=active&&update_pending&&state_ready&&!flush&&!rst;
 wire export_start=active&&export_pending&&state_ready&&!flush&&!rst;
 assign query_ready=!active&&!flush&&!state_busy&&!rst;
 assign tile_ready=active&&!tile_active&&!update_pending&&!export_pending&&!export_active&&state_ready&&!flush&&!rst;
 // An abort-edge input may be consumed speculatively; fatal takes priority over capture/commit.
 assign input_ready=active&&tile_active&&(!packet_valid||state_input_ready)&&!flush&&!rst;
 assign busy=active||flush||state_busy;
 assign flush_pipeline=flush;
 assign output_valid=active&&export_active&&state_valid&&!fatal&&!flush&&!rst;
 assign output_data=state_values;assign output_offset=state_offset;
 assign output_owner=root;assign output_tag=tag;assign output_V_owner=Vroot;assign output_V_tag=Vtag;assign output_V_generation=Vgen;
 wire finish_tile=active&&tile_active&&!packet_valid&&(commit_seen||state_commit)&&(producer_seen||(producer_done&&producer_good));
 pv_state_pipeline #(.WIDTH(40))state(
  .clk(clk),.rst(rst||flush),.command_valid(update_start||export_start),.command_ready(state_ready),
  .command_tag(tag),.command_head({root[98:91],root[90:83]}),.command_step(step),.command_words(words),
  .command_radix(radix),.command_export(export_start),.command_masses(masses),
  .abort_request(1'b0),
  .input_valid(packet_valid&&active&&tile_active&&!flush&&!rst),.input_ready(state_input_ready),
  .input_tag(packet_tag),.input_offset(packet_offset),.input_radix(packet_radix),
  .gamma(packet_gamma),.new_values(packet_data),
  .output_valid(state_valid),.output_ready(output_ready&&active&&export_active&&!flush&&!rst),
  .output_tag(state_tag),.output_offset(state_offset),.output_values(state_values),
  .done(state_done),.committed(state_commit),.failed(state_failed),.error_code(state_error),.busy(state_busy),
  .front_valid(),.front_head(),.front_step(),.front_words(),.front_radix());
 always @(posedge clk)begin
  if(rst||flush||fatal)packet_valid<=0;
  else begin
   if(packet_valid&&state_input_ready&&active&&tile_active)packet_valid<=0;
   if(input_valid&&input_ready)begin
    packet_valid<=1;packet_data<=input_data;packet_offset<=input_offset;packet_last<=input_last;
    packet_owner<=input_owner;packet_tag<=input_tag;packet_radix<=input_radix;
    packet_V_owner<=input_V_owner;packet_V_tag<=input_V_tag;packet_V_generation<=input_V_generation;
    packet_gamma<=gammas[(input_offset/64)*16+:16];
   end
  end
 end
 always @(posedge clk)begin
  tile_committed<=0;query_done<=0;query_failed<=0;flush<=0;
  if(rst)begin
   active<=0;flush<=0;update_pending<=0;tile_active<=0;export_pending<=0;export_active<=0;commit_seen<=0;producer_seen<=0;radix_valid<=0;step<=0;accepted<=0;
  end else if(fatal||(query_take&&!root_good))begin
   active<=0;flush<=1;update_pending<=0;tile_active<=0;export_pending<=0;export_active<=0;commit_seen<=0;producer_seen<=0;
   query_failed<=1;failed_code<=!active?8'he0:cancel_hit?8'h04:producer_failed?8'he5:input_bad?8'he2:producer_bad?8'he3:state_failed?8'he4:packet_identity_bad?8'he6:8'he1;
   event_owner<=active?root:query_owner;event_tag<=active?tag:query_tag;
   event_V_owner<=active?Vroot:query_V_owner;event_V_tag<=active?Vtag:query_V_tag;event_V_generation<=active?Vgen:query_V_generation;
  end else if(query_take)begin
   active<=1;flush<=1;update_pending<=0;root<=query_owner;tag<=query_tag;Vroot<=query_V_owner;Vtag<=query_V_tag;Vgen<=query_V_generation;
   step<=0;radix_valid<=0;tile_active<=0;export_pending<=0;export_active<=0;accepted<=0;
  end else if(active)begin
   if(tile_take)begin
    tile_active<=1;update_pending<=1;frame<=tile_owner;radix<=tile_radix;radix_valid<=1;gammas<=tile_gamma;masses<=tile_masses;
    accepted<=0;commit_seen<=0;producer_seen<=0;
   end
   if(update_start)update_pending<=0;
   if(input_valid&&input_ready)accepted<=accepted+16;
   if(state_commit)commit_seen<=1;
   if(producer_done&&producer_good)producer_seen<=1;
   if(finish_tile)begin
    tile_committed<=1;committed_owner<=frame;tile_active<=0;commit_seen<=0;producer_seen<=0;
    if(frame_final)export_pending<=1;else step<=step+1'b1;
   end
   if(export_start)begin export_pending<=0;export_active<=1;end
   if(export_active&&state_done)begin
    active<=0;update_pending<=0;export_active<=0;query_done<=1;event_owner<=root;event_tag<=tag;event_V_owner<=Vroot;event_V_tag<=Vtag;event_V_generation<=Vgen;
   end
  end
 end
`ifndef SYNTHESIS
 reg held=0;reg[561:0]held_bundle;
 always @(posedge clk)begin
  if(rst||flush||fatal||!active)held<=0;
  else begin
   if(held&&(!output_valid||{output_data,output_offset,output_owner,output_tag,output_V_owner,output_V_tag,output_V_generation}!==held_bundle))
    $fatal(1,"PV state full output hold");
   held<=output_valid&&!output_ready;
   held_bundle<={output_data,output_offset,output_owner,output_tag,output_V_owner,output_V_tag,output_V_generation};
   if(state_valid&&export_active&&state_tag!=tag)$fatal(1,"PV final private tag mismatch");
  end
 end
`endif
endmodule

