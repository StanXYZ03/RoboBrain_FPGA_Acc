`timescale 1ns/1ps
// Private zero-copy Pcache/V -> narrow typed-array loader.
// Data stays in the qualified native caches until its actual consumer accepts.
// This module does not own query completion, arithmetic or V lease release.
module pcache_v_typed_loader_r1(
 input wire clk,input wire rst,
 input wire command_valid,output wire command_ready,input wire[187:0]command_query_owner,input wire[15:0]command_query_tag,
 input wire[1:0]command_tile,input wire[187:0]command_V_owner,input wire[15:0]command_V_tag,input wire[15:0]command_V_generation,
 input wire native_context_valid,output wire native_context_ready,input wire[2888:0]native_context_data,
 input wire[187:0]native_context_owner,input wire[15:0]native_context_tag,input wire[1:0]native_context_group,
 input wire[9:0]native_context_row_mask,input wire native_context_group_valid,
 input wire[159:0]native_context_gamma,input wire native_context_gamma_valid,
 input wire[249:0]native_context_masses,input wire native_context_mass_valid,input wire native_context_mass_final,
 input wire native_join_valid,output wire native_join_ready,input wire[271:0]native_V_data,input wire[9:0]native_V_index,input wire native_V_last,
 input wire native_join_first,input wire native_join_last,input wire signed[7:0]native_join_radix,input wire native_join_zero_head,
 input wire[187:0]native_V_query_owner,input wire[15:0]native_V_query_tag,
 input wire[187:0]native_V_owner,input wire[15:0]native_V_tag,input wire[15:0]native_V_generation,
 output wire frame_valid,input wire frame_ready,output wire[187:0]frame_owner,output wire[15:0]frame_tag,
 output wire[8:0]frame_groups,output wire signed[7:0]frame_radix,
 output wire[159:0]frame_gamma,output wire[249:0]frame_masses,output wire frame_mass_final,
 output wire[187:0]frame_V_owner,output wire[15:0]frame_V_tag,output wire[15:0]frame_V_generation,
 output wire header_valid,input wire header_ready,output wire[2879:0]header_rows,output wire[8:0]header_group,
 output wire column_valid,input wire column_ready,output wire[271:0]column_data,output wire[5:0]column_index,output wire column_last,
 output wire[8:0]column_group,
 input wire cancel_valid,input wire[187:0]cancel_query_owner,input wire[15:0]cancel_query_tag,
 input wire[187:0]cancel_V_owner,input wire[15:0]cancel_V_tag,input wire[15:0]cancel_V_generation,
 output wire ignored_cancel,output wire busy,output reg load_done=0,output reg failed=0,output reg[7:0]failed_code=0,
 output wire[187:0]event_query_owner,output wire[187:0]event_frame_owner,output wire[15:0]event_query_tag,
 output wire[187:0]event_V_owner,output wire[15:0]event_V_tag,output wire[15:0]event_V_generation
);
 localparam[2:0]FRAME=1,HEADER=2,COLUMNS=3,ACK=4,DRAIN=5;
 reg active=0,coefficient_saved=0;reg[2:0]phase=0;
 reg[187:0]root=0,owner=0,Vowner=0;reg[15:0]tag=0,Vtag=0,Vgeneration=0;
 reg[1:0]tile=0,groups=0,group_index=0;reg[5:0]position=0;
 reg signed[7:0]radix=0;reg zero_head=0;
 reg[159:0]saved_gamma=0;reg[249:0]saved_masses=0;reg saved_final=0;
 reg[187:0]command_frame;reg[15:0]command_position,command_remaining;
 wire[16:0]command_query_end={1'b0,command_query_owner[82:67]}+command_query_owner[18:15];
 wire command_shape=command_query_owner[187:180]==2&&command_query_owner[179]&&
  command_query_owner[98:91]<24&&command_query_owner[90:83]<16&&command_query_owner[18:15]>=1&&command_query_owner[18:15]<=10&&
  command_query_owner[50:35]>=1&&command_query_owner[50:35]<=352&&command_query_end<={1'b0,command_query_owner[50:35]}&&
  command_query_owner[66:51]==0&&command_query_owner[14:8]==96&&
  (command_query_owner[34:19]==128||command_query_owner[34:19]==320||command_query_owner[34:19]==352)&&
  (command_query_owner[34:19]!=128||command_tile<2);
 always @*begin
  command_position=({14'd0,command_tile}<<6)+({14'd0,command_tile}<<5);
  command_remaining=command_query_owner[34:19]-command_position;
  command_frame=command_query_owner;
  command_frame[130:99]=command_query_owner[130:99]+{30'd0,command_tile};
  command_frame[66:51]=command_position;
  command_frame[14:8]=command_remaining>=96?7'd96:command_remaining[6:0];
 end
 wire[9:0]row_mask=(11'd1<<owner[18:15])-1'b1;
 wire final_tile=({1'b0,owner[66:51]}+owner[14:8])=={1'b0,root[34:19]};
 wire group_live=group_index<groups;
 wire context_binding=native_context_owner==owner&&native_context_tag==tag&&native_context_group==group_index&&
  native_context_row_mask==row_mask&&native_context_group_valid==group_live&&
  native_context_gamma_valid==(group_index==0)&&native_context_mass_valid==(group_index==0)&&
  native_context_mass_final==((group_index==0)&&final_tile)&&native_context_data[2888:2880]==0;
 reg first_coefficients_bad;
 integer r;
 always @*begin
  first_coefficients_bad=0;
  for(integer x=0;x<10;x=x+1)if(x<owner[18:15])begin
   if(tile==0&&native_context_gamma[x*16+:16]!=0)first_coefficients_bad=1;
   if(native_context_masses[x*25+:25]==0||native_context_masses[x*25+:25]>23068320)first_coefficients_bad=1;
  end
 end
 wire context_bad=active&&native_context_valid&&(!context_binding||((phase==FRAME)&&first_coefficients_bad));
 wire[15:0]absolute_group=(owner[66:51]>>5)+{14'd0,group_index};
 wire[15:0]expected_index=(absolute_group<<6)+{10'd0,position};
 wire expected_V_last=expected_index+1==({1'b0,root[34:19]}<<1);
 wire V_binding=native_V_query_owner==root&&native_V_query_tag==tag&&native_V_owner==Vowner&&
  native_V_tag==Vtag&&native_V_generation==Vgeneration&&expected_index[15:10]==0&&
  native_V_index==expected_index[9:0]&&native_join_first==(position==0)&&native_join_last==(position==63)&&
  native_V_last==expected_V_last&&$signed(native_join_radix)>=-96&&$signed(native_join_radix)<=64&&
  (!coefficient_saved||(native_join_radix==radix&&native_join_zero_head==zero_head));
 wire V_bad=active&&native_join_valid&&(!group_live||!V_binding);
 wire cancel_hit=active&&cancel_valid&&cancel_query_owner==root&&cancel_query_tag==tag&&
  cancel_V_owner==Vowner&&cancel_V_tag==Vtag&&cancel_V_generation==Vgeneration;
 wire fault=context_bad||V_bad||cancel_hit;
 assign command_ready=!active&&!rst;
 assign busy=active;
 assign ignored_cancel=cancel_valid&&!cancel_hit&&!rst;
 assign frame_valid=active&&phase==FRAME&&native_context_valid&&native_join_valid&&!fault&&!rst;
 assign frame_owner=owner;assign frame_tag=tag;assign frame_groups={7'd0,groups};
 assign frame_radix=coefficient_saved?radix:native_join_radix;
 assign frame_gamma=coefficient_saved?saved_gamma:native_context_gamma;
 assign frame_masses=coefficient_saved?saved_masses:native_context_masses;
 assign frame_mass_final=coefficient_saved?saved_final:native_context_mass_final;
 assign frame_V_owner=Vowner;assign frame_V_tag=Vtag;assign frame_V_generation=Vgeneration;
 assign header_valid=active&&phase==HEADER&&native_context_valid&&!fault&&!rst;
 assign header_rows=native_context_data[2879:0];assign header_group={7'd0,group_index};
 assign column_valid=active&&phase==COLUMNS&&native_context_valid&&native_join_valid&&!fault&&!rst;
 assign column_data=native_V_data;assign column_index=position;assign column_last=position==63;assign column_group={7'd0,group_index};
 assign native_join_ready=active&&phase==COLUMNS&&native_context_valid&&column_ready&&!fault&&!rst;
 assign native_context_ready=active&&(phase==ACK||phase==DRAIN)&&!fault&&!rst;
 assign event_query_owner=root;assign event_frame_owner=owner;assign event_query_tag=tag;
 assign event_V_owner=Vowner;assign event_V_tag=Vtag;assign event_V_generation=Vgeneration;
 always @(posedge clk)begin
  load_done<=0;failed<=0;
  if(rst)begin active<=0;phase<=0;coefficient_saved<=0;position<=0;group_index<=0;end
  else if(active&&fault)begin
   active<=0;failed<=1;failed_code<=cancel_hit?8'h04:context_bad?8'hd1:8'hd2;
  end else if(command_valid&&command_ready)begin
   root<=command_query_owner;owner<=command_frame;tag<=command_query_tag;
   Vowner<=command_V_owner;Vtag<=command_V_tag;Vgeneration<=command_V_generation;
   tile<=command_tile;groups<=command_frame[14:13];group_index<=0;position<=0;coefficient_saved<=0;
   if(!command_shape)begin failed<=1;failed_code<=8'he0;end
   else begin active<=1;phase<=FRAME;end
  end else if(active)begin
   if(frame_valid&&frame_ready)begin
    coefficient_saved<=1;radix<=native_join_radix;zero_head<=native_join_zero_head;
    saved_gamma<=native_context_gamma;saved_masses<=native_context_masses;saved_final<=native_context_mass_final;phase<=HEADER;
   end
   if(header_valid&&header_ready)phase<=COLUMNS;
   if(column_valid&&column_ready)begin
    if(position==63)begin position<=0;phase<=ACK;end else position<=position+1'b1;
   end
   if(native_context_valid&&native_context_ready)begin
    if(group_index==3)begin active<=0;load_done<=1;end
    else begin
     group_index<=group_index+1'b1;phase<=(group_index+1'b1<groups)?HEADER:DRAIN;
    end
   end
  end
 end
`ifndef SYNTHESIS
 reg context_held=0,V_held=0;reg[3518:0]held_context;reg[717:0]held_V;
 wire[3518:0]context_bundle={native_context_data,native_context_owner,native_context_tag,native_context_group,
  native_context_gamma,native_context_row_mask,native_context_group_valid,native_context_gamma_valid,
  native_context_masses,native_context_mass_valid,native_context_mass_final};
 wire[717:0]V_bundle={native_V_data,native_V_index,native_V_last,native_V_query_owner,native_V_query_tag,
  native_V_owner,native_V_tag,native_V_generation,native_join_first,native_join_last,native_join_radix,native_join_zero_head};
 always @(posedge clk)begin
  if(rst||fault||!active)begin context_held<=0;V_held<=0;end
  else begin
   if(context_held&&(!native_context_valid||context_bundle!==held_context))$fatal(1,"native context changed before full-column release");
   if(V_held&&(!native_join_valid||V_bundle!==held_V))$fatal(1,"native V changed before array accepted");
   context_held<=native_context_valid&&!native_context_ready;held_context<=context_bundle;
   V_held<=native_join_valid&&!native_join_ready;held_V<=V_bundle;
   if(native_context_ready&&group_live&&phase!=ACK)$fatal(1,"Pcache released before all 64 columns");
   if(native_join_ready&&!group_live)$fatal(1,"padding group consumed V");
  end
 end
`endif
endmodule

