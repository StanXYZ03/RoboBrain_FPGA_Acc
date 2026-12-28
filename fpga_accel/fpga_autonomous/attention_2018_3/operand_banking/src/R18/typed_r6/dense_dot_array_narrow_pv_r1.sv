`timescale 1ns/1ps
// Private retiming of the unchanged packed INT8 arithmetic. Sample payload
// without a wide global CE; replicate the accepted-context control by bank.
// Accept the next context at old step6 and load it one edge later at step7,
// preserving eight-cycle steady-state service and the three reservations.
module dense_dot_array_narrow_pv_r1 #(
 parameter integer TM=4,TN=8,KL=4,RB=7,
 parameter integer STEPS=32/KL,PAIRS=TM*TN/STEPS/2,
 parameter integer CB=(TN>2)?$clog2(TN/2):1,
 parameter integer CW=(TM+TN)*256+TM*32+TN*16+RB,
 parameter integer PW=106+RB+CB
)(input wire clk,input wire rst,
 input wire[CW-1:0]context_data,input wire context_valid,output wire context_ready,
 output wire[PAIRS*PW-1:0]pair_data,output wire pair_valid,input wire pair_ready,
 input wire pv_begin_valid,output wire pv_begin_ready,input wire[TM*288-1:0]pv_rows,
 input wire pv_column_valid,output wire pv_column_ready,input wire[5:0]pv_column_index,
 input wire[271:0]pv_column_data,input wire pv_column_last,output reg pv_fault=0);
 localparam integer SW=$clog2(STEPS),DXBASE=(TM+TN)*256,DWBASE=DXBASE+TM*32,ROWBASE=DWBASE+TN*16;
 reg[CW-1:0]sampled_context;
 reg[255:0]xhold[0:TM-1],whold[0:TN-1];
 reg pv_loading=0,pv_pending=0;reg[5:0]pv_expected=0;reg[1:0]pv_slot=0;
 reg busy=0,start_pending=0;reg[SW-1:0]step=0,emit_pos=0;
 reg[1:0]write_slot=0,read_slot=0,active_slot=0,pending_slot=0,slot_delay[0:3];
 reg reserved[0:2],completed[0:2];
 reg[31:0]dx[0:2][0:TM-1];reg[15:0]dw[0:2][0:TN-1];reg[RB-1:0]row0[0:2];
 wire[41:0]result_read[0:TM-1][0:TN/2-1];
 wire valid_dot[0:TM-1][0:TN/2-1][0:KL-1];
 wire signed[20:0]low_dot[0:TM-1][0:TN/2-1][0:KL-1],high_dot[0:TM-1][0:TN/2-1][0:KL-1];
 assign context_ready=!rst&&!pv_loading&&!pv_pending&&((!busy&&!start_pending)||(busy&&step==STEPS-2))&&!reserved[write_slot];
 wire accept_context=context_valid&&context_ready;
 assign pv_begin_ready=!rst&&!pv_loading&&!pv_pending&&!busy&&!start_pending&&!reserved[write_slot]&&!context_valid;
 assign pv_column_ready=!rst&&pv_loading;
 wire pv_begin_take=pv_begin_valid&&pv_begin_ready;
 wire pv_column_take=pv_column_valid&&pv_column_ready;
 wire pv_bad=pv_column_take&&(pv_column_index!=pv_expected||pv_column_last!=(pv_expected==63));
 wire pv_complete=pv_column_take&&!pv_bad&&pv_expected==63;
 // Allocate a reservation only after all 64 columns are accepted. An
 // aborted partial load cannot leave a hole in the original result ring.
 always @(posedge clk)begin
  pv_fault<=0;
  if(rst)begin pv_loading<=0;pv_pending<=0;pv_expected<=0;pv_slot<=0;end
  else begin
   pv_pending<=pv_complete;
   if(pv_begin_take)begin pv_loading<=1;pv_expected<=0;pv_slot<=write_slot;end
   if(pv_column_take)begin
    if(pv_bad)begin pv_loading<=0;pv_fault<=1;end
    else if(pv_complete)pv_loading<=0;
    else pv_expected<=pv_expected+1'b1;
   end
  end
 end
 assign pair_valid=completed[read_slot];
 always @(posedge clk)sampled_context<=context_data;
 genvar mi,np,kl,lane,phase,bank;
 generate for(bank=0;bank<TM;bank=bank+1)begin:XLOAD
   (* KEEP="TRUE",DONT_TOUCH="TRUE" *)reg local_accept=0;
   always @(posedge clk)begin
     if(rst)local_accept<=0;else local_accept<=accept_context;
     if(!rst&&local_accept)begin
       xhold[bank]<=sampled_context[bank*256+:256];dx[pending_slot][bank]<=sampled_context[DXBASE+bank*32+:32];
     end
     if(!rst&&pv_begin_take)begin
       xhold[bank]<=pv_rows[bank*256+:256];dx[write_slot][bank]<=pv_rows[TM*256+bank*32+:32];
     end
   end
 end
 for(bank=0;bank<TN;bank=bank+1)begin:WLOAD
   (* KEEP="TRUE",DONT_TOUCH="TRUE" *)reg local_accept=0;
   always @(posedge clk)begin
     if(rst)local_accept<=0;else local_accept<=accept_context;
     if(!rst&&local_accept)begin
       whold[bank]<=sampled_context[TM*256+bank*256+:256];dw[pending_slot][bank]<=sampled_context[DWBASE+bank*16+:16];
     end
     if(!rst&&pv_begin_take&&bank>=64)begin whold[bank]<=0;dw[write_slot][bank]<=0;end
     if(!rst&&pv_column_take&&!pv_bad&&bank<64&&pv_column_index==6'(bank))begin
       whold[bank]<=pv_column_data[255:0];dw[pv_slot][bank]<=pv_column_data[271:256];
     end
   end
 end
 for(mi=0;mi<TM;mi=mi+1)begin:M
   for(np=0;np<TN/2;np=np+1)begin:N
     for(kl=0;kl<KL;kl=kl+1)begin:K
       packed_mac8 mac(clk,rst,busy,(step==0),(step==STEPS-1),
         xhold[mi][step*(KL*8)+kl*8+:8],whold[np*2][step*(KL*8)+kl*8+:8],whold[np*2+1][step*(KL*8)+kl*8+:8],
         valid_dot[mi][np][kl],low_dot[mi][np][kl],high_dot[mi][np][kl]);
     end
     (* ram_style="distributed" *)reg[41:0]result_bank[0:2];
     integer q;reg signed[20:0]sum_low,sum_high;
     always @(posedge clk)begin
       if(!rst&&valid_dot[0][0][0])begin
         sum_low=0;sum_high=0;
         for(q=0;q<KL;q=q+1)begin sum_low=sum_low+low_dot[mi][np][q];sum_high=sum_high+high_dot[mi][np][q];end
         result_bank[slot_delay[3]]<={sum_high,sum_low};
       end
     end
     assign result_read[mi][np]=result_bank[read_slot];
   end
 end
 for(lane=0;lane<PAIRS;lane=lane+1)begin:O
   wire[PW-1:0]phases[0:STEPS-1];
   for(phase=0;phase<STEPS;phase=phase+1)begin:P
     localparam integer I=(phase*PAIRS+lane)/(TN/2),J=(phase*PAIRS+lane)%(TN/2);
     wire[RB-1:0]row_tag=row0[read_slot]+I;wire[CB-1:0]column_tag=J;
     assign phases[phase]={column_tag,row_tag,dw[read_slot][J*2+1],dw[read_slot][J*2],dx[read_slot][I],result_read[I][J]};
   end
   assign pair_data[lane*PW+:PW]=phases[emit_pos];
 end endgenerate
 integer a;
 always @(posedge clk)begin
   if(rst)begin
     busy<=0;start_pending<=0;step<=0;emit_pos<=0;write_slot<=0;read_slot<=0;active_slot<=0;pending_slot<=0;
     for(a=0;a<3;a=a+1)begin reserved[a]<=0;completed[a]<=0;end
     for(a=0;a<4;a=a+1)slot_delay[a]<=0;
   end else begin
     slot_delay[0]<=active_slot;for(a=1;a<4;a=a+1)slot_delay[a]<=slot_delay[a-1];
     start_pending<=accept_context;
     if(busy)begin if(step==STEPS-1)busy<=0;else step<=step+1'b1;end
     if(start_pending)begin row0[pending_slot]<=sampled_context[ROWBASE+:RB];active_slot<=pending_slot;busy<=1;step<=0;end
     if(pv_pending)begin active_slot<=pv_slot;busy<=1;step<=0;end
     if(pv_begin_take)row0[write_slot]<=0;
     if(pv_complete)begin reserved[write_slot]<=1;write_slot<=(write_slot==2)?0:write_slot+1'b1;end
     if(accept_context)begin reserved[write_slot]<=1;pending_slot<=write_slot;write_slot<=(write_slot==2)?0:write_slot+1'b1;end
     if(valid_dot[0][0][0])completed[slot_delay[3]]<=1;
     if(pair_valid&&pair_ready)begin
       if(emit_pos==STEPS-1)begin emit_pos<=0;reserved[read_slot]<=0;completed[read_slot]<=0;read_slot<=(read_slot==2)?0:read_slot+1'b1;end
       else emit_pos<=emit_pos+1'b1;
     end
   end
 end
 `ifndef SYNTHESIS
 always @(posedge clk)if(!rst)begin
   if(start_pending&&busy&&step!=STEPS-1)$fatal(1,"delayed context overwrote an active K block");
   if(start_pending&&!reserved[pending_slot])$fatal(1,"delayed load without reservation");
 end
 always @(posedge clk)if(!rst)begin
   if(pv_pending&&busy)$fatal(1,"PV launch overwrote active G32");
   if(pv_pending&&!reserved[pv_slot])$fatal(1,"PV launch without complete reservation");
   if(pv_begin_take&&accept_context)$fatal(1,"two input claimants");
   if(pv_complete&&accept_context)$fatal(1,"PV and wide reservation collision");
 end
 initial if(TM!=10||TN!=96||KL!=4||RB!=7)$fatal(1,"qualified narrow PV geometry");
 initial if(TM<=0||TN<2||TN%2||!(KL==4||KL==8)||TM*TN%(STEPS*2))$fatal(1,"unsupported geometry");
 `endif
endmodule
