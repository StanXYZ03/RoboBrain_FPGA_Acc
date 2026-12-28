`timescale 1ns/1ps
// Parameterized INTEGER stage only. No FP32 scaling, AXI/cache or model graph
// is implied. Its wide vector ports are internal chip interfaces, not pins.
module dense_dot_array #(
 parameter integer TM=4,TN=8,KL=2,RB=7,
 parameter integer STEPS=32/KL,
 parameter integer PAIRS=TM*TN/STEPS/2,
 parameter integer CB=(TN>2)?$clog2(TN/2):1,
 parameter integer CW=(TM+TN)*256+TM*32+TN*16+RB,
 parameter integer PW=106+RB+CB
)(input wire clk,input wire rst,
 input wire[CW-1:0]context_data,input wire context_valid,output wire context_ready,
 output wire[PAIRS*PW-1:0]pair_data,output wire pair_valid,input wire pair_ready);
 localparam integer SW=$clog2(STEPS),DXBASE=(TM+TN)*256,DWBASE=DXBASE+TM*32,ROWBASE=DWBASE+TN*16;
 reg[255:0]xhold[0:TM-1],whold[0:TN-1];
 reg busy=0;reg[SW-1:0]step=0,emit_pos=0;
 reg[1:0]write_slot=0,read_slot=0,active_slot=0,slot_delay[0:3];
 reg reserved[0:2],completed[0:2];
 reg[31:0]dx[0:2][0:TM-1];reg[15:0]dw[0:2][0:TN-1];reg[RB-1:0]row0[0:2];
 reg signed[20:0]result[0:2][0:TM-1][0:TN-1];
 wire valid_dot[0:TM-1][0:TN/2-1][0:KL-1];
 wire signed[20:0]low_dot[0:TM-1][0:TN/2-1][0:KL-1],high_dot[0:TM-1][0:TN/2-1][0:KL-1];
 // A new context may load on the SAME edge that consumes the old last K beat.
 // Three result reservations cover the DSP pipeline and output serializer.
 assign context_ready=(!busy||step==STEPS-1)&&!reserved[write_slot];
 assign pair_valid=completed[read_slot];
 genvar mi,np,kl,lane,phase;
 generate for(mi=0;mi<TM;mi=mi+1)begin:M
   for(np=0;np<TN/2;np=np+1)begin:N
     for(kl=0;kl<KL;kl=kl+1)begin:K
       packed_mac_probe mac(clk,rst,busy,(step==0),(step==STEPS-1),
         xhold[mi][step*(KL*8)+kl*8+:8],whold[np*2][step*(KL*8)+kl*8+:8],whold[np*2+1][step*(KL*8)+kl*8+:8],
         valid_dot[mi][np][kl],low_dot[mi][np][kl],high_dot[mi][np][kl]);
     end
   end
 end
 for(lane=0;lane<PAIRS;lane=lane+1)begin:O
   wire[PW-1:0]phases[0:STEPS-1];
   for(phase=0;phase<STEPS;phase=phase+1)begin:P
     localparam integer I=(phase*PAIRS+lane)/(TN/2),J=(phase*PAIRS+lane)%(TN/2);
     wire[RB-1:0]row_tag=row0[read_slot]+I;
     wire[CB-1:0]column_tag=J;
     assign phases[phase]={column_tag,row_tag,dw[read_slot][J*2+1],dw[read_slot][J*2],dx[read_slot][I],
                           result[read_slot][I][J*2+1],result[read_slot][I][J*2]};
   end
   assign pair_data[lane*PW+:PW]=phases[emit_pos];
 end endgenerate
 integer a,b,c;reg signed[20:0]sum_low,sum_high;
 always @(posedge clk)begin
   if(rst)begin
     busy<=0;step<=0;emit_pos<=0;write_slot<=0;read_slot<=0;active_slot<=0;
     for(a=0;a<3;a=a+1)begin reserved[a]<=0;completed[a]<=0;end
     for(a=0;a<4;a=a+1)slot_delay[a]<=0;
   end else begin
     slot_delay[0]<=active_slot;for(a=1;a<4;a=a+1)slot_delay[a]<=slot_delay[a-1];
     if(busy)begin if(step==STEPS-1)busy<=0;else step<=step+1'b1;end
     if(context_valid&&context_ready)begin
       for(a=0;a<TM;a=a+1)begin xhold[a]<=context_data[a*256+:256];dx[write_slot][a]<=context_data[DXBASE+a*32+:32];end
       for(a=0;a<TN;a=a+1)begin whold[a]<=context_data[TM*256+a*256+:256];dw[write_slot][a]<=context_data[DWBASE+a*16+:16];end
       row0[write_slot]<=context_data[ROWBASE+:RB];reserved[write_slot]<=1;
       active_slot<=write_slot;write_slot<=(write_slot==2)?0:write_slot+1'b1;busy<=1;step<=0;
     end
     if(valid_dot[0][0][0])begin
       for(a=0;a<TM;a=a+1)for(b=0;b<TN/2;b=b+1)begin
         sum_low=0;sum_high=0;
         for(c=0;c<KL;c=c+1)begin sum_low=sum_low+low_dot[a][b][c];sum_high=sum_high+high_dot[a][b][c];end
         result[slot_delay[3]][a][b*2]<=sum_low;result[slot_delay[3]][a][b*2+1]<=sum_high;
       end
       completed[slot_delay[3]]<=1;
     end
     if(pair_valid&&pair_ready)begin
       if(emit_pos==STEPS-1)begin
         emit_pos<=0;reserved[read_slot]<=0;completed[read_slot]<=0;read_slot<=(read_slot==2)?0:read_slot+1'b1;
       end else emit_pos<=emit_pos+1'b1;
     end
   end
 end
 initial begin
   if(TM<=0||TN<2||TN%2||!(KL==1||KL==2||KL==4||KL==8)||TM*TN%(STEPS*2))$fatal(1,"unsupported geometry");
 end
endmodule
