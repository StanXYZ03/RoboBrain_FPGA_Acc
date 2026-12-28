`timescale 1ns/1ps
// Integer dot array + ACTUAL FP32/BRAM accumulator. One output N tile per
// command, K32 groups in order, M blocks inside each group. Context W/X are
// wide ON-CHIP wires; this module is NOT a DDR/AXI frontend or full model.
// Serial output drain is visible. No ideal double-buffer overlap is claimed.
module dense_tile_engine #(
 parameter integer TM=10,TN=96,KL=4,RB=7,
 parameter integer STEPS=32/KL,PAIRS=TM*TN/STEPS/2,
 parameter integer CB=$clog2(TN/2),CW=(TM+TN)*256+TM*32+TN*16+RB,
 parameter integer PW=106+RB+CB
)(input wire clk,input wire rst,input wire start,output wire ready,
 input wire[3:0]mblocks,input wire[8:0]groups,
 input wire[CW-1:0]context_data,input wire context_valid,output wire context_ready,
 output wire[PAIRS*64-1:0]data_out,output wire valid_out,input wire ready_out,
 output wire[6:0]address_out,output wire done,input wire resume,output wire error);
 wire int_ready,pair_valid,backend_ready,backend_accept;
 wire[PAIRS*PW-1:0]pair_data;wire[PAIRS*106-1:0]payload;
 reg active=0,valid_configuration=0;reg[31:0]accepted=0,total=0;
 assign ready=backend_ready&&!active;
 wire launch=start&&ready;
 wire allowed=active&&valid_configuration&&!done&&(accepted<total);
 assign context_ready=allowed&&int_ready;
 dense_dot_array_v2 #(.TM(TM),.TN(TN),.KL(KL),.RB(RB))integer_core(
   clk,rst,context_data,context_valid&&allowed,int_ready,pair_data,pair_valid,backend_accept);
 genvar lane;
 generate for(lane=0;lane<PAIRS;lane=lane+1)begin:P
   assign payload[lane*106+:106]=pair_data[lane*PW+:106];
 end endgenerate
 wire config_ok=(mblocks>=1)&&(mblocks<=10)&&(groups>=1)&&(groups<=304);
 wire[7:0]addresses=config_ok?(mblocks*STEPS):0;
 banked_accumulator #(.PAIRS(PAIRS))backend(clk,rst,launch,backend_ready,addresses,groups,
   payload,pair_valid,backend_accept,data_out,valid_out,ready_out,address_out,done,resume,error);
 always @(posedge clk)begin
   if(rst)begin active<=0;accepted<=0;total<=0;valid_configuration<=0;end
   else begin
     if(launch)begin active<=1;accepted<=0;total<=mblocks*groups;valid_configuration<=config_ok;end
     if(context_valid&&context_ready)accepted<=accepted+1'b1;
     if(done&&resume)active<=0;
   end
 end
 initial if(KL!=4||TM!=10||TN!=96)$fatal(1,"This prototype is qualified for TM10/TN96/KL4 only");
endmodule
