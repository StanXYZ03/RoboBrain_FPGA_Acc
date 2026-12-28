`timescale 1ns/1ps
// Versioned internal command/EOF stream interface. Older result draining may
// overlap a new N-tile command. No AXI/cache/network frontend is implied.
module dense_tile_engine_vision #(
 parameter integer TM=10,TN=96,KL=4,RB=9,
 parameter integer STEPS=32/KL,PAIRS=TM*TN/STEPS/2,CB=$clog2(TN/2),
 parameter integer CW=(TM+TN)*256+TM*32+TN*16+RB,PW=106+RB+CB
)(input wire clk,input wire rst,
 input wire command_valid,output wire command_ready,input wire[5:0]mblocks,
 input wire[8:0]groups,input wire[15:0]command_tag,
 input wire[CW-1:0]context_data,input wire context_valid,output wire context_ready,
 output wire[PAIRS*64-1:0]data_out,output wire valid_out,input wire ready_out,
 output wire[8:0]address_out,output wire[15:0]tag_out,
 output wire last_out,output wire has_data_out,output wire error_out);
 reg active=0,valid_configuration=0;reg[31:0]accepted=0,total=0;
 wire backend_command_ready,int_ready,pair_valid,backend_accept;
 wire[PAIRS*PW-1:0]pair_data;wire[PAIRS*106-1:0]payload;
 assign command_ready=backend_command_ready&&(!active||!valid_configuration||accepted==total);
 wire launch=command_valid&&command_ready;
 wire allowed=active&&valid_configuration&&(accepted<total);
 assign context_ready=allowed&&int_ready;
 dense_dot_array_v2 #(.TM(TM),.TN(TN),.KL(KL),.RB(RB))integer_core(
   clk,rst,context_data,context_valid&&allowed,int_ready,pair_data,pair_valid,backend_accept);
 genvar lane;
 generate for(lane=0;lane<PAIRS;lane=lane+1)begin:P
   assign payload[lane*106+:106]=pair_data[lane*PW+:106];
 end endgenerate
 wire config_ok=(mblocks>=1)&&(mblocks<=36)&&(groups>=1)&&(groups<=304);
 wire[9:0]addresses=config_ok?(mblocks*STEPS):0;
 banked_accumulator_stream #(.PAIRS(PAIRS),.MAX_ADDR(512),.AB(9),.DEPTH(512),.AW(9))backend(
   clk,rst,launch,backend_command_ready,addresses,groups,command_tag,payload,pair_valid,backend_accept,
   data_out,valid_out,ready_out,address_out,tag_out,last_out,has_data_out,error_out);
 always @(posedge clk)begin
   if(rst)begin active<=0;valid_configuration<=0;accepted<=0;total<=0;end
   else begin
     if(launch)begin active<=1;valid_configuration<=config_ok;accepted<=0;total<=mblocks*groups;end
     if(context_valid&&context_ready)accepted<=accepted+1'b1;
   end
 end
 initial if(KL!=4||TM!=10||TN!=96)$fatal(1,"stream engine qualified only for TM10/TN96/KL4");
endmodule

