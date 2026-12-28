`timescale 1ns/1ps
// Exact V3 protocol/control; constant bank write enables replace a variable
// 24576-bit part-select write. The previous actual synthesis attributed56274
// LUTs to that frontend. No packing, precision, order or handshakes change.
module dense_weight_join_v2(
 input wire clk,input wire rst,input wire start,input wire[31:0]group_count,input wire[5:0]mblocks,
 input wire[511:0]weight_data,input wire[3:0]weight_valid,output wire[3:0]weight_ready,
 input wire[2888:0]x_context,input wire x_valid,output wire x_ready,
 output wire[29000:0]context_data,output wire context_valid,input wire context_ready,
 output reg done=0);
 reg active=0,shadow_have=0,current_have=0;
 reg[24575:0]shadow_q,current_q;reg[1535:0]shadow_d,current_d;
 reg[5:0]beat=0,block_index=0,mb=0;
 reg[31:0]groups=0,received=0,consumed=0;
 wire read_group=active&&!shadow_have&&received<groups&&(&weight_valid);
 assign weight_ready={4{read_group}};
 assign context_data={x_context[2888:2880],current_d,x_context[2879:2560],current_q,x_context[2559:0]};
 assign context_valid=active&&current_have&&x_valid;
 assign x_ready=active&&current_have&&context_ready;
 wire accept=context_valid&&context_ready;
 genvar bank;
 generate
   for(bank=0;bank<48;bank=bank+1)begin:Q
     always @(posedge clk)if(read_group&&beat==bank)shadow_q[bank*512+:512]<=weight_data;
   end
   for(bank=0;bank<3;bank=bank+1)begin:D
     always @(posedge clk)if(read_group&&beat==48+bank)shadow_d[bank*512+:512]<=weight_data;
   end
 endgenerate
 always @(posedge clk)begin
   done<=0;
   if(rst)begin
     active<=0;shadow_have<=0;current_have<=0;beat<=0;block_index<=0;mb<=0;
     groups<=0;received<=0;consumed<=0;done<=0;
   end else if(start)begin
     active<=1;shadow_have<=0;current_have<=0;beat<=0;block_index<=0;
     mb<=mblocks;groups<=group_count;received<=0;consumed<=0;
   end else begin
     if(read_group)begin
       if(beat==50)begin beat<=0;shadow_have<=1;received<=received+1'b1;end else beat<=beat+1'b1;
     end
     if(active&&!current_have&&shadow_have)begin
       current_q<=shadow_q;current_d<=shadow_d;current_have<=1;shadow_have<=0;
     end
     if(accept)begin
       if(block_index==mb-1)begin
         block_index<=0;current_have<=0;consumed<=consumed+1'b1;
         if(consumed==groups-1)begin active<=0;done<=1;end
       end else block_index<=block_index+1'b1;
     end
   end
 end
endmodule
