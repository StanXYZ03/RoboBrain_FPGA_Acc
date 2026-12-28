`timescale 1ns/1ps
// V3: each N96/K32 group comprises51 beats, each striped over4x128 ports.
// Two group buffers. A current group is reused for every M block; no copies
// of W enter the X FIFO. Captured W is stable until the last context accepts.
module dense_weight_join(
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
       if(beat<48)shadow_q[beat*512+:512]<=weight_data;
       else shadow_d[(beat-48)*512+:512]<=weight_data;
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
