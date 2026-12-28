`timescale 1ns/1ps
// Same original va/vm/vp/fa/fm/la/lm/lp recurrence. No operand dependence.
module packed_mac8_control_r1(
 input wire clk,input wire rst,input wire in_valid,input wire first,input wire last,
 output reg va,output reg vm,output reg fm,output reg out_valid,output wire capture);
 reg vp,fa,la,lm,lp;
 assign capture=!rst&&vp&&lp;
 always @(posedge clk)begin
   if(rst)begin va<=0;vm<=0;vp<=0;out_valid<=0;end
   else begin
     va<=in_valid;vm<=va;vp<=vm;out_valid<=0;
     if(in_valid)begin fa<=first;la<=last;end
     if(va)begin fm<=fa;lm<=la;end
     if(vm)lp<=lm;
     if(vp&&lp)out_valid<=1;
   end
 end
`ifndef SYNTHESIS
 integer terms=0;
 always @(posedge clk)begin
   if(rst)terms=0;
   else if(in_valid)begin
     if(first)terms=0;
     terms=terms+1;if(terms>8)$fatal(1,"packed_mac8 maximum valid terms exceeded");
   end
 end
`endif
endmodule
