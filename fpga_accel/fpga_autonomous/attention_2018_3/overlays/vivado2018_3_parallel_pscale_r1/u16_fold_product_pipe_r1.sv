`timescale 1ns/1ps
// RNE(a*b/65535), exactly the frozen U16 coefficient product. No ties
// exist with this odd denominator. Two elastic arithmetic stages, II=1.
module u16_fold_product_pipe_r1 #(parameter integer TAG_WIDTH=16)(
 input wire clk,input wire rst,input wire input_valid,output wire input_ready,
 input wire[15:0]input_a,input wire[15:0]input_b,input wire[TAG_WIDTH-1:0]input_tag,
 output wire output_valid,input wire output_ready,output wire[15:0]output_product,
 output wire[TAG_WIDTH-1:0]output_tag
);
 reg v0=0,v1=0;(* use_dsp="yes" *)reg[31:0]product;
 reg[15:0]rounded;reg[TAG_WIDTH-1:0]t0,t1;
 wire advance=!v1||output_ready;
 function automatic[15:0]divide_rne(input[31:0]x);
 reg[16:0]q,r;begin
  q={1'b0,x[31:16]};r={1'b0,x[31:16]}+{1'b0,x[15:0]};
  if(r>=17'd65535)begin r=r-17'd65535;q=q+1'b1;end
  if(r>=17'd32768)q=q+1'b1;
  divide_rne=q[15:0];
 end endfunction
 assign input_ready=advance&&!rst;assign output_valid=v1&&!rst;
 assign output_product=rounded;assign output_tag=t1;
 always @(posedge clk)begin
  if(rst)begin v0<=0;v1<=0;end
  else if(advance)begin
   v0<=input_valid;v1<=v0;
   if(input_valid)begin product<=input_a*input_b;t0<=input_tag;end
   if(v0)begin rounded<=divide_rne(product);t1<=t0;end
  end
 end
endmodule
