`timescale 1ns/1ps
// Exact existing rule: FP32(FP32(1/127) * FP32(U16/65535)).
// Positive normal-or-zero bounded domain; both FP32 rounding points remain.
// One shared scalar path, no lookup ROM and no change to the P8 code stream.
module p_scale_u16_repeat_r1 #(parameter integer TAG_WIDTH=16)(
 input wire clk,input wire rst,input wire input_valid,output wire input_ready,
 input wire[15:0]input_weight,input wire[TAG_WIDTH-1:0]input_tag,
 output wire output_valid,input wire output_ready,output wire[31:0]output_scale,
 output wire[TAG_WIDTH-1:0]output_tag
);
 // n/(2^16-1) has the infinite binary expansion 0.nnn... .
 // For 0<n<65535 its tail is nonzero, so the first discarded 1 bit
 // is strictly above a halfway tie. n=65535 is handled as exact one.
 function automatic[31:0]ratio_bits(input[15:0]n);
 integer k,i;reg[3:0]shift;reg[47:0]repeated;
 reg[24:0]mantissa;reg[7:0]biased;
 begin
  ratio_bits=0;k=0;shift=0;repeated=0;mantissa=0;biased=0;
  if(n==16'hffff)ratio_bits=32'h3f800000;
  else if(n!=0)begin
   for(i=1;i<16;i=i+1)if(n[i])k=i;
   shift=15-k;repeated={n,n,n}<<shift;
   mantissa={1'b0,repeated[47:24]}+repeated[23];biased=k+111;
   if(mantissa[24])begin mantissa=mantissa>>1;biased=biased+1'b1;end
   ratio_bits={1'b0,biased,mantissa[22:0]};
  end
 end endfunction
 function automatic[31:0]rounded_product(input[47:0]p,input[7:0]e,input z);
 reg[24:0]m;reg[7:0]exponent;reg increment;
 begin
  rounded_product=0;
  if(!z)begin
   exponent=e;
   if(p[47])begin m={1'b0,p[47:24]};increment=p[23]&&((|p[22:0])||p[24]);exponent=e+1'b1;end
   else begin m={1'b0,p[46:23]};increment=p[22]&&((|p[21:0])||p[23]);end
   m=m+increment;
   if(m[24])begin m=m>>1;exponent=exponent+1'b1;end
   rounded_product={1'b0,exponent,m[22:0]};
  end
 end endfunction
 reg v0=0,v1=0,v2=0;reg[31:0]ratio,scale;
 (* use_dsp="yes" *)reg[47:0]product;
 reg[7:0]exponent;reg zero;
 reg[TAG_WIDTH-1:0]t0,t1,t2;
 wire advance=!v2||output_ready;
 assign input_ready=advance&&!rst;assign output_valid=v2&&!rst;
 assign output_scale=scale;assign output_tag=t2;
 always @(posedge clk)begin
  if(rst)begin v0<=0;v1<=0;v2<=0;end
  else if(advance)begin
   v0<=input_valid;v1<=v0;v2<=v1;
   if(input_valid)begin ratio<=ratio_bits(input_weight);t0<=input_tag;end
   if(v0)begin
    // FP32(1/127)=0x3c010204: significand 0x810204, exponent -7.
    product<={1'b1,ratio[22:0]}*24'h810204;
    exponent<=ratio[30:23]-8'd7;zero<=ratio==0;t1<=t0;
   end
   if(v1)begin scale<=rounded_product(product,exponent,zero);t2<=t1;end
  end
 end
endmodule
