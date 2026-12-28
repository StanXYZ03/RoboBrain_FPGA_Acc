`timescale 1ns/1ps
// Private exact delta-only specialization of fixed_scale_right_lane.
// old must be zero. Same finite/positive scale domain, INT21 bound, right
// shift>=4-or-zero rule, W40 overflow checks, ties-to-even, and opaque tag.
// Three DSP multipliers replace the two-DSP plus fabric partial products.
// Eleven registered stages, II1. Full pipeline freezes on output backpressure.
module scale_delta_dsp3_r1(
 input wire ap_clk,input wire ap_rst,
 input wire[159:0]input_r_dout,input wire input_r_empty_n,output wire input_r_read,
 output wire[63:0]output_r_din,input wire output_r_full_n,output wire output_r_write);
 reg[10:0]occupied=0;
 wire advance=!occupied[10]||output_r_full_n;
 assign input_r_read=!ap_rst&&advance&&input_r_empty_n;
 assign output_r_write=!ap_rst&&occupied[10]&&output_r_full_n;
 wire[31:0]a=input_r_dout[31:0];wire[15:0]w=input_r_dout[47:32];
 wire signed[20:0]dot=input_r_dout[68:48];wire signed[7:0]radix=input_r_dout[76:69];
 wire[7:0]ax=a[30:23];wire[4:0]wx=w[14:10];
 wire[22:0]af=a[22:0];wire[9:0]wf=w[9:0];
 wire signed[10:0]ae=ax==0?11'sd0:$signed({3'b0,ax})-11'sd150;
 wire signed[10:0]we=wx==0?-11'sd24:$signed({6'b0,wx})-11'sd25;
 wire signed[10:0]shift_now=$signed({{3{radix[7]}},radix})-ae-we;
 wire signed[21:0]wide_dot={{1{dot[20]}},dot};
 wire[21:0]mag_now=dot[20]?-wide_dot:wide_dot;
 reg[23:0]am0;reg[10:0]wm0;
 reg[19:0]mag[0:2];reg signed[10:0]sh[0:8];
 reg neg[0:9],base_valid[0:8];reg[15:0]tag[0:9];
 (* use_dsp="yes" *)reg[34:0]scale1;
 reg[34:0]scale2;
 (* use_dsp="yes" *)reg[37:0]partial_low3;
 (* use_dsp="yes" *)reg[36:0]partial_high3;
 reg[37:0]partial_low4;reg[36:0]partial_high4;
 reg[53:0]product5;
 reg[55:0]jam6,jam7,jam8;
 reg[41:0]rounded9;reg round_valid9;
 reg[63:0]result10;
 assign output_r_din=result10;
 function automatic[55:0]jam_right(input[55:0]x,input integer distance);
 reg[55:0]y;begin y=x>>distance;y[0]=y[0]||(|(x&((56'd1<<distance)-1'b1)));jam_right=y;end
 endfunction
 function automatic[55:0]shift01(input[55:0]x,input[1:0]amount);
 reg[55:0]y;begin y=amount[0]?jam_right(x,1):x;shift01=amount[1]?jam_right(y,2):y;end
 endfunction
 function automatic[55:0]shift23(input[55:0]x,input[1:0]amount);
 reg[55:0]y;begin y=amount[0]?jam_right(x,4):x;shift23=amount[1]?jam_right(y,8):y;end
 endfunction
 function automatic[55:0]shift45(input[55:0]x,input[1:0]amount);
 reg[55:0]y;begin y=amount[0]?jam_right(x,16):x;shift45=amount[1]?jam_right(y,32):y;end
 endfunction
 wire[5:0]amount5=sh[5]>=4&&sh[5]<55?sh[5][5:0]:6'd0;
 wire[5:0]amount6=sh[6]>=4&&sh[6]<55?sh[6][5:0]:6'd0;
 wire[5:0]amount7=sh[7]>=4&&sh[7]<55?sh[7][5:0]:6'd0;
 wire[40:0]quotient8=jam8[42:2];
 wire round_up8=jam8[1]&&(jam8[0]||quotient8[0]);
 wire range9=neg[9]?(rounded9<=42'h08000000000):(rounded9<42'h08000000000);
 wire valid9=round_valid9&&range9;
 wire[39:0]signed_delta9=neg[9]?(~rounded9[39:0]+40'd1):rounded9[39:0];
 integer i;
 always @(posedge ap_clk)begin
  if(ap_rst)occupied<=0;
  else if(advance)occupied<={occupied[9:0],input_r_empty_n};
  if(advance)begin
   am0<=ax==0?24'd0:{1'b1,af};wm0<=wx==0?{1'b0,wf}:{1'b1,wf};mag[0]<=mag_now[19:0];
   sh[0]<=shift_now;neg[0]<=dot[20];tag[0]<=input_r_dout[132:117];
   base_valid[0]<=!a[31]&&!w[15]&&ax!=255&&wx!=31&&!(ax==0&&af!=0)&&
     dot>=-21'sd524288&&dot<=21'sd524288&&input_r_dout[116:77]==0;
   for(i=1;i<=2;i=i+1)mag[i]<=mag[i-1];
   for(i=1;i<=8;i=i+1)begin sh[i]<=sh[i-1];base_valid[i]<=base_valid[i-1];end
   for(i=1;i<=9;i=i+1)begin neg[i]<=neg[i-1];tag[i]<=tag[i-1];end
   // Register boundary 0 -> 2: 24x11 unsigned significand product.
   scale1<=am0*wm0;scale2<=scale1;
   // Boundary 2 -> 4: exact 35x20 product split into 18x20 and 17x20.
   partial_low3<=scale2[17:0]*mag[2];partial_high3<=scale2[34:18]*mag[2];
   partial_low4<=partial_low3;partial_high4<=partial_high3;
   product5<={16'd0,partial_low4}+{partial_high4[35:0],18'd0};
   // Shift<4 only accepts an exact zero product, exactly as the old lane.
   base_valid[6]<=base_valid[5]&&(sh[5]>=4||product5==0);
   jam6<=(sh[5]>=55||product5==0)?56'd0:shift01({product5,2'b0},amount5[1:0]);
   jam7<=shift23(jam6,amount6[3:2]);jam8<=shift45(jam7,amount7[5:4]);
   rounded9<={1'b0,quotient8}+round_up8;
   round_valid9<=base_valid[8]&&jam8[55:43]==0;
   result10<={7'd0,tag[9],valid9,(valid9?signed_delta9:40'd0)};
  end
 end
 `ifndef SYNTHESIS
 reg held=0;reg[63:0]held_word;
 always @(posedge ap_clk)begin
  if(ap_rst)held<=0;
  else begin
   if(held&&(!occupied[10]||output_r_din!==held_word))$fatal(1,"DSP3 delta changed while held");
   held<=occupied[10]&&!output_r_full_n;if(occupied[10]&&!output_r_full_n)held_word<=output_r_din;
   if(input_r_read&&input_r_dout[116:77]!=0)$fatal(1,"delta-only specialization received old state");
  end
 end
 `endif
endmodule
