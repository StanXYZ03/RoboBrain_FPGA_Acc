`timescale 1ns/1ps
// One three-multiplier lane for the two validated arithmetic contracts.
// Static rounds the F32*F16 scale before the dot multiply. Attention preserves
// the unrounded product through the independently rounded W40 conversion.
module dual_mode_scaled_mac_r1 #(parameter FP32_DELTA_ONLY=0)(
  input wire clk,input wire rst,input wire in_valid,output wire in_ready,
  input wire in_fp32,input wire[31:0]in_a,input wire[15:0]in_w,
  input wire signed[20:0]in_dot,input wire signed[7:0]in_radix,
  input wire[31:0]in_previous,input wire[15:0]in_tag,
  output wire out_valid,input wire out_ready,output wire out_fp32,
  output wire out_ok,output wire[39:0]out_data,output wire[15:0]out_tag
);
  localparam integer ADD_LATENCY=8, DELTA_LAST=10, LAST=DELTA_LAST+ADD_LATENCY;
  reg[LAST:0]valid=0;
  wire advance;
  assign in_ready=!rst&&advance;

  // Denormal binary16 weights keep their unshifted integer significand.
  wire[7:0]ax=in_a[30:23];
  wire[4:0]wx=in_w[14:10];
  wire[22:0]af=in_a[22:0];
  wire[9:0]wf=in_w[9:0];
  wire signed[10:0]ae=ax==0?11'sd0:$signed({3'b0,ax})-11'sd150;
  wire signed[10:0]we=wx==0?-11'sd24:$signed({6'b0,wx})-11'sd25;
  wire signed[10:0]scale_exponent=ae+we;
  wire signed[10:0]fixed_shift=$signed({{3{in_radix[7]}},in_radix})-scale_exponent;
  wire signed[21:0]dot_extended={{1{in_dot[20]}},in_dot};
  wire[21:0]absolute_dot=in_dot[20]?-dot_extended:dot_extended;
  wire[7:0]prior_exp=in_previous[30:23];
  wire input_ok=!in_a[31]&&ax!=255&&wx!=31&&!(ax==0&&af!=0)
              &&in_dot>=-21'sd524288&&in_dot<=21'sd524288
              &&(in_fp32?(in_previous[30:0]==0||(prior_exp>=1&&prior_exp<=252)):!in_w[15]);

  reg mode[0:LAST],ok[0:10],negative[0:9];
  reg[15:0]tag[0:LAST];
  reg[31:0]previous[0:10];
  reg[23:0]a0;
  reg[10:0]w0;
  reg signed[10:0]exponent[0:3],shift[0:9];
  reg[19:0]mag[0:4];
  (* use_dsp="yes" *)reg[34:0]raw1;
  reg[34:0]raw2,raw3,multiplier4;
  reg[3:0]scale_distance2;
  reg[25:0]scale_jam3;
  reg[7:0]factor_exp[4:6];
  (* use_dsp="yes" *)reg[37:0]partial_lo5;
  (* use_dsp="yes" *)reg[36:0]partial_hi5;
  reg[53:0]combined6,combined7;
  reg[5:0]distance7;
  reg[7:0]delta_exp[7:10];
  reg[55:0]jam8,jam9,jam10;
  reg result_good[0:ADD_LATENCY-1];
  integer i;

  // Only the 24x11 scale reduction and 35x20 dot product need multipliers.
  // A balanced group encoder avoids a priority chain across the whole word.
  function automatic[5:0] leading_one(input[55:0]data);
    reg[6:0]present;
    reg[2:0]group_number,bit_number;
    reg[7:0]chunk;
    integer k;
    begin
      for(k=0;k<7;k=k+1)present[k]=|data[k*8+:8];
      casez(present)
        7'b1??????:group_number=6;
        7'b01?????:group_number=5;
        7'b001????:group_number=4;
        7'b0001???:group_number=3;
        7'b00001??:group_number=2;
        7'b000001?:group_number=1;
        default:group_number=0;
      endcase
      chunk=data[group_number*8+:8];
      casez(chunk)
        8'b1???????:bit_number=7;
        8'b01??????:bit_number=6;
        8'b001?????:bit_number=5;
        8'b0001????:bit_number=4;
        8'b00001???:bit_number=3;
        8'b000001??:bit_number=2;
        8'b0000001?:bit_number=1;
        default:bit_number=0;
      endcase
      leading_one={group_number,bit_number};
    end
  endfunction

  function automatic[55:0] jam(input[55:0]data,input integer n);
    reg[55:0]q;
    begin
      q=data>>n;
      q[0]=q[0]||(|(data&((56'd1<<n)-1'b1)));
      jam=q;
    end
  endfunction

  wire[5:0]scale_top=leading_one({21'd0,raw1});
  wire[36:0]scale_left={raw2,2'b0};
  wire[36:0]scale_shifted=scale_left>>scale_distance2;
  wire[36:0]scale_lost=scale_left&((37'd1<<scale_distance2)-1'b1);
  wire[24:0]scale_rounded={1'b0,scale_jam3[25:2]}+
      25'(scale_jam3[1]&&(scale_jam3[0]||scale_jam3[2]));
  wire[23:0]scale_mantissa=scale_rounded[24]?scale_rounded[24:1]:scale_rounded[23:0];
  wire signed[10:0]factor_exp_wide=exponent[3]+11'sd150+11'(scale_rounded[24]);
  wire factor_ok=raw3==0||(factor_exp_wide>=31&&factor_exp_wide<=224);
  wire[5:0]product_top=leading_one({2'd0,combined6});
  wire[5:0]normal_distance=combined6==0?6'd0:product_top-6'd23;
  wire[55:0]shift_input7=(!mode[7]&&(shift[7]>=55||combined7==0))?56'd0:{combined7,2'b0};
  wire[55:0]partial_jam7=distance7[0]?jam(shift_input7,1):shift_input7;
  reg[3:0]late_distance8;
  reg[1:0]late_distance9;
  wire[55:0]partial_jam8=late_distance8[0]?jam(jam8,4):jam8;
  wire[55:0]partial_jam9=late_distance9[0]?jam(jam9,16):jam9;
  wire[41:0]rounded10={1'b0,jam10[42:2]}+42'(jam10[1]&&(jam10[0]||jam10[2]));
  reg negative10;
  wire fixed_range10=negative10?(rounded10<=42'h08000000000):(rounded10<42'h08000000000);
  wire good10=ok[10]&&(mode[10]||(jam10[55:43]==0&&fixed_range10));
  wire[39:0]fixed10=negative10?(~rounded10[39:0]+40'd1):rounded10[39:0];
  wire[7:0]packed_exp=jam10==0?8'd0:delta_exp[10]+8'(rounded10[24]);
  wire[22:0]packed_fraction=rounded10[24]?rounded10[23:1]:rounded10[22:0];
  wire[31:0]delta10={negative10,packed_exp,packed_fraction};
  wire[31:0]sum;
  wire sum_valid;

  generate if (!FP32_DELTA_ONLY) begin: accumulate
    fp_pair_unit_ap_fadd_8_no_dsp_32 fp_add (
      .aclk(clk),.aclken(advance&&!rst),
      .s_axis_a_tvalid(valid[DELTA_LAST]&&mode[DELTA_LAST]&&!rst),.s_axis_a_tdata(good10?previous[10]:32'd0),
      .s_axis_b_tvalid(valid[DELTA_LAST]&&mode[DELTA_LAST]&&!rst),.s_axis_b_tdata(good10?delta10:32'd0),
      .m_axis_result_tvalid(sum_valid),.m_axis_result_tdata(sum)
    );
  end endgenerate
  wire w40_valid=valid[DELTA_LAST]&&!mode[DELTA_LAST];
  wire fp32_valid=FP32_DELTA_ONLY?(valid[DELTA_LAST]&&mode[DELTA_LAST]):(valid[LAST]&&mode[LAST]);
  wire selected_valid=in_fp32?fp32_valid:w40_valid;
  assign advance=!selected_valid||out_ready;
  assign out_valid=!rst&&selected_valid;
  assign out_fp32=in_fp32;
  assign out_ok=(in_fp32&&!FP32_DELTA_ONLY)?result_good[ADD_LATENCY-1]:good10;
  assign out_tag=(in_fp32&&!FP32_DELTA_ONLY)?tag[LAST]:tag[DELTA_LAST];
  assign out_data=!out_ok?40'd0:(in_fp32?{8'd0,FP32_DELTA_ONLY?delta10:sum}:fixed10);
`ifndef SYNTHESIS
  reg prior_mode=0;
  always @(posedge clk)begin
    prior_mode<=in_fp32;
    if(!rst&&prior_mode!=in_fp32)
      for(integer s=0;s<=LAST;s=s+1)
        if(valid[s]&&mode[s]==prior_mode&&(prior_mode||s<=DELTA_LAST))
          $fatal(1,"exclusive source switched without draining the previous mode");
  end
`endif

  always @(posedge clk)begin
    if(rst)valid<=0;
    else if(advance)valid<={valid[LAST-1:0],in_valid};
    if(advance)begin
      mode[0]<=in_fp32;tag[0]<=in_tag;previous[0]<=in_previous;ok[0]<=input_ok;
      for(i=1;i<=LAST;i=i+1)begin mode[i]<=mode[i-1];tag[i]<=tag[i-1];end
      for(i=1;i<=10;i=i+1)begin previous[i]<=previous[i-1];ok[i]<=ok[i-1];end
      negative[0]<=in_dot[20]^(in_fp32&&in_w[15]);
      for(i=1;i<=9;i=i+1)begin negative[i]<=negative[i-1];shift[i]<=shift[i-1];end
      negative10<=negative[9];
      a0<=ax==0?24'd0:{1'b1,af};w0<={wx!=0,wf};
      exponent[0]<=scale_exponent;shift[0]<=fixed_shift;mag[0]<=absolute_dot[19:0];
      exponent[1]<=exponent[0];exponent[2]<=exponent[1];
      exponent[3]<=exponent[2]+11'(scale_distance2);
      for(i=1;i<=4;i=i+1)mag[i]<=mag[i-1];

      raw1<=a0*w0;
      raw2<=raw1;scale_distance2<=raw1==0?4'd0:4'(scale_top-6'd23);
      raw3<=raw2;scale_jam3<={scale_shifted[25:1],(scale_shifted[0]||(|scale_lost))};
      multiplier4<=mode[3]?{11'd0,scale_mantissa}:raw3;
      factor_exp[4]<=8'(factor_exp_wide);
      ok[4]<=ok[3]&&(!mode[3]||factor_ok);
      for(i=5;i<=6;i=i+1)factor_exp[i]<=factor_exp[i-1];

      partial_lo5<=multiplier4[17:0]*mag[4];
      partial_hi5<=multiplier4[34:18]*mag[4];
      combined6<={16'd0,partial_lo5}+{partial_hi5[35:0],18'd0};
      combined7<=combined6;
      distance7<=mode[6]?normal_distance:((shift[6]>=4&&shift[6]<55)?shift[6][5:0]:6'd0);
      delta_exp[7]<=factor_exp[6]+{2'b0,normal_distance};
      for(i=8;i<=10;i=i+1)delta_exp[i]<=delta_exp[i-1];
      ok[7]<=ok[6]&&(mode[6]||shift[6]>=4||combined6==0);

      jam8<=distance7[1]?jam(partial_jam7,2):partial_jam7;
      late_distance8<=distance7[5:2];
      jam9<=late_distance8[1]?jam(partial_jam8,8):partial_jam8;
      late_distance9<=late_distance8[3:2];
      jam10<=late_distance9[1]?jam(partial_jam9,32):partial_jam9;

      result_good[0]<=good10;
      for(i=1;i<ADD_LATENCY;i=i+1)begin
        result_good[i]<=result_good[i-1];
      end
    end
  end
endmodule
