`timescale 1ns/1ps
// Four-lane elastic FP32 add using the previously qualified generated IP.
// Direct IP latency is 8 enabled clocks (not the HLS wrapper latency 10).
// Supported enabled domain: x=zero/normal exponent<=252,
// bias=zero/normal exponent25..252. This excludes FTZ and overflow ambiguity.
// A rejected lane is quiet NaN, so downstream group validation must fail.
module bias4_add(
 input wire clk,input wire rst,input wire[127:0]data_in,input wire[127:0]bias_in,
 input wire enable_in,input wire[34:0]meta_in,input wire valid_in,output wire ready_in,
 output wire[127:0]data_out,output wire[34:0]meta_out,output wire valid_out,input wire ready_out);
 reg[7:0]v=0;reg[34:0]meta[0:7];reg[127:0]raw[0:7];reg[3:0]bad[0:7];reg[7:0]enabled=0;
 wire advance=!v[7]||ready_out;assign ready_in=advance&&!rst;
 assign valid_out=v[7]&&!rst;assign meta_out=meta[7];
 wire[127:0]sum;wire[3:0]bad_in;
 genvar lane;
 generate for(lane=0;lane<4;lane=lane+1)begin:L
   wire[31:0]x=data_in[lane*32+:32],b=bias_in[lane*32+:32];
   wire xok=(x[30:0]==0)||(x[30:23]>=1&&x[30:23]<=252);
   wire bok=(b[30:0]==0)||(b[30:23]>=25&&b[30:23]<=252);
   assign bad_in[lane]=enable_in&&(!xok||!bok);
   nonlinear4_fadd_32ns_32ns_32_10_no_dsp_1_ip adder(
     .aclk(clk),.aclken(advance),.s_axis_a_tvalid(1'b1),.s_axis_a_tdata(x),
     .s_axis_b_tvalid(1'b1),.s_axis_b_tdata(b),.m_axis_result_tvalid(),
     .m_axis_result_tdata(sum[lane*32+:32]));
   assign data_out[lane*32+:32]=!enabled[7]?raw[7][lane*32+:32]:
     bad[7][lane]?32'h7fc00000:sum[lane*32+:32];
 end endgenerate
 integer i;
 always @(posedge clk)begin
   if(rst)begin v<=0;enabled<=0;end
   else if(advance)begin
     v<={v[6:0],valid_in};enabled<={enabled[6:0],enable_in};
     meta[0]<=meta_in;raw[0]<=data_in;bad[0]<=bad_in;
     for(i=1;i<8;i=i+1)begin meta[i]<=meta[i-1];raw[i]<=raw[i-1];bad[i]<=bad[i-1];end
   end
 end
endmodule
