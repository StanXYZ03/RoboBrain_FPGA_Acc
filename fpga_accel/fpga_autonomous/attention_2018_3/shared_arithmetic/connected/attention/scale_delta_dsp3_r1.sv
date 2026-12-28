`timescale 1ns/1ps
module scale_delta_dsp3_r1(
  input wire ap_clk,input wire ap_rst,
  input wire[159:0]input_r_dout,input wire input_r_empty_n,output wire input_r_read,
  output wire[63:0]output_r_din,input wire output_r_full_n,output wire output_r_write
);
  wire ready,valid,unused_mode,ok;
  wire[15:0]tag;
  wire[39:0]value;
  assign input_r_read=input_r_empty_n&&ready;
  assign output_r_write=valid&&output_r_full_n;
  assign output_r_din={7'd0,tag,ok,value};
  dual_mode_scaled_mac_r1 core(.clk(ap_clk),.rst(ap_rst),.in_valid(input_r_empty_n),.in_ready(ready),
     .in_fp32(1'b0),.in_a(input_r_dout[31:0]),.in_w(input_r_dout[47:32]),.in_dot(input_r_dout[68:48]),
     .in_radix(input_r_dout[76:69]),.in_previous(32'd0),.in_tag(input_r_dout[132:117]),
     .out_valid(valid),.out_ready(output_r_full_n),.out_fp32(unused_mode),.out_ok(ok),.out_data(value),.out_tag(tag));
endmodule
