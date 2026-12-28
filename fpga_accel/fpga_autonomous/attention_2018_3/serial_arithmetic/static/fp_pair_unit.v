`timescale 1ns/1ps
module fp_pair_unit(
  input wire ap_clk,input wire ap_rst,
  input wire[255:0]input_V_V_dout,input wire input_V_V_empty_n,output wire input_V_V_read,
  output wire[127:0]output_V_V_din,input wire output_V_V_full_n,output wire output_V_V_write
);
  wire ready, valid;
  wire[97:0]pair_result;
  assign input_V_V_read=input_V_V_empty_n&&ready;
  assign output_V_V_write=valid&&output_V_V_full_n;
  assign output_V_V_din={46'd0,pair_result[97:80],pair_result[71:40],pair_result[31:0]};
  paired_mode_scaled_mac_r3 folded(
    .clk(ap_clk),.rst(ap_rst),.fp32_mode(1'b1),.in_valid(input_V_V_empty_n),.in_ready(ready),
    .a(input_V_V_dout[31:0]),.w(input_V_V_dout[63:32]),.dot(input_V_V_dout[105:64]),
    .previous(input_V_V_dout[169:106]),.radix(8'd0),.in_tag(input_V_V_dout[185:170]),
    .out_ready(output_V_V_full_n),.out_valid(valid),.result(pair_result));
endmodule
