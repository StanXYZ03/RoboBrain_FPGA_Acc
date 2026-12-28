`timescale 1ns/1ps
// One W40 result per cycle or two FP32 results from two consecutive inputs.
// Mode changes require all accepted requests to retire before the switch.
module paired_mode_scaled_mac_r3 #(parameter FP32_DELTA_ONLY=0)(
  input wire clk, input wire rst, input wire fp32_mode,
  input wire in_valid, output wire in_ready,
  input wire [31:0] a, input wire [31:0] w,
  input wire [41:0] dot, input wire [63:0] previous,
  input wire signed [7:0] radix, input wire [15:0] in_tag,
  input wire out_ready, output wire out_valid, output wire [97:0] result
);
  reg send_second=0, receive_second=0;
  reg [31:0] saved_a, saved_previous;
  reg [15:0] saved_w, saved_tag;
  reg [20:0] saved_dot;
  reg [31:0] first_value;
  reg first_good;
  wire credit, valid, good;
  wire [39:0] value;
  wire [15:0] tag;
  wire ready_for_scalar=!fp32_mode||receive_second ? out_ready : 1'b1;
  assign in_ready=credit&&!send_second;
  assign out_valid=valid&&(!fp32_mode||receive_second);
  assign result=fp32_mode ? {tag,good,first_good,8'd0,value[31:0],8'd0,first_value} :
                            {tag,1'b0,good,40'd0,value};

  dual_mode_scaled_mac_r1 #(.FP32_DELTA_ONLY(FP32_DELTA_ONLY)) scale(
    .clk(clk), .rst(rst), .in_valid(send_second||in_valid), .in_ready(credit),
    .in_fp32(fp32_mode), .in_a(send_second?saved_a:a), .in_w(send_second?saved_w:w[15:0]),
    .in_dot(send_second?saved_dot:dot[20:0]), .in_radix(radix),
    .in_previous(send_second?saved_previous:previous[31:0]),
    .in_tag(send_second?saved_tag:in_tag), .out_valid(valid), .out_ready(ready_for_scalar),
    .out_fp32(), .out_ok(good), .out_data(value), .out_tag(tag)
  );

  always @(posedge clk) begin
    if(rst) begin
      send_second<=0;
      receive_second<=0;
    end else begin
      if(credit) begin
        if(send_second) send_second<=0;
        else if(in_valid&&fp32_mode) begin
          send_second<=1;
          saved_a<=a;
          saved_w<=w[31:16];
          saved_dot<=dot[41:21];
          saved_previous<=previous[63:32];
          saved_tag<=in_tag;
        end
      end
      if(valid&&ready_for_scalar&&fp32_mode) begin
        receive_second<=!receive_second;
        if(!receive_second) begin
          first_value<=value[31:0];
          first_good<=good;
        end
      end
    end
  end

`ifndef SYNTHESIS
  reg [15:0] first_tag;
  always @(posedge clk) if(!rst) begin
    if((send_second||receive_second)&&!fp32_mode) $fatal(1,"mode changed with half a pair in flight");
    if(valid&&ready_for_scalar&&fp32_mode) begin
      if(!receive_second) first_tag<=tag;
      else if(first_tag!==tag) $fatal(1,"serialized FP32 pair tag mismatch");
    end
  end
`endif
endmodule
