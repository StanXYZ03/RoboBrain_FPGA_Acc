`timescale 1ns/1ps
// Comparison boundary for an operation which drains before switching modes.
// Both arms carry the same operands, output record and one-entry interface cut.
module scale_pair_compare_r1 #(parameter integer SHARE=1)(
  input wire clk,input wire rst,input wire fp32_mode,
  input wire in_valid,output wire in_ready,
  input wire[31:0]a,input wire[31:0]w,input wire[41:0]dot,input wire[63:0]previous,
  input wire signed[7:0]radix,input wire[15:0]in_tag,
  input wire out_ready,output reg out_valid=0,
  output reg[97:0]result
);
  wire space=!out_valid||out_ready;
  wire available;
  wire[97:0]response;
  always @(posedge clk)begin
    if(rst)out_valid<=0;
    else if(space)begin
      out_valid<=available;
      if(available)result<=response;
    end
  end

  generate if(SHARE!=0)begin:DUAL
    wire[1:0]input_credit,valid,good,mode;
    wire[39:0]values[0:1];
    wire[15:0]tags[0:1];
    genvar c;
    for(c=0;c<2;c=c+1)begin:LANE
      dual_mode_scaled_mac_r1 scale(
       .clk(clk),.rst(rst),.in_valid(in_valid),.in_ready(input_credit[c]),.in_fp32(fp32_mode),
       .in_a(a),.in_w(w[c*16+:16]),.in_dot(dot[c*21+:21]),.in_radix(radix),
       .in_previous(previous[c*32+:32]),.in_tag(in_tag),.out_valid(valid[c]),.out_ready(space),
       .out_fp32(mode[c]),.out_ok(good[c]),.out_data(values[c]),.out_tag(tags[c]));
    end
    assign in_ready=input_credit[0];
    assign available=valid[0];
    assign response={tags[0],good,values[1],values[0]};
`ifndef SYNTHESIS
    always @(posedge clk)if(!rst)begin
      if(input_credit[0]!==input_credit[1]||valid[0]!==valid[1])$fatal(1,"shared lane handshake diverged");
      if(valid[0]&&(tags[0]!==tags[1]||mode!=={fp32_mode,fp32_mode}))
        $fatal(1,"shared mode changed before paired drain");
    end
`endif
  end else begin:SEPARATE
    wire[1:0]fixed_take,fixed_write;
    wire[63:0]fixed_data[0:1];
    genvar c;
    for(c=0;c<2;c=c+1)begin:W40
      wire[159:0]request={27'd0,in_tag,40'd0,radix,dot[c*21+:21],w[c*16+:16],a};
      scale_delta_dsp3_r1 scale(.ap_clk(clk),.ap_rst(rst),.input_r_dout(request),
       .input_r_empty_n(in_valid&&!fp32_mode),.input_r_read(fixed_take[c]),.output_r_din(fixed_data[c]),
       .output_r_full_n(space),.output_r_write(fixed_write[c]));
    end
    wire f_take,f_write;
    wire[127:0]f_data;
    wire[255:0]f_request={70'd0,in_tag,previous,dot,w,a};
    fp_pair_unit arith(.ap_clk(clk),.ap_rst(rst),.input_V_V_dout(f_request),
     .input_V_V_empty_n(in_valid&&fp32_mode),.input_V_V_read(f_take),.output_V_V_din(f_data),
     .output_V_V_full_n(space),.output_V_V_write(f_write));
    assign in_ready=fp32_mode?f_take:fixed_take[0];
    assign available=fp32_mode?f_write:fixed_write[0];
    assign response=fp32_mode?{f_data[81:64],8'd0,f_data[63:32],8'd0,f_data[31:0]}:
      {fixed_data[0][56:41],fixed_data[1][40],fixed_data[0][40],fixed_data[1][39:0],fixed_data[0][39:0]};
`ifndef SYNTHESIS
    always @(posedge clk)if(!rst)begin
      if(fixed_take[0]!==fixed_take[1]||fixed_write[0]!==fixed_write[1])$fatal(1,"original lane handshake diverged");
      if((fp32_mode&&fixed_write[0])||(!fp32_mode&&f_write))$fatal(1,"original mode changed before drain");
    end
`endif
  end endgenerate
endmodule
