`timescale 1ns/1ps

module shard_swiglu_quantized_group (
    input  wire clk,
    input  wire rst,
    input  wire in_valid,
    output wire in_ready,
    input  wire [1023:0] in_gate,
    input  wire [1023:0] in_up,
    input  wire [31:0] in_tag,
    output reg out_valid,
    input  wire out_ready,
    output reg out_error,
    output reg [255:0] out_activation,
    output reg [31:0] out_scale,
    output reg [31:0] out_tag
);
    localparam [2:0] IDLE=0, SEND_SILU=1, WAIT_SILU=2, SEND_QUANT=3, WAIT_QUANT=4, RESPOND=5;
    reg [2:0] state;
    reg [4:0] element;
    reg [1023:0] gate_values, up_values, hidden_values;
    wire silu_in_ready, silu_valid, silu_error;
    wire [31:0] silu_value,silu_tag;
    wire quant_in_ready,quant_valid,quant_error;
    wire [255:0] quant_codes;
    wire [31:0] quant_scale,quant_tag;

    assign in_ready=!rst && state==IDLE;
    shard_swiglu silu(
        .clk(clk),.rst(rst),.in_valid(state==SEND_SILU),.in_ready(silu_in_ready),
        .in_gate(gate_values[element*32+:32]),.in_up(up_values[element*32+:32]),.in_tag(out_tag),
        .out_valid(silu_valid),.out_ready(state==WAIT_SILU),.out_error(silu_error),.out_value(silu_value),.out_tag(silu_tag)
    );
    shard_quantize_g32 quant(
        .clk(clk),.rst(rst),.in_valid(state==SEND_QUANT),.in_ready(quant_in_ready),.in_values(hidden_values),.in_tag(out_tag),
        .out_valid(quant_valid),.out_ready(state==WAIT_QUANT),.out_q8(quant_codes),.out_scale(quant_scale),
        .out_tag(quant_tag),.out_error(quant_error)
    );

    always @(posedge clk) begin
        if(rst) begin state<=IDLE;out_valid<=0;out_error<=0;end
        else begin
            case(state)
                IDLE: if(in_valid&&in_ready) begin
                    gate_values<=in_gate;
                    up_values<=in_up;
                    out_tag<=in_tag;
                    out_error<=0;
                    element<=0;
                    state<=SEND_SILU;
                end
                SEND_SILU: if(silu_in_ready) state<=WAIT_SILU;
                WAIT_SILU: if(silu_valid) begin
                    if(silu_error || silu_tag!=out_tag) begin
                        out_valid<=1;out_error<=1;out_activation<=0;out_scale<=0;state<=RESPOND;
                    end else begin
                        hidden_values[element*32+:32]<=silu_value;
                        if(element==31) state<=SEND_QUANT;
                        else begin element<=element+1'b1;state<=SEND_SILU;end
                    end
                end
                SEND_QUANT: if(quant_in_ready) state<=WAIT_QUANT;
                WAIT_QUANT: if(quant_valid) begin
                    out_valid<=1;
                    if(quant_error || quant_tag!=out_tag) begin out_error<=1;out_activation<=0;out_scale<=0;end
                    else begin out_activation<=quant_codes;out_scale<=quant_scale;end
                    state<=RESPOND;
                end
                RESPOND: if(out_ready) begin out_valid<=0;state<=IDLE;end
                default: state<=IDLE;
            endcase
        end
    end
endmodule
