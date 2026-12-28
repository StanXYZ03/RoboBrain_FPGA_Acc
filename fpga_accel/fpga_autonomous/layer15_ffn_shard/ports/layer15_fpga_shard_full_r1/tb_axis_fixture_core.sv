`timescale 1ns/1ps

// Test-only boundary fixture. The separately compiled shard performs the arithmetic.
// This fixture checks every decoded stream word at the actual core port widths.
module full_ffn_shard #(
    parameter integer LANES=64
) (
    input wire clk,rst,load_valid,
    output wire load_ready,
    input wire [LANES*272-1:0] load_words,
    output reg weights_ready,
    input wire start_valid,
    output wire start_ready,
    input wire [31:0] start_tag,
    input wire in_valid,
    output wire in_ready,
    input wire [31:0] in_tag,
    input wire [6:0] in_group,
    input wire [255:0] in_activation,
    input wire [31:0] in_scale,
    output wire out_valid,
    input wire out_ready,
    output reg [31:0] out_tag,
    output reg [5:0] out_tile,
    output wire [LANES*32-1:0] out_data,
    output wire out_last,out_error
);
    localparam [1:0] IDLE=0, RECEIVE=1, RETURNS=2, ERROR=3;
    reg [1:0] state;
    reg [9:0] record_index;
    reg [6:0] group_index;
    reg row;
    reg reject_sample;
    reg [LANES*272-1:0] expected_weights[0:959];
    reg [287:0] expected_activations[0:159];
    reg [LANES*32-1:0] expected_returns[0:79];
    wire [287:0] group_sample=expected_activations[80*row+group_index];
    wire is_fault=reject_sample && group_index==0;
    assign load_ready=!rst&&!weights_ready;
    assign start_ready=weights_ready&&state==IDLE&&!rst;
    assign in_ready=state==RECEIVE&&!rst;
    assign out_valid=(state==RETURNS||state==ERROR)&&!rst;
    assign out_error=state==ERROR;
    assign out_last=state==ERROR||out_tile==39;
    assign out_data=state==ERROR?{LANES*32{1'b0}}:expected_returns[40*row+out_tile];

    initial begin
        if(LANES!=64) $fatal(1,"incorrect ABI fixture width");
        $readmemh("weights.hex",expected_weights);
        $readmemh("input_g32.hex",expected_activations);
        $readmemh("down_gold.hex",expected_returns);
    end

    always @(posedge clk) begin
        if(rst)begin
            record_index<=0;
            weights_ready<=0;
            state<=IDLE;
        end else begin
            if(load_valid&&load_ready)begin
                if(load_words!==expected_weights[record_index])$fatal(1,"wire weight record differs %0d",record_index);
                if(record_index==959)weights_ready<=1;
                else record_index<=record_index+1'b1;
            end
            case(state)
                IDLE: if(start_valid&&start_ready)begin
                    out_tag<=start_tag;
                    row<=start_tag==0;
                    reject_sample<=start_tag==32'hcabe0005;
                    group_index<=0;
                    out_tile<=0;
                    state<=RECEIVE;
                end
                RECEIVE: if(in_valid && in_ready)begin
                    if(in_tag!==out_tag || in_group!==group_index || in_activation!==group_sample[255:0] ||
                       in_scale!==(is_fault?32'hbf800000:group_sample[287:256]))
                        $fatal(1,"wire activation differs index %0d",group_index);
                    if(group_index==79)state<=reject_sample?ERROR:RETURNS;
                    else group_index<=group_index+1'b1;
                end
                RETURNS: if(out_ready)begin
                    if(out_last)state<=IDLE;
                    else out_tile<=out_tile+1'b1;
                end
                ERROR: if(out_ready)state<=IDLE;
            endcase
        end
    end
endmodule
