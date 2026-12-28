`timescale 1ns/1ps

// Cold AXI loader. A pair of adjacent lanes occupies exactly 17 32-bit words.
// The SRAM sees its existing eight 34-bit writes without a full-width tile bus.
module q8_weight_pair_loader #(
    parameter integer LANES=64, DEPTH=960,
    parameter integer ADDRESS_BITS=$clog2(DEPTH),
    parameter integer PAIR_BITS=$clog2(LANES/2) > 0 ? $clog2(LANES/2) : 1
) (
    input wire clk,
    input wire rst,
    input wire word_valid,
    output wire word_ready,
    input wire [31:0] word_data,
    output wire write_valid,
    output reg [PAIR_BITS-1:0] write_pair,
    output reg [ADDRESS_BITS-1:0] tile_address,
    output reg [2:0] write_beat,
    output wire [33:0] even_lane, odd_lane,
    output wire weights_ready
);
    localparam [1:0] RECEIVE=0, WRITE_PAIR=1, READY=2;
    reg [1:0] state;
    reg [4:0] word_index;
    reg [543:0] pair_data;

    function automatic [33:0] bank_word(input [271:0] lane, input [2:0] beat);
        bank_word={lane[2*beat+:2], lane[16+8*(24+beat)+:8], lane[16+8*(16+beat)+:8],
                   lane[16+8*(8+beat)+:8], lane[16+8*beat+:8]};
    endfunction

    assign word_ready=!rst && state==RECEIVE;
    assign write_valid=!rst && state==WRITE_PAIR;
    assign weights_ready=!rst && state==READY;
    assign even_lane=bank_word(pair_data[271:0],write_beat);
    assign odd_lane=bank_word(pair_data[543:272],write_beat);

    generate for (genvar word=0;word<17;word=word+1) begin: serial_word
        always @(posedge clk) if (word_ready && word_valid && word_index==word)
            pair_data[word*32+:32]<=word_data;
    end endgenerate

    always @(posedge clk) begin
        if (rst) begin
            state<=RECEIVE;
            word_index<=0;
            write_beat<=0;
            write_pair<=0;
            tile_address<=0;
        end else case (state)
            RECEIVE: if (word_valid) begin
                if (word_index==16) begin
                    word_index<=0;
                    write_beat<=0;
                    state<=WRITE_PAIR;
                end else word_index<=word_index+1'b1;
            end
            WRITE_PAIR: begin
                if (write_beat==7) begin
                    if (write_pair==LANES/2-1) begin
                        write_pair<=0;
                        if (tile_address==DEPTH-1) state<=READY;
                        else begin tile_address<=tile_address+1'b1; state<=RECEIVE; end
                    end else begin write_pair<=write_pair+1'b1; state<=RECEIVE; end
                end else write_beat<=write_beat+1'b1;
            end
            READY: begin end
            default: state<=READY;
        endcase
    end
endmodule
