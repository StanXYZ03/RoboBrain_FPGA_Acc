`timescale 1ns/1ps

// Packet egress for the existing raw shard DMA. Only ROW bodies are packed.
// The raw fetch engine, status trailer, and response tags retain their ABI.
module shard_lossless_reply_axis (
    input wire clk,
    input wire rst,
    input wire s_valid,
    output reg s_ready,
    input wire [31:0] s_data,
    input wire s_last,
    output reg m_valid,
    input wire m_ready,
    output reg [31:0] m_data,
    output reg m_last
);
    localparam [31:0] RESPONSE_MAGIC=32'h52464252, ROW=2, PACK_ABORT=32'h45524252;
    localparam [2:0] HEADER=0, COLLECT=1, SEND_TILE=2, WAIT_TILE=3, TRAILER=4, DRAIN=5, ABORT=6;
    reg [2:0] state;
    reg [1:0] header_index;
    reg [31:0] owner, operation;
    reg [5:0] word_index, tile_index;
    reg [2047:0] tile;
    reg trailer_index;

    wire packed_ready, packed_valid;
    wire [31:0] packed_word;
    wire incoming=s_valid && s_ready;
    fp32_tile_pack pack (
        .clk(clk), .rst(rst), .in_valid(state==SEND_TILE), .in_ready(packed_ready),
        .in_values(tile), .in_tag(owner), .in_tile({2'b0,tile_index}), .in_last(tile_index==39),
        .out_valid(packed_valid), .out_ready(state==WAIT_TILE && m_ready),
        .out_data(packed_word), .out_tag(), .out_last()
    );

    generate for (genvar word=0; word<64; word=word+1) begin: tile_word
        always @(posedge clk) if (!rst && state==COLLECT && incoming && !s_last && word_index==word)
            tile[word*32+:32] <= s_data;
    end endgenerate

    always @* begin
        s_ready=0;
        m_valid=0;
        m_data=s_data;
        m_last=0;
        if (!rst) case(state)
            HEADER, TRAILER: begin
                s_ready=m_ready;
                m_valid=s_valid;
                m_last=s_last;
            end
            COLLECT, DRAIN: s_ready=1;
            WAIT_TILE: begin m_valid=packed_valid; m_data=packed_word; end
            ABORT: begin m_valid=1; m_last=1; m_data=PACK_ABORT; end
            default: begin end
        endcase
    end

    always @(posedge clk) begin
        if (rst) begin
            state<=HEADER;
            header_index<=0;
            word_index<=0;
            tile_index<=0;
            trailer_index<=0;
        end else case(state)
            HEADER: if (incoming) begin
                if (s_last) header_index<=0;
                else if (header_index==0 && s_data!=RESPONSE_MAGIC) state<=DRAIN;
                else if (header_index==1) begin owner<=s_data; header_index<=2; end
                else if (header_index==2) begin operation<=s_data; header_index<=3; end
                else if (header_index==3) begin
                    header_index<=0;
                    trailer_index<=0;
                    if (operation==ROW && s_data==2560) begin
                        word_index<=0;
                        tile_index<=0;
                        state<=COLLECT;
                    end else if (s_data==0) state<=TRAILER;
                    else state<=DRAIN;
                end else header_index<=1;
            end
            COLLECT: if (incoming) begin
                if (s_last) state<=ABORT;
                else if (word_index==63) begin word_index<=0; state<=SEND_TILE; end
                else word_index<=word_index+1'b1;
            end
            SEND_TILE: if (packed_ready) state<=WAIT_TILE;
            WAIT_TILE: if (packed_ready) begin
                if (tile_index==39) state<=TRAILER;
                else begin tile_index<=tile_index+1'b1; state<=COLLECT; end
            end
            TRAILER: if (incoming) begin
                if (s_last || trailer_index) begin header_index<=0; state<=HEADER; end
                else trailer_index<=1;
            end
            DRAIN: if (incoming && s_last) state<=ABORT;
            ABORT: if (m_ready) begin header_index<=0; state<=HEADER; end
            default: state<=HEADER;
        endcase
    end
endmodule
