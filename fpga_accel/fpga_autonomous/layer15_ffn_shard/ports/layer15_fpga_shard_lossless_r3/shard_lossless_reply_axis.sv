`timescale 1ns/1ps

// Capture a new raw tile while the packer sends its private copy of the last
// tile. Both the successful trailer and an abort follow all dispatched tiles.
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
    localparam [2:0] HEADER=0, COLLECT=1, FINISH_ROW=2, TRAILER=3,
                     DRAIN=4, FINISH_ERROR=5, ABORT=6;
    reg [2:0] state;
    reg [1:0] header_index;
    reg [31:0] owner, operation;
    reg [5:0] word_index, tile_index, pending_index;
    reg [2047:0] tile;
    reg tile_pending, trailer_index;

    wire packed_ready, packed_valid;
    wire [31:0] packed_word;
    wire incoming=s_valid && s_ready;
    wire tile_dispatched=tile_pending && packed_ready;
    wire packer_empty=packed_ready && !tile_pending;
    wire send_packed=state==COLLECT || state==FINISH_ROW || state==FINISH_ERROR;

    fp32_tile_pack pack (
        .clk(clk), .rst(rst), .in_valid(tile_pending), .in_ready(packed_ready),
        .in_values(tile), .in_tag(owner), .in_tile({2'b0,pending_index}), .in_last(pending_index==39),
        .out_valid(packed_valid), .out_ready(send_packed && m_ready),
        .out_data(packed_word), .out_tag(), .out_last()
    );

    generate for (genvar word=0; word<64; word=word+1) begin: tile_word
        always @(posedge clk) if (state==COLLECT && incoming && !s_last && word_index==word)
            tile[word*32+:32]<=s_data;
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
            COLLECT, FINISH_ROW, FINISH_ERROR: begin
                s_ready=state==COLLECT && (!tile_pending || packed_ready);
                m_valid=packed_valid;
                m_data=packed_word;
            end
            DRAIN: s_ready=1;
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
            tile_pending<=0;
            trailer_index<=0;
        end else begin
            if (tile_dispatched) tile_pending<=0;
            case(state)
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
                    if (s_last) state<=FINISH_ERROR;
                    else if (word_index==63) begin
                        word_index<=0;
                        pending_index<=tile_index;
                        tile_pending<=1;
                        if (tile_index==39) state<=FINISH_ROW;
                        else tile_index<=tile_index+1'b1;
                    end else word_index<=word_index+1'b1;
                end
                FINISH_ROW: if (packer_empty) state<=TRAILER;
                TRAILER: if (incoming) begin
                    if (s_last || trailer_index) begin header_index<=0; state<=HEADER; end
                    else trailer_index<=1;
                end
                DRAIN: if (incoming && s_last) state<=ABORT;
                FINISH_ERROR: if (packer_empty) state<=ABORT;
                ABORT: if (m_ready) begin header_index<=0; state<=HEADER; end
                default: state<=HEADER;
            endcase
        end
    end
endmodule
