`timescale 1ns/1ps

// Direct frames are unchanged. A warm batch starts with 0x42464252, row count,
// and then the ordinary fixed-length ROW frames with a single outer TLAST.
// Replies are concatenated. A short or failed inner response ends the outer
// response early and drops the rest of the outer request through its TLAST.
module shard_dma_batch_axis (
    input wire clk,
    input wire rst,
    input wire weights_ready,
    input wire s_valid,
    output reg s_ready,
    input wire [31:0] s_data,
    input wire s_last,
    output reg m_valid,
    input wire m_ready,
    output reg [31:0] m_data,
    output reg m_last,
    output reg request_valid,
    input wire request_ready,
    output wire [31:0] request_data,
    output reg request_last,
    input wire reply_valid,
    output reg reply_ready,
    input wire [31:0] reply_data,
    input wire reply_last
);
    localparam [31:0] BATCH_MAGIC=32'h42464252, BATCH_ERROR=32'h45524252;
    localparam [2:0] IDLE=0, DIRECT_INPUT=1, DIRECT_OUTPUT=2, COUNT=3,
                     ROW_INPUT=4, ROW_OUTPUT=5, DRAIN=6, REJECT=7;
    localparam [9:0] REQUEST_LAST=723;
    localparam [11:0] REPLY_STATUS=2564, REPLY_LAST=2565;
    reg [2:0] state;
    reg [6:0] remaining;
    reg [9:0] input_word;
    reg [11:0] output_word;
    reg outer_last_seen, malformed_request, inner_error, send_reject;

    wire in_fire=s_valid && s_ready;
    wire out_fire=m_valid && m_ready;
    wire end_of_row=input_word==REQUEST_LAST || s_last;
    wire expected_outer_last=remaining==1 && input_word==REQUEST_LAST;
    wire failed=inner_error || malformed_request || output_word!=REPLY_LAST;
    assign request_data=s_data;

    always @* begin
        s_ready=0;
        m_valid=0;
        m_data=reply_data;
        m_last=0;
        request_valid=0;
        request_last=s_last;
        reply_ready=0;
        if(!rst) begin
            case(state)
                IDLE: if(s_data==BATCH_MAGIC) s_ready=1;
                      else begin request_valid=s_valid; s_ready=request_ready; end
                DIRECT_INPUT: begin request_valid=s_valid; s_ready=request_ready; end
                DIRECT_OUTPUT: begin m_valid=reply_valid; m_last=reply_last; reply_ready=m_ready; end
                COUNT,DRAIN: s_ready=1;
                ROW_INPUT: begin request_valid=s_valid; s_ready=request_ready; request_last=end_of_row; end
                ROW_OUTPUT: begin
                    m_valid=reply_valid;
                    m_last=reply_last && (remaining==1 || failed);
                    reply_ready=m_ready;
                    if(malformed_request && output_word==REPLY_STATUS) m_data=32'd1;
                end
                REJECT: begin m_valid=1; m_data=BATCH_ERROR; m_last=1; end
            endcase
        end
    end

    always @(posedge clk) begin
        if (rst) begin
            state<=IDLE;
            remaining<=0;
            input_word<=0;
            output_word<=0;
            outer_last_seen<=0;
            malformed_request<=0;
            inner_error<=0;
            send_reject<=0;
        end else begin
            case(state)
                IDLE: if(in_fire) begin
                    if(s_data==BATCH_MAGIC) state<=s_last?REJECT:COUNT;
                    else state<=s_last?DIRECT_OUTPUT:DIRECT_INPUT;
                end
                DIRECT_INPUT: if(in_fire && s_last) state<=DIRECT_OUTPUT;
                DIRECT_OUTPUT: if(out_fire && m_last) state<=IDLE;
                COUNT: if(in_fire) begin
                    if(s_last) state<=REJECT;
                    else if(!weights_ready || s_data==0 || s_data>96) begin send_reject<=1; state<=DRAIN; end
                    else begin remaining<=s_data[6:0]; input_word<=0; state<=ROW_INPUT; end
                end
                ROW_INPUT: if(in_fire) begin
                    if(end_of_row) begin
                        outer_last_seen<=s_last;
                        malformed_request<=s_last!=expected_outer_last;
                        inner_error<=0;
                        output_word<=0;
                        state<=ROW_OUTPUT;
                    end else input_word<=input_word+1'b1;
                end
                ROW_OUTPUT: if(out_fire) begin
                    if(reply_last) begin
                        if(remaining==1 || failed) begin
                            send_reject<=0;
                            state<=outer_last_seen?IDLE:DRAIN;
                        end else begin
                            remaining<=remaining-1'b1;
                            input_word<=0;
                            state<=ROW_INPUT;
                        end
                    end else begin
                        if(output_word==REPLY_STATUS && reply_data!=0) inner_error<=1;
                        output_word<=output_word+1'b1;
                    end
                end
                DRAIN: if(in_fire && s_last) state<=send_reject?REJECT:IDLE;
                REJECT: if(out_fire) state<=IDLE;
                default: state<=IDLE;
            endcase
        end
    end
endmodule
