`timescale 1ns/1ps

// Little-endian 32-bit AXI4-Stream. Header = magic, operation, tag, number of payload words.
// Output header = magic, tag, operation, advertised data words. Trailer = status, service cycles.
// A consumer publishes the row only after a success trailer and the exact advertised payload length.
module shard_axis_adapter #(
    parameter integer LANES=64,
    parameter integer DOWN_TILES=2560/LANES,
    parameter integer DEPTH=2*(256/LANES)*80+DOWN_TILES*8,
    parameter integer LOAD_WORDS=(LANES*272)/32,
    parameter integer INPUT_WORDS=720,
    parameter integer WEIGHT_WORDS=LOAD_WORDS*DEPTH
) (
    input wire clk,
    input wire rst,
    input wire s_valid,
    output wire s_ready,
    input wire [31:0] s_data,
    input wire s_last,
    output wire m_valid,
    input wire m_ready,
    output reg [31:0] m_data,
    output wire m_last,
    output wire weights_ready
);
    localparam [31:0] REQ_MAGIC=32'h53464252, RES_MAGIC=32'h52464252;
    localparam [31:0] LOAD=1, ROW=2;
    localparam [31:0] OK=0, BAD_FRAME=1, BAD_STATE=2, CORE_ERROR=3;
    localparam [3:0] HEADER=0, PAYLOAD=1, WEIGHT_COMMIT=2, WEIGHT_READY=3, DRAIN=4,
                     START_CORE=5, PUSH_GROUP=6, GET_TILE=7, RESPONSE_HEADER=8, RESPONSE_DATA=9, TRAILER=10;
    localparam integer TILE_BITS=$clog2(DOWN_TILES);

    reg [3:0] state;
    reg [1:0] header_word;
    reg [31:0] op,tag,status_code;
    reg [31:0] payload_received,elapsed_cycles;
    reg [$clog2(LOAD_WORDS)-1:0] word_in_bank;
    reg [LANES*272-1:0] weight_record;
    reg [287:0] input_record;
    reg [3:0] word_in_group;
    reg [6:0] group_index;
    (* ram_style = "block" *) reg [287:0] groups [0:79];
    reg [287:0] group_data;
    reg weight_bank_poisoned;

    reg [LANES*32-1:0] response_tile;
    reg [$clog2(LANES)-1:0] response_word;
    reg response_tile_last, response_started;
    reg [TILE_BITS-1:0] expected_tile;
    reg trailer_word;
    wire [31:0] advertised_words=op==ROW?32'd2560:32'd0;
    wire [31:0] expected_payload=op==LOAD ? WEIGHT_WORDS : INPUT_WORDS;
    wire payload_last=payload_received==expected_payload-1;
    wire rx=s_valid && s_ready;
    wire tx=m_valid && m_ready;
    wire core_weight_ready, core_start_ready, core_in_ready, core_out_valid,core_out_last,core_out_error;
    wire [31:0] core_out_tag;
    wire [TILE_BITS-1:0] core_out_tile;
    wire [LANES*32-1:0] core_out_data;
    wire row_running=state==PUSH_GROUP || state==GET_TILE || ((state==RESPONSE_HEADER || state==RESPONSE_DATA) && op==ROW);
    wire prefetch_first=state==START_CORE && core_start_ready;
    wire prefetch_next=state==PUSH_GROUP && core_in_ready && group_index!=79;
    wire [6:0] read_group=prefetch_first?7'd0:group_index+1'b1;

    always @(posedge clk) begin
        if(!rst && (prefetch_first || prefetch_next)) group_data<=groups[read_group];
    end

    generate
        for(genvar word=0;word<LOAD_WORDS;word=word+1) begin: cold_weight_word
            always @(posedge clk) if(!rst && state==PAYLOAD && rx && op==LOAD &&
                                      s_last==payload_last && word_in_bank==word)
                weight_record[word*32+:32]<=s_data;
        end
    endgenerate

    assign s_ready=!rst && (state==HEADER || state==PAYLOAD || state==DRAIN);
    assign m_valid=!rst && (state==RESPONSE_HEADER || state==RESPONSE_DATA || state==TRAILER);
    assign m_last=state==TRAILER && trailer_word;

    always @* begin
        m_data=0;
        case(state)
            RESPONSE_HEADER: case(header_word)
                0: m_data=RES_MAGIC;
                1: m_data=tag;
                2: m_data=op;
                3: m_data=advertised_words;
            endcase
            RESPONSE_DATA: m_data=response_tile[response_word*32+:32];
            TRAILER: m_data=trailer_word?elapsed_cycles:status_code;
            default: m_data=0;
        endcase
    end

    full_ffn_shard #(.LANES(LANES)) shard(
        .clk(clk),.rst(rst),.load_valid(state==WEIGHT_COMMIT),.load_ready(core_weight_ready),
        .load_words(weight_record),.weights_ready(weights_ready),
        .start_valid(state==START_CORE),.start_ready(core_start_ready),.start_tag(tag),
        .in_valid(state==PUSH_GROUP),.in_ready(core_in_ready),.in_tag(tag),.in_group(group_index),
        .in_activation(group_data[255:0]),.in_scale(group_data[287:256]),
        .out_valid(core_out_valid),.out_ready(state==GET_TILE),.out_tag(core_out_tag),.out_tile(core_out_tile),
        .out_data(core_out_data),.out_last(core_out_last),.out_error(core_out_error)
    );

    always @(posedge clk) begin
        if(rst) begin
            state<=HEADER;
            header_word<=0;
            tag<=0;
            op<=0;
            status_code<=OK;
            elapsed_cycles<=0;
            weight_bank_poisoned<=0;
        end else begin
            if(row_running) elapsed_cycles<=elapsed_cycles+1'b1;
            case(state)
                HEADER: if(rx) begin
                    if(header_word==0)begin
                        tag<=0;
                        op<=0;
                        status_code<=OK;
                        elapsed_cycles<=0;
                        response_started<=0;
                    end
                    if(s_last)begin status_code<=BAD_FRAME;header_word<=0;state<=RESPONSE_HEADER;end
                    else if(header_word==0 && s_data!=REQ_MAGIC)begin status_code<=BAD_FRAME;state<=DRAIN;end
                    else if(header_word==1 && s_data!=LOAD && s_data!=ROW)begin status_code<=BAD_FRAME;state<=DRAIN;end
                    else if(header_word==3)begin
                        if(s_data!=expected_payload)begin status_code<=BAD_FRAME;state<=DRAIN;end
                        else if(weight_bank_poisoned || (op==LOAD && weights_ready) || (op==ROW && !weights_ready))begin
                            status_code<=BAD_STATE;state<=DRAIN;
                        end else begin
                            payload_received<=0;
                            word_in_bank<=0;
                            word_in_group<=0;
                            group_index<=0;
                            expected_tile<=0;
                            state<=PAYLOAD;
                        end
                    end else begin
                        if(header_word==1)op<=s_data;
                        if(header_word==2)tag<=s_data;
                        header_word<=header_word+1'b1;
                    end
                end
                PAYLOAD: if(rx)begin
                    if(s_last!=payload_last)begin
                        status_code<=BAD_FRAME;
                        if(op==LOAD)weight_bank_poisoned<=1;
                        header_word<=0;
                        state<=s_last?RESPONSE_HEADER:DRAIN;
                    end else begin
                        payload_received<=payload_received+1'b1;
                        if(op==LOAD)begin
                            if(word_in_bank==LOAD_WORDS-1)begin word_in_bank<=0;state<=WEIGHT_COMMIT;end
                            else word_in_bank<=word_in_bank+1'b1;
                        end else begin
                            if(word_in_group==0) input_record[287:256]<=s_data;
                            else if(word_in_group==8)begin
                                groups[group_index]<={input_record[287:256],s_data,input_record[223:0]};
                                word_in_group<=0;
                                if(payload_last)begin group_index<=0;state<=START_CORE;end
                                else group_index<=group_index+1'b1;
                            end else input_record[(word_in_group-1'b1)*32+:32]<=s_data;
                            if(word_in_group!=8) word_in_group<=word_in_group+1'b1;
                        end
                    end
                end
                WEIGHT_COMMIT: if(core_weight_ready) state<=payload_received==WEIGHT_WORDS?WEIGHT_READY:PAYLOAD;
                WEIGHT_READY: if(weights_ready) begin header_word<=0;state<=RESPONSE_HEADER;end
                DRAIN: if(rx && s_last)begin header_word<=0;state<=RESPONSE_HEADER;end
                START_CORE: if(core_start_ready)begin elapsed_cycles<=0;state<=PUSH_GROUP;end
                PUSH_GROUP: if(core_in_ready)begin
                    if(group_index==79)state<=GET_TILE;
                    else group_index<=group_index+1'b1;
                end
                GET_TILE: if(core_out_valid)begin
                    if(core_out_error || core_out_tag!=tag || core_out_tile!=expected_tile)begin
                        status_code<=CORE_ERROR;
                        if(core_out_tag!=tag || core_out_tile!=expected_tile || !core_out_last) weight_bank_poisoned<=1;
                        trailer_word<=0;
                        if(response_started)state<=TRAILER;
                        else begin header_word<=0;state<=RESPONSE_HEADER;end
                    end else begin
                        response_tile<=core_out_data;
                        response_tile_last<=core_out_last;
                        response_word<=0;
                        expected_tile<=expected_tile+1'b1;
                        if(response_started)state<=RESPONSE_DATA;
                        else begin header_word<=0;state<=RESPONSE_HEADER;end
                    end
                end
                RESPONSE_HEADER: if(tx)begin
                    if(header_word==3)begin
                        response_started<=1;
                        if(op==ROW && status_code==OK)state<=RESPONSE_DATA;
                        else begin trailer_word<=0;state<=TRAILER;end
                    end else header_word<=header_word+1'b1;
                end
                RESPONSE_DATA: if(tx)begin
                    if(response_word==LANES-1)begin
                        if(response_tile_last)begin trailer_word<=0;state<=TRAILER;end
                        else state<=GET_TILE;
                    end else response_word<=response_word+1'b1;
                end
                TRAILER: if(tx)begin
                    if(trailer_word)begin header_word<=0;state<=HEADER;end
                    else trailer_word<=1;
                end
                default:begin state<=HEADER;header_word<=0;end
            endcase
        end
    end

`ifndef SYNTHESIS
    initial if((LANES*272)%32 || LANES<4) $fatal(1,"stream serializer requires full 32-bit weight words");
`endif
endmodule
