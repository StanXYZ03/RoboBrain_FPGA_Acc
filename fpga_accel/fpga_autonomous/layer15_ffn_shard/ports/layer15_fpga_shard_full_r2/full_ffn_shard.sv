`timescale 1ns/1ps

module full_ffn_shard #(
    parameter integer LANES=64,
    parameter integer HIDDEN=256,
    parameter integer OUTPUTS=2560,
    parameter integer INPUT_GROUPS=80,
    parameter integer HIDDEN_GROUPS=HIDDEN/32,
    parameter integer HIDDEN_TILES=HIDDEN/LANES,
    parameter integer DOWN_TILES=OUTPUTS/LANES,
    parameter integer DEPTH=2*HIDDEN_TILES*INPUT_GROUPS+DOWN_TILES*HIDDEN_GROUPS,
    parameter integer ADDRESS_BITS=$clog2(DEPTH),
    parameter integer TILE_BITS=$clog2(DOWN_TILES)
) (
    input wire clk,
    input wire rst,
    input wire load_valid,
    output wire load_ready,
    input wire [LANES*272-1:0] load_words,
    output wire weights_ready,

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
    output wire [31:0] out_tag,
    output wire [TILE_BITS-1:0] out_tile,
    output wire [LANES*32-1:0] out_data,
    output wire out_last,
    output wire out_error
);
    localparam [3:0] IDLE=0, RECEIVE=1, PROJ_START=2, PROJ_FEED=3, PROJ_WAIT=4,
                     ACT_START=5, ACT_WAIT=6, EMIT=7, FAILED=8;
    localparam [1:0] GATE=0, UP=1, DOWN=2;
    localparam integer PROJECTION_BITS=32*LANES;
    localparam integer GATE_REGION=HIDDEN_TILES*INPUT_GROUPS;
    localparam integer DOWN_BASE=2*GATE_REGION;

    reg [3:0] state;
    reg [1:0] phase;
    reg [TILE_BITS-1:0] tile;
    reg [31:0] token_tag;
    reg [6:0] input_index, feed_index;
    reg [ADDRESS_BITS-1:0] tile_base;
    (* ram_style = "block" *) reg [287:0] input_groups [0:INPUT_GROUPS-1];
    reg [287:0] prefetched_group;
    reg [HIDDEN*32-1:0] gate_values, up_values;
    reg [287:0] activated [0:HIDDEN_GROUPS-1];
    reg [PROJECTION_BITS-1:0] pending_output;

    wire [6:0] projection_groups=phase==DOWN ? HIDDEN_GROUPS : INPUT_GROUPS;
    wire [287:0] projection_input=phase==DOWN ? activated[feed_index] : prefetched_group;
    wire [31:0] projection_tag=token_tag ^ {phase,tile,{(30-TILE_BITS){1'b0}}};
    wire projection_start_ready, projection_group_ready, projection_result_valid, projection_result_error;
    wire [31:0] projection_result_tag;
    wire [PROJECTION_BITS-1:0] projection_result;
    wire prefetch_first=state==PROJ_START && projection_start_ready;
    wire prefetch_next=state==PROJ_FEED && projection_group_ready && feed_index!=INPUT_GROUPS-1;
    wire [6:0] read_group=prefetch_first?7'd0:feed_index+1'b1;
    wire save_hidden_tile=state==PROJ_WAIT && projection_result_valid && !projection_result_error &&
        projection_result_tag==projection_tag;

    always @(posedge clk) begin
        if(!rst && phase!=DOWN && (prefetch_first || prefetch_next)) prefetched_group<=input_groups[read_group];
    end

    wire [HIDDEN_GROUPS-1:0] activation_in_ready, activation_valid, activation_error;
    wire [255:0] activation_codes [0:HIDDEN_GROUPS-1];
    wire [31:0] activation_scale [0:HIDDEN_GROUPS-1];
    wire [31:0] activation_tag [0:HIDDEN_GROUPS-1];
    wire [HIDDEN_GROUPS-1:0] activation_bad;
    reg [HIDDEN_GROUPS-1:0] activation_seen;
    reg activation_failed;

    assign start_ready=!rst && weights_ready && state==IDLE;
    assign in_ready=!rst && state==RECEIVE;
    assign out_valid=!rst && (state==EMIT || state==FAILED);
    assign out_tag=token_tag;
    assign out_tile=tile;
    assign out_data=state==FAILED ? {PROJECTION_BITS{1'b0}} : pending_output;
    assign out_last=state==FAILED || tile==DOWN_TILES-1;
    assign out_error=state==FAILED;

    tiled_q8_projection #(.LANES(LANES),.DEPTH(DEPTH),.ADDRESS_BITS(ADDRESS_BITS)) projection(
        .clk(clk),.rst(rst),.load_valid(load_valid),.load_ready(load_ready),.load_words(load_words),.weights_ready(weights_ready),
        .start_valid(state==PROJ_START),.start_ready(projection_start_ready),.start_base(tile_base),.start_groups(projection_groups),
        .start_tag(projection_tag),.group_valid(state==PROJ_FEED),.group_ready(projection_group_ready),
        .group_activation(projection_input[255:0]),.group_activation_scale(projection_input[287:256]),
        .result_valid(projection_result_valid),.result_ready(state==PROJ_WAIT),.result_error(projection_result_error),
        .result_tag(projection_result_tag),.result_values(projection_result)
    );

    generate
        for(genvar col_tile=0;col_tile<HIDDEN_TILES;col_tile=col_tile+1) begin: hidden_tile
            always @(posedge clk) if(!rst && save_hidden_tile && tile==col_tile) begin
                if(phase==GATE) gate_values[col_tile*PROJECTION_BITS+:PROJECTION_BITS]<=projection_result;
                if(phase==UP) up_values[col_tile*PROJECTION_BITS+:PROJECTION_BITS]<=projection_result;
            end
        end
        for(genvar group_index=0;group_index<HIDDEN_GROUPS;group_index=group_index+1) begin: nonlinearity
            assign activation_bad[group_index]=activation_valid[group_index]&&
                (activation_error[group_index] || activation_tag[group_index]!=token_tag);
            shard_swiglu_quantized_group group_unit(
                .clk(clk),.rst(rst),.in_valid(state==ACT_START && (&activation_in_ready)),.in_ready(activation_in_ready[group_index]),
                .in_gate(gate_values[group_index*1024+:1024]),.in_up(up_values[group_index*1024+:1024]),.in_tag(token_tag),
                .out_valid(activation_valid[group_index]),.out_ready(state==ACT_WAIT),.out_error(activation_error[group_index]),
                .out_activation(activation_codes[group_index]),.out_scale(activation_scale[group_index]),.out_tag(activation_tag[group_index])
            );
        end
    endgenerate

    always @(posedge clk) begin
        if(rst) begin
            state<=IDLE;
            phase<=GATE;
            tile<=0;
            activation_seen<=0;
            activation_failed<=0;
        end else begin
            case(state)
                IDLE: if(start_valid && start_ready) begin
                    token_tag<=start_tag;
                    input_index<=0;
                    tile<=0;
                    phase<=GATE;
                    tile_base<=0;
                    state<=RECEIVE;
                end
                RECEIVE: if(in_valid && in_ready) begin
                    if(in_tag!=token_tag || in_group!=input_index) state<=FAILED;
                    else begin
                        input_groups[input_index]<={in_scale,in_activation};
                        if(input_index==INPUT_GROUPS-1) state<=PROJ_START;
                        else input_index<=input_index+1'b1;
                    end
                end
                PROJ_START: if(projection_start_ready) begin
                    feed_index<=0;
                    state<=PROJ_FEED;
                end
                PROJ_FEED: if(projection_group_ready) begin
                    if(feed_index==projection_groups-1) state<=PROJ_WAIT;
                    else feed_index<=feed_index+1'b1;
                end
                PROJ_WAIT: if(projection_result_valid) begin
                    if(projection_result_error || projection_result_tag!=projection_tag) state<=FAILED;
                    else if(phase==DOWN) begin
                        pending_output<=projection_result;
                        state<=EMIT;
                    end else begin
                        tile_base<=tile_base+INPUT_GROUPS;
                        if(tile==HIDDEN_TILES-1)begin
                            tile<=0;
                            if(phase==GATE) begin phase<=UP;state<=PROJ_START;end
                            else begin activation_seen<=0;activation_failed<=0;state<=ACT_START;end
                        end else begin tile<=tile+1'b1;state<=PROJ_START;end
                    end
                end
                ACT_START: if(&activation_in_ready) state<=ACT_WAIT;
                ACT_WAIT: begin
                    activation_seen<=activation_seen|activation_valid;
                    activation_failed<=activation_failed||(|activation_bad);
                    for(integer i=0;i<HIDDEN_GROUPS;i=i+1)
                        if(activation_valid[i]) activated[i]<={activation_scale[i],activation_codes[i]};
                    if(&(activation_seen|activation_valid)) begin
                        if(activation_failed || (|activation_bad)) state<=FAILED;
                        else begin phase<=DOWN;tile<=0;tile_base<=DOWN_BASE;state<=PROJ_START;end
                    end
                end
                EMIT: if(out_ready) begin
                    if(out_last) state<=IDLE;
                    else begin tile<=tile+1'b1;tile_base<=tile_base+HIDDEN_GROUPS;state<=PROJ_START;end
                end
                FAILED: if(out_ready) state<=IDLE;
                default: state<=IDLE;
            endcase
        end
    end

`ifndef SYNTHESIS
    initial if(HIDDEN%LANES || OUTPUTS%LANES || HIDDEN%32 || DOWN_TILES<2)
        $fatal(1,"illegal complete shard geometry");
`endif
endmodule
