`timescale 1ns/1ps

module resident_q8_g32 #(
    parameter integer LANES = 4,
    parameter integer DEPTH = 168,
    parameter integer ADDRESS_BITS = $clog2(DEPTH)
) (
    input  wire clk,
    input  wire rst,
    input  wire load_valid,
    output wire load_ready,
    input  wire [LANES*272-1:0] load_words,
    output reg weights_ready,

    input  wire req_valid,
    output wire req_ready,
    input  wire [ADDRESS_BITS-1:0] req_address,
    input  wire [31:0] req_tag,
    input  wire [255:0] req_activation,
    input  wire [31:0] req_activation_scale,

    output reg result_valid,
    input  wire result_ready,
    output reg result_bad_address,
    output reg [31:0] result_tag,
    output reg [31:0] result_activation_scale,
    output reg [LANES*16-1:0] result_weight_scales,
    output reg [LANES*21-1:0] result_dots
);
    localparam [1:0] IDLE = 2'd0, FEED = 2'd1, DRAIN = 2'd2, RESPOND = 2'd3;
    reg [1:0] state;
    reg [ADDRESS_BITS-1:0] load_index;
    reg [2:0] beat;
    reg [255:0] activation;
    reg loading;
    reg [2:0] load_beat, read_beat;
    reg [LANES*272-1:0] pending_weights;
    reg [ADDRESS_BITS-1:0] group_address;
    reg read_valid;

    wire accept_load = load_valid && load_ready;
    wire accept_request = req_valid && req_ready;
    wire valid_address = req_address < DEPTH;
    assign load_ready = !rst && !weights_ready && !loading;
    assign req_ready = !rst && weights_ready && state == IDLE;

    wire [33:0] weights [0:LANES-1];
    reg [15:0] weight_scale [0:LANES-1];
    wire signed [20:0] partials [0:LANES-1][0:3];
    wire [2*LANES-1:0] pipe_ready;

    generate
        for (genvar lane = 0; lane < LANES; lane = lane+1) begin: bank
            (* ram_style = "block" *) reg [33:0] memory [0:DEPTH*8-1];
            reg [33:0] read_data;
            wire [271:0] word=pending_weights[272*lane+:272];
            wire [33:0] write_data={word[load_beat*2+:2],
                word[16+(24+load_beat)*8+:8],word[16+(16+load_beat)*8+:8],
                word[16+(8+load_beat)*8+:8],word[16+load_beat*8+:8]};
            always @(posedge clk) begin
                if (loading && !rst) memory[{load_index,load_beat}] <= write_data;
                if (state==FEED && !rst) read_data <= memory[{group_address,beat}];
                if (read_valid && !rst) weight_scale[lane][read_beat*2+:2] <= read_data[33:32];
            end
            assign weights[lane] = read_data;
        end
        for (genvar pair = 0; pair < LANES/2; pair = pair+1) begin: pair_dot
            for (genvar segment = 0; segment < 4; segment = segment+1) begin: group_dot
                wire [5:0] byte_index = segment*8 + read_beat;
                packed_mac8 mac(
                    .clk(clk), .rst(rst), .in_valid(read_valid), .first(read_beat==0), .last(read_beat==7),
                    .x(activation[byte_index*8+:8]),
                    .w0(weights[2*pair][segment*8+:8]),
                    .w1(weights[2*pair+1][segment*8+:8]),
                    .out_valid(pipe_ready[pair*4+segment]),
                    .dot0(partials[2*pair][segment]), .dot1(partials[2*pair+1][segment])
                );
            end
        end
    endgenerate

    always @(posedge clk) begin
        if (rst) begin
            weights_ready <= 0;
            load_index <= 0;
            load_beat <= 0;
            loading <= 0;
            read_valid <= 0;
            state <= IDLE;
            beat <= 0;
            result_valid <= 0;
            result_bad_address <= 0;
        end else begin
            read_valid <= state==FEED;
            if (state==FEED) read_beat <= beat;
            if (accept_load) begin
                pending_weights <= load_words;
                loading <= 1;
                load_beat <= 0;
            end else if (loading) begin
                if(load_beat==7) begin
                    loading <= 0;
                    if (load_index==DEPTH-1) weights_ready <= 1;
                    else load_index <= load_index + 1'b1;
                end else load_beat <= load_beat + 1'b1;
            end
            case (state)
                IDLE: if (accept_request) begin
                    result_tag <= req_tag;
                    result_activation_scale <= req_activation_scale;
                    result_bad_address <= !valid_address;
                    if (valid_address) begin
                        group_address <= req_address;
                        activation <= req_activation;
                        beat <= 0;
                        state <= FEED;
                    end else begin
                        result_dots <= 0;
                        result_weight_scales <= 0;
                        result_valid <= 1;
                        state <= RESPOND;
                    end
                end
                FEED: begin
                    if (beat == 7) state <= DRAIN;
                    else beat <= beat + 1'b1;
                end
                DRAIN: if (&pipe_ready) begin
                    for (integer lane = 0; lane < LANES; lane = lane+1) begin
                        result_dots[lane*21+:21] <= partials[lane][0] + partials[lane][1] + partials[lane][2] + partials[lane][3];
                        result_weight_scales[lane*16+:16] <= weight_scale[lane];
                    end
                    result_valid <= 1;
                    state <= RESPOND;
                end
                RESPOND: if (result_ready) begin
                    result_valid <= 0;
                    state <= IDLE;
                end
            endcase
        end
    end

`ifndef SYNTHESIS
    initial if (LANES<2 || LANES%2 || DEPTH<1) $fatal(1,"unsupported resident-bank geometry");
    always @(posedge clk) if (!rst && state==DRAIN && |pipe_ready && !(&pipe_ready))
        $fatal(1,"packed lanes returned on different cycles");
`endif
endmodule
