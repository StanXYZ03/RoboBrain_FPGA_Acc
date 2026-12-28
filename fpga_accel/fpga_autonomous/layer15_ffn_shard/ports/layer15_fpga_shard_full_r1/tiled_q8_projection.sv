`timescale 1ns/1ps

module tiled_q8_projection #(
    parameter integer LANES=64,
    parameter integer DEPTH=960,
    parameter integer ADDRESS_BITS=$clog2(DEPTH)
) (
    input  wire clk,
    input  wire rst,
    input  wire load_valid,
    output wire load_ready,
    input  wire [LANES*272-1:0] load_words,
    output wire weights_ready,

    input  wire start_valid,
    output wire start_ready,
    input  wire [ADDRESS_BITS-1:0] start_base,
    input  wire [6:0] start_groups,
    input  wire [31:0] start_tag,
    input  wire group_valid,
    output wire group_ready,
    input  wire [255:0] group_activation,
    input  wire [31:0] group_activation_scale,

    output reg result_valid,
    input  wire result_ready,
    output reg result_error,
    output reg [31:0] result_tag,
    output reg [LANES*32-1:0] result_values
);
    localparam [1:0] IDLE=0, ACTIVE=1, RESPONSE=2;
    reg [1:0] state;
    reg [ADDRESS_BITS-1:0] issue_address, final_address;
    reg [6:0] completed_groups, last_group;
    reg sent_all, scale_pending;
    reg [LANES*32-1:0] accumulated;
    wire dots_ready, dots_valid, dots_bad;
    wire [31:0] dots_tag, activation_scale;
    wire [LANES*16-1:0] weight_scales;
    wire [LANES*21-1:0] dots;
    wire [LANES/2-1:0] scale_in_ready, scale_valid, pair_ok;
    wire [97:0] scale_result [0:LANES/2-1];

    wire take_scale = state==ACTIVE && scale_pending && (&scale_valid);
    wire scales_ok = &pair_ok;
    wire last_result = completed_groups==last_group;
    wire [LANES*32-1:0] updated;
    wire [LANES*32-1:0] feedback = take_scale ? updated : accumulated;
    wire [ADDRESS_BITS:0] end_exclusive={1'b0,start_base}+{ {(ADDRESS_BITS-6){1'b0}},start_groups};
    wire legal_span=start_groups!=0 && start_groups<=80 && end_exclusive<=DEPTH;
    wire dot_identity_error = state==ACTIVE && dots_valid && (dots_bad || dots_tag!=result_tag);
    wire next_scale_slot = !scale_pending || (take_scale && scales_ok && !last_result);
    wire take_dot = state==ACTIVE && dots_valid && !dot_identity_error && next_scale_slot && (&scale_in_ready);
    wire discard_dot = state!=ACTIVE || dot_identity_error;

    assign start_ready = !rst && weights_ready && dots_ready && !scale_pending && state==IDLE;
    assign group_ready = !rst && state==ACTIVE && !sent_all && dots_ready;

    resident_q8_g32 #(.LANES(LANES),.DEPTH(DEPTH),.ADDRESS_BITS(ADDRESS_BITS)) dot_array(
        .clk(clk),.rst(rst),.load_valid(load_valid),.load_ready(load_ready),.load_words(load_words),.weights_ready(weights_ready),
        .req_valid(group_valid && group_ready),.req_ready(dots_ready),.req_address(issue_address),.req_tag(result_tag),
        .req_activation(group_activation),.req_activation_scale(group_activation_scale),
        .result_valid(dots_valid),.result_ready(take_dot || discard_dot),
        .result_bad_address(dots_bad),.result_tag(dots_tag),.result_activation_scale(activation_scale),
        .result_weight_scales(weight_scales),.result_dots(dots)
    );

    generate
        for (genvar p=0;p<LANES/2;p=p+1) begin: scales
            assign pair_ok[p]=(&scale_result[p][81:80]) && scale_result[p][97:82]==result_tag[15:0];
            assign updated[p*64+:64]={scale_result[p][71:40],scale_result[p][31:0]};
            paired_mode_scaled_mac_r3 lane_pair(
                .clk(clk),.rst(rst),.fp32_mode(1'b1),.in_valid(take_dot),.in_ready(scale_in_ready[p]),
                .a(activation_scale),.w(weight_scales[p*32+:32]),.dot(dots[p*42+:42]),
                .previous(feedback[p*64+:64]),.radix(8'sd0),.in_tag(result_tag[15:0]),
                .out_ready(take_scale || state!=ACTIVE),.out_valid(scale_valid[p]),.result(scale_result[p])
            );
        end
    endgenerate

    always @(posedge clk) begin
        if (rst) begin
            state<=IDLE;
            result_valid<=0;
            result_error<=0;
            accumulated<=0;
            scale_pending<=0;
            sent_all<=0;
        end else begin
            // Dot production may run ahead, while scale commits still follow the original G32 order.
            if (take_dot) scale_pending<=1;
            else if (take_scale || (state!=ACTIVE && (&scale_valid))) scale_pending<=0;

            case(state)
                IDLE: if (start_valid && start_ready) begin
                    accumulated<=0;
                    completed_groups<=0;
                    result_tag<=start_tag;
                    result_error<=0;
                    sent_all<=0;
                    if(legal_span)begin
                        issue_address<=start_base;
                        final_address<=end_exclusive[ADDRESS_BITS-1:0]-1'b1;
                        last_group<=start_groups-1'b1;
                        state<=ACTIVE;
                    end else begin result_valid<=1;result_error<=1;result_values<=0;state<=RESPONSE;end
                end
                ACTIVE: begin
                    if (group_valid && group_ready) begin
                        if (issue_address==final_address) sent_all<=1;
                        else issue_address<=issue_address+1'b1;
                    end
                    if (dot_identity_error || (take_scale && !scales_ok)) begin
                        result_valid<=1;
                        result_error<=1;
                        result_values<=0;
                        state<=RESPONSE;
                    end else if (take_scale) begin
                        if (last_result) begin
                            result_valid<=1;
                            result_values<=updated;
                            state<=RESPONSE;
                        end else begin
                            accumulated<=updated;
                            completed_groups<=completed_groups+1'b1;
                        end
                    end
                end
                RESPONSE: if (result_ready) begin result_valid<=0; state<=IDLE; end
                default: state<=IDLE;
            endcase
        end
    end

`ifndef SYNTHESIS
    initial if(ADDRESS_BITS<7) $fatal(1,"projection address cannot represent one full activation row");
    always @(posedge clk) if(!rst && state==ACTIVE && scale_pending && (|scale_valid) && !(&scale_valid))
        $fatal(1,"paired scale lanes lost retirement alignment");
`endif
endmodule
