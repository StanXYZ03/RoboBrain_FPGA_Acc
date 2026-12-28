`timescale 1ns/1ps

module resident_q8_projection (
    input  wire clk,
    input  wire rst,
    input  wire load_valid,
    output wire load_ready,
    input  wire [1087:0] load_words,
    output wire weights_ready,

    input  wire start_valid,
    output wire start_ready,
    input  wire [1:0] start_projection,
    input  wire [31:0] start_tag,
    input  wire group_valid,
    output wire group_ready,
    input  wire [255:0] group_activation,
    input  wire [31:0] group_activation_scale,

    output reg result_valid,
    input  wire result_ready,
    output reg result_error,
    output reg [31:0] result_tag,
    output reg [127:0] result_values
);
    localparam [1:0] IDLE=0, ACTIVE=1, RESPONSE=2;
    reg [1:0] state;
    reg [7:0] issue_address, final_address, completed_groups, last_group;
    reg sent_all, scale_pending;
    reg [127:0] accumulated;
    wire dots_ready, dots_valid, dots_bad;
    wire [31:0] dots_tag, activation_scale;
    wire [63:0] weight_scales;
    wire [83:0] dots;
    wire [1:0] scale_in_ready, scale_valid;
    wire [97:0] scale_result [0:1];

    wire take_scale = state==ACTIVE && scale_pending && (&scale_valid);
    wire scales_ok = (&scale_result[0][81:80]) && (&scale_result[1][81:80]) &&
        scale_result[0][97:82]==result_tag[15:0] && scale_result[1][97:82]==result_tag[15:0];
    wire last_result = completed_groups==last_group;
    wire [127:0] updated = {scale_result[1][71:40],scale_result[1][31:0],
                            scale_result[0][71:40],scale_result[0][31:0]};
    wire [127:0] feedback = take_scale ? updated : accumulated;
    wire dot_identity_error = state==ACTIVE && dots_valid && (dots_bad || dots_tag!=result_tag);
    wire next_scale_slot = !scale_pending || (take_scale && scales_ok && !last_result);
    wire take_dot = state==ACTIVE && dots_valid && !dot_identity_error && next_scale_slot && (&scale_in_ready);
    wire discard_dot = state!=ACTIVE || dot_identity_error;

    assign start_ready = !rst && weights_ready && dots_ready && !scale_pending && state==IDLE;
    assign group_ready = !rst && state==ACTIVE && !sent_all && dots_ready;

    resident_q8_g32 dot_array(
        .clk(clk),.rst(rst),.load_valid(load_valid),.load_ready(load_ready),.load_words(load_words),.weights_ready(weights_ready),
        .req_valid(group_valid && group_ready),.req_ready(dots_ready),.req_address(issue_address),.req_tag(result_tag),
        .req_activation(group_activation),.req_activation_scale(group_activation_scale),
        .result_valid(dots_valid),.result_ready(take_dot || discard_dot),
        .result_bad_address(dots_bad),.result_tag(dots_tag),.result_activation_scale(activation_scale),
        .result_weight_scales(weight_scales),.result_dots(dots)
    );

    generate
        for (genvar p=0;p<2;p=p+1) begin: scales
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
                    case(start_projection)
                        0: begin issue_address<=0; final_address<=79; last_group<=79; state<=ACTIVE; end
                        1: begin issue_address<=80; final_address<=159; last_group<=79; state<=ACTIVE; end
                        2: begin issue_address<=160; final_address<=167; last_group<=7; state<=ACTIVE; end
                        default: begin result_valid<=1; result_error<=1; result_values<=0; state<=RESPONSE; end
                    endcase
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
    always @(posedge clk) if(!rst && state==ACTIVE && scale_pending && (|scale_valid) && !(&scale_valid))
        $fatal(1,"paired scale lanes lost retirement alignment");
`endif
endmodule
