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
    localparam [2:0] IDLE=0, ACCEPT=1, WAIT_DOT=2, WAIT_SCALE=3, RESPONSE=4;
    reg [2:0] state;
    reg [7:0] weight_address, final_address;
    reg [127:0] accumulated;
    wire dots_ready, dots_valid, dots_bad;
    wire [31:0] dots_tag, activation_scale;
    wire [63:0] weight_scales;
    wire [83:0] dots;
    wire [1:0] scale_in_ready, scale_valid;
    wire [97:0] scale_result [0:1];
    wire process_dot = state==WAIT_DOT && dots_valid && !dots_bad && dots_tag==result_tag;
    wire take_dot = process_dot && (&scale_in_ready);
    wire take_scale = state==WAIT_SCALE && (&scale_valid);
    wire scales_ok = (&scale_result[0][81:80]) && (&scale_result[1][81:80]) &&
        scale_result[0][97:82]==result_tag[15:0] && scale_result[1][97:82]==result_tag[15:0];
    wire [127:0] updated = {scale_result[1][71:40],scale_result[1][31:0],
                            scale_result[0][71:40],scale_result[0][31:0]};

    assign start_ready = !rst && weights_ready && state==IDLE;
    assign group_ready = !rst && state==ACCEPT && dots_ready;

    resident_q8_g32 dot_array(
        .clk(clk),.rst(rst),.load_valid(load_valid),.load_ready(load_ready),.load_words(load_words),.weights_ready(weights_ready),
        .req_valid(group_valid && state==ACCEPT),.req_ready(dots_ready),.req_address(weight_address),.req_tag(result_tag),
        .req_activation(group_activation),.req_activation_scale(group_activation_scale),
        .result_valid(dots_valid),.result_ready(take_dot || (state==WAIT_DOT && (dots_bad || dots_tag!=result_tag))),
        .result_bad_address(dots_bad),.result_tag(dots_tag),.result_activation_scale(activation_scale),
        .result_weight_scales(weight_scales),.result_dots(dots)
    );

    generate
        for (genvar p=0;p<2;p=p+1) begin: scales
            paired_mode_scaled_mac_r3 lane_pair(
                .clk(clk),.rst(rst),.fp32_mode(1'b1),.in_valid(take_dot),.in_ready(scale_in_ready[p]),
                .a(activation_scale),.w(weight_scales[p*32+:32]),.dot(dots[p*42+:42]),
                .previous(accumulated[p*64+:64]),.radix(8'sd0),.in_tag(result_tag[15:0]),
                .out_ready(take_scale),.out_valid(scale_valid[p]),.result(scale_result[p])
            );
        end
    endgenerate

    always @(posedge clk) begin
        if (rst) begin
            state<=IDLE;
            result_valid<=0;
            result_error<=0;
            accumulated<=0;
        end else begin
            case(state)
                IDLE: if (start_valid && start_ready) begin
                    accumulated<=0;
                    result_tag<=start_tag;
                    result_error<=0;
                    case(start_projection)
                        0: begin weight_address<=0; final_address<=79; state<=ACCEPT; end
                        1: begin weight_address<=80; final_address<=159; state<=ACCEPT; end
                        2: begin weight_address<=160; final_address<=167; state<=ACCEPT; end
                        default: begin result_valid<=1; result_error<=1; result_values<=0; state<=RESPONSE; end
                    endcase
                end
                ACCEPT: if (group_valid && group_ready) state<=WAIT_DOT;
                WAIT_DOT: begin
                    if (dots_valid && (dots_bad || dots_tag!=result_tag)) begin
                        result_valid<=1; result_error<=1; result_values<=0; state<=RESPONSE;
                    end else if(take_dot) state<=WAIT_SCALE;
                end
                WAIT_SCALE: if (take_scale) begin
                    if (!scales_ok || weight_address==final_address) begin
                        result_valid<=1;
                        result_values<=scales_ok?updated:128'd0;
                        result_error<=!scales_ok;
                        state<=RESPONSE;
                    end else begin
                        accumulated<=updated;
                        weight_address<=weight_address+1'b1;
                        state<=ACCEPT;
                    end
                end
                RESPONSE: if (result_ready) begin result_valid<=0; state<=IDLE; end
                default: state<=IDLE;
            endcase
        end
    end
endmodule
