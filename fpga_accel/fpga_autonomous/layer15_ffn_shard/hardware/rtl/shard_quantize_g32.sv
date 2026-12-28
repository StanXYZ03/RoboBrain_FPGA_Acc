`timescale 1ns/1ps

module shard_quantize_g32 (
    input  wire clk,
    input  wire rst,
    input  wire in_valid,
    output wire in_ready,
    input  wire [1023:0] in_values,
    input  wire [31:0] in_tag,
    output reg out_valid,
    input  wire out_ready,
    output reg [255:0] out_q8,
    output reg [31:0] out_scale,
    output reg [31:0] out_tag,
    output reg out_error
);
    localparam [2:0] IDLE=0,SCAN=1,DIVIDE_MAX=2,WAIT_INVERSE=3,WORK=4,RESPOND=5;
    reg [2:0] state;
    reg [4:0] reset_drain;
    reg [1023:0] values;
    reg [127:0] scan_values;
    reg [2:0] scan_step;
    reg scan_issue, pair_valid, chunk_valid;
    reg pair_last, chunk_last, pair_bad, chunk_bad;
    reg [30:0] pair_left, pair_right, chunk_peak;
    reg [30:0] highest;
    reg had_bad_input;
    reg [31:0] inverse;
    reg launch_scale, scale_done;
    reg [5:0] mul_issued, mul_received;
    reg mul_bad;

    function automatic [30:0] abs_max(input [30:0] a,input [30:0] b);
        abs_max=a>b?a:b;
    endfunction

    function automatic unsupported(input [30:0] v);
        unsupported=(&v[30:23]) || ((v[30:23]==0) && (v[22:0]!=0));
    endfunction

    function automatic [7:0] int8_round(input [31:0] v);
        integer shift;
        reg [24:0] with_half;
        reg [7:0] magnitude;
        begin
            shift=150-v[30:23];
            if(v[30:23]<126) magnitude=0;
            else if(v[30:23]>=134) magnitude=127;
            else begin
                with_half={2'b01,v[22:0]}+(25'd1<<(shift-1));
                magnitude=8'(with_half>>shift);
            end
            int8_round=v[31]?(~magnitude+8'd1):magnitude;
        end
    endfunction

    wire [2:0] next_scan_step=scan_step+1'b1;
    wire [30:0] a=scan_values[0+:31],b=scan_values[32+:31];
    wire [30:0] c=scan_values[64+:31],d=scan_values[96+:31];
    wire valid_max=!had_bad_input && highest!=0;
    wire div_valid=!rst && ((state==DIVIDE_MAX && valid_max) || (state==WORK && launch_scale));
    wire [31:0] div_a=state==DIVIDE_MAX?32'h42fe0000:32'h3f800000;
    wire [31:0] div_b=state==DIVIDE_MAX?{1'b0,highest}:inverse;
    wire divide_result_valid;
    wire [31:0] divide_result;
    wire mul_valid=!rst && state==WORK && mul_issued<32;
    wire mul_result_valid;
    wire [31:0] mul_result;
    assign in_ready=!rst && reset_drain==0 && state==IDLE;

    pv_final_reciprocal_fdiv_32ns_32ns_32_16_no_dsp_1_ip divide(
        .aclk(clk),.aclken(1'b1),.s_axis_a_tvalid(div_valid),.s_axis_a_tdata(div_a),
        .s_axis_b_tvalid(div_valid),.s_axis_b_tdata(div_b),.m_axis_result_tvalid(divide_result_valid),
        .m_axis_result_tdata(divide_result)
    );
    fp_pair_unit_ap_fmul_4_med_dsp_32 multiply(
        .aclk(clk),.aclken(1'b1),.s_axis_a_tvalid(mul_valid),.s_axis_a_tdata(values[mul_issued[4:0]*32+:32]),
        .s_axis_b_tvalid(mul_valid),.s_axis_b_tdata(inverse),.m_axis_result_tvalid(mul_result_valid),
        .m_axis_result_tdata(mul_result)
    );

    always @(posedge clk) begin
        if(rst) begin
            state<=IDLE;
            reset_drain<=18;
            out_valid<=0;
            out_error<=0;
        end else begin
            if(reset_drain!=0) reset_drain<=reset_drain-1'b1;
            case(state)
                IDLE: if(in_ready && in_valid) begin
                    values<=in_values;
                    scan_values<=in_values[127:0];
                    out_tag<=in_tag;
                    out_error<=0;
                    highest<=0;
                    scan_step<=0;
                    scan_issue<=1;
                    pair_valid<=0;
                    chunk_valid<=0;
                    had_bad_input<=0;
                    state<=SCAN;
                end
                SCAN: begin
                    // One comparator per stage isolates the captured input
                    // selection, local reduction, and running maximum.
                    pair_valid<=scan_issue;
                    if(scan_issue) begin
                        pair_left<=abs_max(a,b);
                        pair_right<=abs_max(c,d);
                        pair_last<=scan_step==7;
                        pair_bad<=unsupported(a)||unsupported(b)||unsupported(c)||unsupported(d);
                        if(scan_step==7) scan_issue<=0;
                        else begin
                            scan_step<=next_scan_step;
                            scan_values<=values[128*next_scan_step+:128];
                        end
                    end
                    chunk_valid<=pair_valid;
                    if(pair_valid) begin
                        chunk_peak<=abs_max(pair_left,pair_right);
                        chunk_last<=pair_last;
                        chunk_bad<=pair_bad;
                    end
                    if(chunk_valid) begin
                        highest<=abs_max(highest,chunk_peak);
                        had_bad_input<=had_bad_input || chunk_bad;
                        if(chunk_last) state<=DIVIDE_MAX;
                    end
                end
                DIVIDE_MAX: begin
                    if(valid_max) state<=WAIT_INVERSE;
                    else begin
                        out_error<=had_bad_input;
                        out_scale<=0;
                        out_q8<=0;
                        out_valid<=1;
                        state<=RESPOND;
                    end
                end
                WAIT_INVERSE: if(divide_result_valid) begin
                    if(unsupported(divide_result[30:0]) || divide_result[30:0]==0) begin
                        out_error<=1;
                        out_scale<=0;
                        out_q8<=0;
                        out_valid<=1;
                        state<=RESPOND;
                    end else begin
                        inverse<=divide_result;
                        launch_scale<=1;
                        scale_done<=0;
                        mul_issued<=0;
                        mul_received<=0;
                        mul_bad<=0;
                        state<=WORK;
                    end
                end
                WORK: begin
                    launch_scale<=0;
                    if(mul_valid) mul_issued<=mul_issued+1'b1;
                    if(divide_result_valid) begin out_scale<=divide_result; scale_done<=1; end
                    if(mul_result_valid) begin
                        out_q8[mul_received[4:0]*8+:8]<=int8_round(mul_result);
                        mul_bad<=mul_bad || (&mul_result[30:23]);
                        if(mul_received==31) begin
                            out_error<=mul_bad || (&mul_result[30:23]) || !scale_done || unsupported(out_scale[30:0]);
                            out_valid<=1;
                            state<=RESPOND;
                        end else mul_received<=mul_received+1'b1;
                    end
                end
                RESPOND: if(out_ready) begin out_valid<=0;state<=IDLE;end
                default: state<=IDLE;
            endcase
        end
    end
endmodule
