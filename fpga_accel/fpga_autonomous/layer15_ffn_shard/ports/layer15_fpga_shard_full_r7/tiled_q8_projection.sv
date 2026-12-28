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
    input  wire [31:0] load_word,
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
    reg sent_all;
    reg [LANES*32-1:0] accumulated;
    reg [6:0] deltas_in_flight;
    reg delta_pending;
    reg add_active, send_second, receive_second;
    reg [7:0] add_valid;
    wire dots_ready, dots_valid, dots_bad;
    wire [31:0] dots_tag, activation_scale;
    wire [LANES*16-1:0] weight_scales;
    wire [LANES*21-1:0] dots;
    wire [LANES/2-1:0] delta_in_ready, delta_valid, pair_ok, previous_ok, sum_valid;
    wire [97:0] delta_result [0:LANES/2-1];

    wire take_sum = add_active && add_valid[7] && receive_second;
    wire last_result = completed_groups==last_group;
    wire [LANES*32-1:0] updated;
    wire [LANES*32-1:0] feedback = take_sum ? updated : accumulated;
    wire [ADDRESS_BITS:0] end_exclusive={1'b0,start_base}+{ {(ADDRESS_BITS-6){1'b0}},start_groups};
    wire legal_span=start_groups!=0 && start_groups<=80 && end_exclusive<=DEPTH;
    wire dot_identity_error = state==ACTIVE && dots_valid && (dots_bad || dots_tag!=result_tag);
    // A scale result can retire without seeing the adder's same-cycle feedback.
    // A full slot deasserts ready even if its entry is consumed this cycle.
    wire accept_delta = state!=ACTIVE || !delta_pending;
    wire receive_delta = (&delta_valid) && accept_delta;
    wire capture_delta = state==ACTIVE && receive_delta;
    wire take_delta = state==ACTIVE && delta_pending && (!add_active || take_sum);
    wire delta_error = state==ACTIVE && take_delta && !((&pair_ok) && (&previous_ok));
    wire start_add = state==ACTIVE && take_delta && !delta_error && !dot_identity_error;
    wire add_input_valid = start_add || send_second;
    // Any dots accepted on a delta-fault cycle retire into the discard path.
    wire take_dot = state==ACTIVE && dots_valid && !dot_identity_error && (&delta_in_ready);
    wire discard_dot = state!=ACTIVE || dot_identity_error;

    assign start_ready = !rst && weights_ready && dots_ready && deltas_in_flight==0 && !delta_pending && !add_active && state==IDLE;
    assign group_ready = !rst && state==ACTIVE && !sent_all && dots_ready;

    resident_q8_g32 #(.LANES(LANES),.DEPTH(DEPTH),.ADDRESS_BITS(ADDRESS_BITS)) dot_array(
        .clk(clk),.rst(rst),.load_valid(load_valid),.load_ready(load_ready),.load_word(load_word),.weights_ready(weights_ready),
        .req_valid(group_valid && group_ready),.req_ready(dots_ready),.req_address(issue_address),.req_tag(result_tag),
        .req_activation(group_activation),.req_activation_scale(group_activation_scale),
        .result_valid(dots_valid),.result_ready(take_dot || discard_dot),
        .result_bad_address(dots_bad),.result_tag(dots_tag),.result_activation_scale(activation_scale),
        .result_weight_scales(weight_scales),.result_dots(dots)
    );

    generate
        for (genvar p=0;p<LANES/2;p=p+1) begin: scales
            reg [31:0] previous_high, delta_high, first_sum;
            reg [63:0] pending_values;
            reg pending_ok;
            wire [31:0] sum;
            wire [31:0] previous_low = feedback[p*64+:32];
            wire [31:0] next_previous_high = feedback[p*64+32+:32];
            function automatic legal_previous(input [31:0] value);
                legal_previous = value[30:0]==0 || (value[30:23]>=1 && value[30:23]<=252);
            endfunction
            assign previous_ok[p] = legal_previous(previous_low) && legal_previous(next_previous_high);
            assign pair_ok[p]=pending_ok;
            assign updated[p*64+:64]={sum,first_sum};
            paired_mode_scaled_mac_r3 #(.FP32_DELTA_ONLY(1)) lane_pair(
                .clk(clk),.rst(rst),.fp32_mode(1'b1),.in_valid(take_dot),.in_ready(delta_in_ready[p]),
                .a(activation_scale),.w(weight_scales[p*32+:32]),.dot(dots[p*42+:42]),
                .previous(64'd0),.radix(8'sd0),.in_tag(result_tag[15:0]),
                .out_ready(accept_delta),.out_valid(delta_valid[p]),.result(delta_result[p])
            );
            // Use the rounded FP32 dot contribution directly. Launch early scale
            // independently, but consume it in order against the latest sum.
            fp_pair_unit_ap_fadd_8_no_dsp_32 fp_add (
                .aclk(clk),.aclken(!rst),
                .s_axis_a_tvalid(add_input_valid && !rst),.s_axis_a_tdata(send_second?previous_high:previous_low),
                .s_axis_b_tvalid(add_input_valid && !rst),.s_axis_b_tdata(send_second?delta_high:pending_values[31:0]),
                .m_axis_result_tvalid(sum_valid[p]),.m_axis_result_tdata(sum)
            );
            always @(posedge clk) if (!rst) begin
                if (capture_delta) begin
                    pending_values <= {delta_result[p][71:40],delta_result[p][31:0]};
                    pending_ok <= (&delta_result[p][81:80]) && delta_result[p][97:82]==result_tag[15:0];
                end
                if (start_add) begin
                    previous_high <= next_previous_high;
                    delta_high <= pending_values[63:32];
                end
                if (add_valid[7] && !receive_second) first_sum <= sum;
            end
        end
    endgenerate

    always @(posedge clk) begin
        if (rst) begin
            state<=IDLE;
            result_valid<=0;
            result_error<=0;
            accumulated<=0;
            deltas_in_flight<=0;
            delta_pending<=0;
            add_active<=0;
            add_valid<=0;
            receive_second<=0;
            send_second<=0;
            sent_all<=0;
        end else begin
            if (take_dot && !receive_delta) deltas_in_flight<=deltas_in_flight+1'b1;
            if (receive_delta && !take_dot) deltas_in_flight<=deltas_in_flight-1'b1;
            if (state!=ACTIVE || take_delta) delta_pending<=0;
            else if (capture_delta) delta_pending<=1;
            send_second<=start_add;
            add_valid<={add_valid[6:0],add_input_valid};
            if (add_valid[7]) receive_second<=!receive_second;
            if (start_add) add_active<=1;
            else if (take_sum) add_active<=0;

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
                    if (dot_identity_error || delta_error) begin
                        result_valid<=1;
                        result_error<=1;
                        result_values<=0;
                        state<=RESPONSE;
                    end else if (take_sum) begin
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
    always @(posedge clk) if(!rst) begin
        if ((|delta_valid) && !(&delta_valid)) $fatal(1,"paired scale lanes lost retirement alignment");
        if (receive_delta && deltas_in_flight==0) $fatal(1,"floating-point delta lost its owner");
        if (capture_delta && take_delta) $fatal(1,"projection delta queue must not overwrite an entry");
        if (add_valid[7] && !(&sum_valid)) $fatal(1,"ordered add lanes lost retirement alignment");
        if (send_second && start_add) $fatal(1,"ordered add pair collided with the next group");
    end
`endif
endmodule
