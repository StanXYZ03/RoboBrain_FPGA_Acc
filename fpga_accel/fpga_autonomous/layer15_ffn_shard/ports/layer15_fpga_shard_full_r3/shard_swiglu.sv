`timescale 1ns/1ps

module shard_swiglu (
    input  wire clk,
    input  wire rst,
    input  wire in_valid,
    output wire in_ready,
    input  wire [31:0] in_gate,
    input  wire [31:0] in_up,
    input  wire [31:0] in_tag,
    output reg out_valid,
    input  wire out_ready,
    output reg out_error,
    output reg [31:0] out_value,
    output reg [31:0] out_tag
);
    localparam [3:0] IDLE=0, INTERPOLATE_PRODUCT=1, INTERPOLATE_SUM=2, PACK_PROBABILITY=3,
                     GATE_MUL=4, GATE_WAIT=5, UP_MUL=6, UP_WAIT=7, RESPOND=8;
    reg [3:0] state;
    reg [2:0] reset_drain;
    reg [31:0] gate_value,up_value,product,probability_f32;
    reg [11:0] fraction;
    reg negative_gate,saturate;
    (* rom_style="block" *) reg [24:0] sigmoid [0:4096];
    reg [24:0] left,right;
    reg [36:0] interpolate_product;
    reg [24:0] logistic_q24;
    initial $readmemh("sigmoid_q24.hex",sigmoid);

    // For a finite |gate| < 16, Q20 is an arithmetic truncation of binary32.
    function automatic [23:0] positive_q20(input [30:0] f);
        integer shift;
        reg [23:0] mantissa;
        begin
            shift=130-f[30:23];
            mantissa={1'b1,f[22:0]};
            positive_q20=(f[30:23]==0||shift>=24)?24'd0:(mantissa>>shift);
        end
    endfunction

    function automatic [31:0] unit_to_f32(input [24:0] v);
        integer i;
        reg [7:0] exponent;
        reg [24:0] mantissa;
        reg [4:0] top;
        begin
            top=0;
            for(i=0;i<25;i=i+1) if(v[i]) top=i[4:0];
            exponent=8'd103+top;
            mantissa=top==24?(v>>1):(v<<(23-top));
            unit_to_f32=(v==0)?32'd0:{1'b0,exponent,mantissa[22:0]};
        end
    endfunction

    wire [23:0] q20=positive_q20(in_gate[30:0]);
    wire out_of_domain=in_gate[30:0] >= 31'h41800000;
    wire [12:0] address=out_of_domain?13'd4095:{1'b0,q20[23:12]};
    wire finite_gate=in_gate[30:23]!=8'hff;
    wire finite_up=in_up[30:23]!=8'hff;
    wire [24:0] diff=right-left;
    wire [24:0] positive=saturate?25'h1000000:left+interpolate_product[36:12];
    wire [24:0] logistic=negative_gate?(25'h1000000-positive):positive;

    wire multiply_valid=!rst && (state==GATE_MUL || state==UP_MUL);
    wire multiply_out_valid;
    wire [31:0] multiply_out;
    fp_pair_unit_ap_fmul_4_med_dsp_32 multiplier(
        .aclk(clk),.aclken(1'b1),.s_axis_a_tvalid(multiply_valid),
        .s_axis_a_tdata(state==GATE_MUL?gate_value:product),.s_axis_b_tvalid(multiply_valid),
        .s_axis_b_tdata(state==GATE_MUL?probability_f32:up_value),
        .m_axis_result_tvalid(multiply_out_valid),.m_axis_result_tdata(multiply_out)
    );
    assign in_ready=!rst && reset_drain==0 && state==IDLE;

    always @(posedge clk) begin
        if (rst) begin
            state<=IDLE;
            reset_drain<=4;
            out_valid<=0;
            out_error<=0;
        end else begin
            if (reset_drain!=0) reset_drain<=reset_drain-1'b1;
            case(state)
                IDLE: if (in_valid && in_ready) begin
                    out_tag<=in_tag;
                    out_error<=!finite_gate || !finite_up;
                    if (finite_gate && finite_up) begin
                        gate_value<=in_gate;
                        up_value<=in_up;
                        negative_gate<=in_gate[31];
                        saturate<=out_of_domain;
                        fraction<=q20[11:0];
                        left<=sigmoid[address];
                        right<=sigmoid[address+1'b1];
                        state<=INTERPOLATE_PRODUCT;
                    end else begin
                        out_value<=0;
                        out_valid<=1;
                        state<=RESPOND;
                    end
                end
                INTERPOLATE_PRODUCT: begin interpolate_product<=diff*fraction+37'd2048; state<=INTERPOLATE_SUM; end
                INTERPOLATE_SUM: begin logistic_q24<=logistic; state<=PACK_PROBABILITY; end
                PACK_PROBABILITY: begin probability_f32<=unit_to_f32(logistic_q24); state<=GATE_MUL; end
                GATE_MUL: state<=GATE_WAIT;
                GATE_WAIT: if(multiply_out_valid) begin product<=multiply_out; state<=UP_MUL; end
                UP_MUL: state<=UP_WAIT;
                UP_WAIT: if(multiply_out_valid) begin
                    out_value<=multiply_out;
                    out_valid<=1;
                    out_error<=multiply_out[30:23]==8'hff;
                    state<=RESPOND;
                end
                RESPOND: if(out_ready) begin out_valid<=0; state<=IDLE; end
            endcase
        end
    end
endmodule
