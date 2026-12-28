`timescale 1ns/1ps
// Resource probe, NOT integrated into resident_gemm. Exact signed INT8 x2 MAC.
// A gap of 18 bits fits the DSP's signed 27-bit A input for ALL INT8 weights.
// DSP P accumulates the packed stream. A signed 3-bit wrap counter reconstructs
// the low dot and corrects the high dot, including the INT8 -128 corner.
module packed_mac_probe(
    input wire clk,input wire rst,
    input wire in_valid,input wire first,input wire last,
    input wire signed [7:0] x,w0,w1,
    output reg out_valid,output reg signed [20:0] dot0,dot1
);
    wire signed [26:0] w0_ext={{19{w0[7]}},w0};
    wire signed [26:0] w1_ext={{19{w1[7]}},w1};
    (* use_dsp="no" *) wire signed [26:0] packed_operand=w0_ext+(w1_ext<<<18);
    wire signed [47:0] p_reg;
    reg va,vm,vp,fa,fm,fp,la,lm,lp,sa,sm,sp;
    reg previous_low_sign;
    reg signed [2:0] wraps;
    wire old_sign=fp?1'b0:previous_low_sign;
    wire positive_wrap=!old_sign&&!sp&&p_reg[17];
    wire negative_wrap=old_sign&&sp&&!p_reg[17];
    wire signed [2:0] base_wraps=fp?3'sd0:wraps;
    wire signed [2:0] next_wraps=base_wraps+(positive_wrap?3'sd1:3'sd0)-(negative_wrap?3'sd1:3'sd0);
    wire signed [20:0] low_value={{3{p_reg[17]}},p_reg[17:0]};
    wire signed [20:0] wrap_value={{18{next_wraps[2]}},next_wraps};
    // Explicit MREG and PREG implement the accumulating feedback INSIDE one
    // DSP. The first behavioral probe inferred a separate multiplication DSP
    // and accumulation DSP; that result is preserved in packed_mac_phys_r1.
    DSP48E2 #(
        .A_INPUT("DIRECT"),.B_INPUT("DIRECT"),.AMULTSEL("A"),.BMULTSEL("B"),
        .AREG(1),.ACASCREG(1),.BREG(1),.BCASCREG(1),.MREG(1),.PREG(1),
        .ADREG(0),.DREG(0),.CREG(0),.INMODEREG(0),.OPMODEREG(0),
        .ALUMODEREG(0),.CARRYINREG(0),.CARRYINSELREG(0),
        .USE_MULT("MULTIPLY"),.USE_SIMD("ONE48"),.USE_PATTERN_DETECT("NO_PATDET")
    ) mac_dsp (
        .CLK(clk),.A({{3{packed_operand[26]}},packed_operand}),.B({{10{x[7]}},x}),.C(48'd0),.D(27'd0),
        .ACIN(30'd0),.BCIN(18'd0),.PCIN(48'd0),.CARRYCASCIN(1'b0),.MULTSIGNIN(1'b0),
        .INMODE(5'b00000),.ALUMODE(4'b0000),
        .OPMODE(fm?9'b000000101:9'b000100101),.CARRYINSEL(3'b000),.CARRYIN(1'b0),
        .CEA1(in_valid),.CEA2(in_valid),.CEB1(in_valid),.CEB2(in_valid),.CEM(va),.CEP(vm),
        .CEAD(1'b0),.CED(1'b0),.CEC(1'b0),.CEALUMODE(1'b1),.CECTRL(1'b1),.CEINMODE(1'b1),.CECARRYIN(1'b1),
        .RSTA(rst),.RSTB(rst),.RSTM(rst),.RSTP(rst),.RSTC(rst),.RSTD(rst),
        .RSTALUMODE(rst),.RSTCTRL(rst),.RSTINMODE(rst),.RSTALLCARRYIN(rst),.P(p_reg)
    );
    always @(posedge clk) begin
        if(rst)begin
            va<=0;vm<=0;vp<=0;out_valid<=0;wraps<=0;previous_low_sign<=0;
        end else begin
            va<=in_valid;vm<=va;vp<=vm;out_valid<=0;
            if(in_valid)begin
                fa<=first;la<=last;sa<=x[7]^w0[7];
            end
            if(va)begin
                fm<=fa;lm<=la;sm<=sa;
            end
            if(vm)begin
                fp<=fm;lp<=lm;sp<=sm;
            end
            if(vp)begin
                wraps<=next_wraps;previous_low_sign<=p_reg[17];
                if(lp)begin
                    dot0<=low_value+(wrap_value<<<18);
                    dot1<=($signed(p_reg)>>>18)-wrap_value+(p_reg[17]?21'sd1:21'sd0);
                    out_valid<=1;
                end
            end
        end
    end
endmodule
