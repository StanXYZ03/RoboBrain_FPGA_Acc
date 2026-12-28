`timescale 1ns/1ps
// Exact full-range signed INT8 pair, for at most EIGHT valid terms per dot.
// Each product lies in [-16256,16384]; an 8-term low dot lies in
// [-130048,131072]. The sole signed-18 overflow is +131072, recognizable
// from low bits 18'h20000 (the negative value -131072 is unreachable).
// Thus no running wrap counter is required. Gap18 still fits ALL weights.
// The DSP pre-adder forms w0 + (w1<<18); no external operand adder.
// Source: AMD UG579 pre-adder/INMODE table; this is NOT a novelty claim.
module packed_mac8(
 input wire clk,input wire rst,input wire in_valid,input wire first,input wire last,
 input wire signed[7:0]x,w0,w1,
 output reg out_valid,output reg signed[20:0]dot0,dot1
);
 wire signed[26:0]upper_operand=$signed({w1,18'b0});
 wire signed[26:0]lower_operand={{19{w0[7]}},w0};
 wire signed[47:0]p_reg;
 reg va,vm,vp,fa,fm,la,lm,lp;
 wire corner=(p_reg[17:0]==18'h20000);
 wire signed[20:0]low=corner?21'sd131072:{{3{p_reg[17]}},p_reg[17:0]};
 wire signed[20:0]high=$signed(p_reg)>>>18;
 wire signed[20:0]corrected_high=high+((p_reg[17]&&!corner)?21'sd1:21'sd0);
 DSP48E2 #(
 .A_INPUT("DIRECT"),.B_INPUT("DIRECT"),.AMULTSEL("AD"),.BMULTSEL("B"),.PREADDINSEL("A"),
 .AREG(1),.ACASCREG(1),.BREG(1),.BCASCREG(1),.MREG(1),.PREG(1),
 .ADREG(0),.DREG(1),.CREG(0),.INMODEREG(0),.OPMODEREG(0),
 .ALUMODEREG(0),.CARRYINREG(0),.CARRYINSELREG(0),
 .USE_MULT("MULTIPLY"),.USE_SIMD("ONE48"),.USE_PATTERN_DETECT("NO_PATDET")
 )mac_dsp(
 .CLK(clk),.A({{3{upper_operand[26]}},upper_operand}),.B({{10{x[7]}},x}),.D(lower_operand),.C(48'd0),
 .ACIN(30'd0),.BCIN(18'd0),.PCIN(48'd0),.CARRYCASCIN(1'b0),.MULTSIGNIN(1'b0),
 .INMODE(5'b00100),.ALUMODE(4'b0000),.OPMODE(fm?9'b000000101:9'b000100101),
 .CARRYINSEL(3'b000),.CARRYIN(1'b0),
 .CEA1(in_valid),.CEA2(in_valid),.CEB1(in_valid),.CEB2(in_valid),.CED(in_valid),.CEM(va),.CEP(vm),
 .CEAD(1'b0),.CEC(1'b0),.CEALUMODE(1'b1),.CECTRL(1'b1),.CEINMODE(1'b1),.CECARRYIN(1'b1),
 .RSTA(rst),.RSTB(rst),.RSTD(rst),.RSTM(rst),.RSTP(rst),.RSTC(rst),
 .RSTALUMODE(rst),.RSTCTRL(rst),.RSTINMODE(rst),.RSTALLCARRYIN(rst),.P(p_reg));
 always @(posedge clk)begin
   if(rst)begin va<=0;vm<=0;vp<=0;out_valid<=0;end
   else begin
     va<=in_valid;vm<=va;vp<=vm;out_valid<=0;
     if(in_valid)begin fa<=first;la<=last;end
     if(va)begin fm<=fa;lm<=la;end
     if(vm)lp<=lm;
     if(vp&&lp)begin dot0<=low;dot1<=corrected_high;out_valid<=1;end
   end
 end
`ifndef SYNTHESIS
 integer terms=0;
 always @(posedge clk)begin
   if(rst)terms=0;
   else if(in_valid)begin
     if(first)terms=0;
     terms=terms+1;if(terms>8)$fatal(1,"packed_mac8 maximum valid terms exceeded");
   end
 end
`endif
endmodule
