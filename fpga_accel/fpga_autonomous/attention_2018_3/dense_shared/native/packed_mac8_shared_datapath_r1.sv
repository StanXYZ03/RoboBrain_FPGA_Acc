`timescale 1ns/1ps
// Original signed INT8 DSP datapath and correction, byte-for-byte primitive.
// Controls come from one regional copy of the exact original control FSM.
module packed_mac8_shared_datapath_r1(
 input wire clk,input wire rst,input wire in_valid,input wire va,input wire vm,input wire fm,input wire capture,
 input wire signed[7:0]x,w0,w1,output reg signed[20:0]dot0,dot1);
 wire signed[26:0]upper_operand=$signed({w1,18'b0});
 wire signed[26:0]lower_operand={{19{w0[7]}},w0};
 wire signed[47:0]p_reg;
 wire corner=(p_reg[17:0]==18'h20000);
 wire signed[20:0]low={{3{p_reg[17]&&!corner}},p_reg[17:0]};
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
 always @(posedge clk)if(capture)begin dot0<=low;dot1<=corrected_high;end
endmodule
