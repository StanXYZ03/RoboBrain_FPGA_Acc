`timescale 1ns/1ps
// One-beat elastic cut preserving all 60 packed INT8 pair results and scales.
// Register banks are explicit to prevent absorption into downstream DSP input
// registers; physical improvement must still be measured on the complete core.
module pair_elastic_register_r1(
 input wire clk,input wire rst,input wire input_valid,output wire input_ready,
 input wire[7139:0]input_data,output wire output_valid,input wire output_ready,
 output wire[7139:0]output_data);
 reg valid=0;
 assign input_ready=!rst&&(!valid||output_ready);
 assign output_valid=!rst&&valid;
 genvar p;
 generate for(p=0;p<60;p=p+1)begin:BANK
  (* DONT_TOUCH="yes" *)reg[118:0]payload;
  always @(posedge clk)if(input_valid&&input_ready)payload<=input_data[p*119+:119];
  assign output_data[p*119+:119]=payload;
 end endgenerate
 always @(posedge clk)begin
  if(rst)valid<=0;
  else if(input_ready)valid<=input_valid;
 end
 `ifndef SYNTHESIS
 reg held=0;reg[7139:0]previous;
 always @(posedge clk)begin
  if(rst)held<=0;
  else begin
   if(held&&(!output_valid||output_data!==previous))$fatal(1,"PAIR register changed under output backpressure");
   held<=output_valid&&!output_ready;
   if(output_valid&&!output_ready)previous<=output_data;
  end
 end
 `endif
endmodule
