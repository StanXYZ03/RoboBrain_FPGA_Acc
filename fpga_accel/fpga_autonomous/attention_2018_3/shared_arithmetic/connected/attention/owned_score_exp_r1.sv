`timescale 1ns/1ps
module owned_score_exp_r1 #(parameter integer F=10)(
 input wire clk,input wire rst,
 input wire input_valid,output wire input_ready,
 input wire [15:0]input_tag,input wire [31:0]input_mask,
 input wire signed [8:0]input_exponent,input wire [1535:0]input_distances,
 output wire output_valid,input wire output_ready,
 output wire [15:0]output_tag,output wire [31:0]output_mask,
 output wire [511:0]output_values,output wire failed,output wire [15:0]failed_tag
);
 wire index_valid,index_ready,index_failed,rom_failed;
 wire [15:0]index_tag;wire [31:0]index_mask;wire [511:0]addresses;
 owned_distance_index_r1 #(.F(F))indexer(clk,rst,input_valid,input_ready,input_tag,input_mask,
   input_exponent,input_distances,index_valid,index_ready,index_tag,index_mask,addresses,index_failed,failed_tag);
 owned_exp_lookup_r1 #(.F(F))lookup(clk,rst,index_valid,index_ready,index_tag,index_mask,addresses,
   output_valid,output_ready,output_tag,output_mask,output_values,rom_failed);
 // The address stage only emits legal ROM addresses; this fault is an invariant alarm.
 assign failed=index_failed||rom_failed;
endmodule
