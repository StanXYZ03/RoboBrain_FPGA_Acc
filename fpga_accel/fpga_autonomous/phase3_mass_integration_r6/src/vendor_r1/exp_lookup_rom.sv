`timescale 1ns/1ps
module exp_lookup_rom_pair #(parameter integer F=10)(
 input wire clk,input wire enable,input wire [15:0]address0,input wire [15:0]address1,
 output reg [15:0]value0,output reg [15:0]value1
);
 localparam integer DEPTH=16<<F;
 (* rom_style="block" *)reg [15:0]memory[0:DEPTH-1];
 initial $readmemh("exp_rom.mem",memory);
 always @(posedge clk)if(enable)begin
   value0<=address0<DEPTH?memory[address0[F+3:0]]:16'd0;
   value1<=address1<DEPTH?memory[address1[F+3:0]]:16'd0;
 end
endmodule

// 16 identical dual-read ROMs give 32 independent addresses per accepted beat.
module exp_lookup_rom #(parameter integer F=10)(
 input wire clk,input wire rst,
 input wire input_valid,output wire input_ready,
 input wire [15:0]input_tag,input wire [31:0]input_mask,input wire [511:0]input_addresses,
 output reg output_valid=0,input wire output_ready,
 output reg [15:0]output_tag,output reg [31:0]output_mask,
 output wire [511:0]output_values,output reg failed=0
);
 localparam integer CUTOFF=16<<F;
 wire room=!output_valid||output_ready;
 reg invalid_address;
 integer lane;
 always @*begin
   invalid_address=0;
   for(integer i=0;i<32;i=i+1)
     if(input_mask[i]&&input_addresses[i*16+:16]>CUTOFF)invalid_address=1;
 end
 wire accept=input_valid&&input_ready;
 wire enable=accept&&!invalid_address;
 assign input_ready=room&&!rst;
 wire [511:0]raw_values;
 genvar bank;
 generate for(bank=0;bank<16;bank=bank+1)begin:B
   exp_lookup_rom_pair #(.F(F))rom(clk,enable,
     input_addresses[(bank*2)*16+:16],input_addresses[(bank*2+1)*16+:16],
     raw_values[(bank*2)*16+:16],raw_values[(bank*2+1)*16+:16]);
 end endgenerate
 generate for(bank=0;bank<32;bank=bank+1)begin:M
   assign output_values[bank*16+:16]=output_mask[bank]?raw_values[bank*16+:16]:16'd0;
 end endgenerate
 always @(posedge clk)begin
   failed<=0;
   if(rst)begin output_valid<=0;output_mask<=0;end
   else if(room)begin
     output_valid<=input_valid&&!invalid_address;
     if(accept&&invalid_address)failed<=1;
     if(enable)begin output_tag<=input_tag;output_mask<=input_mask;end
   end
 end
 initial begin if(F!=8&&F!=10)$fatal(1,"qualified exponent grids");end
endmodule
