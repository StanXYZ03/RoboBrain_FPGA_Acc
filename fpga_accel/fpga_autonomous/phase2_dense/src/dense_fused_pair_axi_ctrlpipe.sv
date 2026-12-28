`timescale 1ns/1ps
// Six AXI128 masters for the fused two-matrix primitive (5 read / 1 write).
// R0 reads X then bias; R1..4 read up then down weights. Intermediate Y and
// generated D4 B have no DDR transaction. No PS interconnect/register block.
// read_bases: X,bias,upW0..3,downW0..3, each64bit. All memory is caller-owned.
module dense_fused_pair_axi_ctrlpipe(
 input wire clk,input wire rst,input wire command_valid,output wire command_ready,
 input wire[8:0]command_m,input wire[13:0]command_k,input wire[13:0]command_hidden,input wire[13:0]command_n,
 input wire[13:0]command_id,input wire command_gelu,input wire command_bias_enable,
 input wire[639:0]command_read_bases,input wire[63:0]command_write_base,
 output wire result_valid,input wire result_ready,output wire[2:0]result_status,
 output reg[63:0]cycles=0,output wire[63:0]activation_bytes,output wire[63:0]bias_bytes,
 output wire[255:0]weight_bytes,output wire[63:0]output_bytes,
 output wire[319:0]araddr,output wire[39:0]arlen,output wire[14:0]arsize,
 output wire[9:0]arburst,output wire[4:0]arvalid,input wire[4:0]arready,
 input wire[639:0]rdata,input wire[9:0]rresp,input wire[4:0]rlast,input wire[4:0]rvalid,output wire[4:0]rready,
 output wire[63:0]awaddr,output wire[7:0]awlen,output wire[2:0]awsize,output wire[1:0]awburst,
 output wire awvalid,input wire awready,output wire[127:0]wdata,output wire[15:0]wstrb,
 output wire wlast,output wire wvalid,input wire wready,input wire[1:0]bresp,input wire bvalid,output wire bready);
 wire[770:0]raw_command={command_read_bases,command_write_base,command_id,command_bias_enable,command_gelu,command_n,command_hidden,command_k,command_m};
 wire[770:0]prepared;wire[99:0]geometry;wire prepared_valid,prepared_invalid,guard_ready,inner_ready,inner_valid;
 wire[2:0]inner_status;wire[63:0]inner_cycles,inner_x,inner_b,inner_y;wire[255:0]inner_w;
 reg issued=0,active=0;
 assign command_ready=guard_ready&&inner_ready&&!inner_valid;
 fused_pair_prepare guard(clk,rst,raw_command,command_valid&&inner_ready&&!inner_valid,guard_ready,
   prepared,geometry,prepared_invalid,prepared_valid,prepared_invalid?result_ready:inner_ready);
 assign result_valid=(prepared_valid&&prepared_invalid)||inner_valid;
 assign result_status=prepared_valid&&prepared_invalid?3'd1:inner_status;
 assign activation_bytes=issued?inner_x:64'b0;assign bias_bytes=issued?inner_b:64'b0;
 assign weight_bytes=issued?inner_w:256'b0;assign output_bytes=issued?inner_y:64'b0;
 always @(posedge clk)begin
   if(rst)begin issued<=0;active<=0;cycles<=0;end
   else begin
     if(command_valid&&command_ready)begin issued<=0;active<=1;cycles<=0;end
     else if(active&&!result_valid)cycles<=cycles+1'b1;
     if(prepared_valid&&!prepared_invalid&&inner_ready)issued<=1;
     if(result_valid)active<=0;
   end
 end
 dense_fused_pair_axi_prepared core(clk,rst,prepared_valid&&!prepared_invalid,inner_ready,
   prepared[8:0],prepared[22:9],prepared[36:23],prepared[50:37],prepared[66:53],prepared[51],prepared[52],
   prepared[770:131],prepared[130:67],geometry,inner_valid,result_ready,inner_status,inner_cycles,inner_x,inner_b,inner_w,inner_y,
   araddr,arlen,arsize,arburst,arvalid,arready,rdata,rresp,rlast,rvalid,rready,
   awaddr,awlen,awsize,awburst,awvalid,awready,wdata,wstrb,wlast,wvalid,wready,bresp,bvalid,bready);
endmodule
