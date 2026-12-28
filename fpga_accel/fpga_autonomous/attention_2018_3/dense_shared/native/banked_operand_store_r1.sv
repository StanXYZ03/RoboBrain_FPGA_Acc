`timescale 1ns/1ps
// Private synchronous operand banks, not a public ownership/lease protocol.
// The controller must finish loading and qualify the complete owner before
// allowing reads. Addresses 0..7 are persistent Q/K, 8 is the P/V workspace,
// and 9 is a bitstream-initialized, permanently unwritable zero word.
// clear_zero_slots fences initialization visibility only; no runtime RAM reset.
module banked_operand_store_r1(
 input wire clk,input wire rst,input wire clear_zero_slots,
 input wire static_x_write_valid,input wire[3:0]static_x_write_bank,input wire[3:0]static_x_write_block,
 input wire[1:0]static_x_write_group,input wire[287:0]static_x_write_data,
 input wire static_read,input wire[3:0]static_read_block,input wire[1:0]static_read_group,
 input wire read_v_resident,input wire[3:0]read_v_group,
 input wire x_write_valid,input wire[3:0]x_write_bank,input wire x_write_group,
 input wire[287:0]x_write_data,
 input wire x_write_header,input wire[2879:0]x_header_rows,
 input wire w_write_valid,input wire[6:0]w_write_bank,input wire[4:0]w_write_address,
 input wire[271:0]w_write_data,
 input wire read_enable,input wire read_is_PV,input wire[1:0]read_tile,
 input wire read_group,input wire[3:0]read_rows,input wire[6:0]read_columns,
 output reg read_valid=0,output wire[2879:0]read_row_data,
 output wire[26111:0]read_column_data,output reg zero_initialized=0);
 wire read_take=!rst&&read_enable&&zero_initialized&&!clear_zero_slots;
 always @(posedge clk)begin
  if(rst)begin zero_initialized<=0;read_valid<=0;end
  else begin
   if(clear_zero_slots)zero_initialized<=1;
   read_valid<=read_take;
  end
 end
 genvar bank;
 generate for(bank=0;bank<10;bank=bank+1)begin:X
  (* ram_style="block" *)reg[287:0]memory[0:127];
  initial memory[9]=288'd0;
  reg[287:0]payload;
  wire[6:0]address=bank>=read_rows?7'd9:
    (static_read?(7'd16+{1'b0,static_read_block,static_read_group}):(read_is_PV?7'd8:{6'b0,read_group}));
  wire write_one=x_write_valid&&x_write_bank==4'(bank);
  wire write_static=static_x_write_valid&&static_x_write_bank==4'(bank);
  wire write_enable=!rst&&!clear_zero_slots&&(x_write_header||write_one||write_static);
  wire[6:0]write_address=write_static?(7'd16+{1'b0,static_x_write_block,static_x_write_group}):
    (x_write_header?7'd8:{6'b0,x_write_group});
  wire[287:0]write_data=write_static?static_x_write_data:
    (x_write_header?{x_header_rows[2560+bank*32+:32],x_header_rows[bank*256+:256]}:x_write_data);
  always @(posedge clk)begin
   if(write_enable)memory[write_address]<=write_data;
   if(read_take)payload<=memory[address];
  end
  assign read_row_data[bank*256+:256]=payload[255:0];
  assign read_row_data[2560+bank*32+:32]=payload[287:256];
 `ifndef SYNTHESIS
  always @(posedge clk)if(read_take)begin
   if(x_write_header&&address==8)$fatal(1,"banked row read/write collision");
   if(write_enable&&address==write_address)$fatal(1,"banked Q read/write collision");
  end
 `endif
 end
 for(bank=0;bank<96;bank=bank+1)begin:W
  (* ram_style="block" *)reg[271:0]memory[0:31];
  initial memory[31]=272'd0;
  reg[271:0]payload;
  // Only legal 32/64/96-column commands reach this private primitive.
  wire column_present=bank<32?1'b1:(bank<64?read_columns[6]:(read_columns[6]&&read_columns[5]));
  wire[4:0]active_address=static_read?(5'd20+{2'b00,read_tile[0],static_read_group}):
    (read_is_PV?(read_v_resident?(5'd8+{1'b0,read_v_group}):5'd19):{2'b00,read_tile,read_group});
  wire[4:0]address=column_present?active_address:5'd31;
  wire write_one=w_write_valid&&w_write_bank==7'(bank);
  wire write_enable=!rst&&!clear_zero_slots&&write_one;
  wire[4:0]write_address=w_write_address;
  wire[271:0]write_data=w_write_data;
  always @(posedge clk)begin
   if(write_enable)memory[write_address]<=write_data;
   if(read_take)payload<=memory[address];
  end
  assign read_column_data[bank*272+:272]=payload;
 `ifndef SYNTHESIS
  always @(posedge clk)if(read_take&&write_one&&address==w_write_address)$fatal(1,"banked K/V read/write collision");
 `endif
 end endgenerate
 `ifndef SYNTHESIS
 always @(posedge clk)if(!rst)begin
  if(clear_zero_slots&&(x_write_valid||x_write_header||w_write_valid||read_enable))$fatal(1,"banked zero initialization collided with work");
  if(x_write_header&&x_write_valid)$fatal(1,"two row write claimants");
  if(x_write_valid&&x_write_bank>=10)$fatal(1,"invalid private Q bank");
  if(w_write_valid&&(w_write_bank>=96||w_write_address>27))$fatal(1,"invalid private K/V bank/address");
  if(read_enable&&(!zero_initialized||read_rows<1||read_rows>10||
     (read_columns!=32&&read_columns!=64&&read_columns!=96)||(read_is_PV&&read_columns!=64)))$fatal(1,"invalid private read command");
 end
 `endif
endmodule
