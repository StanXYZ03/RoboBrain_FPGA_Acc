`timescale 1ns/1ps
module tb_operand_bank_queue_r1;
 reg clk=0;always #2.5 clk=~clk;
 reg rst=1,clear_zero_slots=0;
 reg offer=0;
 reg[6:0]w_write_bank=0;
 reg[3:0]w_write_address=0;
 reg[271:0]w_write_data=0;
 wire w_write_ready,w_write_idle;
 wire w_write_valid=offer&&w_write_ready;
 reg read_columns_enable=0,read_columns_half=0,read_columns_is_PV=0;
 reg[1:0]read_columns_beat=0,read_tile=0;
 reg read_group=0;
 reg[6:0]read_columns=96;
 wire read_valid,zero_initialized;
 wire[3263:0]read_column_data;
 reg[271:0]expected[0:95][0:8];
 integer accepts=0,stalls=0,cycle=0,checks=0,streams=0;
 integer rng=1430275447;
 banked_operand_store_r1 #(.W_BEATS(4)) dut(
  .clk(clk),.rst(rst),.clear_zero_slots(clear_zero_slots),.x_write_valid(1'b0),
  .x_write_bank(4'd0),.x_write_group(1'b0),.x_write_data(288'd0),
  .x_write_header(1'b0),.x_header_rows(2880'd0),.w_write_valid(w_write_valid),
  .w_write_bank(w_write_bank),.w_write_address(w_write_address),.w_write_data(w_write_data),
  .w_write_ready(w_write_ready),.w_write_idle(w_write_idle),
  .read_rows_enable(1'b0),.read_rows_is_PV(1'b0),.read_rows_group(1'b0),.read_rows(4'd1),
  .read_columns_enable(read_columns_enable),.read_columns_half(read_columns_half),
  .read_columns_beat(read_columns_beat),.read_columns_is_PV(read_columns_is_PV),
  .read_tile(read_tile),.read_group(read_group),.read_columns(read_columns),
  .read_valid(read_valid),.read_row_data(),.read_column_data(read_column_data),.zero_initialized(zero_initialized));
 always @(posedge clk)begin
  cycle=cycle+1;
  if(cycle>40000)$fatal(1,"queue stress watchdog");
  if(!rst&&offer&&!w_write_ready)stalls=stalls+1;
  if(!rst&&w_write_valid)begin
   expected[w_write_bank][w_write_address]=w_write_data;
   accepts=accepts+1;
  end
 end
 function automatic[271:0]word(input integer version, bank, address);
  reg[271:0]value;
  begin
   for(integer i=0;i<32;i=i+1)value[i*8+:8]=8'(version*(i+1)+bank*(i+7)+address*41);
   value[271:256]=16'(version*109+bank*101+address*73);
   word=value;
  end
 endfunction
 // Called on a falling edge; continuous traffic is offered on adjacent
 // cycles when there is credit. W payload stays stable through a stall.
 task automatic send_word(input integer version, bank, address);
  begin
   offer=1;w_write_bank=7'(bank);w_write_address=4'(address);w_write_data=word(version,bank,address);
   do @(posedge clk);while(!w_write_ready);
   @(negedge clk);
  end
 endtask
 task automatic drain;
  begin offer=0;while(!w_write_idle)@(negedge clk);end
 endtask
 task automatic check_location(input integer address,columns);
  reg[271:0]ref_word;
  reg[67:0]ref_beat;
  integer logical_column;
  begin
   for(integer half=0;half<2;half=half+1)for(integer beat=0;beat<4;beat=beat+1)begin
    read_columns_enable=1;read_columns_half=1'(half);read_columns_beat=2'(beat);
    read_columns_is_PV=address==8;read_tile=2'(address/2);read_group=1'(address%2);read_columns=7'(columns);
    @(posedge clk);#1;
    if(!read_valid)$fatal(1,"W read did not complete");
    for(integer bank=0;bank<48;bank=bank+1)begin
     logical_column=48*half+bank;
     ref_word=logical_column<columns?expected[logical_column][address]:272'd0;
     ref_beat={ref_word[256+beat*4+:4],ref_word[beat*64+:64]};
     if(read_column_data[bank*68+:68]!==ref_beat)$fatal(1,"saved W mismatch addr%0d bank%0d beat%0d",address,logical_column,beat);
     checks=checks+1;
    end
    @(negedge clk);
   end
   read_columns_enable=0;
  end
 endtask
 task automatic reset_store;
  begin
   rst=1;offer=0;read_columns_enable=0;
   repeat(3)@(negedge clk);
   rst=0;clear_zero_slots=1;
   @(negedge clk);clear_zero_slots=0;
   if(!zero_initialized||!w_write_idle)$fatal(1,"reset did not empty pending W writes");
  end
 endtask
 initial begin:DRIVE
  integer start_stalls,bank,address;
  @(negedge clk);reset_store();
  for(integer a=0;a<8;a=a+1)for(integer c=0;c<96;c=c+1)send_word(1,c,a);
  drain();
  for(integer keys=32;keys<=352;keys=keys+32)begin
   start_stalls=stalls;
   for(integer i=0;i<2*keys;i=i+1)send_word(keys,(i%192)/2,2*(i/192)+i%2);
   drain();
   if(stalls!=start_stalls)$fatal(1,"dense legal K load stalled at K%0d",keys);
   streams=streams+1;
  end
  for(integer column=0;column<64;column=column+1)send_word(17,column,8);
  drain();
  start_stalls=stalls;
  for(integer i=0;i<1300;i=i+1)begin
   bank=int'($unsigned($random(rng))%96);
   if(i%5<3)bank=(i%2)*48;
   address=int'($unsigned($random(rng))%9);
   // Ingress gaps are mixed into same-bank rewrites and overlapping strips.
   if(i%11==0)begin offer=0;@(negedge clk);end
   send_word(2000+i,bank,address);
  end
  drain();
  if(stalls<=start_stalls)$fatal(1,"adversarial stream never exercised stalls");
  // Fill the uncommitted path then cancel. A new owner rewrites its entire
  // operand footprint. No read observes the aborted partial load.
  send_word(4000,0,0);send_word(4001,48,0);send_word(4002,0,0);
  reset_store();send_word(5000,0,0);send_word(5001,48,0);drain();
  for(integer a=0;a<8;a=a+1)begin
   check_location(a,32);check_location(a,64);check_location(a,96);
  end
  check_location(8,64);
  if(streams!=11||checks!=9600)$fatal(1,"queue stress missing coverage");
  $display("PASS_OPERAND_BANK_QUEUE_STRESS accepts%0d stalls%0d streams%0d checks%0d cycles%0d",accepts,stalls,streams,checks,cycle);
  $finish;
 end
endmodule
