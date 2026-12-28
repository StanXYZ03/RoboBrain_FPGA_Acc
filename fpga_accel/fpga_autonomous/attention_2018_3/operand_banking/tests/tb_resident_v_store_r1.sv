`timescale 1ns/1ps
module tb_resident_v_store_r1;
 reg clk=0;always #2.5 clk=~clk;
 reg rst=1,clear_zero_slots=0,offer=0;
 reg[6:0]w_write_bank=0;
 reg[4:0]w_write_address=0;
 reg[271:0]w_write_data=0;
 wire w_write_ready,w_write_idle;
 wire w_write_valid=offer&&w_write_ready;
 reg read_columns_enable=0,read_columns_half=0,read_columns_is_PV=0;
 reg[1:0]read_columns_beat=0,read_tile=0;
 reg read_group=0;
 reg[3:0]read_v_absolute_group=0;
 reg[6:0]read_columns=96;
 wire read_valid,zero_initialized;
 wire[3263:0]read_column_data;
 reg[271:0]real_v[0:703];
 integer accepts=0,stalls=0,cycle=0,read_checks=0,read_K_checks=0;
 banked_operand_store_r1 #(.W_BEATS(4)) dut(
  .clk(clk),.rst(rst),.clear_zero_slots(clear_zero_slots),.x_write_valid(1'b0),
  .x_write_bank(4'd0),.x_write_group(1'b0),.x_write_data(288'd0),
  .x_write_header(1'b0),.x_header_rows(2880'd0),.w_write_valid(w_write_valid),
  .w_write_bank(w_write_bank),.w_write_address(w_write_address),.w_write_data(w_write_data),
  .w_write_ready(w_write_ready),.w_write_idle(w_write_idle),
  .read_rows_enable(1'b0),.read_rows_is_PV(1'b0),.read_rows_group(1'b0),.read_rows(4'd1),
  .read_columns_enable(read_columns_enable),.read_columns_half(read_columns_half),
  .read_columns_beat(read_columns_beat),.read_columns_is_PV(read_columns_is_PV),
  .read_v_absolute_group(read_v_absolute_group),.read_tile(read_tile),.read_group(read_group),.read_columns(read_columns),
  .read_valid(read_valid),.read_row_data(),.read_column_data(read_column_data),.zero_initialized(zero_initialized));
 always @(posedge clk)begin
  cycle=cycle+1;
  if(cycle>12000)$fatal(1,"resident-store watchdog");
  if(!rst&&offer&&!w_write_ready)stalls=stalls+1;
  if(!rst&&w_write_valid)accepts=accepts+1;
 end
 function automatic[271:0]key_data(input integer bank,address);
  reg[271:0]value;
  begin
   for(integer i=0;i<32;i=i+1)value[i*8+:8]=8'(bank*(i+7)+address*41);
   value[271:256]=16'(bank*101+address*73);
   key_data=value;
  end
 endfunction
 task automatic write_word(input integer bank,address, input reg[271:0]value);
  begin
   offer=1;w_write_bank=7'(bank);w_write_address=5'(address);w_write_data=value;
   do @(posedge clk);while(!w_write_ready);
   @(negedge clk);
  end
 endtask
 task automatic drain;
  begin offer=0;while(!w_write_idle)@(negedge clk);end
 endtask
 task automatic check_read(input integer is_pv,address);
  reg[271:0]word;
  integer column;
  begin
   read_columns_enable=1;read_columns_is_PV=1'(is_pv);read_columns=is_pv?7'd64:7'd96;
   read_v_absolute_group=4'(address);read_tile=2'(address/2);read_group=1'(address%2);
   for(integer h=0;h<2;h=h+1)for(integer b=0;b<4;b=b+1)begin
    read_columns_half=1'(h);read_columns_beat=2'(b);
    @(posedge clk);#1;
    if(!read_valid)$fatal(1,"resident read did not complete");
    for(integer bank=0;bank<48;bank=bank+1)begin
     column=h*48+bank;
     if(is_pv)word=column<64?real_v[address*64+column]:272'd0;
     else word=key_data(column,address);
     if(read_column_data[bank*68+:68]!=={word[256+b*4+:4],word[b*64+:64]})
      $fatal(1,"resident payload or scale mismatch PV%0d group%0d col%0d beat%0d",is_pv,address,column,b);
     if(is_pv)read_checks=read_checks+1;
     else read_K_checks=read_K_checks+1;
    end
    @(negedge clk);
   end
   read_columns_enable=0;
  end
 endtask
 initial begin
  $readmemh("actual_V_words.mem",real_v);
  for(integer v=0;v<704;v=v+1)if($isunknown(real_v[v]))$fatal(1,"missing frozen V word");
  repeat(4)@(negedge clk);rst=0;clear_zero_slots=1;
  @(negedge clk);clear_zero_slots=0;
  if(!zero_initialized)$fatal(1,"zero base unavailable");
  for(integer a=0;a<8;a=a+1)for(integer C=0;C<96;C=C+1)write_word(C,a,key_data(C,a));
  drain();
  for(integer k=0;k<704;k=k+1)write_word(k%64,8+k/64,real_v[k]);
  drain();
  for(integer request=0;request<36;request=request+1)
   for(integer g=0;g<11;g=g+1)check_read(1,(g+request*5)%11);
  for(integer a=0;a<8;a=a+1)check_read(0,a);
  if(stalls!=0||accepts!=1472||read_checks!=152064||read_K_checks!=3072)$fatal(1,"resident test coverage");
  $display("PASS_RESIDENT_V_STORE accepted%0d Vbeatchecks%0d Kbeatchecks%0d ingressstalls%0d cycles%0d",accepts,read_checks,read_K_checks,stalls,cycle);
  $finish;
 end
endmodule
