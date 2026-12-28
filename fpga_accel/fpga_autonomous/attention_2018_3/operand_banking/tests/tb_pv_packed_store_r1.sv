`timescale 1ns/1ps
module tb_pv_packed_store_r1;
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
 reg[11:0]read_v_group_by_region=0;
 reg[2:0]read_v_upper_by_region=0,read_v_mask_by_region=0;
 wire read_valid,zero_initialized;
 wire[3263:0]read_column_data;
 reg[271:0]real_v[0:703];
 integer accepts=0,stalls=0,cycle=0,Vchecks=0,Kchecks=0,stripes=0,mixed=0;
 banked_operand_store_r1 #(.W_BEATS(4)) dut(
  .clk(clk),.rst(rst),.clear_zero_slots(clear_zero_slots),.x_write_valid(1'b0),.x_write_bank(4'd0),
  .x_write_group(1'b0),.x_write_data(288'd0),.x_write_header(1'b0),.x_header_rows(2880'd0),
  .w_write_valid(w_write_valid),.w_write_bank(w_write_bank),.w_write_address(w_write_address),
  .w_write_data(w_write_data),.w_write_ready(w_write_ready),.w_write_idle(w_write_idle),
  .read_rows_enable(1'b0),.read_rows_is_PV(1'b0),.read_rows_group(1'b0),.read_rows(4'd1),
  .read_columns_enable(read_columns_enable),.read_columns_half(read_columns_half),
  .read_columns_beat(read_columns_beat),.read_columns_is_PV(read_columns_is_PV),
  .read_v_group_by_region(read_v_group_by_region),.read_v_upper_by_region(read_v_upper_by_region),
  .read_v_mask_by_region(read_v_mask_by_region),.read_tile(read_tile),.read_group(read_group),
  .read_columns(7'd96),.read_valid(read_valid),.read_row_data(),.read_column_data(read_column_data),
  .zero_initialized(zero_initialized));

 always @(posedge clk)begin
  cycle=cycle+1;
  if(cycle>12000)$fatal(1,"packed operand store watchdog");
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

 task automatic write_word(input integer bank,address,input reg[271:0]word);
  begin
   offer=1;w_write_bank=7'(bank);w_write_address=5'(address);w_write_data=word;
   do @(posedge clk);while(!w_write_ready);
   @(negedge clk);
  end
 endtask

 task automatic drain;
  begin offer=0;while(!w_write_idle)@(negedge clk);end
 endtask

 task automatic read_beat(input integer is_V,base,groups,stripe,half,beat);
  reg[271:0]word;
  integer offset;
  begin
   read_columns_enable=1;read_columns_is_PV=1'(is_V);read_columns_half=1'(half);read_columns_beat=2'(beat);
   @(posedge clk);#1;
   if(!read_valid)$fatal(1,"expected read response");
   for(integer bank=0;bank<48;bank=bank+1)begin
    offset=stripe*48+bank;
    if(is_V)word=offset<groups*64?real_v[base*64+offset]:272'd0;
    else word=key_data(half*48+bank,base);
    if(read_column_data[bank*68+:68]!=={word[256+beat*4+:4],word[beat*64+:64]})
     $fatal(1,"packed W mismatch V%0d base%0d groups%0d stripe%0d bank%0d beat%0d",is_V,base,groups,stripe,bank,beat);
    if(is_V)Vchecks=Vchecks+1;
    else Kchecks=Kchecks+1;
   end
   @(negedge clk);
   read_columns_enable=0;
  end
 endtask

 task automatic play_tile(input integer base,groups,pause);
  begin
   for(integer stripe=0;stripe<(groups*64+47)/48;stripe=stripe+1)begin
    case(stripe)
     0:begin read_v_group_by_region={4'(base),4'(base),4'(base)};read_v_upper_by_region=3'b000;read_v_mask_by_region=3'b111;end
     1:begin read_v_group_by_region={4'(base+1),4'(base+1),4'(base)};read_v_upper_by_region=3'b001;read_v_mask_by_region=groups==1?3'b001:3'b111;end
     2:begin read_v_group_by_region={4'(base+2),4'(base+1),4'(base+1)};read_v_upper_by_region=3'b010;read_v_mask_by_region=groups==2?3'b011:3'b111;end
     3:begin read_v_group_by_region={4'(base+2),4'(base+2),4'(base+2)};read_v_upper_by_region=3'b100;read_v_mask_by_region=3'b111;end
     default:$fatal(1,"illegal stripe");
    endcase
    if((stripe==1&&groups>=2)||(stripe==2&&groups==3))mixed=mixed+1;
    stripes=stripes+1;
    for(integer beat=0;beat<4;beat=beat+1)read_beat(1,base,groups,stripe,0,beat);
    if(pause!=0)begin
     @(posedge clk);#1;
     if(read_valid)$fatal(1,"unexpected response in issue gap");
     @(negedge clk);
    end
   end
  end
 endtask

 initial begin
  $readmemh("actual_V_words.mem",real_v);
  for(integer v=0;v<704;v=v+1)if($isunknown(real_v[v]))$fatal(1,"missing frozen V word");
  repeat(4)@(negedge clk);rst=0;clear_zero_slots=1;
  @(negedge clk);clear_zero_slots=0;
  if(!zero_initialized)$fatal(1,"zero group is unavailable");
  for(integer a=0;a<8;a=a+1)for(integer c=0;c<96;c=c+1)write_word(c,a,key_data(c,a));
  drain();
  for(integer i=0;i<704;i=i+1)write_word(i%64,8+i/64,real_v[i]);
  drain();
  for(integer q=0;q<36;q=q+1)begin
   for(integer base=0;base<9;base=base+3)play_tile(base,3,q%2);
   play_tile(9,2,q%2);
  end
  for(integer gap=0;gap<2;gap=gap+1)for(integer base=0;base<11;base=base+3)
   for(integer groups=1;groups<=3&&base+groups<=11;groups=groups+1)play_tile(base,groups,gap);
  for(integer a=0;a<8;a=a+1)begin
   read_tile=2'(a/2);read_group=1'(a%2);
   for(integer half=0;half<2;half=half+1)for(integer beat=0;beat<4;beat=beat+1)read_beat(0,a,0,0,half,beat);
  end
  if(accepts!=1472||Vchecks!=115968||Kchecks!=3072||stripes!=604||mixed!=272)$fatal(1,"packed store coverage");
  $display("PASS_PV_PACKED_STORE accepted%0d Vbeatchecks%0d Kbeatchecks%0d ingressstalls%0d stripes%0d mixed%0d cycles%0d",
           accepts,Vchecks,Kchecks,stalls,stripes,mixed,cycle);
  $finish;
 end
endmodule
