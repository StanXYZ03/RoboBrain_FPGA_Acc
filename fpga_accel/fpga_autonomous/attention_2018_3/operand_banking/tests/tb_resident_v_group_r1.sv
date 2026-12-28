`timescale 1ns/1ps
module tb_resident_v_group_r1;
 localparam [187:0] VOWNER=188'h02ff441a907fff35d6ffff80020000000000b000b0560e6;
 localparam [187:0] QOWNER0=188'h02ff441a907fff3880000000020000000000b000b0560e6;
 localparam [187:0] QOWNER1=188'h02ff441a907fff3880000200020005000000b000b0560e6;
 reg clk=0;always #2.5 clk=~clk;
 reg rst=1,clear_zero_slots=0,throttle=0;
 reg load_begin_valid=0,load_valid=0,load_last=0;
 wire load_begin_ready,load_ready;
 reg[15:0]load_begin_tag=16'hffff,load_begin_generation=0,load_key_count=352;
 reg[187:0]load_begin_owner=VOWNER,load_owner=VOWNER;
 reg[15:0]load_tag=16'hffff,load_generation=0;reg[9:0]load_index=0;reg[271:0]load_data=0;
 wire backing_write_ready,backing_write_empty,backing_write_valid;
 wire[6:0]backing_write_column;wire[4:0]backing_write_address;wire[271:0]backing_write_payload;
 wire bank_valid,bank_loaded,bank_zero_head;wire[15:0]bank_tag,bank_generation,bank_key_count;
 wire[187:0]bank_owner;wire[9:0]bank_block_count;wire signed[7:0]bank_radix;
 reg acquire_valid=0;wire acquire_ready;
 reg[15:0]acquire_V_tag=16'hffff,acquire_V_generation=0,acquire_query_tag=0;
 reg[187:0]acquire_V_owner=VOWNER,acquire_query_owner=0;
 wire lease_valid,lease_allocated;
 reg read_valid=0;wire read_ready;reg[15:0]read_query_tag=0,read_V_generation=0,read_V_tag=16'hffff;
 reg[187:0]read_query_owner=0,read_V_owner=VOWNER;reg[9:0]read_index=0;
 wire output_valid;reg output_ready=0;wire[3:0]output_group;
 wire[15:0]output_query_tag,output_V_tag,output_V_generation;
 wire[187:0]output_query_owner,output_V_owner;wire[9:0]output_index;wire output_last;
 reg release_valid=0;wire release_ready;
 reg[15:0]release_query_tag=0,release_V_tag=16'hffff,release_V_generation=0;
 reg[187:0]release_query_owner=0,release_V_owner=VOWNER;wire lease_released;
 reg retire_valid=0;wire retire_ready;
 reg[15:0]retire_tag=16'hffff,retire_generation=0;reg[187:0]retire_owner=VOWNER;wire bank_retired;
 reg qualified_query_abort=0,cancel_valid=0,cancel_is_query=0;
 reg[15:0]cancel_tag=16'hffff,cancel_generation=0;reg[187:0]cancel_owner=VOWNER;
 wire ignored_cancel,failed,failed_query_valid;wire[7:0]failed_code;
 wire[15:0]failed_V_tag,failed_V_generation,failed_query_tag;
 wire[187:0]failed_V_owner,failed_query_owner;
 vbank_resident_group_provider_r1 provider(.*);

 reg store_read=0,store_half=0;reg[1:0]store_beat=0;reg[3:0]store_group=0;
 wire store_ready,store_read_valid,zero_initialized;
 wire[3263:0]stored;
 assign backing_write_ready=store_ready&&!throttle;
 banked_operand_store_r1 #(.W_BEATS(4)) store(
  .clk(clk),.rst(rst),.clear_zero_slots(clear_zero_slots),.x_write_valid(1'b0),
  .x_write_bank(4'd0),.x_write_group(1'b0),.x_write_data(288'd0),
  .x_write_header(1'b0),.x_header_rows(2880'd0),.w_write_valid(backing_write_valid),
  .w_write_bank(backing_write_column),.w_write_address(backing_write_address),.w_write_data(backing_write_payload),
  .w_write_ready(store_ready),.w_write_idle(backing_write_empty),
  .read_rows_enable(1'b0),.read_rows_is_PV(1'b0),.read_rows_group(1'b0),.read_rows(4'd1),
  .read_columns_enable(store_read),.read_columns_half(store_half),.read_columns_beat(store_beat),
  .read_columns_is_PV(1'b1),.read_columns(7'd64),.read_v_absolute_group(store_group),.read_tile(2'd0),.read_group(1'b0),
  .read_valid(store_read_valid),.read_row_data(),.read_column_data(stored),.zero_initialized(zero_initialized));

 reg[271:0]actual_v[0:703];
 integer cycle=0,backing_writes=0,load_plans=0,grants=0,exact_beats=0,failures=0,throttle_cycles=0;
 always @(posedge clk)begin
  cycle<=cycle+1;
  if(cycle>10000)$fatal(1,"V grant test watchdog");
  if(backing_write_valid)backing_writes<=backing_writes+1;
  if(load_valid&&!load_ready)throttle_cycles<=throttle_cycles+1;
  if(bank_loaded)load_plans<=load_plans+1;
  if(output_valid&&output_ready)grants<=grants+1;
  if(failed)failures<=failures+1;
 end
 always @(negedge clk)throttle<=!rst&&(cycle%23==7||cycle%23==8);

 function automatic integer expected_v_radix;
  integer p,e,f,maximum;
  begin
   maximum=-25;
   for(integer j=0;j<704;j=j+1)begin
    e=int'(actual_v[j][270:266]);f=int'(actual_v[j][265:256]);
    if(e!=0) p=e-15+(f!=0);
    else begin
     p=-24;
     for(integer k=0;k<10;k=k+1)if(f>(1<<k))p=k+1-24;
    end
    if(e!=0||f!=0)if(p>maximum)maximum=p;
   end
   expected_v_radix=maximum-21;
  end
 endfunction
 task automatic load_object(input reg[15:0]generation,input integer words);
  begin
   @(negedge clk);load_begin_valid=1;load_begin_generation=generation;load_generation=generation;
   do @(posedge clk);while(!load_begin_ready);
   @(negedge clk);load_begin_valid=0;
   for(integer i=0;i<words;i=i+1)begin
    load_valid=1;load_index=10'(i);load_data=actual_v[i];load_last=i==703;
    do @(posedge clk);while(!load_ready);
    @(negedge clk);
   end
   load_valid=0;load_last=0;
   if(words==704)begin
    while(!bank_loaded)@(negedge clk);
    if(!backing_write_empty||!bank_valid||bank_owner!==VOWNER||bank_generation!==generation||bank_tag!==16'hffff||bank_key_count!=352||
       bank_block_count!=704||bank_zero_head||$signed(bank_radix)!=expected_v_radix())$fatal(1,"resident publication or radix mismatch");
   end
  end
 endtask
 task automatic acquire(input reg[187:0]query,input reg[15:0]qtag,generation);
  begin
   @(negedge clk);acquire_valid=1;acquire_query_owner=query;acquire_query_tag=qtag;acquire_V_generation=generation;
   do @(posedge clk);while(!acquire_ready);
   @(negedge clk);acquire_valid=0;
   if(!lease_valid||release_ready)$fatal(1,"lease absent or prematurely releasable");
   read_query_owner=query;read_query_tag=qtag;read_V_owner=VOWNER;read_V_tag=16'hffff;read_V_generation=generation;
   release_query_owner=query;release_query_tag=qtag;release_V_generation=generation;
  end
 endtask
 task automatic request_group(input integer absolute_index);
  begin
   read_index=10'(absolute_index);read_valid=1;
   do @(posedge clk);while(!read_ready);
   @(negedge clk);read_valid=0;
  end
 endtask
 task automatic read_group_data(input integer group_id);
  reg[271:0]expected_word;
  integer column;
  begin
   request_group(group_id*64);
   if(!output_valid||release_ready)$fatal(1,"group grant missing or early release");
   store_group=output_group;
   for(integer half=0;half<2;half=half+1)for(integer beat=0;beat<4;beat=beat+1)begin
    if(!output_valid||output_group!==4'(group_id)||output_index!==10'(group_id*64+63)||output_last!==(group_id==10)||
       output_query_tag!==read_query_tag||output_query_owner!==read_query_owner||output_V_tag!==16'hffff||
       output_V_owner!==VOWNER||output_V_generation!==read_V_generation)$fatal(1,"group grant full identity or extent changed during hold");
    store_read=1;store_half=1'(half);store_beat=2'(beat);
    @(posedge clk);#1;
    if(!store_read_valid)$fatal(1,"resident V read data missing");
    for(integer bank=0;bank<48;bank=bank+1)begin
     column=half*48+bank;expected_word=column<64?actual_v[group_id*64+column]:272'd0;
     if(stored[bank*68+:68]!=={expected_word[256+beat*4+:4],expected_word[beat*64+:64]})$fatal(1,"grant read operand or scale mismatch");
     exact_beats=exact_beats+1;
    end
    @(negedge clk);
   end
   store_read=0;output_ready=1;
   @(posedge clk);
   @(negedge clk);output_ready=0;
  end
 endtask
 task automatic release_query;
  begin
   if(!release_ready)$fatal(1,"lease release absent after eleven accepted groups");
   release_valid=1;@(posedge clk);@(negedge clk);release_valid=0;
   if(!lease_released||lease_valid||!bank_valid)$fatal(1,"release did not retain object");
  end
 endtask
 task automatic expect_read_failure(input reg[7:0]code);
  begin
   if(output_valid||bank_valid||lease_valid||!failed||failed_code!==code||!failed_query_valid||
      failed_V_tag!==16'hffff||failed_V_owner!==VOWNER||failed_V_generation!==acquire_V_generation||
      failed_query_tag!==acquire_query_tag||failed_query_owner!==acquire_query_owner)$fatal(1,"failure did not bind full owner");
  end
 endtask
 initial begin
  $readmemh("actual_V_words.mem",actual_v);
  for(integer i=0;i<704;i=i+1)if($isunknown(actual_v[i]))$fatal(1,"missing frozen V word");
  repeat(4)@(negedge clk);rst=0;clear_zero_slots=1;
  @(negedge clk);clear_zero_slots=0;
  if(!zero_initialized)$fatal(1,"resident store never initialized");
  load_object(16'hffff,704);
  acquire(QOWNER0,16'hffff,16'hffff);
  for(integer g=0;g<11;g=g+1)read_group_data(g);
  release_query();
  acquire(QOWNER1,16'h0000,16'hffff);
  for(integer g=0;g<11;g=g+1)read_group_data(g);
  release_query();
  if(backing_writes!=704||!retire_ready)$fatal(1,"query reuse rewrote V or failed to retire");
  retire_generation=16'hffff;retire_valid=1;
  @(posedge clk);@(negedge clk);retire_valid=0;
  if(!bank_retired||bank_valid)$fatal(1,"old generation still valid");

  load_object(16'd0,704);
  acquire(QOWNER0,16'h0001,16'h0000);
  read_V_generation=16'hffff;request_group(0);expect_read_failure(8'hf3);
  load_object(16'd1,704);
  acquire(QOWNER0,16'h0002,16'h0001);
  request_group(64);expect_read_failure(8'hf4);
  load_object(16'd2,704);
  acquire(QOWNER1,16'h0003,16'h0002);
  read_V_owner=VOWNER^188'h1;request_group(0);expect_read_failure(8'hf3);

  load_object(16'd3,7);
  cancel_generation=16'd3;cancel_valid=1;
  @(posedge clk);@(negedge clk);cancel_valid=0;
  if(!failed||bank_valid||failed_code!==8'h04||failed_query_valid||failed_V_owner!==VOWNER||failed_V_generation!==16'd3)
   $fatal(1,"partial V cancel did not invalidate the generation");
  load_object(16'd4,704);
  acquire(QOWNER0,16'h0004,16'h0004);
  for(integer g=0;g<11;g=g+1)read_group_data(g);
  release_query();
  repeat(4)@(negedge clk);
  if(backing_writes!=3527||load_plans!=5||grants!=33||exact_beats!=12672||failures!=4||throttle_cycles<1)
   $fatal(1,"owned V group coverage missing");
  $display("PASS_RESIDENT_V_GROUP_LEASE writes%0d plans%0d grants%0d exactbeats%0d failures%0d stalls%0d",backing_writes,load_plans,grants,exact_beats,failures,throttle_cycles);
  $finish;
 end
endmodule
