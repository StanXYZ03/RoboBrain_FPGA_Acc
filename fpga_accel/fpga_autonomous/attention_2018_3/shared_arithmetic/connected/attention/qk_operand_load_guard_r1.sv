`timescale 1ns/1ps
// One request owns the actual Q/K load until a fully qualified idle release.
// Point statistics consume exactly the same accepted words that write RAM.
// Parent must mask public results with fault_now and discard this entire owner.
module qk_operand_load_guard_r1 #(parameter integer RESIDENT_K=0)(
 input wire clk,input wire rst,
 input wire header_valid,output wire header_ready,input wire[187:0]header_owner,input wire[15:0]header_tag,
 input wire[1:0]header_K_mode,input wire[219:0]header_K_id,
 input wire retire_K_valid,output wire retire_K_ready,input wire[219:0]retire_K_id,
 output wire resident_K_valid,input wire preload_w_idle,
 input wire word_valid,output wire word_ready,input wire[187:0]word_owner,input wire[15:0]word_tag,
 input wire word_is_K,input wire[9:0]word_index,input wire[287:0]word_data,input wire word_last,
 input wire cancel_valid,input wire[187:0]cancel_owner,input wire[15:0]cancel_tag,output wire ignored_cancel,
 input wire release_valid,output wire release_ready,input wire[187:0]release_owner,input wire[15:0]release_tag,output wire ignored_release,input wire consumer_idle,
 input wire qualified_parent_abort,
 input wire preload_ready,input wire zero_initialized,
 output wire preload_clear,output wire x_write_valid,output wire[3:0]x_write_bank,output wire x_write_group,output wire[287:0]x_write_data,
 output wire w_write_valid,output wire[6:0]w_write_bank,output wire[3:0]w_write_address,output wire[271:0]w_write_data,
 output reg owner_valid=0,output wire loaded,output reg[187:0]owner=0,output reg[15:0]tag=0,
 output wire signed[9:0]minimum_R,output wire fault_now,output wire flush,
 output reg failed=0,output reg[7:0]failed_code=0,output reg[187:0]failed_owner=0,output reg[15:0]failed_tag=0,
 output reg released=0);
 localparam IDLE=0,CLEAR=1,Q=2,K=3,CHECK=4,READY=5;
 reg[2:0]state=IDLE;reg[4:0]Q_words=0;reg[9:0]K_words=0,index=0;
 localparam [1:0] LEGACY=0,FILL=1,REUSE=2;
 wire[1:0]K_mode=RESIDENT_K?header_K_mode:LEGACY;
 wire reuse_K=K_mode==REUSE;
 reg retained=0,publish_K=0,reusing_K=0;
 reg[219:0]K_id;
 reg[79:0]K_scope;
 wire[79:0]header_K_scope={header_owner[178:131],header_owner[98:83],header_owner[34:19]};
 wire reuse_good=retained&&header_K_id==K_id&&header_K_scope==K_scope&&zero_initialized&&preload_w_idle;
 assign resident_K_valid=RESIDENT_K&&!rst&&retained;
 assign retire_K_ready=resident_K_valid&&!owner_valid&&consumer_idle&&preload_w_idle&&retire_K_id==K_id;
 wire retire_K_take=retire_K_valid&&retire_K_ready;
 wire[4:0]header_Q_words={header_owner[18:15],1'b0};
 wire[9:0]header_K_words={header_owner[27:19],1'b0};
 wire[16:0]qend={1'b0,header_owner[82:67]}+{13'd0,header_owner[18:15]};
 wire geometry_good=header_owner[187:180]==2&&header_owner[179]&&header_owner[98:91]<24&&header_owner[90:83]<16&&
  header_owner[18:15]>=1&&header_owner[18:15]<=10&&header_owner[50:35]>=1&&header_owner[50:35]<=352&&
  qend<={1'b0,header_owner[50:35]}&&header_owner[66:51]==0&&
  header_owner[34:19]>=32&&header_owner[34:19]<=352&&header_owner[23:19]==0&&
  header_owner[14:8]==(header_owner[34:19]>=96?7'd96:header_owner[25:19]);
 wire header_good=geometry_good&&(K_mode==LEGACY||(K_mode==FILL&&(!retained||header_K_id!=K_id))||(reuse_K&&reuse_good));
 assign header_ready=!rst&&!owner_valid&&state==IDLE&&preload_ready&&!qualified_parent_abort&&!retire_K_take;
 wire header_take=header_valid&&header_ready;
 wire launch=header_take&&header_good;
 wire word_binding=word_owner==owner&&word_tag==tag;
 wire is_data_state=state==Q||state==K;
 wire word_kind_good=word_is_K==(state==K);
 wire word_tail_good=word_last==(state==K&&index==K_words-1'b1);
 wire word_bad=owner_valid&&word_valid&&state!=CLEAR&&
  (!is_data_state||!word_binding||!word_kind_good||word_index!=index||!word_tail_good);
 wire cancel_hit=owner_valid&&cancel_valid&&cancel_owner==owner&&cancel_tag==tag;
 assign ignored_cancel=!rst&&cancel_valid&&!cancel_hit;
 wire point_valid,point_safe,A_ready,W_ready;wire[4:0]A_count;wire[9:0]W_count;
 wire point_bad=owner_valid&&state==CHECK&&point_valid&&!point_safe;
 assign fault_now=!rst&&((owner_valid&&(word_bad||cancel_hit||qualified_parent_abort||point_bad))||(header_take&&!header_good));
 assign flush=rst||fault_now;
 assign loaded=!rst&&owner_valid&&state==READY&&!fault_now;
 assign word_ready=!rst&&owner_valid&&is_data_state&&preload_ready&&zero_initialized&&word_binding&&word_kind_good&&
  word_index==index&&word_tail_good&&(state==K?W_ready:A_ready)&&!fault_now;
 wire word_take=word_valid&&word_ready;
 assign preload_clear=!rst&&owner_valid&&state==CLEAR&&preload_ready&&!fault_now;
 assign x_write_valid=word_take&&state==Q;
 assign x_write_bank=index[4:1];assign x_write_group=index[0];assign x_write_data=word_data;
 // 2 words/key, 96 keys/bank stripe: boundaries are 192-word multiples.
 wire[9:0]stripe_index=index>=576?index-576:index>=384?index-384:index>=192?index-192:index;
 wire[1:0]stripe=index>=576?2'd3:index>=384?2'd2:index>=192?2'd1:2'd0;
 assign w_write_valid=word_take&&state==K;
 assign w_write_bank=stripe_index[7:1];assign w_write_address={1'b0,stripe,index[0]};assign w_write_data=word_data[271:0];
 wire release_binding=release_owner==owner&&release_tag==tag;
 assign release_ready=loaded&&consumer_idle&&release_binding&&!qualified_parent_abort;
 assign ignored_release=!rst&&release_valid&&(!owner_valid||!release_binding);
 wire release_take=release_valid&&release_ready;
 qk_point_guard_r1 point_guard(.clk(clk),.rst(rst||qualified_parent_abort),
  .query_begin(launch),.query_scale_count(header_Q_words),.key_begin(launch&&!reuse_K),.key_scale_count(header_K_words),
  .a_valid(word_take&&state==Q),.a_ready(A_ready),.a_scale(word_data[287:256]),
  .w_valid(word_take&&state==K),.w_ready(W_ready),.w_scale(word_data[271:256]),
  .preferred_R($signed(owner[7:0])),.plan_valid(point_valid),.point_safe(point_safe),.minimum_R(minimum_R),.accepted_a(A_count),.accepted_w(W_count));
 always @(posedge clk)begin
  failed<=0;released<=0;
  if(rst)begin owner_valid<=0;state<=IDLE;Q_words<=0;K_words<=0;index<=0;retained<=0;publish_K<=0;reusing_K<=0;end
  else if(fault_now)begin
   failed<=1;failed_owner<=owner_valid?owner:header_owner;failed_tag<=owner_valid?tag:header_tag;
   failed_code<=cancel_hit?8'h04:qualified_parent_abort?8'h05:word_bad?8'hd1:point_bad?8'hd2:geometry_good&&reuse_K?8'hd3:8'hd0;
   owner_valid<=0;state<=IDLE;index<=0;retained<=0;publish_K<=0;reusing_K<=0;
  end else if(launch)begin
   owner_valid<=1;owner<=header_owner;tag<=header_tag;Q_words<=header_Q_words;K_words<=header_K_words;index<=0;
   publish_K<=K_mode==FILL;reusing_K<=reuse_K;
   state<=reuse_K?Q:CLEAR;
   if(!reuse_K)retained<=0;
   if(K_mode==FILL)begin K_id<=header_K_id;K_scope<=header_K_scope;end
  end else if(owner_valid)begin
   if(preload_clear)state<=Q;
   if(word_take)begin
    if(state==Q&&index==Q_words-1'b1)begin state<=reusing_K?CHECK:K;index<=0;end
    else if(state==K&&index==K_words-1'b1)begin state<=CHECK;index<=0;end
    else index<=index+1'b1;
   end
   if(state==CHECK&&point_valid&&point_safe&&(!publish_K||preload_w_idle))begin
    state<=READY;
    if(publish_K)retained<=1;
   end
   if(release_take)begin owner_valid<=0;state<=IDLE;released<=1;end
  end else if(retire_K_take)retained<=0;
 end
 `ifndef SYNTHESIS
 always @(posedge clk)if(!rst)begin
  if((x_write_valid||w_write_valid)&&(!preload_ready||!zero_initialized||fault_now))$fatal(1,"QK RAM write without safe accepted load");
  if(reusing_K&&(w_write_valid||preload_clear))$fatal(1,"reuse overwrote persistent K");
  if(loaded&&publish_K&&!resident_K_valid)$fatal(1,"resident data published without lease");
  if(x_write_valid&&w_write_valid)$fatal(1,"two QK RAM claimants");
  if(loaded&&(!point_valid||!point_safe||A_count!=Q_words||W_count!=K_words))$fatal(1,"QK data exposed without exact scale prescan counts");
  if(w_write_valid&&(w_write_bank>=96||w_write_address>7))$fatal(1,"QK bank mapping escaped persistent namespace");
  if(released&&owner_valid)$fatal(1,"released QK owner retained");
 end
 `endif
endmodule
