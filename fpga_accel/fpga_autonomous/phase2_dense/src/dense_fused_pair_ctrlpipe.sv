`timescale 1ns/1ps
// Streaming two-matrix primitive: X*Wup -> bias/PWL/D4 resident B -> B*Wdown.
// One physical integer/FP engine reused for both matrices; original Q8 bytes.
// Inputs are transport streams, not a PS/network driver. Final output is the
// raw second matrix (no down bias, residual, LayerNorm, or model-quality claim).
module dense_fused_pair_ctrlpipe(
 input wire clk,input wire rst,input wire command_valid,output wire command_ready,
 input wire[8:0]command_m,input wire[13:0]command_k,input wire[13:0]command_hidden,input wire[13:0]command_n,
 input wire[13:0]command_id,input wire command_gelu,input wire command_bias_enable,
 input wire[127:0]x_data,input wire x_valid,output wire x_ready,
 input wire[127:0]bias_data,input wire bias_valid,output wire bias_ready,
 input wire[511:0]weight_data,input wire[3:0]weight_valid,output wire[3:0]weight_ready,
 output reg matrix_phase=0,output wire[127:0]output_data,output wire output_valid,input wire output_ready,
 output reg result_valid=0,input wire result_ready,output reg[2:0]result_status=0,
 output reg[63:0]cycles=0,output reg[63:0]x_bytes=0,output reg[63:0]bias_bytes=0,
 output reg[255:0]weight_bytes=0,output reg[63:0]output_bytes=0,output wire[1:0]cache_slots);
 localparam IDLE=0,CONFIG=1,ARM=2,LOAD=3,LAUNCH_UP=4,RUN_UP=5,LAUNCH_DOWN=6,RUN_DOWN=7,GEOMETRY=8,CHECK_CAPACITY=9;
 reg[8:0]rows_left=0;reg[13:0]up_left=0,down_left=0;reg[3:0]row_mod=0;reg[14:0]capacity=0;
 reg[3:0]state=IDLE;reg clear_pipeline=0;wire unit_rst=rst||clear_pipeline;
 reg[8:0]m=0,gin=0,gout=0;reg[13:0]hidden=0,n=0,rid=0;reg[5:0]mb=0;
 reg[6:0]up_nt=0,down_nt=0;reg gelu=0,use_bias=0;
 reg configure=0,load_start=0,compute_start=0,post_start=0,store_start=0;
 wire config_valid,config_error,cache_busy,load_done,load_error,emit_done,emit_error,store_done,store_error;
 wire[2888:0]xc;wire xc_valid,xc_ready;
 wire[320:0]packet;wire packet_valid,packet_ready;
 wire post_busy,post_done,post_error;wire[31:0]post_raw,post_kept,post_packets;
 wire[8:0]kg=matrix_phase?gout:gin;wire[6:0]nt=matrix_phase?down_nt:up_nt;
 wire[31:0]weight_groups=nt*kg;
 wire[29000:0]ec;wire ec_valid,ec_ready,join_done;
 wire engine_command_ready;reg issue_commands=0;reg[15:0]next_tag=0;
 wire[3839:0]engine_data;wire engine_valid,engine_ready,engine_last,engine_has_data,engine_error;
 wire[8:0]engine_address;wire[15:0]engine_tag;
 wire[127:0]serialized;wire serialized_valid,serialized_ready,serialize_done,numeric_error,protocol_error;
 reg join_finished=0,serialize_finished=0,post_finished=0,store_finished=0;
 wire poison=(state==RUN_UP)&&(numeric_error||protocol_error);
 d4_dual_region_cache cache(clk,unit_rst,configure,m,gin,gout,rid,poison,config_valid,config_error,cache_busy,cache_slots,
   load_start,x_data,x_valid,x_ready,load_done,load_error,compute_start,matrix_phase,nt,
   xc,xc_valid,xc_ready,emit_done,emit_error,store_start,packet,packet_valid,packet_ready,store_done,store_error);
 dense_weight_join_v2 joiner(clk,unit_rst,compute_start,weight_groups,mb,weight_data,weight_valid,weight_ready,
   xc,xc_valid,xc_ready,ec,ec_valid,ec_ready,join_done);
 dense_tile_engine_vision engine(clk,unit_rst,issue_commands,engine_command_ready,mb,kg,next_tag,
   ec,ec_valid,ec_ready,engine_data,engine_valid,engine_ready,engine_address,engine_tag,engine_last,engine_has_data,engine_error);
 dense_result_words serializer(clk,unit_rst,compute_start,mb,nt,engine_data,engine_valid,engine_ready,
   engine_address,engine_tag,engine_last,engine_has_data,engine_error,serialized,serialized_valid,serialized_ready,
   serialize_done,numeric_error,protocol_error);
 wire post_raw_ready;
 dense_post_d4 post(clk,unit_rst,post_start,m,hidden,rid,gelu,use_bias,bias_data,bias_valid,bias_ready,
   serialized,serialized_valid&&!matrix_phase,post_raw_ready,packet,packet_valid,packet_ready,
   post_busy,post_done,post_error,post_raw,post_kept,post_packets);
 assign output_data=serialized;assign output_valid=serialized_valid&&matrix_phase;
 assign serialized_ready=matrix_phase?output_ready:post_raw_ready;
 assign command_ready=state==IDLE&&!result_valid;
 
 wire[8:0]requested_gin=command_k>>5,requested_gout=command_hidden>>5;
 wire shape_ok=command_m>=1&&command_m<=352&&command_k>=128&&command_k<=9728&&command_k[6:0]==0&&
   command_hidden>=128&&command_hidden<=9728&&command_hidden[6:0]==0&&command_n>=1&&command_n<=9728;
 integer p;
 always @(posedge clk)begin
   configure<=0;load_start<=0;compute_start<=0;post_start<=0;store_start<=0;clear_pipeline<=0;
   if(rst)begin
     state<=IDLE;rows_left<=0;up_left<=0;down_left<=0;row_mod<=0;capacity<=0;matrix_phase<=0;result_valid<=0;result_status<=0;cycles<=0;
     m<=0;gin<=0;gout<=0;hidden<=0;n<=0;rid<=0;mb<=0;up_nt<=0;down_nt<=0;gelu<=0;use_bias<=0;
     configure<=0;load_start<=0;compute_start<=0;post_start<=0;store_start<=0;clear_pipeline<=0;issue_commands<=0;next_tag<=0;
     join_finished<=0;serialize_finished<=0;post_finished<=0;store_finished<=0;
     x_bytes<=0;bias_bytes<=0;weight_bytes<=0;output_bytes<=0;
   end else begin
     if(result_valid&&result_ready)result_valid<=0;
     if(state!=IDLE)cycles<=cycles+1'b1;
     if(x_valid&&x_ready)x_bytes<=x_bytes+16;
     if(bias_valid&&bias_ready)bias_bytes<=bias_bytes+16;
     for(p=0;p<4;p=p+1)if(weight_valid[p]&&weight_ready[p])weight_bytes[p*64+:64]<=weight_bytes[p*64+:64]+16;
     if(output_valid&&output_ready)output_bytes<=output_bytes+16;
     if(join_done)join_finished<=1;if(serialize_done)serialize_finished<=1;
     if(post_done)post_finished<=1;if(store_done)store_finished<=1;
     if(compute_start)begin next_tag<=0;issue_commands<=1;end
     else if(issue_commands&&engine_command_ready)begin
       if(next_tag==nt-1'b1)issue_commands<=0;else next_tag<=next_tag+1'b1;
     end
     case(state)
       IDLE:if(command_valid&&command_ready)begin
         cycles<=0;x_bytes<=0;bias_bytes<=0;weight_bytes<=0;output_bytes<=0;matrix_phase<=0;result_status<=0;
         m<=command_m;gin<=requested_gin;gout<=requested_gout;hidden<=command_hidden;n<=command_n;
         rid<=command_id;mb<=0;up_nt<=0;down_nt<=0;rows_left<=command_m;up_left<=command_hidden;down_left<=command_n;row_mod<=0;capacity<=0;
         gelu<=command_gelu;use_bias<=command_bias_enable;
         join_finished<=0;serialize_finished<=0;post_finished<=0;store_finished<=0;
         if(!shape_ok)begin result_valid<=1;result_status<=1;end else state<=GEOMETRY;
       end
       // Iterative ceil divisions and capacity sum replace the long constant
       // divide -> multiply -> compare command path. No timing exceptions.
       GEOMETRY:begin
         if(rows_left!=0)begin
           rows_left<=rows_left-1'b1;
           if(row_mod==0)begin mb<=mb+1'b1;capacity<=capacity+{1'b0,gin}+{1'b0,gout};end
           if(row_mod==9)row_mod<=0;else row_mod<=row_mod+1'b1;
         end
         if(up_left!=0)begin up_left<=up_left>96?up_left-96:0;up_nt<=up_nt+1'b1;end
         if(down_left!=0)begin down_left<=down_left>96?down_left-96:0;down_nt<=down_nt+1'b1;end
         if(rows_left==0&&up_left==0&&down_left==0)state<=CHECK_CAPACITY;
       end
       CHECK_CAPACITY:begin
         if(capacity>5760)begin result_valid<=1;result_status<=1;state<=IDLE;end else state<=CONFIG;
       end
       CONFIG:begin configure<=1;state<=ARM;end
       ARM:begin load_start<=1;post_start<=1;state<=LOAD;end
       LOAD:if(load_done)begin
         if(load_error||!config_valid||config_error)begin result_valid<=1;result_status<=2;clear_pipeline<=1;state<=IDLE;end
         else state<=LAUNCH_UP;
       end
       LAUNCH_UP:begin compute_start<=1;store_start<=1;state<=RUN_UP;end
       RUN_UP:if(join_finished&&serialize_finished&&post_finished&&store_finished)begin
         if(numeric_error||post_error||store_error||cache_slots!=3||protocol_error||emit_error)begin
           result_valid<=1;result_status<=protocol_error||(emit_error&&!numeric_error)?3:2;clear_pipeline<=1;state<=IDLE;
         end else begin
           matrix_phase<=1;join_finished<=0;serialize_finished<=0;state<=LAUNCH_DOWN;
         end
       end
       LAUNCH_DOWN:begin compute_start<=1;state<=RUN_DOWN;end
       RUN_DOWN:if(join_finished&&serialize_finished)begin
         result_valid<=1;result_status<=protocol_error||emit_error?3:numeric_error?2:0;clear_pipeline<=protocol_error||emit_error||numeric_error;state<=IDLE;
       end
       default:state<=IDLE;
     endcase
   end
 end
endmodule



