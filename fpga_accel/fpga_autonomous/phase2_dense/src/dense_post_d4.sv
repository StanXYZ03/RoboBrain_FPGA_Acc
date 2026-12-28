`timescale 1ns/1ps
// Candidate fused V3 padded-Y -> bias -> PWL -> rational D4 stream.
// Biases are loaded once per command, then read synchronously at 4/cycle.
// Padding rows and N-tail groups are drained without entering arithmetic.
// This module does not write DDR, implement residuals, or claim model quality.
module dense_post_d4(
 input wire clk,input wire rst,input wire start,input wire[8:0]m_in,input wire[13:0]n_in,
 input wire[13:0]request_id_in,input wire gelu_in,input wire bias_enable_in,
 input wire[127:0]bias_data,input wire bias_valid,output wire bias_ready,
 input wire[127:0]raw_data,input wire raw_valid,output wire raw_ready,
 output wire[320:0]packet_data,output wire packet_valid,input wire packet_ready,
 output reg busy=0,output reg done=0,output reg error=0,
 output reg[31:0]raw_words=0,output reg[31:0]kept_words=0,output reg[31:0]packet_count=0);
 reg[8:0]m=0,padded_m=0,groups=0,row=0;reg[6:0]ntiles=0,nt=0;
 reg[4:0]word_in_row=0;reg[13:0]rid=0;reg gelu=0,use_bias=0,loading_bias=0,raw_done=0;
 reg[11:0]bias_ptr=0,bias_words=0;reg[31:0]target_packets=0;
 (* ram_style="block" *)reg[127:0]bias_mem[0:2431];
 wire valid_shape=m_in>=1&&m_in<=352&&n_in>=128&&n_in<=9728&&n_in[6:0]==0;
 wire[8:0]absolute_group=nt*3+word_in_row[4:3];
 wire keep=row<m&&absolute_group<groups;
 reg stage_valid=0;reg[127:0]stage_raw,stage_bias;reg[34:0]stage_meta;
 wire bias_add_ready,bias_add_valid,nonlinear_ready;wire[127:0]biased;wire[34:0]biased_meta;
 wire stage_ready=!stage_valid||bias_add_ready;
 assign bias_ready=busy&&loading_bias&&!rst;
 assign raw_ready=busy&&!loading_bias&&!raw_done&&(!keep||stage_ready)&&!rst;
 wire take=raw_valid&&raw_ready;
 wire[11:0]bias_address=nt*24+word_in_row;
 wire protocol_error;
 wire[320:0]arithmetic_packet;wire arithmetic_valid;
 assign packet_data=arithmetic_packet;assign packet_valid=arithmetic_valid&&busy&&!rst;
 bias4_add bias_add(clk,rst,stage_raw,stage_bias,use_bias,stage_meta,stage_valid&&busy,bias_add_ready,
   biased,biased_meta,bias_add_valid,nonlinear_ready);
 activation_d4_stream nonlinear(clk,rst,biased,biased_meta[31:0],biased_meta[32],biased_meta[33],biased_meta[34],
   bias_add_valid&&busy,nonlinear_ready,arithmetic_packet,arithmetic_valid,packet_ready&&busy,protocol_error);
 always @(posedge clk)begin
   done<=0;
   if(rst)begin
     busy<=0;done<=0;error<=0;stage_valid<=0;loading_bias<=0;raw_done<=0;
     m<=0;padded_m<=0;groups<=0;row<=0;ntiles<=0;nt<=0;word_in_row<=0;rid<=0;gelu<=0;use_bias<=0;
     bias_ptr<=0;bias_words<=0;target_packets<=0;raw_words<=0;kept_words<=0;packet_count<=0;
   end else if(start&&!busy)begin
     busy<=valid_shape;done<=!valid_shape;error<=!valid_shape;stage_valid<=0;loading_bias<=bias_enable_in&&valid_shape;
     raw_done<=0;m<=m_in;padded_m<=((m_in+9)/10)*10;groups<=n_in>>5;ntiles<=(n_in+95)/96;
     row<=0;nt<=0;word_in_row<=0;rid<=request_id_in;gelu<=gelu_in;use_bias<=bias_enable_in;
     bias_ptr<=0;bias_words<=n_in>>2;target_packets<=m_in*(n_in>>5);raw_words<=0;kept_words<=0;packet_count<=0;
   end else if(busy)begin
     if(start||protocol_error)error<=1;
     if(bias_valid&&bias_ready)begin
       bias_mem[bias_ptr]<=bias_data;
       if(bias_ptr==bias_words-1'b1)loading_bias<=0;else bias_ptr<=bias_ptr+1'b1;
     end
     if(stage_ready)begin
       stage_valid<=take&&keep;
       if(take&&keep)begin
         stage_raw<=raw_data;stage_bias<=use_bias?bias_mem[bias_address]:128'b0;
         stage_meta<={gelu,word_in_row[2:0]==7,word_in_row[2:0]==0,rid,absolute_group,row};
       end
     end
     if(take)begin
       raw_words<=raw_words+1'b1;if(keep)kept_words<=kept_words+1'b1;
       if(word_in_row==23)begin
         word_in_row<=0;
         if(row==padded_m-1'b1)begin row<=0;if(nt==ntiles-1'b1)raw_done<=1;else nt<=nt+1'b1;end
         else row<=row+1'b1;
       end else word_in_row<=word_in_row+1'b1;
     end
     if(packet_valid&&packet_ready)begin
       packet_count<=packet_count+1'b1;
       if(arithmetic_packet[320]||packet_count>=target_packets)error<=1;
     end
     if(raw_done&&packet_count==target_packets)begin busy<=0;done<=1;stage_valid<=0;end
   end
 end
endmodule
