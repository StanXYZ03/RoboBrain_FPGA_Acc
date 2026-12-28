`timescale 1ns/1ps
// Isolated internal adapter. Outputs feed local scratch/merge logic, not a
// committed model tensor. merge_complete is the downstream full-result ack.
module stream_retire_bridge #(parameter integer LANES=16)(
 input wire clk,input wire rst,
 input wire command_valid,output wire command_ready,
 input wire [15:0]command_tag,input wire [9:0]command_words,
 input wire abort_request,
 input wire [LANES*40-1:0]input_values,input wire [7:0]input_radix,
 input wire [15:0]input_tag,input wire [9:0]input_offset,
 input wire input_valid,output wire input_ready,
 output wire [LANES*32-1:0]output_values,output wire [15:0]output_tag,
 output wire [9:0]output_offset,output wire output_valid,input wire output_ready,
 input wire merge_complete,input wire [15:0]merge_tag,
 output reg done=0,output reg failed=0,output wire busy
);
 reg active=0,flush=1;reg [15:0]tag=0;
 reg [9:0]words=0,accepted=0,delivered=0;
 reg [LANES*32-1:0]fifo[0:1];reg head=0,tail=0;reg [1:0]count=0;
 wire [LANES-1:0]reads,writes,valid_numbers,valid_tags;
 wire [LANES*32-1:0]converted;
 wire pop=output_valid&&output_ready;
 wire room=(count<2)||pop;
 wire input_bad=active&&input_valid&&(input_tag!=tag||input_offset!=accepted||accepted>=words);
 wire feed=active&&!flush&&input_valid&&!input_bad;
 wire push=(&writes)&&active&&!flush;
 wire skew=((|reads)&&!(&reads))||((|writes)&&!(&writes));
 wire number_bad=push&&(!(&valid_numbers)||!(&valid_tags));
 assign input_ready=active&&!flush&&!input_bad&&(&reads);
 assign command_ready=!active&&!flush;
 assign busy=active||flush;
 assign output_values=fifo[head];assign output_tag=tag;assign output_offset=delivered;
 assign output_valid=active&&!flush&&(count!=0);
 genvar lane;
 generate for(lane=0;lane<LANES;lane=lane+1)begin:C
   wire [159:0]packet={27'b0,tag,input_values[lane*40+:40],input_radix,69'b0};
   wire [63:0]result;
   fixed_scale_epilogue convert(.ap_clk(clk),.ap_rst(rst||flush),
     .input_r_dout(packet),.input_r_empty_n(feed),.input_r_read(reads[lane]),
     .output_r_din(result),.output_r_full_n(room&&active&&!flush),.output_r_write(writes[lane]));
   assign converted[lane*32+:32]=result[31:0];
   assign valid_numbers[lane]=result[40];assign valid_tags[lane]=(result[56:41]==tag);
 end endgenerate
 always @(posedge clk)begin
   done<=0;failed<=0;flush<=0;
   if(rst)begin active<=0;flush<=1;count<=0;head<=0;tail<=0;accepted<=0;delivered<=0;end
   else if(active&&(abort_request||input_bad||skew||number_bad))begin
     active<=0;flush<=1;count<=0;head<=0;tail<=0;failed<=1;
   end else begin
     if(command_valid&&command_ready)begin
       if(command_words==0||command_words>640||command_words%LANES!=0)begin failed<=1;end
       else begin
         active<=1;flush<=1;tag<=command_tag;words<=command_words;accepted<=0;delivered<=0;
         count<=0;head<=0;tail<=0;
       end
     end
     if(active&&!flush)begin
       if(feed&&(&reads))accepted<=accepted+LANES;
       if(push)begin fifo[tail]<=converted;tail<=!tail;end
       if(pop)begin head<=!head;delivered<=delivered+LANES;end
       case({push,pop})2'b10:count<=count+1'b1;2'b01:count<=count-1'b1;default:begin end endcase
       if(merge_complete)begin
         if(merge_tag!=tag||accepted!=words||delivered!=words||count!=0)begin
           failed<=1;active<=0;flush<=1;count<=0;
         end else begin done<=1;active<=0;end
       end
     end
   end
 end
 initial begin if(LANES<1||LANES>32||64%LANES!=0)$fatal(1,"unsupported lane count");end
endmodule
