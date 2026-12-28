`timescale 1ns/1ps
// Double-buffered row state: an aborted working bank never becomes visible.
module pv_state_store #(parameter integer WIDTH=40,parameter integer LANES=16)(
 input wire clk,input wire rst,
 input wire command_valid,output wire command_ready,
 input wire [15:0]command_tag,input wire [15:0]command_head,
 input wire [1:0]command_step,input wire [9:0]command_words,
 input wire [7:0]command_radix,input wire command_read_only,
 input wire abort_request,input wire finish_request,
 input wire read_valid,output wire read_ready,
 input wire [15:0]read_tag,input wire [9:0]read_offset,
 output wire response_valid,input wire response_ready,
 output wire [15:0]response_tag,output wire [9:0]response_offset,
 output wire [LANES*WIDTH-1:0]response_values,
 input wire write_valid,output wire write_ready,
 input wire [15:0]write_tag,input wire [9:0]write_offset,
 input wire [LANES*WIDTH-1:0]write_values,
 output reg done=0,output reg committed=0,output reg failed=0,output reg [3:0]error_code=0,
 output wire busy,
 output reg front_valid=0,output reg [15:0]front_head=0,
 output reg [1:0]front_step=0,output reg [9:0]front_words=0,output reg [7:0]front_radix=0
);
 (* ram_style="block" *)reg [LANES*WIDTH-1:0]memory[0:79];
 reg active=0,front_slot=0,read_zero=0,read_only=0;
 reg [15:0]tag=0,head=0;reg [1:0]step=0;reg [9:0]words=0,read_count=0,write_count=0;
 reg [7:0]radix=0;
 reg q0_valid=0,q1_valid=0,q0_zero=0;
 reg [LANES*WIDTH-1:0]q0_raw,q1_values;
 reg [15:0]q0_tag,q1_tag;reg [9:0]q0_offset,q1_offset;
 wire shape_ok=command_words!=0&&command_words<=640&&command_words%64==0;
 wire same_front=front_valid&&command_head==front_head&&command_words==front_words&&command_radix==front_radix;
 wire sequence_ok=command_read_only?(same_front&&command_step==front_step):
   ((command_step==0)||(same_front&&front_step!=3&&command_step==front_step+1'b1));
 wire bad_read=active&&read_valid&&(read_tag!=tag||read_offset!=read_count||read_count>=words||read_offset%LANES!=0);
 wire bad_write=active&&write_valid&&(read_only||write_tag!=tag||write_offset!=write_count||write_count>=words||write_offset%LANES!=0);
 wire bad_finish=active&&finish_request&&(read_count!=words||write_count!=(read_only?0:words)||q0_valid||q1_valid);
 wire fault=bad_read||bad_write||bad_finish;
 wire advance1=!q1_valid||response_ready;
 wire advance0=!q0_valid||advance1;
 wire read_fire=read_valid&&read_ready;
 wire write_fire=write_valid&&write_ready;
 wire [6:0]read_address=(front_slot?7'd40:7'd0)+(read_offset/16);
 wire [6:0]write_address=(front_slot?7'd0:7'd40)+(write_offset/16);
 assign command_ready=!active&&!rst;
 assign busy=active;
 assign read_ready=active&&advance0&&!fault&&!abort_request&&!rst;
 assign write_ready=active&&!read_only&&!fault&&!abort_request&&!rst;
 assign response_valid=active&&q1_valid&&!fault&&!abort_request&&!rst;
 assign response_values=q1_values;assign response_tag=q1_tag;assign response_offset=q1_offset;
 always @(posedge clk)begin
   if(read_fire)q0_raw<=memory[read_address];
   if(write_fire)memory[write_address]<=write_values;
 end
 always @(posedge clk)begin
   done<=0;committed<=0;failed<=0;
   if(rst)begin
     active<=0;front_valid<=0;front_slot<=0;q0_valid<=0;q1_valid<=0;error_code<=0;
     read_count<=0;write_count<=0;
   end else if(active&&(fault||abort_request))begin
     active<=0;q0_valid<=0;q1_valid<=0;failed<=1;
     error_code<=abort_request?5:bad_read?2:bad_write?3:4;
   end else if(command_valid&&command_ready)begin
     if(!shape_ok||!sequence_ok)begin failed<=1;error_code<=1;end
     else begin
       active<=1;tag<=command_tag;head<=command_head;step<=command_step;words<=command_words;
       radix<=command_radix;read_only<=command_read_only;read_zero<=!command_read_only&&command_step==0;
       read_count<=0;write_count<=0;q0_valid<=0;q1_valid<=0;error_code<=0;
     end
   end else if(active)begin
     if(advance1)begin
       q1_valid<=q0_valid;
       if(q0_valid)begin q1_values<=q0_zero?{LANES*WIDTH{1'b0}}:q0_raw;q1_tag<=q0_tag;q1_offset<=q0_offset;end
     end
     if(advance0)begin
       q0_valid<=read_fire;
       if(read_fire)begin q0_tag<=read_tag;q0_offset<=read_offset;q0_zero<=read_zero;end
     end
     if(read_fire)read_count<=read_count+LANES;
     if(write_fire)write_count<=write_count+LANES;
     if(finish_request)begin
       active<=0;done<=1;
       if(!read_only)begin
         front_slot<=!front_slot;front_valid<=1;front_head<=head;front_step<=step;
         front_words<=words;front_radix<=radix;committed<=1;
       end
     end
   end
 end
 initial begin
   if((WIDTH!=32&&WIDTH!=40)||LANES!=16)$fatal(1,"qualified state layout");
 end
endmodule
