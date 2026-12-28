`timescale 1ns/1ps
// Ordered ID0 writer with <=8 outstanding B responses. A whole burst is
// buffered BEFORE AW is offered: writes cannot monopolize the interconnect
// while their source waits for unrelated DDR reads. One W beat/cycle.
module linear_axi_write128_pipe #(
 parameter integer DEPTH=512,AB=9,MAX_BURST=64,OUTSTANDING=8
)(input wire clk,input wire rst,input wire start,input wire[63:0]base,input wire[31:0]words,
 output reg busy=0,output reg done=0,output reg error=0,output reg[63:0]bytes_written=0,
 output wire[63:0]awaddr,output wire[7:0]awlen,output wire[2:0]awsize,
 output wire[1:0]awburst,output wire awvalid,input wire awready,
 output wire[127:0]wdata,output wire[15:0]wstrb,output wire wlast,output wire wvalid,input wire wready,
 input wire[1:0]bresp,input wire bvalid,output wire bready,
 input wire[127:0]data_in,input wire valid_in,output wire ready_in);
 (* ram_style="block" *)reg[127:0]mem[0:DEPTH-1];
 reg[AB-1:0]wp=0,rp=0;reg[AB:0]count=0,buffered=0,reserved=0;
 reg[127:0]front;reg front_valid=0;
 reg[31:0]input_left=0,issue_left=0,write_left=0;reg[63:0]next_addr=0;
 reg aw_hold=0;reg[63:0]hold_addr=0;reg[6:0]hold_words=0;
 reg[6:0]lengths[0:7];reg[2:0]lpw=0,lpr=0;reg[3:0]data_pending=0,response_pending=0;
 reg[6:0]beat=0;
 wire[8:0]page_words=9'd256-{1'b0,next_addr[11:4]};
 wire[31:0]cap=issue_left<MAX_BURST?issue_left:MAX_BURST;
 wire[6:0]burst_words=cap<page_words?cap[6:0]:page_words[6:0];
 assign awaddr=hold_addr;assign awlen=hold_words-1'b1;assign awsize=4;assign awburst=1;
 assign awvalid=aw_hold;
 assign wdata=front;assign wstrb=16'hffff;
 assign wvalid=busy&&data_pending!=0&&front_valid;
 assign wlast=beat==lengths[lpr]-1'b1;
 assign bready=busy&&response_pending!=0;
 assign ready_in=busy&&input_left!=0&&count<DEPTH;
 wire aw_take=awvalid&&awready,w_take=wvalid&&wready,b_take=bvalid&&bready;
 wire push=valid_in&&ready_in;
 wire refill=(!front_valid||w_take)&&count!=0;
 wire w_end=w_take&&wlast;
 always @(posedge clk)begin
   done<=0;
   if(rst)begin
     busy<=0;done<=0;error<=0;bytes_written<=0;wp<=0;rp<=0;count<=0;buffered<=0;reserved<=0;
     front_valid<=0;input_left<=0;issue_left<=0;write_left<=0;next_addr<=0;aw_hold<=0;
     lpw<=0;lpr<=0;data_pending<=0;response_pending<=0;beat<=0;
   end else if(start&&!busy)begin
     busy<=words!=0;done<=words==0;error<=base[3:0]!=0;bytes_written<=0;
     wp<=0;rp<=0;count<=0;buffered<=0;reserved<=0;front_valid<=0;
     input_left<=words;issue_left<=words;write_left<=words;next_addr<=base;aw_hold<=0;
     lpw<=0;lpr<=0;data_pending<=0;response_pending<=0;beat<=0;
   end else if(busy)begin
     if(push)begin mem[wp]<=data_in;wp<=wp+1'b1;input_left<=input_left-1'b1;end
     if(!front_valid||w_take)begin
       front_valid<=count!=0;
       if(count!=0)begin front<=mem[rp];rp<=rp+1'b1;end
     end
     case({push,refill})2'b10:count<=count+1'b1;2'b01:count<=count-1'b1;default:;endcase
     case({push,w_take})2'b10:buffered<=buffered+1'b1;2'b01:buffered<=buffered-1'b1;default:;endcase
     if(!aw_hold&&issue_left!=0&&response_pending<OUTSTANDING&&buffered>=reserved+burst_words)begin
       aw_hold<=1;hold_addr<=next_addr;hold_words<=burst_words;
     end
     if(aw_take)begin
       aw_hold<=0;issue_left<=issue_left-hold_words;next_addr<=next_addr+(hold_words<<4);
       lengths[lpw]<=hold_words;lpw<=lpw+1'b1;
     end
     case({aw_take,w_end})2'b10:data_pending<=data_pending+1'b1;2'b01:data_pending<=data_pending-1'b1;default:;endcase
     case({aw_take,b_take})2'b10:response_pending<=response_pending+1'b1;2'b01:response_pending<=response_pending-1'b1;default:;endcase
     if(aw_take||w_take)reserved<=reserved+(aw_take?hold_words:0)-(w_take?1:0);
     if(w_take)begin
       bytes_written<=bytes_written+16;write_left<=write_left-1'b1;
       if(w_end)begin beat<=0;lpr<=lpr+1'b1;end else beat<=beat+1'b1;
     end
     if(b_take)begin
       if(bresp!=0)error<=1;
       if(response_pending==1&&!aw_hold&&issue_left==0&&write_left==0)begin busy<=0;done<=1;front_valid<=0;end
     end
   end
 end
 initial if(DEPTH!=(1<<AB)||MAX_BURST>64||MAX_BURST<1||OUTSTANDING>8||OUTSTANDING<1||DEPTH<MAX_BURST)
   $fatal(1,"unsupported pipelined writer geometry");
endmodule
