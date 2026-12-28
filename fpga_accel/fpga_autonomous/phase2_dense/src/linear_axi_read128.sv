`timescale 1ns/1ps
// Bounded, in-order ID0 linear reader. Reservation includes issued beats,
// buffered beats and the output register; downstream stalls cannot overflow.
// One 128-bit beat/cycle; <=8 outstanding <=64-beat bursts, no 4KiB crossing.
module linear_axi_read128 #(
 parameter integer DEPTH=256,AW=8,MAX_BURST=64,OUTSTANDING=8
)(input wire clk,input wire rst,input wire start,input wire[63:0]base,
 input wire[31:0]words,output reg busy=0,output reg done=0,output reg error=0,
 output reg[63:0]bytes_read=0,
 output wire[63:0]araddr,output wire[7:0]arlen,output wire[2:0]arsize,
 output wire[1:0]arburst,output wire arvalid,input wire arready,
 input wire[127:0]rdata,input wire[1:0]rresp,input wire rlast,input wire rvalid,output wire rready,
 output reg[127:0]data_out,output reg valid_out=0,input wire ready_out);
 (* ram_style="block" *)reg[127:0]mem[0:DEPTH-1];
 reg[AW-1:0]wp=0,rp=0;reg[AW:0]count=0;
 reg[31:0]issue_left=0,consume_left=0;reg[63:0]next_addr=0;
 reg[AW:0]reserved=0;
 reg[6:0]lengths[0:7];reg[2:0]lpw=0,lpr=0;reg[3:0]pending=0;reg[6:0]response_beat=0;
 wire[8:0]page_words=9'd256-{1'b0,next_addr[11:4]};
 wire[31:0]burst_cap=issue_left<MAX_BURST?issue_left:MAX_BURST;
 wire[6:0]burst_words=burst_cap<page_words?burst_cap[6:0]:page_words[6:0];
 // Register AR selection so VALID/address/length remain stable under a stall.
 reg ar_hold=0;reg[63:0]hold_addr=0;reg[6:0]hold_words=0;
 assign araddr=hold_addr;assign arlen=hold_words-1'b1;
 assign arsize=3'd4;assign arburst=2'b01;assign arvalid=ar_hold;
 wire ar_take=arvalid&&arready;
 wire pop=valid_out&&ready_out;
 wire refill=(!valid_out||ready_out)&&(count!=0);
 assign rready=busy&&(pending!=0)&&(count<DEPTH);
 wire push=rready&&rvalid;
 wire response_end=push&&(response_beat==lengths[lpr]-1'b1);
 always @(posedge clk)begin
   done<=0;
   if(rst)begin
     busy<=0;done<=0;error<=0;bytes_read<=0;valid_out<=0;
     wp<=0;rp<=0;count<=0;reserved<=0;issue_left<=0;consume_left<=0;
     next_addr<=0;ar_hold<=0;lpw<=0;lpr<=0;pending<=0;response_beat<=0;
   end else if(start&&!busy)begin
     busy<=words!=0;done<=words==0;error<=base[3:0]!=0;bytes_read<=0;
     valid_out<=0;wp<=0;rp<=0;count<=0;reserved<=0;
     issue_left<=words;consume_left<=words;next_addr<=base;ar_hold<=0;
     lpw<=0;lpr<=0;pending<=0;response_beat<=0;
   end else if(busy)begin
     if(!ar_hold&&issue_left!=0&&pending<OUTSTANDING&&reserved+burst_words<=DEPTH)begin
       ar_hold<=1;hold_addr<=next_addr;hold_words<=burst_words;
     end
     if(ar_take)begin
       ar_hold<=0;issue_left<=issue_left-hold_words;next_addr<=next_addr+(hold_words<<4);
       lengths[lpw]<=hold_words;lpw<=lpw+1'b1;
     end
     case({ar_take,response_end})2'b10:pending<=pending+1'b1;2'b01:pending<=pending-1'b1;default:;endcase
     if(push)begin
       mem[wp]<=rdata;wp<=wp+1'b1;bytes_read<=bytes_read+16;
       if(rresp!=0||rlast!=(response_beat==lengths[lpr]-1'b1))error<=1;
       if(response_end)begin response_beat<=0;lpr<=lpr+1'b1;end else response_beat<=response_beat+1'b1;
     end
     if(!valid_out||ready_out)begin
       valid_out<=count!=0;
       if(count!=0)begin data_out<=mem[rp];rp<=rp+1'b1;end
     end
     case({push,refill})2'b10:count<=count+1'b1;2'b01:count<=count-1'b1;default:;endcase
     if(ar_take||pop)reserved<=reserved+(ar_take?hold_words:0)-(pop?1:0);
     if(pop)begin
       consume_left<=consume_left-1'b1;
       if(consume_left==1)begin busy<=0;done<=1;valid_out<=0;end
     end
   end
 end
 initial if(DEPTH!=(1<<AW)||OUTSTANDING>8||OUTSTANDING<1||MAX_BURST>64||MAX_BURST<1||DEPTH<MAX_BURST)
   $fatal(1,"unsupported linear AXI reader parameters");
endmodule
