`timescale 1ns/1ps
// Finite, conservative single-outstanding linear writer. Response latency is
// exposed in cycle measurements; no ideal DDR throughput claim is implied.
module linear_axi_write128 #(
 parameter integer MAX_BURST=64
)(input wire clk,input wire rst,input wire start,input wire[63:0]base,input wire[31:0]words,
 output reg busy=0,output reg done=0,output reg error=0,output reg[63:0]bytes_written=0,
 output wire[63:0]awaddr,output wire[7:0]awlen,output wire[2:0]awsize,
 output wire[1:0]awburst,output wire awvalid,input wire awready,
 output wire[127:0]wdata,output wire[15:0]wstrb,output wire wlast,output wire wvalid,input wire wready,
 input wire[1:0]bresp,input wire bvalid,output wire bready,
 input wire[127:0]data_in,input wire valid_in,output wire ready_in);
 localparam IDLE=0,ADDR=1,DATA=2,RESP=3;
 reg[1:0]state=IDLE;reg[63:0]addr=0;reg[31:0]remaining=0;reg[6:0]length=0,beat=0;
 wire[8:0]page_words=9'd256-{1'b0,addr[11:4]};
 wire[31:0]cap=remaining<MAX_BURST?remaining:MAX_BURST;
 wire[6:0]next_length=cap<page_words?cap[6:0]:page_words[6:0];
 assign awaddr=addr;assign awlen=length-1'b1;assign awsize=4;assign awburst=1;
 assign awvalid=busy&&state==ADDR;
 assign wdata=data_in;assign wstrb=16'hffff;assign wlast=beat==length-1'b1;
 assign wvalid=busy&&state==DATA&&valid_in;assign ready_in=busy&&state==DATA&&wready;
 assign bready=busy&&state==RESP;
 always @(posedge clk)begin
   done<=0;
   if(rst)begin busy<=0;done<=0;error<=0;bytes_written<=0;state<=IDLE;addr<=0;remaining<=0;length<=0;beat<=0;end
   else if(start&&!busy)begin
     busy<=words!=0;done<=words==0;error<=base[3:0]!=0;bytes_written<=0;
     addr<=base;remaining<=words;state<=IDLE;beat<=0;
   end else if(busy)case(state)
     IDLE:begin length<=next_length;beat<=0;state<=ADDR;end
     ADDR:if(awready)state<=DATA;
     DATA:if(wvalid&&wready)begin
       bytes_written<=bytes_written+16;
       if(wlast)begin remaining<=remaining-length;addr<=addr+(length<<4);state<=RESP;end else beat<=beat+1'b1;
     end
     RESP:if(bvalid)begin
       if(bresp!=0)error<=1;
       if(remaining==0)begin busy<=0;done<=1;state<=IDLE;end else state<=IDLE;
     end
   endcase
 end
 initial if(MAX_BURST>64||MAX_BURST<1)$fatal(1,"writer burst bounds");
endmodule
