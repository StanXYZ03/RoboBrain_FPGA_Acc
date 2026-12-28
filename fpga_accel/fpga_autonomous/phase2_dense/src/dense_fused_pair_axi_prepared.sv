`timescale 1ns/1ps
// Six AXI128 masters for the fused two-matrix primitive (5 read / 1 write).
// R0 reads X then bias; R1..4 read up then down weights. Intermediate Y and
// generated D4 B have no DDR transaction. No PS interconnect/register block.
// read_bases: X,bias,upW0..3,downW0..3, each64bit. All memory is caller-owned.
module dense_fused_pair_axi_prepared(
 input wire clk,input wire rst,input wire command_valid,output wire command_ready,
 input wire[8:0]command_m,input wire[13:0]command_k,input wire[13:0]command_hidden,input wire[13:0]command_n,
 input wire[13:0]command_id,input wire command_gelu,input wire command_bias_enable,
 input wire[639:0]command_read_bases,input wire[63:0]command_write_base,
 input wire[99:0]command_geometry,
 output reg result_valid=0,input wire result_ready,output reg[2:0]result_status=0,
 output reg[63:0]cycles=0,output reg[63:0]activation_bytes=0,output reg[63:0]bias_bytes=0,
 output reg[255:0]weight_bytes=0,output wire[63:0]output_bytes,
 output wire[319:0]araddr,output wire[39:0]arlen,output wire[14:0]arsize,
 output wire[9:0]arburst,output wire[4:0]arvalid,input wire[4:0]arready,
 input wire[639:0]rdata,input wire[9:0]rresp,input wire[4:0]rlast,input wire[4:0]rvalid,output wire[4:0]rready,
 output wire[63:0]awaddr,output wire[7:0]awlen,output wire[2:0]awsize,output wire[1:0]awburst,
 output wire awvalid,input wire awready,output wire[127:0]wdata,output wire[15:0]wstrb,
 output wire wlast,output wire wvalid,input wire wready,input wire[1:0]bresp,input wire bvalid,output wire bready);
 reg io_started=0;reg busy=0,core_command=0,core_result_ready=0;wire core_command_ready,core_result_valid;wire[2:0]core_status;
 reg[8:0]m=0;reg[13:0]k=0,h=0,n=0,rid=0;reg gelu=0,use_bias=0;
 reg[639:0]bases=0;reg[63:0]ybase=0;reg[5:0]mb=0;reg[6:0]up_nt=0,down_nt=0;
 reg[8:0]gin=0,gout=0;reg[4:0]read_start=0;reg write_start=0;
 reg x_finished=0,bias_started=0,bias_finished=0,down_started=0;
 reg[3:0]up_finished=0,down_finished=0;reg write_finished=0,axi_error=0,early_abort=0;
 reg[319:0]reader_bases=0;reg[159:0]reader_words=0;
 reg[31:0]prepared_down_words=0,ywords_reg=0;
 wire[4:0]read_busy,read_done,read_error;wire[319:0]read_bytes;
 wire[639:0]streams;wire[4:0]stream_valid,stream_ready;
 wire core_phase,core_xready,core_bready;wire[3:0]core_wready;
 wire[127:0]core_output;wire core_output_valid,core_output_ready;
 wire[63:0]core_xbytes,core_bbytes,core_ybytes,core_cycles;wire[255:0]core_wbytes;wire[1:0]slots;
 wire preoutput_fault=core_result_valid&&core_status!=0&&core_ybytes==0;
 wire drain=early_abort||preoutput_fault;
 assign stream_ready[0]=drain?1'b1:bias_started?core_bready:core_xready;
 assign stream_ready[4:1]=drain?4'b1111:core_wready;
 dense_fused_pair_ctrlpipe core(clk,rst,core_command,core_command_ready,m,k,h,n,rid,gelu,use_bias,
   streams[127:0],stream_valid[0]&&!bias_started&&!drain,core_xready,
   streams[127:0],stream_valid[0]&&bias_started&&!drain,core_bready,
   streams[639:128],stream_valid[4:1]&{4{!drain}},core_wready,core_phase,
   core_output,core_output_valid,core_output_ready,core_result_valid,core_result_ready,core_status,
   core_cycles,core_xbytes,core_bbytes,core_wbytes,core_ybytes,slots);
 genvar p;
 generate for(p=0;p<5;p=p+1)begin:R
   linear_axi_read128 reader(clk,rst,read_start[p],reader_bases[p*64+:64],reader_words[p*32+:32],
     read_busy[p],read_done[p],read_error[p],read_bytes[p*64+:64],araddr[p*64+:64],arlen[p*8+:8],arsize[p*3+:3],
     arburst[p*2+:2],arvalid[p],arready[p],rdata[p*128+:128],rresp[p*2+:2],rlast[p],rvalid[p],rready[p],
     streams[p*128+:128],stream_valid[p],stream_ready[p]);
 end endgenerate
 wire writer_busy,write_done,write_error;wire[63:0]write_bytes;
 wire[31:0]ywords=ywords_reg;
 // No final output word has been accepted when preoutput_fault is true.
 // Consequently the whole-burst-buffered writer has issued no AW or W, and
 // resetting only this unused writer cannot abandon an AXI transaction.
 linear_axi_write128_pipe writer(clk,rst||drain,write_start,ybase,ywords,writer_busy,write_done,write_error,write_bytes,
   awaddr,awlen,awsize,awburst,awvalid,awready,wdata,wstrb,wlast,wvalid,wready,bresp,bvalid,bready,
   core_output,core_output_valid,core_output_ready);
 assign output_bytes=io_started&&!drain?write_bytes:64'b0;
 assign command_ready=!busy&&!result_valid&&core_command_ready;
 // Private module: command_geometry is trusted only from fused_pair_prepare.
 wire[5:0]req_mb=command_geometry[5:0];wire[6:0]req_up_nt=command_geometry[12:6],req_down_nt=command_geometry[19:13];
 wire[8:0]req_gin=command_k>>5,req_gout=command_hidden>>5;
 wire shape_ok=1'b1,io_ok=1'b1;

 integer i;
 always @(posedge clk)begin
   core_command<=0;core_result_ready<=0;read_start<=0;write_start<=0;
   if(rst)begin
     prepared_down_words<=0;ywords_reg<=0;busy<=0;io_started<=0;result_valid<=0;result_status<=0;cycles<=0;activation_bytes<=0;bias_bytes<=0;weight_bytes<=0;
     m<=0;k<=0;h<=0;n<=0;rid<=0;gelu<=0;use_bias<=0;bases<=0;ybase<=0;mb<=0;up_nt<=0;down_nt<=0;gin<=0;gout<=0;
     core_command<=0;core_result_ready<=0;read_start<=0;write_start<=0;reader_bases<=0;reader_words<=0;
     x_finished<=0;bias_started<=0;bias_finished<=0;down_started<=0;up_finished<=0;down_finished<=0;
     write_finished<=0;axi_error<=0;early_abort<=0;
   end else begin
     if(result_valid&&result_ready)result_valid<=0;
     if(command_valid&&command_ready)begin
       cycles<=0;io_started<=0;activation_bytes<=0;bias_bytes<=0;weight_bytes<=0;result_status<=0;early_abort<=0;
       x_finished<=0;bias_started<=0;bias_finished<=!command_bias_enable;down_started<=0;up_finished<=0;down_finished<=0;
       write_finished<=0;axi_error<=0;
       m<=command_m;k<=command_k;h<=command_hidden;n<=command_n;rid<=command_id;gelu<=command_gelu;use_bias<=command_bias_enable;
       prepared_down_words<={11'b0,command_geometry[79:59]};ywords_reg<={12'b0,command_geometry[99:80]};
       bases<=command_read_bases;ybase<=command_write_base;mb<=req_mb;gin<=req_gin;gout<=req_gout;up_nt<=req_up_nt;down_nt<=req_down_nt;
       if(!shape_ok||!io_ok)begin result_valid<=1;result_status<=1;end
       else begin
         busy<=1;io_started<=1;core_command<=1;read_start<=5'b11111;write_start<=1;
         reader_bases<={command_read_bases[383:128],command_read_bases[63:0]};
         reader_words<={{4{{11'b0,command_geometry[58:38]}}},{14'b0,command_geometry[37:20]}};
       end
     end
     if(busy)begin
       cycles<=cycles+1'b1;
       // Ignore stale status on the edge that restarts that transport engine.
       if((|(read_error&~read_start))||(write_error&&!write_start&&!drain))axi_error<=1;
       if(read_done[0])begin
         if(!bias_started)begin x_finished<=1;activation_bytes<=read_bytes[63:0];end
         else begin bias_finished<=1;bias_bytes<=read_bytes[63:0];end
       end
       if(x_finished&&use_bias&&!bias_started&&!core_result_valid&&!early_abort)begin
         reader_bases[63:0]<=bases[127:64];reader_words[31:0]<=h>>2;read_start[0]<=1;bias_started<=1;
       end
       for(i=0;i<4;i=i+1)if(read_done[i+1])begin
         if(!down_started)up_finished[i]<=1;else down_finished[i]<=1;
         weight_bytes[i*64+:64]<=weight_bytes[i*64+:64]+read_bytes[(i+1)*64+:64];
       end
       if(core_phase&&!down_started&&(&up_finished)&&!drain)begin
         down_started<=1;read_start[4:1]<=4'b1111;
         reader_bases[319:64]<=bases[639:384];reader_words[159:32]<={4{prepared_down_words}};
       end
       if(preoutput_fault)begin
         early_abort<=1;if(!bias_started)bias_finished<=1;if(!down_started)down_finished<=4'b1111;
       end
       if(write_done)write_finished<=1;
       if(core_result_valid&&x_finished&&bias_finished&&(&up_finished)&&(&down_finished)&&
         (write_finished||early_abort)&&!(|read_busy))begin
         result_valid<=1;core_result_ready<=1;busy<=0;
         result_status<=axi_error||(|read_error)||write_error?5:core_status==3?4:core_status;
       end
     end
   end
 end
endmodule





