`timescale 1ns/1ps
// Offline-qualified command shell, V3. Read port0: native D4 activation;
// read ports1..4: striped original Q8 groups; write port: padded FP32 tiles.
// PS/AXI interconnect and AXI-Lite register adapter are NOT included here.
module dense_gemm_v3 #(parameter integer PIPELINED_WRITE=0,STATIC_WEIGHT_BANKS=0)(
 input wire clk,input wire rst,
 input wire command_valid,output wire command_ready,
 input wire[8:0]command_m,input wire[13:0]command_n,input wire[13:0]command_k,
 input wire command_load_activation,input wire[63:0]command_cache_key,
 input wire[319:0]command_read_bases,input wire[63:0]command_write_base,
 output reg result_valid=0,input wire result_ready,output reg[2:0]result_status=0,
 output reg result_cache_hit=0,output wire[63:0]activation_bytes,
 output wire[255:0]weight_bytes,output wire[63:0]output_bytes,output reg[63:0]cycles=0,
 output wire[319:0]araddr,output wire[39:0]arlen,output wire[14:0]arsize,
 output wire[9:0]arburst,output wire[4:0]arvalid,input wire[4:0]arready,
 input wire[639:0]rdata,input wire[9:0]rresp,input wire[4:0]rlast,input wire[4:0]rvalid,output wire[4:0]rready,
 output wire[63:0]awaddr,output wire[7:0]awlen,output wire[2:0]awsize,output wire[1:0]awburst,
 output wire awvalid,input wire awready,output wire[127:0]wdata,output wire[15:0]wstrb,
 output wire wlast,output wire wvalid,input wire wready,input wire[1:0]bresp,input wire bvalid,output wire bready);
 localparam IDLE=0,LOAD=1,PREPARE=2,EXECUTE=3;
 reg[1:0]state=IDLE;reg busy=0;
 reg[8:0]m=0,kg=0;reg[13:0]k=0;reg[5:0]mb=0;reg[6:0]nt=0;
 reg[319:0]bases=0;reg[63:0]ybase=0,key=0;
 reg cache_valid=0;reg[63:0]cached_key=0;reg[8:0]cached_m=0;reg[13:0]cached_k=0;
 reg loaded=0,executed=0;
 reg[4:0]read_start=0;reg write_start=0,cache_load_start=0,compute_start=0;
 wire[4:0]read_busy,read_done,read_error;wire[319:0]read_bytes;
 wire[639:0]streams;wire[4:0]stream_valid,stream_ready;
 reg[4:0]reads_finished=0;reg write_finished=0,serialize_finished=0;
 wire write_busy,write_done,write_error;wire[63:0]write_bytes;
 wire[31:0]xwords=m*(kg>>2)*9;
 wire[31:0]wgroups=nt*kg,wport_words=wgroups*51;
 wire[31:0]ywords=nt*mb*240;
 genvar p;
 generate for(p=0;p<5;p=p+1)begin:R
   linear_axi_read128 reader(
     .clk(clk),.rst(rst),.start(read_start[p]),.base(bases[p*64+:64]),.words(p==0?xwords:wport_words),
     .busy(read_busy[p]),.done(read_done[p]),.error(read_error[p]),.bytes_read(read_bytes[p*64+:64]),
     .araddr(araddr[p*64+:64]),.arlen(arlen[p*8+:8]),.arsize(arsize[p*3+:3]),.arburst(arburst[p*2+:2]),
     .arvalid(arvalid[p]),.arready(arready[p]),.rdata(rdata[p*128+:128]),.rresp(rresp[p*2+:2]),
     .rlast(rlast[p]),.rvalid(rvalid[p]),.rready(rready[p]),
     .data_out(streams[p*128+:128]),.valid_out(stream_valid[p]),.ready_out(stream_ready[p]));
 end endgenerate
 assign activation_bytes=loaded?read_bytes[63:0]:64'b0;
 assign weight_bytes=executed?read_bytes[319:64]:256'b0;
 assign output_bytes=executed?write_bytes:64'b0;
 wire cache_load_done,cache_load_error,cache_emit_done;
 wire[2888:0]xc;wire xc_valid,xc_ready;
 d4_activation_cache cache(
   .clk(clk),.rst(rst),.load_start(cache_load_start),.m(m),.groups(kg),
   .load_data(streams[127:0]),.load_valid(stream_valid[0]),.load_ready(stream_ready[0]),
   .load_done(cache_load_done),.load_error(cache_load_error),.emit_start(compute_start),.ntiles(nt),
   .context_data(xc),.context_valid(xc_valid),.context_ready(xc_ready),.emit_done(cache_emit_done));
 wire[29000:0]ec;wire ec_valid,ec_ready,join_done;
 generate if(STATIC_WEIGHT_BANKS)begin:WSTATIC
   dense_weight_join_v2 joiner(clk,rst,compute_start,wgroups,mb,streams[639:128],stream_valid[4:1],stream_ready[4:1],
     xc,xc_valid,xc_ready,ec,ec_valid,ec_ready,join_done);
 end else begin:WVARIABLE
   dense_weight_join joiner(clk,rst,compute_start,wgroups,mb,streams[639:128],stream_valid[4:1],stream_ready[4:1],
     xc,xc_valid,xc_ready,ec,ec_valid,ec_ready,join_done);
 end endgenerate
 reg[15:0]next_tag=0;reg issue_commands=0;
 wire engine_command_ready;
 wire[3839:0]engine_data;wire engine_valid,engine_ready;
 wire[8:0]engine_address;wire[15:0]engine_tag;wire engine_last,engine_has_data,engine_error;
 dense_tile_engine_vision engine(
   clk,rst,issue_commands,engine_command_ready,mb,kg,next_tag,
   ec,ec_valid,ec_ready,engine_data,engine_valid,engine_ready,
   engine_address,engine_tag,engine_last,engine_has_data,engine_error);
 always @(posedge clk)begin
   if(rst)begin next_tag<=0;issue_commands<=0;end
   else if(compute_start)begin next_tag<=0;issue_commands<=1;end
   else if(issue_commands&&engine_command_ready)begin
     if(next_tag==nt-1'b1)issue_commands<=0;else next_tag<=next_tag+1'b1;
   end
 end
 wire[127:0]serialized;wire serialized_valid,serialized_ready,serialize_done,numeric_error,protocol_error;
 dense_result_words serializer(clk,rst,compute_start,mb,nt,engine_data,engine_valid,engine_ready,
   engine_address,engine_tag,engine_last,engine_has_data,engine_error,
   serialized,serialized_valid,serialized_ready,serialize_done,numeric_error,protocol_error);
 generate if(PIPELINED_WRITE)begin:WP
   linear_axi_write128_pipe writer(clk,rst,write_start,ybase,ywords,write_busy,write_done,write_error,write_bytes,
     awaddr,awlen,awsize,awburst,awvalid,awready,wdata,wstrb,wlast,wvalid,wready,bresp,bvalid,bready,
     serialized,serialized_valid,serialized_ready);
 end else begin:WS
   linear_axi_write128 writer(clk,rst,write_start,ybase,ywords,write_busy,write_done,write_error,write_bytes,
     awaddr,awlen,awsize,awburst,awvalid,awready,wdata,wstrb,wlast,wvalid,wready,bresp,bvalid,bready,
     serialized,serialized_valid,serialized_ready);
 end endgenerate
 assign command_ready=!busy&&!result_valid;
 wire[5:0]requested_mb=(command_m+9)/10;
 wire[8:0]requested_kg=command_k>>5;
 wire[6:0]requested_nt=(command_n+95)/96;
 wire shape_ok=command_m>=1&&command_m<=352&&command_n>=1&&command_n<=9728&&
   command_k>=128&&command_k<=9728&&command_k[6:0]==0&&requested_mb*requested_kg<=4864;
 wire alignment_ok=command_read_bases[3:0]==0&&command_read_bases[67:64]==0&&
   command_read_bases[131:128]==0&&command_read_bases[195:192]==0&&command_read_bases[259:256]==0&&command_write_base[3:0]==0;
 function automatic fits(input[63:0]address,input[63:0]length);
   fits=length!=0&&address<=64'hffffffffffffffff-(length-1'b1);
 endfunction
 wire[63:0]requested_x_bytes=64'd144*(command_k>>7)*command_m;
 wire[63:0]requested_w_bytes=64'd816*requested_nt*requested_kg;
 wire[63:0]requested_y_bytes=64'd3840*requested_nt*requested_mb;
 wire address_range_ok=(!command_load_activation||fits(command_read_bases[63:0],requested_x_bytes))&&
   fits(command_read_bases[127:64],requested_w_bytes)&&fits(command_read_bases[191:128],requested_w_bytes)&&
   fits(command_read_bases[255:192],requested_w_bytes)&&fits(command_read_bases[319:256],requested_w_bytes)&&fits(command_write_base,requested_y_bytes);
 wire hit=cache_valid&&cached_key==command_cache_key&&cached_m==command_m&&cached_k==command_k;
 reg cache_finished=0;
 always @(posedge clk)begin
   read_start<=0;write_start<=0;cache_load_start<=0;compute_start<=0;
   if(rst)begin
     state<=IDLE;busy<=0;result_valid<=0;result_status<=0;result_cache_hit<=0;cycles<=0;
     cache_valid<=0;cached_key<=0;cached_m<=0;cached_k<=0;loaded<=0;executed<=0;
     read_start<=0;write_start<=0;cache_load_start<=0;compute_start<=0;
     reads_finished<=0;write_finished<=0;serialize_finished<=0;cache_finished<=0;
     m<=0;kg<=0;k<=0;mb<=0;nt<=0;bases<=0;ybase<=0;key<=0;
   end else begin
     if(result_valid&&result_ready)result_valid<=0;
     if(busy)cycles<=cycles+1'b1;
     reads_finished<=reads_finished|read_done;
     if(cache_load_done)cache_finished<=1;
     if(write_done)write_finished<=1;
     if(serialize_done)serialize_finished<=1;
     if(command_valid&&command_ready)begin
       cycles<=0;loaded<=0;executed<=0;result_cache_hit<=0;result_status<=0;
       reads_finished<=0;write_finished<=0;serialize_finished<=0;cache_finished<=0;
       m<=command_m;kg<=requested_kg;k<=command_k;mb<=requested_mb;nt<=requested_nt;
       bases<=command_read_bases;ybase<=command_write_base;key<=command_cache_key;
       if(!shape_ok||!alignment_ok||!address_range_ok)begin result_valid<=1;result_status<=1;end
       else if(!command_load_activation&&!hit)begin result_valid<=1;result_status<=3;end
       else begin
         busy<=1;
         if(command_load_activation)begin
           cache_valid<=0;loaded<=1;read_start<=5'b00001;cache_load_start<=1;state<=LOAD;
         end else begin result_cache_hit<=1;state<=PREPARE;end
       end
     end
     if(busy)case(state)
       LOAD:if(reads_finished[0]&&cache_finished)begin
         if(cache_load_error||read_error[0])begin
           result_status<=read_error[0]?5:2;busy<=0;result_valid<=1;state<=IDLE;
         end else begin
           cache_valid<=1;cached_key<=key;cached_m<=m;cached_k<=k;state<=PREPARE;
         end
       end
       PREPARE:begin
         executed<=1;read_start<=5'b11110;write_start<=1;compute_start<=1;state<=EXECUTE;
       end
       EXECUTE:if((&reads_finished[4:1])&&write_finished&&serialize_finished)begin
         result_status<=(|read_error[4:1])||write_error?5:protocol_error?4:numeric_error?2:0;
         busy<=0;result_valid<=1;state<=IDLE;
       end
       default:;
     endcase
   end
 end
endmodule
