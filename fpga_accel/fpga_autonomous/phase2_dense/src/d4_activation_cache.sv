`timescale 1ns/1ps
// Native chunk-major D4: four FP32 scales +128 signed bytes per144B record.
// 10 row banks; capacity is a product bound, not MAX_M*MAX_K allocation.
module d4_activation_cache #(
 parameter integer QDEPTH=4864,SDEPTH=1216
)(input wire clk,input wire rst,
 input wire load_start,input wire[8:0]m,input wire[8:0]groups,
 input wire[127:0]load_data,input wire load_valid,output wire load_ready,
 output reg load_done=0,output reg load_error=0,
 input wire emit_start,input wire[6:0]ntiles,
 output wire[2888:0]context_data,output reg context_valid=0,input wire context_ready,
 output reg emit_done=0);
 reg loading=0,emitting=0;reg[8:0]rows=0,kg=0;reg[5:0]mb_count=0;
 reg[6:0]chunks=0,chunk=0;reg[8:0]load_row=0;
 reg[3:0]mi=0,part=0;reg[5:0]mb=0;reg[127:0]low_q=0;
 wire take=loading&&load_valid;
 assign load_ready=loading;
 wire[12:0]write_q_addr=mb*kg+{chunk,2'b00}+(part>>1)-1'b1;
 wire[10:0]write_s_addr=mb*chunks+chunk;
 reg[5:0]read_mb=0;reg[8:0]read_g=0;reg[6:0]read_nt=0,nt_count=0;
 reg[31:0]requests_left=0;
 wire read_enable=emitting&&requests_left!=0&&(!context_valid||context_ready);
 wire[12:0]read_q_addr=read_mb*kg+read_g;
 wire[10:0]read_s_addr=read_mb*chunks+(read_g>>2);
 reg[1:0]scale_select=0;reg[8:0]row_tag=0;reg[9:0]row_mask=0;
 wire[2559:0]q_bundle;wire[319:0]s_bundle;
 genvar r,s;
 generate for(r=0;r<10;r=r+1)begin:B
   (* ram_style="block" *)reg[255:0]qmem[0:QDEPTH-1];
   reg[255:0]qread;
   always @(posedge clk)begin
     if(take&&mi==r&&part!=0&&!part[0])qmem[write_q_addr]<={load_data,low_q};
     if(read_enable)qread<=qmem[read_q_addr];
   end
   assign q_bundle[r*256+:256]=row_mask[r]?qread:256'b0;
   wire[127:0]all_scales;
   for(s=0;s<4;s=s+1)begin:S
     (* ram_style="block" *)reg[31:0]smem[0:SDEPTH-1];reg[31:0]sread;
     always @(posedge clk)begin
       if(take&&mi==r&&part==0)smem[write_s_addr]<=load_data[s*32+:32];
       if(read_enable&&read_g[1:0]==s)sread<=smem[read_s_addr];
     end
     assign all_scales[s*32+:32]=sread;
   end
   assign s_bundle[r*32+:32]=row_mask[r]?all_scales[scale_select*32+:32]:32'b0;
 end endgenerate
 assign context_data={row_tag,s_bundle,q_bundle};
 integer i;
 always @(posedge clk)begin
   load_done<=0;emit_done<=0;
   if(rst)begin
     loading<=0;emitting<=0;load_done<=0;load_error<=0;context_valid<=0;emit_done<=0;
     rows<=0;kg<=0;mb_count<=0;chunks<=0;chunk<=0;load_row<=0;mi<=0;part<=0;mb<=0;
     read_mb<=0;read_g<=0;read_nt<=0;nt_count<=0;requests_left<=0;scale_select<=0;row_tag<=0;row_mask<=0;
   end else begin
     if(load_start)begin
       loading<=1;load_error<=0;rows<=m;kg<=groups;mb_count<=(m+9)/10;chunks<=groups>>2;
       chunk<=0;load_row<=0;mi<=0;part<=0;mb<=0;
     end
     if(take)begin
       if(part==0)for(i=0;i<4;i=i+1)begin
         if(load_data[i*32+31]||load_data[i*32+23+:8]==255||
           (load_data[i*32+23+:8]==0&&load_data[i*32+:23]!=0))load_error<=1;
       end
       if(part!=0&&part[0])low_q<=load_data;
       if(part==8)begin
         part<=0;
         if(load_row==rows-1)begin
           load_row<=0;mi<=0;mb<=0;
           if(chunk==chunks-1)begin loading<=0;load_done<=1;end else chunk<=chunk+1'b1;
         end else begin
           load_row<=load_row+1'b1;
           if(mi==9)begin mi<=0;mb<=mb+1'b1;end else mi<=mi+1'b1;
         end
       end else part<=part+1'b1;
     end
     if(emit_start)begin
       // m/groups are latched again: cached execution need not load new data.
       rows<=m;kg<=groups;mb_count<=(m+9)/10;chunks<=groups>>2;
       read_mb<=0;read_g<=0;read_nt<=0;nt_count<=ntiles;
       requests_left<=ntiles*((m+9)/10)*groups;emitting<=1;context_valid<=0;
     end else if(emitting&&(!context_valid||context_ready))begin
       context_valid<=requests_left!=0;
       if(requests_left==0)begin emitting<=0;emit_done<=1;end
       else begin
         requests_left<=requests_left-1'b1;row_tag<=read_mb*10;scale_select<=read_g[1:0];
         for(i=0;i<10;i=i+1)row_mask[i]<=read_mb*10+i<rows;
         if(read_mb==mb_count-1)begin
           read_mb<=0;
           if(read_g==kg-1)begin read_g<=0;read_nt<=read_nt+1'b1;end else read_g<=read_g+1'b1;
         end else read_mb<=read_mb+1'b1;
       end
     end
   end
 end
endmodule
