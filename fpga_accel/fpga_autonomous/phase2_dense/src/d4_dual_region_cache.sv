`timescale 1ns/1ps
// NEW two-region cache for one A -> activation/D4 -> B -> next matrix chain.
// Fixed ownership: native loader writesA, fused packets writeB; A/B reads
// select independent descriptors. Configuration cannot change while busy.
module d4_dual_region_cache #(
 parameter integer QDEPTH=5760,SDEPTH=1440
)(input wire clk,input wire rst,
 input wire configure,input wire[8:0]m_in,input wire[8:0]input_groups,input wire[8:0]output_groups,
 input wire[13:0]request_id_in,input wire invalidate,
 output reg config_valid=0,output reg config_error=0,output wire busy,output reg[1:0]slot_valid=0,
 input wire load_start,input wire[127:0]load_data,input wire load_valid,output wire load_ready,
 output reg load_done=0,output reg load_error=0,
 input wire emit_start,input wire emit_slot,input wire[6:0]ntiles,
 output wire[2888:0]context_data,output reg context_valid=0,input wire context_ready,
 output reg emit_done=0,output reg emit_error=0,
 input wire store_start,input wire[320:0]packet_in,input wire packet_valid,output wire packet_ready,
 output reg store_done=0,output reg store_error=0);
 reg[8:0]m=0,gin=0,gout=0;reg[5:0]mb_count=0;reg[13:0]request_id=0;
 reg[12:0]b_qbase=0;reg[10:0]b_sbase=0;
 reg loading=0,emitting=0,storing=0,read_slot=0,load_poison=0,store_poison=0;
 assign busy=loading||emitting||storing;
 wire[5:0]requested_mb=(m_in+9)/10;
 wire config_ok=m_in>=1&&m_in<=352&&input_groups>=4&&input_groups<=304&&input_groups[1:0]==0&&
   output_groups>=4&&output_groups<=304&&output_groups[1:0]==0&&
   requested_mb*({1'b0,input_groups}+{1'b0,output_groups})<=QDEPTH&&
   requested_mb*(({1'b0,input_groups}+{1'b0,output_groups})>>2)<=SDEPTH;
 wire accept_config=configure&&!busy;
 reg[6:0]load_chunk=0;reg[8:0]load_row=0;reg[5:0]load_mb=0;reg[3:0]load_mi=0,load_part=0;reg[127:0]low_q=0;
 assign load_ready=loading&&!rst;
 wire load_take=load_valid&&load_ready;
 wire native_qwrite=load_take&&load_part!=0&&!load_part[0],native_swrite=load_take&&load_part==0;
 wire[12:0]native_qaddr=load_mb*gin+{load_chunk,2'b00}+(load_part>>1)-1'b1;
 wire[10:0]native_saddr=load_mb*(gin>>2)+load_chunk;
 reg[8:0]store_row=0,store_base_g=0;reg[1:0]store_local_g=0;reg[5:0]store_mb=0;reg[3:0]store_mi=0;
 wire[8:0]store_g=store_base_g+store_local_g;
 wire[1:0]groups_in_tile=(gout-store_base_g>=3)?2'd3:(gout-store_base_g);
 wire[31:0]expected_tag={request_id,store_g,store_row};
 wire[31:0]packet_scale=packet_in[287:256];
 wire packet_scale_ok=!packet_scale[31]&&packet_scale[30:23]!=255&&
   (packet_scale[30:23]!=0||packet_scale[22:0]==0);
 wire packet_good=!packet_in[320]&&packet_in[319:288]==expected_tag&&packet_scale_ok;
 assign packet_ready=storing&&!loading&&!rst;
 wire store_take=packet_valid&&packet_ready,store_write=store_take&&packet_good;
 wire[12:0]store_qaddr=b_qbase+store_mb*gout+store_g;
 wire[10:0]store_saddr=b_sbase+store_mb*(gout>>2)+(store_g>>2);
 wire qwrite=native_qwrite||store_write;
 wire[12:0]qaddr=native_qwrite?native_qaddr:store_qaddr;
 wire[255:0]qdata=native_qwrite?{load_data,low_q}:packet_in[255:0];
 wire[3:0]qmi=native_qwrite?load_mi:store_mi;
 wire[10:0]saddr=native_swrite?native_saddr:store_saddr;
 reg[8:0]read_g=0,read_kg=0;reg[5:0]read_mb=0;reg[31:0]requests_left=0;
 reg[12:0]read_qbase=0;reg[10:0]read_sbase=0;
 wire read_enable=emitting&&requests_left!=0&&(!context_valid||context_ready)&&!rst;
 wire[12:0]read_qaddr=read_qbase+read_mb*read_kg+read_g;
 wire[10:0]read_saddr=read_sbase+read_mb*(read_kg>>2)+(read_g>>2);
 reg[9:0]row_mask=0;reg[8:0]row_tag=0;reg[1:0]scale_select=0;
 wire[2559:0]read_q;wire[319:0]read_s;
 genvar row,s;
 generate for(row=0;row<10;row=row+1)begin:B
   (* ram_style="block" *)reg[255:0]qmem[0:QDEPTH-1];reg[255:0]qreg;
   always @(posedge clk)begin
     if(qwrite&&qmi==row)qmem[qaddr]<=qdata;
     if(read_enable)qreg<=qmem[read_qaddr];
   end
   assign read_q[row*256+:256]=row_mask[row]?qreg:256'b0;
   wire[127:0]scales;
   for(s=0;s<4;s=s+1)begin:S
     (* ram_style="block" *)reg[31:0]smem[0:SDEPTH-1];reg[31:0]sreg;
     wire sw=(native_swrite&&load_mi==row)||(store_write&&store_mi==row&&store_g[1:0]==s);
     wire[31:0]sd=native_swrite?load_data[s*32+:32]:packet_scale;
     always @(posedge clk)begin
       if(sw)smem[saddr]<=sd;
       if(read_enable&&read_g[1:0]==s)sreg<=smem[read_saddr];
     end
     assign scales[s*32+:32]=sreg;
   end
   assign read_s[row*32+:32]=row_mask[row]?scales[scale_select*32+:32]:32'b0;
 end endgenerate
 assign context_data={row_tag,read_s,read_q};
 integer i;
 always @(posedge clk)begin
   load_done<=0;emit_done<=0;store_done<=0;
   if(rst)begin
     config_valid<=0;config_error<=0;slot_valid<=0;loading<=0;emitting<=0;storing<=0;
     load_done<=0;load_error<=0;emit_done<=0;emit_error<=0;store_done<=0;store_error<=0;
     m<=0;gin<=0;gout<=0;mb_count<=0;request_id<=0;b_qbase<=0;b_sbase<=0;
     load_chunk<=0;load_row<=0;load_mb<=0;load_mi<=0;load_part<=0;load_poison<=0;store_poison<=0;
     store_row<=0;store_base_g<=0;store_local_g<=0;store_mb<=0;store_mi<=0;
     read_g<=0;read_kg<=0;read_mb<=0;requests_left<=0;read_qbase<=0;read_sbase<=0;read_slot<=0;
     row_mask<=0;row_tag<=0;scale_select<=0;context_valid<=0;
   end else if(accept_config)begin
     config_valid<=config_ok;config_error<=!config_ok;slot_valid<=0;
     m<=m_in;gin<=input_groups;gout<=output_groups;mb_count<=requested_mb;request_id<=request_id_in;
     b_qbase<=requested_mb*input_groups;b_sbase<=(requested_mb*input_groups)>>2;
     load_error<=0;emit_error<=0;store_error<=0;load_poison<=0;store_poison<=0;
   end else begin
     if(configure)config_error<=1;
     if(load_start)begin
       if(config_valid&&!busy&&!emit_start&&!store_start&&!invalidate)begin
         loading<=1;load_error<=0;load_poison<=0;slot_valid<=0;
         load_chunk<=0;load_row<=0;load_mb<=0;load_mi<=0;load_part<=0;
       end else begin load_error<=1;if(!loading)load_done<=1;end
     end
     if(load_take)begin
       if(load_part==0)for(i=0;i<4;i=i+1)
         if(load_data[i*32+31]||load_data[i*32+23+:8]==255||
           (load_data[i*32+23+:8]==0&&load_data[i*32+:23]!=0))load_error<=1;
       if(load_part!=0&&load_part[0])low_q<=load_data;
       if(load_part==8)begin
         load_part<=0;
         if(load_row==m-1)begin
           load_row<=0;load_mi<=0;load_mb<=0;
           if(load_chunk==(gin>>2)-1)begin loading<=0;load_done<=1;slot_valid[0]<=!load_error&&!load_poison&&!invalidate&&!load_start;end
           else load_chunk<=load_chunk+1'b1;
         end else begin
           load_row<=load_row+1'b1;
           if(load_mi==9)begin load_mi<=0;load_mb<=load_mb+1'b1;end else load_mi<=load_mi+1'b1;
         end
       end else load_part<=load_part+1'b1;
     end
     if(store_start)begin
       if(config_valid&&slot_valid[0]&&!storing&&!loading&&!(emitting&&read_slot)&&
         !(emit_start&&emit_slot)&&!load_start&&!invalidate)begin
         storing<=1;store_error<=0;store_poison<=0;slot_valid[1]<=0;
         store_row<=0;store_base_g<=0;store_local_g<=0;store_mb<=0;store_mi<=0;
       end else begin store_error<=1;if(!storing)store_done<=1;end
     end
     if(store_take)begin
       if(!packet_good)store_error<=1;
       if(store_local_g==groups_in_tile-1'b1)begin
         store_local_g<=0;
         if(store_row==m-1)begin
           store_row<=0;store_mi<=0;store_mb<=0;
           if(store_base_g+groups_in_tile==gout)begin
             storing<=0;store_done<=1;slot_valid[1]<=!store_error&&packet_good&&!store_poison&&!invalidate&&!store_start;
           end else store_base_g<=store_base_g+3;
         end else begin
           store_row<=store_row+1'b1;
           if(store_mi==9)begin store_mi<=0;store_mb<=store_mb+1'b1;end else store_mi<=store_mi+1'b1;
         end
       end else store_local_g<=store_local_g+1'b1;
     end
     if(emit_start)begin
       if(config_valid&&slot_valid[emit_slot]&&!emitting&&!loading&&!(storing&&emit_slot)&&
         !(store_start&&emit_slot)&&!load_start&&!invalidate&&ntiles>=1&&ntiles<=102)begin
         read_slot<=emit_slot;read_kg<=emit_slot?gout:gin;
         read_qbase<=emit_slot?b_qbase:0;read_sbase<=emit_slot?b_sbase:0;
         read_g<=0;read_mb<=0;requests_left<=ntiles*mb_count*(emit_slot?gout:gin);
         emitting<=1;emit_error<=0;context_valid<=0;
       end else begin emit_error<=1;if(!emitting)emit_done<=1;end
     end
     if(emitting&&(!context_valid||context_ready))begin
       context_valid<=requests_left!=0;
       if(requests_left==0)begin emitting<=0;emit_done<=1;end
       else begin
         requests_left<=requests_left-1'b1;row_tag<=read_mb*10;scale_select<=read_g[1:0];
         for(i=0;i<10;i=i+1)row_mask[i]<=read_mb*10+i<m;
         if(read_mb==mb_count-1)begin read_mb<=0;if(read_g==read_kg-1)read_g<=0;else read_g<=read_g+1'b1;end
         else read_mb<=read_mb+1'b1;
       end
     end
     if(invalidate)begin
       slot_valid<=0;
       if(loading)begin load_poison<=1;load_error<=1;end
       if(storing)begin store_poison<=1;store_error<=1;end
       if(emitting)emit_error<=1;
     end
   end
 end
endmodule
