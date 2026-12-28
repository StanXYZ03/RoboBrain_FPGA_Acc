`timescale 1ns/1ps
// Isolated transport prototype. No QK arithmetic, scale arithmetic, exponential,
// normalization, public FFN ABI integration, or attention-quality claim.
// Eight consecutive 120-word beats contain one padded 10x96 W40 score tile.
module score_tile_buffer32 #(
 parameter MEMORY_STYLE="distributed"
)(input wire clk,input wire rst,
 input wire begin_valid,output wire begin_ready,input wire[15:0]begin_id,
 input wire[3:0]begin_rows,input wire[6:0]begin_keys,
 input wire[4799:0]in_data,input wire in_valid,output wire in_ready,
 input wire[2:0]in_phase,input wire[15:0]in_id,input wire in_last,input wire in_error,
 output reg status_valid=0,input wire status_ready,output reg[15:0]status_id=0,output reg status_error=0,
 output wire front_valid,output wire[15:0]front_id,output wire[3:0]front_rows,output wire[6:0]front_keys,
 input wire read_valid,output wire read_ready,input wire[15:0]read_id,input wire[3:0]read_row,input wire[2:0]read_block,
 output reg response_valid=0,input wire response_ready,output reg[1279:0]response_data,
 output reg[31:0]response_mask=0,output reg[15:0]response_id=0,
 output reg[3:0]response_row=0,output reg[2:0]response_block=0,output reg response_error=0,
 input wire release_valid,output wire release_ready,input wire[15:0]release_id);
 reg[1:0]owned=0,visible=0;
 reg write_slot=0,read_slot=0,writing=0,write_bad=0;
 reg[2:0]write_phase=0;
 reg[15:0]tile_id[0:1];reg[3:0]tile_rows[0:1];reg[6:0]tile_keys[0:1];
 wire begin_legal=begin_rows>=1&&begin_rows<=10&&(begin_keys==32||begin_keys==64||begin_keys==96);
 assign begin_ready=!writing&&!owned[write_slot]&&(!status_valid||status_ready);
 assign in_ready=writing;
 wire push=in_valid&&in_ready;
 wire beat_bad=in_phase!=write_phase||in_id!=tile_id[write_slot]||in_last!=(write_phase==7)||in_error;
 assign front_valid=visible[read_slot];assign front_id=tile_id[read_slot];
 assign front_rows=tile_rows[read_slot];assign front_keys=tile_keys[read_slot];
 wire advance=!response_valid||response_ready;
 assign read_ready=front_valid&&advance;
 wire request=read_valid&&read_ready;
 reg p1_valid=0,p2_valid=0,p1_slot=0;
 reg[2:0]p1_phase=0;reg[3:0]p1_group=0,p2_group=0;
 reg[15:0]p1_id=0,p2_id=0;reg[31:0]p1_mask=0,p2_mask=0;
 reg[3:0]p1_row=0,p2_row=0;reg[2:0]p1_block=0,p2_block=0;
 reg p1_error=0,p2_error=0;
 assign release_ready=front_valid&&!p1_valid&&!p2_valid&&!response_valid&&!read_valid&&release_id==front_id;
 wire release_tile=release_valid&&release_ready;
 `include "score_readmap32.svh"
 wire[6:0]map_now=score_readmap32(read_row,read_block);
 wire read_bad=read_row>=10||read_block>=3||read_id!=front_id;
 reg[31:0]mask_now;integer z;
 always @*begin
   mask_now=0;
   for(integer k=0;k<32;k=k+1)
     if(!read_bad&&read_row<front_rows&&(read_block*32+k)<front_keys)mask_now[k]=1;
 end
 wire[39:0]bank_read[0:119];
 genvar bank;
 generate for(bank=0;bank<120;bank=bank+1)begin:B
   // One write port and one registered read port, two slots x eight phases.
   // Four distinct eight-word banks may cross into the following phase.
   (* ram_style=MEMORY_STYLE *)reg[39:0]mem[0:15];
   reg[39:0]read_value;
   localparam integer G=bank/8;
   wire[4:0]bank_distance=G>=p1_group?G-p1_group:G+15-p1_group;
   wire selected=bank_distance<4;
   wire[2:0]read_phase=p1_phase+((G<p1_group)?1'b1:1'b0);
   always @(posedge clk)begin
     if(!rst&&push)mem[{write_slot,write_phase}]<=in_data[bank*40+:40];
     if(!rst&&advance&&p1_valid&&selected)read_value<=mem[{p1_slot,read_phase}];
   end
   assign bank_read[bank]=read_value;
 end endgenerate
 reg[1279:0]selected_words;
 integer r,g,part;
 always @*begin
   selected_words=0;
   for(part=0;part<4;part=part+1)begin
     for(r=0;r<8;r=r+1)begin
       for(g=0;g<15;g=g+1)begin
         if((p2_group+part>=15?p2_group+part-15:p2_group+part)==g)
           selected_words[(part*8+r)*40+:40]=bank_read[g*8+r];
       end
     end
   end
 end
 always @(posedge clk)begin
   if(rst)begin
     owned<=0;visible<=0;write_slot<=0;read_slot<=0;writing<=0;write_bad<=0;write_phase<=0;
     status_valid<=0;status_id<=0;status_error<=0;p1_valid<=0;p2_valid<=0;response_valid<=0;
     response_mask<=0;response_error<=0;
   end else begin
     if(status_valid&&status_ready)status_valid<=0;
     if(release_tile)begin owned[read_slot]<=0;visible[read_slot]<=0;read_slot<=!read_slot;end
     if(begin_valid&&begin_ready)begin
       if(!begin_legal)begin status_valid<=1;status_id<=begin_id;status_error<=1;end
       else begin
         owned[write_slot]<=1;visible[write_slot]<=0;writing<=1;write_phase<=0;write_bad<=0;
         tile_id[write_slot]<=begin_id;tile_rows[write_slot]<=begin_rows;tile_keys[write_slot]<=begin_keys;
       end
     end
     if(push)begin
       write_bad<=write_bad||beat_bad;
       if(write_phase==7)begin
         writing<=0;status_valid<=1;status_id<=tile_id[write_slot];status_error<=write_bad||beat_bad;
         if(write_bad||beat_bad)begin owned[write_slot]<=0;visible[write_slot]<=0;end
         else begin visible[write_slot]<=1;write_slot<=!write_slot;end
       end else write_phase<=write_phase+1'b1;
     end
     if(advance)begin
       response_valid<=p2_valid;
       if(p2_valid)begin
         for(z=0;z<32;z=z+1)response_data[z*40+:40]<=p2_mask[z]?selected_words[z*40+:40]:40'b0;
         response_mask<=p2_mask;response_id<=p2_id;response_row<=p2_row;response_block<=p2_block;response_error<=p2_error;
       end
       p2_valid<=p1_valid;p2_id<=p1_id;p2_row<=p1_row;p2_block<=p1_block;
       p2_mask<=p1_mask;p2_group<=p1_group;p2_error<=p1_error;
       p1_valid<=request;
       if(request)begin
         p1_slot<=read_slot;p1_phase<=map_now[2:0];p1_group<=map_now[6:3];
         p1_id<=read_id;p1_row<=read_row;p1_block<=read_block;p1_mask<=mask_now;p1_error<=read_bad;
       end
     end
   end
 end
 `ifndef SYNTHESIS
 always @(posedge clk)if(!rst)begin
   if(writing&&(!owned[write_slot]||visible[write_slot]))$fatal(1,"writer slot ownership");
   if((visible&~owned)!=0)$fatal(1,"visible without ownership");
   if(push&&p1_valid&&p1_slot==write_slot)$fatal(1,"read/write slot collision");
   if(request&&!visible[read_slot])$fatal(1,"read before complete tile commit");
 end
 `endif
endmodule
