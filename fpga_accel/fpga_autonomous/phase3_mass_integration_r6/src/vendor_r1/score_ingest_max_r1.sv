`timescale 1ns/1ps
// Isolated final-signed-W40 G32 maximum reducer. Not a QK accumulator, softmax,
// adopted precision, public FFN ABI, or novelty claim. One radix per 10x96 tile.
module score_ingest_max_r1(
 input wire clk,input wire rst,
 input wire begin_valid,output wire begin_ready,
 input wire[7:0]begin_version,input wire begin_final_score,
 input wire[31:0]begin_request_id,input wire[15:0]begin_epoch,input wire[31:0]begin_tile_id,
 input wire[7:0]begin_layer,input wire[7:0]begin_head,
 input wire[15:0]begin_query_start,input wire[15:0]begin_key_start,
 input wire[15:0]begin_query_total,input wire[15:0]begin_key_total,
 input wire[3:0]begin_rows,input wire[6:0]begin_keys,input wire signed[7:0]begin_radix,
 input wire[4799:0]in_data,input wire in_valid,output wire in_ready,
 input wire[2:0]in_phase,input wire[31:0]in_request_id,input wire[15:0]in_epoch,
 input wire[31:0]in_tile_id,input wire in_last,input wire in_error,
 output wire out_valid,input wire out_ready,output wire[187:0]out_meta,
 output wire[1199:0]out_group_maxima,output wire[29:0]out_group_mask,
 output wire[4:0]out_error_flags);
 localparam[39:0]MIN40=40'h8000000000;
 function automatic[39:0]max40(input[39:0]a,input[39:0]b);
   begin max40=$signed(a)>$signed(b)?a:b;end
 endfunction
 reg[1:0]owned=0,visible=0;
 reg write_slot=0,read_slot=0,writing=0,draining=0;
 reg[2:0]write_phase=0;reg[4:0]write_flags=0;
 reg[31:0]active_request=0,active_tile=0;reg[15:0]active_epoch=0;
 reg[187:0]metadata[0:1];reg[3:0]rows[0:1];reg[6:0]keys[0:1];reg[4:0]flags[0:1];
 wire[187:0]meta_now={begin_version,begin_final_score,begin_request_id,begin_epoch,begin_tile_id,
   begin_layer,begin_head,begin_query_start,begin_key_start,begin_query_total,begin_key_total,
   begin_rows,begin_keys,begin_radix};
 wire[16:0]query_end={1'b0,begin_query_start}+{13'b0,begin_rows};
 wire[16:0]key_end={1'b0,begin_key_start}+{10'b0,begin_keys};
 wire key_start_legal=begin_key_start==0||begin_key_start==96||begin_key_start==192||begin_key_start==288;
 wire descriptor_legal=begin_version==2&&begin_final_score&&begin_layer<24&&begin_head<16&&
   begin_rows>=1&&begin_rows<=10&&(begin_keys==32||begin_keys==64||begin_keys==96)&&
   begin_query_total>=1&&begin_query_total<=352&&query_end<=begin_query_total&&
   begin_key_total>=32&&begin_key_total<=352&&begin_key_total[4:0]==0&&
   key_start_legal&&key_end<=begin_key_total&&(begin_keys==96||key_end==begin_key_total);
 assign begin_ready=!rst&&!writing&&!draining&&!owned[write_slot];
 assign in_ready=!rst&&writing;
 wire push=in_valid&&in_ready;
 wire[4:0]beat_flags={in_error,(in_last!=(write_phase==7)),
   (in_request_id!=active_request||in_epoch!=active_epoch||in_tile_id!=active_tile),
   (in_phase!=write_phase),1'b0};
 assign out_valid=!rst&&visible[read_slot];
 assign out_meta=metadata[read_slot];assign out_error_flags=flags[read_slot];
 // Three registered levels reduce each fixed eight-word atom. The producer's
 // real row-major phase map makes every G32 boundary an eight-word boundary.
 reg[39:0]pairmax[0:14][0:3],quadmax[0:14][0:1],octmax[0:14];
 reg[39:0]fragment_pair[0:4][0:1],fragment[0:4];
 reg[39:0]selected[0:4][0:3];
 reg[4:0]valid_pipe=0;reg[2:0]phase_pipe[0:4];
 reg[39:0]maxima[0:1][0:29];
 integer s,t;
 always @*begin
   for(s=0;s<5;s=s+1)for(t=0;t<4;t=t+1)selected[s][t]=MIN40;
   for(t=0;t<4;t=t+1)begin
     case(phase_pipe[2][1:0])
       0:begin
         selected[0][t]=octmax[t];selected[1][t]=octmax[t+4];selected[2][t]=octmax[t+8];
         if(t<3)selected[3][t]=octmax[t+12];
       end
       1:begin
         if(t==0)selected[0][t]=octmax[0];
         selected[1][t]=octmax[t+1];selected[2][t]=octmax[t+5];selected[3][t]=octmax[t+9];
         if(t<2)selected[4][t]=octmax[t+13];
       end
       2:begin
         if(t<2)selected[0][t]=octmax[t];
         selected[1][t]=octmax[t+2];selected[2][t]=octmax[t+6];selected[3][t]=octmax[t+10];
         if(t==0)selected[4][t]=octmax[14];
       end
       3:begin
         if(t<3)selected[0][t]=octmax[t];
         selected[1][t]=octmax[t+3];selected[2][t]=octmax[t+7];selected[3][t]=octmax[t+11];
       end
     endcase
   end
 end
 genvar o,j,g;
 generate for(o=0;o<15;o=o+1)begin:O
   for(j=0;j<4;j=j+1)begin:P
     always @(posedge clk)if(!rst&&push)pairmax[o][j]<=max40(in_data[(o*8+j*2)*40+:40],in_data[(o*8+j*2+1)*40+:40]);
   end
   for(j=0;j<2;j=j+1)begin:Q
     always @(posedge clk)if(!rst&&valid_pipe[0])quadmax[o][j]<=max40(pairmax[o][j*2],pairmax[o][j*2+1]);
   end
   always @(posedge clk)if(!rst&&valid_pipe[1])octmax[o]<=max40(quadmax[o][0],quadmax[o][1]);
 end
 for(o=0;o<5;o=o+1)begin:F
   for(j=0;j<2;j=j+1)begin:P
     always @(posedge clk)if(!rst&&valid_pipe[2])fragment_pair[o][j]<=max40(selected[o][j*2],selected[o][j*2+1]);
   end
   always @(posedge clk)if(!rst&&valid_pipe[3])fragment[o]<=max40(fragment_pair[o][0],fragment_pair[o][1]);
 end
 for(g=0;g<30;g=g+1)begin:G
   localparam integer FIRST=(g*32)/120,LAST=(g*32+31)/120,FRAGMENT=g-(FIRST*120)/32;
   always @(posedge clk)if(!rst&&valid_pipe[4])begin
     if(phase_pipe[4]==FIRST)maxima[write_slot][g]<=fragment[FRAGMENT];
     else if(FIRST!=LAST&&phase_pipe[4]==LAST)maxima[write_slot][g]<=max40(maxima[write_slot][g],fragment[0]);
   end
   assign out_group_mask[g]=out_valid&&flags[read_slot]==0&&(g/3)<rows[read_slot]&&(g%3)<keys[read_slot][6:5];
   assign out_group_maxima[g*40+:40]=out_group_mask[g]?maxima[read_slot][g]:40'b0;
 end endgenerate
 integer k;
 always @(posedge clk)begin
   if(rst)begin
     owned<=0;visible<=0;write_slot<=0;read_slot<=0;writing<=0;draining<=0;write_phase<=0;write_flags<=0;valid_pipe<=0;
   end else begin
     valid_pipe<={valid_pipe[3:0],push};
     if(push)phase_pipe[0]<=write_phase;
     for(k=1;k<5;k=k+1)if(valid_pipe[k-1])phase_pipe[k]<=phase_pipe[k-1];
     if(out_valid&&out_ready)begin owned[read_slot]<=0;visible[read_slot]<=0;read_slot<=!read_slot;end
     if(begin_valid&&begin_ready)begin
       owned[write_slot]<=1;visible[write_slot]<=0;metadata[write_slot]<=meta_now;rows[write_slot]<=begin_rows;keys[write_slot]<=begin_keys;
       if(!descriptor_legal)begin flags[write_slot]<=1;visible[write_slot]<=1;write_slot<=!write_slot;end
       else begin
         writing<=1;write_phase<=0;write_flags<=0;flags[write_slot]<=0;
         active_request<=begin_request_id;active_epoch<=begin_epoch;active_tile<=begin_tile_id;
       end
     end
     if(push)begin
       write_flags<=write_flags|beat_flags;
       if(write_phase==7)begin writing<=0;draining<=1;flags[write_slot]<=write_flags|beat_flags;end
       else write_phase<=write_phase+1'b1;
     end
     if(valid_pipe[4]&&phase_pipe[4]==7)begin
       visible[write_slot]<=1;draining<=0;write_slot<=!write_slot;
     end
   end
 end
 `ifndef SYNTHESIS
 always @(posedge clk)if(!rst)begin
   if((visible&~owned)!=0)$fatal(1,"visible slot without ownership");
   if((writing||draining)&&(!owned[write_slot]||visible[write_slot]))$fatal(1,"active slot ownership");
   if(writing&&draining)$fatal(1,"write/drain overlap");
   if(valid_pipe[4]&&!owned[write_slot])$fatal(1,"pipeline without reserved slot");
   if(valid_pipe[4]&&phase_pipe[4]==7&&!draining)$fatal(1,"final reduction before drain");
 end
 `endif
endmodule
