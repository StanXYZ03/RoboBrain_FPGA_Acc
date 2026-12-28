`timescale 1ns/1ps
module probability_cache_payload_guard_r1 #(parameter integer USE_BRAM=0)(
 input wire clk,input wire rst,
 input wire begin_valid,output wire begin_ready,input wire begin_slot,
 input wire [15:0]begin_tag,input wire [3:0]begin_head,input wire [1:0]begin_tile,
 input wire [3:0]begin_rows,input wire [1:0]begin_groups,input wire [8:0]begin_row_base,
 input wire write_valid,output wire write_ready,input wire write_slot,
 input wire [15:0]write_tag,input wire [3:0]write_head,input wire [1:0]write_tile,
 input wire [3:0]write_row,input wire [1:0]write_group,input wire [255:0]write_codes,
 input wire [959:0]owned_scale_table,
 input wire emit_valid,output wire emit_ready,input wire emit_slot,
 input wire [15:0]emit_tag,input wire [3:0]emit_head,input wire [1:0]emit_tile,
 input wire abort_valid,input wire abort_slot,input wire [15:0]abort_tag,
 input wire [3:0]abort_head,input wire [1:0]abort_tile,
 output wire context_valid,input wire context_ready,output wire [2888:0]context_data,
 output wire [15:0]context_tag,output wire [3:0]context_head,
 output wire [1:0]context_tile,output wire [1:0]context_group,
 output reg done=0,output reg failed=0,output reg [3:0]error_code=0,
 output wire [1:0]slot_valid,output wire [3:0]slot_states,output wire payload_ram_write
);
 localparam [1:0]FREE=0,FILL=1,VALID=2,DRAIN=3;
 reg [1:0]states[0:1];reg [15:0]tags[0:1];reg [3:0]heads[0:1],rows[0:1];
 reg [1:0]tiles[0:1],groups[0:1];reg [8:0]bases[0:1];reg [29:0]seen[0:1],expected[0:1];
 reg emitting=0,selected_slot=0;reg [2:0]issue_group=0;
 reg q0_valid=0,q1_valid=0;reg [1:0]q0_group,q1_group;
 reg [9:0]q0_rows;reg q0_live;
 reg [2888:0]q1_data;reg [15:0]active_tag;reg [3:0]active_head;
 reg [1:0]active_tile;reg [3:0]active_rows;reg [1:0]active_groups;reg [8:0]active_base;
 wire abort_owned=abort_valid&&states[abort_slot]!=FREE&&abort_tag==tags[abort_slot]&&
   abort_head==heads[abort_slot]&&abort_tile==tiles[abort_slot];
 wire abort_current=abort_owned&&emitting&&abort_slot==selected_slot;
 assign begin_ready=states[begin_slot]==FREE&&!abort_valid&&!rst;
 wire begin_fire=begin_valid&&begin_ready;
 assign emit_ready=!emitting&&states[emit_slot]==VALID&&!abort_valid&&!begin_fire&&!rst;
 wire emit_fire=emit_valid&&emit_ready;
 assign write_ready=states[write_slot]==FILL&&!abort_valid&&!begin_fire&&!emit_fire&&!rst;
 wire write_fire=write_valid&&write_ready;
 reg bad_codes;reg [29:0]new_expected;
 integer i,g;
 always @*begin
   bad_codes=0;new_expected=0;
   for(integer lane=0;lane<32;lane=lane+1)if(write_codes[lane*8+7])bad_codes=1;
   for(integer gr=0;gr<3;gr=gr+1)for(integer row=0;row<10;row=row+1)
     if(gr<begin_groups&&row<begin_rows)new_expected[gr*10+row]=1;
 end
 wire [5:0]write_bit_index=write_group*10+write_row;
 wire [29:0]write_bit=30'd1<<write_bit_index;
 reg owned_scales_good;reg[31:0]scale_word;
 always @*begin
  owned_scales_good=1;scale_word=0;
  for(integer sw=0;sw<30;sw=sw+1)begin
   scale_word=owned_scale_table[sw*32+:32];
   if(scale_word[31]||scale_word[30:23]==255||(scale_word[30:23]==0&&scale_word[22:0]!=0))owned_scales_good=0;
  end
 end
 wire packet_good=write_tag==tags[write_slot]&&write_head==heads[write_slot]&&write_tile==tiles[write_slot]&&
   write_row<rows[write_slot]&&write_group<groups[write_slot]&&!(|(seen[write_slot]&write_bit))&&!bad_codes;
 wire shape_good=begin_rows>=1&&begin_rows<=10&&begin_groups>=1&&begin_groups<=3&&
   begin_row_base%10==0&&({1'b0,begin_row_base}+begin_rows)<=352;
 wire emit_good=emit_tag==tags[emit_slot]&&emit_head==heads[emit_slot]&&emit_tile==tiles[emit_slot]&&owned_scales_good;
 // Payload capture can prewrite a held correct packet during begin/emit
 // arbitration. Only the original write_fire updates seen/VALID. Reset and
 // cancellation still block every RAM write; no extra RAM port is added.
 assign payload_ram_write=write_valid&&states[write_slot]==FILL&&!abort_valid&&!rst&&packet_good;
 wire advance1=!q1_valid||context_ready;
 wire advance0=!q0_valid||advance1;
 wire read_fire=emitting&&issue_group<4&&advance0&&!abort_current&&!rst;
 wire pop=context_valid&&context_ready;
 wire [2879:0]bank_data;
 assign context_valid=emitting&&q1_valid&&!abort_current&&!rst;
 assign context_data=q1_data;assign context_tag=active_tag;assign context_head=active_head;
 assign context_tile=active_tile;assign context_group=q1_group;
 assign slot_valid={states[1]==VALID,states[0]==VALID};assign slot_states={states[1],states[0]};
 genvar row_bank;
 generate for(row_bank=0;row_bank<10;row_bank=row_bank+1)begin:R
   probability_packet_bank #(.USE_BRAM(USE_BRAM))bank(clk,
     payload_ram_write&&write_row==row_bank,{write_slot,write_group},{32'd0,write_codes},
     read_fire,{selected_slot,issue_group[1:0]},bank_data[row_bank*288+:288]);
 end endgenerate
 always @(posedge clk)begin
   done<=0;failed<=0;
   if(rst)begin
     states[0]<=FREE;states[1]<=FREE;seen[0]<=0;seen[1]<=0;emitting<=0;issue_group<=0;
     q0_valid<=0;q1_valid<=0;error_code<=0;
   end else begin
     if(emitting&&!abort_current)begin
       if(advance1)begin
         q1_valid<=q0_valid;
         if(q0_valid)begin
           q1_group<=q0_group;q1_data[2888:2880]<=active_base;
           for(i=0;i<10;i=i+1)begin
             q1_data[i*256+:256]<=q0_live&&q0_rows[i]?bank_data[i*288+:256]:256'd0;
             q1_data[2560+i*32+:32]<=q0_live&&q0_rows[i]?owned_scale_table[(i*3+q0_group)*32+:32]:32'd0;
           end
         end
       end
       if(advance0)begin
         q0_valid<=read_fire;
         if(read_fire)begin
           q0_group<=issue_group[1:0];q0_live<=issue_group<active_groups;
           for(i=0;i<10;i=i+1)q0_rows[i]<=i<active_rows;
         end
       end
       if(read_fire)issue_group<=issue_group+1'b1;
       if(pop&&q1_group==3)begin emitting<=0;states[selected_slot]<=FREE;done<=1;q0_valid<=0;q1_valid<=0;end
     end
     if(abort_valid)begin
       if(!abort_owned)begin failed<=1;error_code<=5;end
       else begin
         states[abort_slot]<=FREE;seen[abort_slot]<=0;failed<=1;error_code<=4;
         if(abort_current)begin emitting<=0;q0_valid<=0;q1_valid<=0;end
       end
     end else if(begin_fire)begin
       if(!shape_good)begin failed<=1;error_code<=1;end
       else begin
         states[begin_slot]<=FILL;tags[begin_slot]<=begin_tag;heads[begin_slot]<=begin_head;tiles[begin_slot]<=begin_tile;
         rows[begin_slot]<=begin_rows;groups[begin_slot]<=begin_groups;bases[begin_slot]<=begin_row_base;
         seen[begin_slot]<=0;expected[begin_slot]<=new_expected;error_code<=0;
       end
     end else if(emit_fire)begin
       if(!emit_good)begin failed<=1;error_code<=3;end
       else begin
         states[emit_slot]<=DRAIN;emitting<=1;selected_slot<=emit_slot;issue_group<=0;q0_valid<=0;q1_valid<=0;
         active_tag<=tags[emit_slot];active_head<=heads[emit_slot];active_tile<=tiles[emit_slot];
         active_rows<=rows[emit_slot];active_groups<=groups[emit_slot];active_base<=bases[emit_slot];error_code<=0;
       end
     end else if(write_fire)begin
       if(!packet_good)begin states[write_slot]<=FREE;seen[write_slot]<=0;failed<=1;error_code<=2;end
       else begin
         seen[write_slot]<=seen[write_slot]|write_bit;
         if((seen[write_slot]|write_bit)==expected[write_slot])states[write_slot]<=VALID;
       end
     end
   end
 end
`ifndef SYNTHESIS
 reg held_scale_table=0;reg[959:0]held_scales;
 always @(posedge clk)begin
  if(rst||!emitting)held_scale_table<=0;
  else begin
   if(held_scale_table&&owned_scale_table!==held_scales)$fatal(1,"owned scale changed during actual cache read");
   held_scale_table<=1;held_scales<=owned_scale_table;
  end
 end
`endif
 initial begin if(USE_BRAM!=0&&USE_BRAM!=1)$fatal(1,"two storage policies");end
endmodule
