`timescale 1ns/1ps
// Actual U21 sums and U16 coefficients; one frozen two-cycle mass lane.
// Descriptor references cannot be reused before the corresponding cache drain.
module native_u25_mass_state_r2(
 input wire clk,input wire rst,
 input wire query_begin,input wire[15:0]query_tag,input wire[187:0]query_meta,
 input wire allocate,input wire allocate_slot,input wire[15:0]allocate_tag,input wire[187:0]allocate_meta,
 input wire release_valid,input wire release_slot,
 input wire coefficient_fire,input wire coefficient_payload_present,input wire[15:0]coefficient_tag,input wire[187:0]coefficient_meta,
 input wire[2:0]coefficient_group,input wire[511:0]coefficient_values,input wire[31:0]coefficient_mask,
 input wire local_fire,input wire[15:0]local_tag,input wire[187:0]local_meta,
 input wire[3:0]local_row,input wire[1:0]local_group,input wire[20:0]local_mass,
 output wire[1:0]snapshot_known,output wire[499:0]snapshot_values,output wire idle,
 output reg fatal_error=0,output reg[7:0]fatal_code=0,
 output wire debug_issue,output wire debug_return,output wire[8:0]debug_ticket,
 output wire[24:0]debug_updated_mass
);
 function automatic[1:0]tile_ref(input[187:0]h);
 begin case(h[66:51])0:tile_ref=0;96:tile_ref=1;192:tile_ref=2;default:tile_ref=3;endcase end endfunction
 function automatic[123:0]query_owner(input[187:0]h);
 begin query_owner={h[178:131],h[98:67],h[50:15],h[7:0]};end endfunction
 reg live=0;reg[15:0]owner_tag=0;reg[187:0]owner_meta=0;
 reg[1:0]owned=0,known=0;reg[187:0]descriptors[0:1];
 reg[29:0]mass_seen[0:1];reg[2:0]coefficient_seen[0:1];
 reg[3:0]expected_local_row[0:1];reg[1:0]expected_local_group[0:1];
 reg[20:0]local_values[0:59];
 // Fixed slot/group banks, each with ten fixed row-pair destinations.
 // Every valid row still writes exactly its original two U16 operands.
 reg[319:0]coefficient_banks[0:5];
 wire[15:0]alphas[0:59],betas[0:59];
 genvar coefficient_slot,coefficient_group_index,coefficient_row;
 generate
  for(coefficient_slot=0;coefficient_slot<2;coefficient_slot=coefficient_slot+1)begin:COEFFICIENT_SLOT
   for(coefficient_group_index=0;coefficient_group_index<3;coefficient_group_index=coefficient_group_index+1)begin:COEFFICIENT_GROUP
    for(coefficient_row=0;coefficient_row<10;coefficient_row=coefficient_row+1)begin:COEFFICIENT_ROW
     assign alphas[coefficient_slot*30+coefficient_row*3+coefficient_group_index]=
      coefficient_banks[coefficient_slot*3+coefficient_group_index][coefficient_row*32+:16];
     assign betas[coefficient_slot*30+coefficient_row*3+coefficient_group_index]=
      coefficient_banks[coefficient_slot*3+coefficient_group_index][coefficient_row*32+16+:16];
    end
   end
  end
 endgenerate
 wire cslot=tile_ref(coefficient_meta)&1'b1,mslot=tile_ref(local_meta)&1'b1;
 // Payload storage is not a validity signal. Open banks may sample stale
 // or invalid input even in reset/abort; every valid C edge overwrites all
 // valid row pairs before coefficient_seen can permit an arithmetic issue.
 // Once seen, retain the bank until allocation/query reset clears validity.
 wire[59:0]coefficient_payload_write_mask,coefficient_payload_candidate_mask;
 genvar pre_slot,pre_group,pre_row;
 generate for(pre_slot=0;pre_slot<2;pre_slot=pre_slot+1)begin:PRE_SLOT
  for(pre_group=0;pre_group<3;pre_group=pre_group+1)begin:PRE_GROUP
   for(pre_row=0;pre_row<10;pre_row=pre_row+1)begin:PRE_ROW
    assign coefficient_payload_candidate_mask[(pre_slot*3+pre_group)*10+pre_row]=
     cslot==pre_slot&&coefficient_group==pre_group&&!coefficient_seen[pre_slot][pre_group]&&pre_row<coefficient_meta[18:15];
   end
  end
 end endgenerate
 // Do not sample score-exponential packets on the shared physical bus.
 assign coefficient_payload_write_mask=coefficient_payload_candidate_mask&{60{coefficient_payload_present}};
 always @(posedge clk)begin
  if(coefficient_payload_write_mask[0])coefficient_banks[0][0+:32]<=coefficient_values[0+:32];
  if(coefficient_payload_write_mask[1])coefficient_banks[0][32+:32]<=coefficient_values[32+:32];
  if(coefficient_payload_write_mask[2])coefficient_banks[0][64+:32]<=coefficient_values[64+:32];
  if(coefficient_payload_write_mask[3])coefficient_banks[0][96+:32]<=coefficient_values[96+:32];
  if(coefficient_payload_write_mask[4])coefficient_banks[0][128+:32]<=coefficient_values[128+:32];
  if(coefficient_payload_write_mask[5])coefficient_banks[0][160+:32]<=coefficient_values[160+:32];
  if(coefficient_payload_write_mask[6])coefficient_banks[0][192+:32]<=coefficient_values[192+:32];
  if(coefficient_payload_write_mask[7])coefficient_banks[0][224+:32]<=coefficient_values[224+:32];
  if(coefficient_payload_write_mask[8])coefficient_banks[0][256+:32]<=coefficient_values[256+:32];
  if(coefficient_payload_write_mask[9])coefficient_banks[0][288+:32]<=coefficient_values[288+:32];
  if(coefficient_payload_write_mask[10])coefficient_banks[1][0+:32]<=coefficient_values[0+:32];
  if(coefficient_payload_write_mask[11])coefficient_banks[1][32+:32]<=coefficient_values[32+:32];
  if(coefficient_payload_write_mask[12])coefficient_banks[1][64+:32]<=coefficient_values[64+:32];
  if(coefficient_payload_write_mask[13])coefficient_banks[1][96+:32]<=coefficient_values[96+:32];
  if(coefficient_payload_write_mask[14])coefficient_banks[1][128+:32]<=coefficient_values[128+:32];
  if(coefficient_payload_write_mask[15])coefficient_banks[1][160+:32]<=coefficient_values[160+:32];
  if(coefficient_payload_write_mask[16])coefficient_banks[1][192+:32]<=coefficient_values[192+:32];
  if(coefficient_payload_write_mask[17])coefficient_banks[1][224+:32]<=coefficient_values[224+:32];
  if(coefficient_payload_write_mask[18])coefficient_banks[1][256+:32]<=coefficient_values[256+:32];
  if(coefficient_payload_write_mask[19])coefficient_banks[1][288+:32]<=coefficient_values[288+:32];
  if(coefficient_payload_write_mask[20])coefficient_banks[2][0+:32]<=coefficient_values[0+:32];
  if(coefficient_payload_write_mask[21])coefficient_banks[2][32+:32]<=coefficient_values[32+:32];
  if(coefficient_payload_write_mask[22])coefficient_banks[2][64+:32]<=coefficient_values[64+:32];
  if(coefficient_payload_write_mask[23])coefficient_banks[2][96+:32]<=coefficient_values[96+:32];
  if(coefficient_payload_write_mask[24])coefficient_banks[2][128+:32]<=coefficient_values[128+:32];
  if(coefficient_payload_write_mask[25])coefficient_banks[2][160+:32]<=coefficient_values[160+:32];
  if(coefficient_payload_write_mask[26])coefficient_banks[2][192+:32]<=coefficient_values[192+:32];
  if(coefficient_payload_write_mask[27])coefficient_banks[2][224+:32]<=coefficient_values[224+:32];
  if(coefficient_payload_write_mask[28])coefficient_banks[2][256+:32]<=coefficient_values[256+:32];
  if(coefficient_payload_write_mask[29])coefficient_banks[2][288+:32]<=coefficient_values[288+:32];
  if(coefficient_payload_write_mask[30])coefficient_banks[3][0+:32]<=coefficient_values[0+:32];
  if(coefficient_payload_write_mask[31])coefficient_banks[3][32+:32]<=coefficient_values[32+:32];
  if(coefficient_payload_write_mask[32])coefficient_banks[3][64+:32]<=coefficient_values[64+:32];
  if(coefficient_payload_write_mask[33])coefficient_banks[3][96+:32]<=coefficient_values[96+:32];
  if(coefficient_payload_write_mask[34])coefficient_banks[3][128+:32]<=coefficient_values[128+:32];
  if(coefficient_payload_write_mask[35])coefficient_banks[3][160+:32]<=coefficient_values[160+:32];
  if(coefficient_payload_write_mask[36])coefficient_banks[3][192+:32]<=coefficient_values[192+:32];
  if(coefficient_payload_write_mask[37])coefficient_banks[3][224+:32]<=coefficient_values[224+:32];
  if(coefficient_payload_write_mask[38])coefficient_banks[3][256+:32]<=coefficient_values[256+:32];
  if(coefficient_payload_write_mask[39])coefficient_banks[3][288+:32]<=coefficient_values[288+:32];
  if(coefficient_payload_write_mask[40])coefficient_banks[4][0+:32]<=coefficient_values[0+:32];
  if(coefficient_payload_write_mask[41])coefficient_banks[4][32+:32]<=coefficient_values[32+:32];
  if(coefficient_payload_write_mask[42])coefficient_banks[4][64+:32]<=coefficient_values[64+:32];
  if(coefficient_payload_write_mask[43])coefficient_banks[4][96+:32]<=coefficient_values[96+:32];
  if(coefficient_payload_write_mask[44])coefficient_banks[4][128+:32]<=coefficient_values[128+:32];
  if(coefficient_payload_write_mask[45])coefficient_banks[4][160+:32]<=coefficient_values[160+:32];
  if(coefficient_payload_write_mask[46])coefficient_banks[4][192+:32]<=coefficient_values[192+:32];
  if(coefficient_payload_write_mask[47])coefficient_banks[4][224+:32]<=coefficient_values[224+:32];
  if(coefficient_payload_write_mask[48])coefficient_banks[4][256+:32]<=coefficient_values[256+:32];
  if(coefficient_payload_write_mask[49])coefficient_banks[4][288+:32]<=coefficient_values[288+:32];
  if(coefficient_payload_write_mask[50])coefficient_banks[5][0+:32]<=coefficient_values[0+:32];
  if(coefficient_payload_write_mask[51])coefficient_banks[5][32+:32]<=coefficient_values[32+:32];
  if(coefficient_payload_write_mask[52])coefficient_banks[5][64+:32]<=coefficient_values[64+:32];
  if(coefficient_payload_write_mask[53])coefficient_banks[5][96+:32]<=coefficient_values[96+:32];
  if(coefficient_payload_write_mask[54])coefficient_banks[5][128+:32]<=coefficient_values[128+:32];
  if(coefficient_payload_write_mask[55])coefficient_banks[5][160+:32]<=coefficient_values[160+:32];
  if(coefficient_payload_write_mask[56])coefficient_banks[5][192+:32]<=coefficient_values[192+:32];
  if(coefficient_payload_write_mask[57])coefficient_banks[5][224+:32]<=coefficient_values[224+:32];
  if(coefficient_payload_write_mask[58])coefficient_banks[5][256+:32]<=coefficient_values[256+:32];
  if(coefficient_payload_write_mask[59])coefficient_banks[5][288+:32]<=coefficient_values[288+:32];
 end
 reg[24:0]history[0:9];reg[9:0]row_busy=0;
 reg[249:0]snapshots[0:1];reg[2:0]next_tile=0,total_tiles=0,returned_tiles=0;
 reg[1:0]next_group=0;reg[3:0]next_row=0;
 wire selected_slot=next_tile[0];wire[187:0]selected_meta=descriptors[selected_slot];
 wire[3:0]selected_rows=selected_meta[18:15];wire[1:0]selected_groups=selected_meta[14:13];
 wire[5:0]selected_index=next_row*3+next_group;
 wire[6:0]selected_address=(selected_slot?7'd30:7'd0)+selected_index;
 wire[5:0]mass_index=local_row*3+local_group;
 wire[31:0]expected_coefficient_mask;
 genvar lane;
 generate for(lane=0;lane<32;lane=lane+1)begin:EXPECTED_MASK
  assign expected_coefficient_mask[lane]=(lane/2)<coefficient_meta[18:15];
 end endgenerate
 reg first_alpha_bad;
 always @*begin
  first_alpha_bad=0;
  for(integer ar=0;ar<10;ar=ar+1)
   if(coefficient_meta[66:51]==0&&coefficient_group==0&&ar<coefficient_meta[18:15]&&coefficient_values[ar*32+:16]!=0)first_alpha_bad=1;
 end
 wire lane_done,lane_ready,lane_idle;wire[63:0]lane_answer;
 reg valid0=0,valid1=0;reg[8:0]ticket0=0,ticket1=0;
 // One always-consumed return stage. Bounds/status are checked BEFORE
 // narrowing to U25. The complete nine-bit immutable descriptor reference
 // travels with the value; descriptor reuse waits for this stage to drain.
 reg return_valid_q=0,return_good_q=0;
 reg[8:0]return_ticket_q=0;reg[24:0]return_value_q=0;
 wire raw_return_good=valid1&&lane_done&&lane_answer[63:32]==32'd1&&lane_answer[31:0]<=32'd23068320;
 wire return_slot=return_ticket_q[8];wire[1:0]return_tile=return_ticket_q[7:6];
 wire[3:0]return_row=return_ticket_q[5:2];wire[1:0]return_group=return_ticket_q[1:0];
 wire return_good=return_valid_q&&return_good_q;
 wire bypass=return_good&&return_row==next_row;
 wire[24:0]previous=bypass?return_value_q:history[next_row];
 wire can_issue=live&&!rst&&!fatal_error&&next_tile<total_tiles&&owned[selected_slot]&&
  tile_ref(selected_meta)==next_tile[1:0]&&next_row<selected_rows&&next_group<selected_groups&&
  coefficient_seen[selected_slot][next_group]&&mass_seen[selected_slot][selected_index]&&
  (!row_busy[next_row]||bypass);
 wire issue=can_issue&&lane_ready;
 fixed_probability_mass_lane lane_unit(.ap_clk(clk),.ap_rst(rst),.ap_start(can_issue),
  .ap_done(lane_done),.ap_ready(lane_ready),.ap_idle(lane_idle),
  .alpha(alphas[selected_address]),.beta(betas[selected_address]),.mass({7'd0,previous}),
  .local_r({11'd0,local_values[selected_address]}),.ap_return(lane_answer));
 assign snapshot_known=known;assign snapshot_values={snapshots[1],snapshots[0]};
 assign idle=live&&next_tile==total_tiles&&returned_tiles==total_tiles&&!valid0&&!valid1&&!return_valid_q&&row_busy==0;
 assign debug_issue=issue;assign debug_return=return_valid_q;assign debug_ticket=return_ticket_q;
 assign debug_updated_mass=return_value_q;
 integer r;
 always @(posedge clk)begin
  if(rst)begin
   live<=0;owner_tag<=0;owner_meta<=0;owned<=0;known<=0;next_tile<=0;total_tiles<=0;returned_tiles<=0;
   next_group<=0;next_row<=0;row_busy<=0;valid0<=0;valid1<=0;return_valid_q<=0;return_good_q<=0;fatal_error<=0;fatal_code<=0;
   mass_seen[0]<=0;mass_seen[1]<=0;coefficient_seen[0]<=0;coefficient_seen[1]<=0;
   expected_local_row[0]<=0;expected_local_row[1]<=0;expected_local_group[0]<=0;expected_local_group[1]<=0;
   for(r=0;r<10;r=r+1)history[r]<=0;
  end else if(!fatal_error)begin
   valid0<=issue;valid1<=valid0;ticket1<=ticket0;
   return_valid_q<=lane_done;
   if(lane_done)begin
    return_ticket_q<=ticket1;return_value_q<=lane_answer[24:0];return_good_q<=raw_return_good;
   end
   if(query_begin)begin
    live<=1;owner_tag<=query_tag;owner_meta<=query_meta;owned<=0;known<=0;
    next_tile<=0;total_tiles<=query_meta[34:19]==128?3'd2:3'd4;returned_tiles<=0;
    next_group<=0;next_row<=0;row_busy<=0;valid0<=0;valid1<=0;return_valid_q<=0;return_good_q<=0;
    mass_seen[0]<=0;mass_seen[1]<=0;coefficient_seen[0]<=0;coefficient_seen[1]<=0;
    expected_local_row[0]<=0;expected_local_row[1]<=0;expected_local_group[0]<=0;expected_local_group[1]<=0;
    for(r=0;r<10;r=r+1)history[r]<=0;
    if(valid0||valid1||return_valid_q||allocate||coefficient_fire||local_fire)begin fatal_error<=1;fatal_code<=8'ha0;end
   end else begin
    if(release_valid)begin
     if(!owned[release_slot]||!known[release_slot])begin fatal_error<=1;fatal_code<=8'ha1;end
     owned[release_slot]<=0;known[release_slot]<=0;
    end
    if(allocate)begin
     // Allocation mirrors a raw native header reservation, before the native
     // source has checked the completed data frame. Retain the full header;
     // validate query ownership when actual validated operands arrive below.
     // Otherwise a bad raw tile header would abort earlier than the existing
     // source contract and could strand a producer still sending its frame.
     if(!live||allocate_tag!=owner_tag||allocate_slot!=(tile_ref(allocate_meta)&2'd1)||
       (owned[allocate_slot]&&!(release_valid&&release_slot==allocate_slot)))begin fatal_error<=1;fatal_code<=8'ha2;end
     else begin
      owned[allocate_slot]<=1;known[allocate_slot]<=0;descriptors[allocate_slot]<=allocate_meta;
      mass_seen[allocate_slot]<=0;coefficient_seen[allocate_slot]<=0;
      expected_local_row[allocate_slot]<=0;expected_local_group[allocate_slot]<=0;
     end
    end
    if(coefficient_fire)begin
     if(!live||!owned[cslot]||coefficient_tag!=owner_tag||coefficient_meta!=descriptors[cslot]||
       query_owner(coefficient_meta)!=query_owner(owner_meta)||coefficient_meta[187:179]!=owner_meta[187:179]||
       coefficient_group>=3||coefficient_group>=coefficient_meta[14:13]||coefficient_mask!=expected_coefficient_mask||first_alpha_bad)begin fatal_error<=1;fatal_code<=8'ha3;end
     else if(coefficient_seen[cslot][coefficient_group]||coefficient_seen[cslot]!=((3'd1<<coefficient_group)-1'b1))begin fatal_error<=1;fatal_code<=8'ha4;end
     else begin
      coefficient_seen[cslot][coefficient_group]<=1;
      // The payload is independently sampled only while this bank is
      // unvalidated. The original complete-owner/mask/order checks above
      // alone commit coefficient_seen. No new logical acceptance or issue.

     end
    end
    if(local_fire)begin
     if(!live||!owned[mslot]||local_tag!=owner_tag||local_meta!=descriptors[mslot]||local_row>=10||local_row>=local_meta[18:15]||
       query_owner(local_meta)!=query_owner(owner_meta)||local_meta[187:179]!=owner_meta[187:179]||
       local_group>=3||local_group>=local_meta[14:13]||local_mass<21'd65535||local_mass>21'd2097120)begin fatal_error<=1;fatal_code<=8'ha5;end
     else if(mass_seen[mslot][mass_index]||local_row!=expected_local_row[mslot]||local_group!=expected_local_group[mslot])begin fatal_error<=1;fatal_code<=8'ha6;end
     else begin
      mass_seen[mslot][mass_index]<=1;local_values[(mslot?30:0)+mass_index]<=local_mass;
      if(local_row+1==local_meta[18:15])begin expected_local_row[mslot]<=0;expected_local_group[mslot]<=expected_local_group[mslot]+1'b1;end
      else expected_local_row[mslot]<=expected_local_row[mslot]+1'b1;
     end
    end
    // Raw HLS protocol/invalid-word errors keep their original two-cycle
    // detection edge. Only a validated result's normal delivery gains a stage.
    if(lane_done&&(!raw_return_good||!owned[ticket1[8]]||
       tile_ref(descriptors[ticket1[8]])!=ticket1[7:6]||!row_busy[ticket1[5:2]]))begin
     fatal_error<=1;fatal_code<=8'ha7;
    end
    if(return_valid_q)begin
     if(!return_good||!owned[return_slot]||tile_ref(descriptors[return_slot])!=return_tile||!row_busy[return_row])begin fatal_error<=1;fatal_code<=8'ha7;end
     else begin
      history[return_row]<=return_value_q;row_busy[return_row]<=0;
      if(return_group+1==descriptors[return_slot][14:13]&&return_row+1==descriptors[return_slot][18:15])begin
       for(r=0;r<10;r=r+1)snapshots[return_slot][r*25+:25]<=r<descriptors[return_slot][18:15]?(r==return_row?return_value_q:history[r]):25'd0;
       known[return_slot]<=1;returned_tiles<=returned_tiles+1'b1;
      end
     end
    end
    if(issue)begin
     ticket0<={selected_slot,next_tile[1:0],next_row,next_group};row_busy[next_row]<=1;
     if(next_row+1==selected_rows)begin
      next_row<=0;
      if(next_group+1==selected_groups)begin next_group<=0;next_tile<=next_tile+1'b1;end
      else next_group<=next_group+1'b1;
     end else next_row<=next_row+1'b1;
    end
    if(lane_done!=valid1)begin fatal_error<=1;fatal_code<=8'ha8;end
   end
  end
 end
`ifndef SYNTHESIS
 always @(posedge clk)if(!rst&&!fatal_error)begin
  if(coefficient_fire&&!coefficient_payload_present)$fatal(1,"accepted coefficient lacks local coefficient packet hint");
  if(can_issue&&!lane_ready)$fatal(1,"frozen mass lane unexpectedly denied scheduled command");
  if(issue&&!owned[selected_slot])$fatal(1,"mass issue without live full descriptor");
  if(query_begin&&(valid0||valid1||return_valid_q))$fatal(1,"mass owner reused before primitive drain");
 end
`endif
endmodule
