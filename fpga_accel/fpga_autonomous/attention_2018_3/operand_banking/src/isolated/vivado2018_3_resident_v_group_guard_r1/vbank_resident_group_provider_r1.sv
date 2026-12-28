`timescale 1ns/1ps
// Owned V group grants for an external resident operand store.
// A full V-object descriptor and generation stay live across query read leases.
// Prescan consumes the SAME accepted, validated block-scale as the BRAM writer.
module vbank_resident_group_provider_r1(
 input wire clk,input wire rst,
 input wire load_begin_valid,output wire load_begin_ready,
 input wire[15:0]load_begin_tag,input wire[187:0]load_begin_owner,
 input wire[15:0]load_begin_generation,input wire[15:0]load_key_count,
 input wire load_valid,output wire load_ready,input wire[15:0]load_tag,
 input wire[187:0]load_owner,input wire[15:0]load_generation,
 input wire[9:0]load_index,input wire[271:0]load_data,input wire load_last,
 input wire backing_write_ready,input wire backing_write_empty,
 output wire backing_write_valid,output wire[6:0]backing_write_column,
 output wire[4:0]backing_write_address,output wire[271:0]backing_write_payload,
 output wire bank_valid,output reg bank_loaded=0,
 output wire[15:0]bank_tag,output wire[187:0]bank_owner,
 output wire[15:0]bank_generation,output wire[15:0]bank_key_count,
 output wire[9:0]bank_block_count,output reg signed[7:0]bank_radix=0,
 output reg bank_zero_head=0,
 input wire acquire_valid,output wire acquire_ready,
 input wire[15:0]acquire_V_tag,input wire[187:0]acquire_V_owner,input wire[15:0]acquire_V_generation,
 input wire[15:0]acquire_query_tag,input wire[187:0]acquire_query_owner,
 output wire lease_valid,output wire lease_allocated,
 input wire read_valid,output wire read_ready,input wire[15:0]read_query_tag,
 input wire[187:0]read_query_owner,input wire[15:0]read_V_generation,
 input wire[187:0]read_V_owner,input wire[15:0]read_V_tag,input wire[9:0]read_index,
 output wire output_valid,input wire output_ready,output wire[3:0]output_group,
 output wire[15:0]output_query_tag,output wire[187:0]output_query_owner,
 output wire[15:0]output_V_tag,output wire[187:0]output_V_owner,output wire[15:0]output_V_generation,
 output wire[9:0]output_index,output wire output_last,
 input wire release_valid,output wire release_ready,
 input wire[15:0]release_query_tag,input wire[187:0]release_query_owner,
 input wire[15:0]release_V_tag,input wire[187:0]release_V_owner,input wire[15:0]release_V_generation,
 output reg lease_released=0,
 input wire retire_valid,output wire retire_ready,input wire[15:0]retire_tag,
 input wire[187:0]retire_owner,input wire[15:0]retire_generation,output reg bank_retired=0,
 input wire qualified_query_abort,
 input wire cancel_valid,input wire cancel_is_query,input wire[15:0]cancel_tag,
 input wire[187:0]cancel_owner,input wire[15:0]cancel_generation,
 output reg ignored_cancel=0,output reg failed=0,output reg[7:0]failed_code=0,
 output reg[15:0]failed_V_tag=0,output reg[187:0]failed_V_owner=0,output reg[15:0]failed_V_generation=0,
 output reg failed_query_valid=0,output reg[15:0]failed_query_tag=0,output reg[187:0]failed_query_owner=0
);
 localparam EMPTY=2'd0,LOADING=2'd1,AVAILABLE=2'd2,LEASED=2'd3;
 reg[1:0]state=EMPTY;
 reg[15:0]vtag=0,vgen=0,keys=0,qtag=0;
 reg[187:0]vowner=0,qowner=0;
 reg[9:0]count=0,write_next=0,read_next=0,out_index=0;
 reg out_valid=0;
 wire public_cancel_match=cancel_valid&&state!=EMPTY&&cancel_generation==vgen&&
  (cancel_is_query?(state==LEASED&&cancel_tag==qtag&&cancel_owner==qowner):
                    (cancel_tag==vtag&&cancel_owner==vowner));
 // Trusted only after full owner qualification by the enclosing single-owner controller.
 wire cancel_match=(qualified_query_abort&&state==LEASED)||public_cancel_match;
 wire begin_bad=load_key_count==0||load_key_count>352||load_key_count[4:0]!=0||
  load_begin_owner[187:180]!=8'd2||!load_begin_owner[179]||
  load_begin_owner[90:83]>15||load_begin_owner[34:19]!=load_key_count;
 wire[9:0]incoming_count={load_key_count[8:5],6'b0};
 wire hs_command_ready,hs_input_ready,hs_plan_valid,hs_failed;
 wire[7:0]hs_code;wire signed[7:0]hs_radix;wire hs_zero;
 wire[15:0]hs_tag,hs_gen;wire[187:0]hs_owner;wire[9:0]hs_count;
 wire begin_fire=load_begin_valid&&load_begin_ready;
 wire load_format_bad=load_data[271]||load_data[270:266]==5'd31;
 wire load_identity_good=load_tag==vtag&&load_owner==vowner&&load_generation==vgen;
 wire load_payload_good=load_identity_good&&!load_format_bad&&load_index==write_next&&
  load_last==({1'b0,write_next}+11'd1=={1'b0,count});
 wire load_fire=load_valid&&load_ready;
 wire ram_write_fire=load_fire&&load_payload_good;
 wire hs_plan_ready=state==LOADING&&!cancel_match&&backing_write_empty;
 wire hs_plan_fire=hs_plan_valid&&hs_plan_ready;
 assign load_begin_ready=!rst&&state==EMPTY&&!cancel_valid&&hs_command_ready&&backing_write_empty;
 assign load_ready=!rst&&state==LOADING&&!cancel_match&&hs_input_ready&&backing_write_ready;
 assign backing_write_valid=ram_write_fire;
 assign backing_write_column={1'b0,load_index[5:0]};
 assign backing_write_address=5'd8+{1'b0,load_index[9:6]};
 assign backing_write_payload=load_data;
 assign bank_valid=!rst&&(state==AVAILABLE||state==LEASED)&&!cancel_match;
 assign bank_tag=vtag;assign bank_owner=vowner;assign bank_generation=vgen;
 assign lease_allocated=!rst&&state==LEASED;
 assign bank_key_count=keys;assign bank_block_count=count;assign lease_valid=!rst&&state==LEASED&&!cancel_match;
 assign acquire_ready=!rst&&state==AVAILABLE&&!cancel_valid&&!retire_valid;
 assign retire_ready=!rst&&state==AVAILABLE&&!cancel_valid;
 wire acquire_V_bad=acquire_V_tag!=vtag||acquire_V_owner!=vowner||acquire_V_generation!=vgen;
 wire[16:0]query_end={1'b0,acquire_query_owner[82:67]}+{13'd0,acquire_query_owner[18:15]};
 wire query_geometry_bad=acquire_query_owner[187:180]!=8'd2||!acquire_query_owner[179]||
  acquire_query_owner[178:131]!=vowner[178:131]||
  acquire_query_owner[98:83]!=vowner[98:83]||
  acquire_query_owner[34:19]!=keys||acquire_query_owner[66:51]!=0||
  acquire_query_owner[50:35]==0||acquire_query_owner[50:35]>352||
  acquire_query_owner[18:15]==0||acquire_query_owner[18:15]>10||
  query_end>{1'b0,acquire_query_owner[50:35]}||
  acquire_query_owner[14:8]!=(keys>96?7'd96:keys[6:0]);
 assign read_ready=!rst&&state==LEASED&&read_next<count&&(!out_valid||output_ready)&&!cancel_valid&&!qualified_query_abort&&!release_valid;
 wire read_fire=read_valid&&read_ready;
 wire read_bad=read_query_tag!=qtag||read_query_owner!=qowner||read_V_generation!=vgen||
               read_V_owner!=vowner||read_V_tag!=vtag;
 wire read_index_bad=read_index!=read_next;
 wire group_grant=read_fire&&!read_bad&&!read_index_bad;
 assign output_valid=!rst&&state==LEASED&&out_valid&&!cancel_match;
 assign output_group=out_index[9:6];assign output_query_tag=qtag;assign output_query_owner=qowner;
 assign output_V_tag=vtag;assign output_V_owner=vowner;assign output_V_generation=vgen;
 assign output_index=out_index;
 assign output_last=({1'b0,out_index}+11'd1)=={1'b0,count};
 assign release_ready=!rst&&state==LEASED&&read_next==count&&!out_valid&&!cancel_valid&&!qualified_query_abort;
 wire release_bad=release_query_tag!=qtag||release_query_owner!=qowner||
  release_V_tag!=vtag||release_V_owner!=vowner||release_V_generation!=vgen;
 wire retire_bad=retire_tag!=vtag||retire_owner!=vowner||retire_generation!=vgen;
 pv_head_radix_prescan_r1 prescan(
  .clk(clk),.rst(rst),
  .command_valid(begin_fire&&!begin_bad),.command_ready(hs_command_ready),
  .command_tag(load_begin_tag),.command_owner(load_begin_owner),.command_generation(load_begin_generation),
  .command_scale_count(incoming_count),
  .input_valid(load_valid&&state==LOADING&&!cancel_match&&backing_write_ready),.input_ready(hs_input_ready),
  .input_tag(load_tag),.input_owner(load_owner),.input_generation(load_generation),
  .input_index(load_index),.input_scale(load_data[271:256]),.input_last(load_last),
  .cancel_valid(cancel_match&&state==LOADING),.cancel_tag(vtag),.cancel_owner(vowner),.cancel_generation(vgen),
  .plan_valid(hs_plan_valid),.plan_ready(hs_plan_ready),
  .plan_tag(hs_tag),.plan_owner(hs_owner),.plan_generation(hs_gen),.plan_scale_count(hs_count),
  .plan_radix(hs_radix),.plan_zero_head(hs_zero),
  .done(),.failed(hs_failed),.failed_code(hs_code),.failed_tag(),.failed_owner(),.failed_generation(),
  .failure_discards_owner(),.ignored_cancel());
 task automatic fail_owned(input[7:0]reason);
 begin
  failed<=1;failed_code<=reason;failed_V_tag<=vtag;failed_V_owner<=vowner;failed_V_generation<=vgen;
  failed_query_valid<=state==LEASED;failed_query_tag<=qtag;failed_query_owner<=qowner;
  state<=EMPTY;out_valid<=0;read_next<=0;write_next<=0;
 end endtask
 always @(posedge clk)begin
  bank_loaded<=0;bank_retired<=0;lease_released<=0;failed<=0;ignored_cancel<=0;
  if(rst)begin state<=EMPTY;out_valid<=0;read_next<=0;write_next<=0;count<=0;failed_code<=0;failed_query_valid<=0;end
  else begin
   if(cancel_valid&&!cancel_match)ignored_cancel<=1;
   if(cancel_match)fail_owned(8'h04);
   else if(state==LOADING&&hs_failed)fail_owned(hs_code);
   else begin
    if(output_valid&&output_ready)out_valid<=0;
    if(begin_fire)begin
     vtag<=load_begin_tag;vowner<=load_begin_owner;vgen<=load_begin_generation;keys<=load_key_count;
     count<=incoming_count;write_next<=0;read_next<=0;out_valid<=0;failed_code<=0;
     if(begin_bad)begin
      state<=EMPTY;failed<=1;failed_code<=8'hf0;
      failed_V_tag<=load_begin_tag;failed_V_owner<=load_begin_owner;failed_V_generation<=load_begin_generation;
      failed_query_valid<=0;
     end else state<=LOADING;
    end else if(ram_write_fire)write_next<=write_next+1'b1;
    else if(hs_plan_fire)begin
     if(hs_tag!=vtag||hs_owner!=vowner||hs_gen!=vgen||hs_count!=count||write_next!=count)
      fail_owned(8'hf5);
     else begin state<=AVAILABLE;bank_loaded<=1;bank_radix<=hs_radix;bank_zero_head<=hs_zero;end
    end else if(retire_valid&&retire_ready)begin
     if(retire_bad)fail_owned(8'hf7);
     else begin state<=EMPTY;bank_retired<=1;end
    end else if(acquire_valid&&acquire_ready)begin
     if(acquire_V_bad||query_geometry_bad)fail_owned(acquire_V_bad?8'hf1:8'hf2);
     else begin state<=LEASED;qtag<=acquire_query_tag;qowner<=acquire_query_owner;read_next<=0;out_valid<=0;end
    end else if(read_fire)begin
     if(read_bad||read_index_bad)fail_owned(read_bad?8'hf3:8'hf4);
     else begin read_next<=read_next+10'd64;out_index<=read_index+10'd63;out_valid<=1;end
    end else if(release_valid&&release_ready)begin
     if(release_bad)fail_owned(8'hf6);
     else begin state<=AVAILABLE;lease_released<=1;end
    end
   end
  end
 end
`ifndef SYNTHESIS
 reg held=0;reg[434:0]held_bundle;
 wire[434:0]whole_output={output_query_tag,output_query_owner,output_V_tag,output_V_owner,output_V_generation,output_index,output_last};
 always @(posedge clk)begin
  if(rst||cancel_match)held<=0;
  else begin
   if(qualified_query_abort&&state!=LEASED)$fatal(1,"private qualified abort without owned lease");
   if(held&&(!output_valid||whole_output!==held_bundle))$fatal(1,"held full V/query block changed");
   held<=output_valid&&!output_ready;if(output_valid&&!output_ready)held_bundle<=whole_output;
   if(ram_write_fire&&state!=LOADING)$fatal(1,"V RAM write without live load owner");
   if(group_grant&&(state!=LEASED||!bank_valid||read_index[5:0]!=0))$fatal(1,"V group read without exact live lease or alignment");
   if(bank_loaded&&(write_next!=count||!backing_write_empty))$fatal(1,"V plan before complete actual writes");
   if(state==LEASED&&read_next>count)$fatal(1,"V reads escaped head extent");
  end
 end
`endif
endmodule
