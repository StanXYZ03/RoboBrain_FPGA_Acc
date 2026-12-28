`timescale 1ns/1ps
// Private W40 PV head prescan. This consumes actual V-scale fields; the V
// memory provider and integration/clock qualification remain separate costs.
module pv_head_radix_prescan_r1(
 input wire clk,input wire rst,
 input wire command_valid,output wire command_ready,
 input wire[15:0]command_tag,input wire[187:0]command_owner,input wire[15:0]command_generation,
 input wire[9:0]command_scale_count,
 input wire input_valid,output wire input_ready,
 input wire[15:0]input_tag,input wire[187:0]input_owner,input wire[15:0]input_generation,
 input wire[9:0]input_index,input wire[15:0]input_scale,input wire input_last,
 input wire cancel_valid,input wire[15:0]cancel_tag,input wire[187:0]cancel_owner,input wire[15:0]cancel_generation,
 output wire plan_valid,input wire plan_ready,output wire[15:0]plan_tag,output wire[187:0]plan_owner,
 output wire[15:0]plan_generation,output wire[9:0]plan_scale_count,
 output reg signed[7:0]plan_radix=0,output reg plan_zero_head=0,
 output wire done,output reg failed=0,output reg[7:0]failed_code=0,
 output wire[15:0]failed_tag,output wire[187:0]failed_owner,output wire[15:0]failed_generation,
 output wire failure_discards_owner,output reg ignored_cancel=0
);
 reg active=0,plan_valid_q=0,seen_positive=0;
 reg[15:0]owner_tag=0,owner_generation=0;reg[187:0]owner=0;
 reg[9:0]scale_count=0,accepted=0;
 reg signed[6:0]maximum_ceil=-7'sd25;
 function automatic signed[6:0]half_ceil_exp(input[15:0]h);
 integer bi;
 begin
  if(h[14:10]!=0)
   half_ceil_exp=$signed({2'b00,h[14:10]})-7'sd15+(h[9:0]!=0?7'sd1:7'sd0);
  else begin
   half_ceil_exp=-7'sd24;
   for(bi=0;bi<10;bi=bi+1)
    if(h[9:0]>(10'd1<<bi))half_ceil_exp=bi+1-24;
  end
 end endfunction
 wire scale_format_bad=input_scale[15]||input_scale[14:10]==5'd31;
 wire scale_nonzero=|input_scale[14:0];
 wire signed[6:0]decoded_ceil=half_ceil_exp(input_scale);
 wire take_max=scale_nonzero&&(!seen_positive||decoded_ceil>maximum_ceil);
 wire signed[6:0]updated_maximum=take_max?decoded_ceil:maximum_ceil;
 wire updated_seen=seen_positive||scale_nonzero;
 wire cancel_match=cancel_valid&&(active||plan_valid_q)&&cancel_tag==owner_tag&&
   cancel_owner==owner&&cancel_generation==owner_generation;
 wire count_bad=command_scale_count==0||command_scale_count>704||command_scale_count[5:0]!=0;
 wire input_owner_bad=input_tag!=owner_tag||input_owner!=owner||input_generation!=owner_generation;
 wire index_bad=input_index!=accepted;
 wire final_field=({1'b0,accepted}+11'd1)=={1'b0,scale_count};
 wire last_bad=input_last!=final_field;
 assign command_ready=!rst&&!active&&!plan_valid_q&&!cancel_valid;
 assign input_ready=!rst&&active&&!cancel_match;
 assign plan_valid=!rst&&plan_valid_q&&!cancel_match;
 assign plan_tag=owner_tag;assign plan_owner=owner;assign plan_generation=owner_generation;
 assign plan_scale_count=scale_count;
 assign done=plan_valid&&plan_ready;
 assign failed_tag=owner_tag;assign failed_owner=owner;assign failed_generation=owner_generation;
 assign failure_discards_owner=failed;
 always @(posedge clk)begin
  failed<=0;ignored_cancel<=0;
  if(rst)begin
   active<=0;plan_valid_q<=0;seen_positive<=0;scale_count<=0;accepted<=0;
   maximum_ceil<=-7'sd25;failed_code<=0;
  end else begin
   if(cancel_valid&&!cancel_match)ignored_cancel<=1;
   if(cancel_match)begin
    active<=0;plan_valid_q<=0;seen_positive<=0;accepted<=0;
    failed<=1;failed_code<=8'h04;
   end else if(plan_valid_q&&plan_ready)plan_valid_q<=0;
   else if(command_valid&&command_ready)begin
    owner_tag<=command_tag;owner<=command_owner;owner_generation<=command_generation;
    scale_count<=command_scale_count;accepted<=0;seen_positive<=0;maximum_ceil<=-7'sd25;failed_code<=0;
    if(count_bad)begin active<=0;failed<=1;failed_code<=8'he0;end
    else active<=1;
   end else if(input_valid&&input_ready)begin
    if(input_owner_bad||scale_format_bad||index_bad||last_bad)begin
     active<=0;plan_valid_q<=0;failed<=1;
     failed_code<=input_owner_bad?8'he1:scale_format_bad?8'he2:index_bad?8'he3:8'he4;
    end else begin
     accepted<=accepted+1'b1;maximum_ceil<=updated_maximum;seen_positive<=updated_seen;
     if(final_field)begin
      active<=0;plan_valid_q<=1;plan_zero_head<=!updated_seen;
      // Original nonzero-head W40 rule: ceil(Pmax)=-6, +19+4-(40-2).
      // The old max() had no all-zero-head definition. Zero V is exact for
      // every grid; this private extension deterministically chooses radix 0.
      plan_radix<=updated_seen?($signed({updated_maximum[6],updated_maximum})-8'sd21):8'sd0;
     end
    end
   end
  end
 end
`ifndef SYNTHESIS
 reg held=0;reg[238:0]held_plan;
 wire[238:0]whole_plan={plan_tag,plan_owner,plan_generation,plan_scale_count,plan_radix,plan_zero_head};
 always @(posedge clk)begin
  if(rst||cancel_match)held<=0;
  else begin
   if(held&&(!plan_valid||whole_plan!==held_plan))$fatal(1,"held full prescan plan changed");
   held<=plan_valid&&!plan_ready;
   if(plan_valid&&!plan_ready)held_plan<=whole_plan;
   if(active&&plan_valid_q)$fatal(1,"overlapping scale scan/result owner");
   if(active&&accepted>=scale_count)$fatal(1,"scale scan escaped bounded extent");
   if(plan_valid&&!plan_zero_head&&($signed(plan_radix)<-45||$signed(plan_radix)>-5))
    $fatal(1,"nonzero head outside original W40 point bounds");
  end
 end
`endif
endmodule
