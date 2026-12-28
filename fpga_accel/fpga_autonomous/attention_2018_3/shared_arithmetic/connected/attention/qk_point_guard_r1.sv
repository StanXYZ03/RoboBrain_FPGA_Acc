`timescale 1ns/1ps
// Private scale scanner. Complete owner/index/lease checks belong to the
// loader; RAM writes and these scan handshakes must be the same accepted word.
// K-head statistics persist across query_begin, matching resident K storage.
// For two G32 terms, |dot|<=2^19 and strict scale upper bounds 2^ca,2^cw:
// R>=ca+cw-18 bounds real magnitude below 2^38, plus at most one RNE unit.
// This validates an existing R; it never silently changes the numeric policy.
module qk_point_guard_r1(
 input wire clk,input wire rst,
 input wire query_begin,input wire[4:0]query_scale_count,
 input wire key_begin,input wire[9:0]key_scale_count,
 input wire a_valid,output wire a_ready,input wire[31:0]a_scale,
 input wire w_valid,output wire w_ready,input wire[15:0]w_scale,
 input wire signed[7:0]preferred_R,
 output wire plan_valid,output wire point_safe,output wire signed[9:0]minimum_R,
 output reg query_complete=0,key_complete=0,
 output reg bad_query=0,bad_key=0,
 output reg[4:0]accepted_a=0,output reg[9:0]accepted_w=0);
 reg query_active=0,key_active=0,a_seen=0,w_seen=0;
 reg[4:0]expected_a=0;reg[9:0]expected_w=0;
 reg signed[9:0]maximum_a=10'sh200,maximum_w=10'sh200;
 wire a_count_bad=query_scale_count<2||query_scale_count>20||query_scale_count[0];
 wire w_count_bad=key_scale_count<64||key_scale_count>704||key_scale_count[0];
 assign a_ready=!rst&&query_active&&!query_complete&&!query_begin;
 assign w_ready=!rst&&key_active&&!key_complete&&!key_begin;
 wire a_take=a_valid&&a_ready,w_take=w_valid&&w_ready;
 wire[7:0]ax=a_scale[30:23];wire[22:0]af=a_scale[22:0];
 wire[4:0]wx=w_scale[14:10];wire[9:0]wf=w_scale[9:0];
 wire a_legal=!a_scale[31]&&ax!=255&&!(ax==0&&af!=0);
 wire w_legal=!w_scale[15]&&wx!=31;
 wire a_nonzero=(ax!=0)||(af!=0),w_nonzero=(wx!=0)||(wf!=0);
 wire signed[9:0]a_exponent=$signed({2'b00,ax})-10'sd126;
 wire signed[9:0]w_exponent=wx==0?-10'sd14:($signed({5'b0,wx})-10'sd14);
 wire signed[9:0]nonzero_minimum=maximum_a+maximum_w-10'sd18;
 assign minimum_R=(!a_seen||!w_seen)?-10'sd128:nonzero_minimum;
 assign plan_valid=!rst&&!query_begin&&!key_begin&&query_complete&&key_complete;
 assign point_safe=plan_valid&&!bad_query&&!bad_key&&
   ((!a_seen||!w_seen)||($signed({{2{preferred_R[7]}},preferred_R})>=minimum_R));
 always @(posedge clk)begin
  if(rst)begin
   query_active<=0;key_active<=0;query_complete<=0;key_complete<=0;bad_query<=0;bad_key<=0;
   a_seen<=0;w_seen<=0;maximum_a<=10'sh200;maximum_w<=10'sh200;
   expected_a<=0;expected_w<=0;accepted_a<=0;accepted_w<=0;
  end else begin
   if(query_begin)begin
    query_active<=1;query_complete<=a_count_bad;bad_query<=a_count_bad;a_seen<=0;maximum_a<=10'sh200;
    expected_a<=query_scale_count;accepted_a<=0;
   end else if(a_take)begin
    accepted_a<=accepted_a+1'b1;if(accepted_a+1'b1==expected_a)query_complete<=1;
    if(!a_legal)bad_query<=1;
    if(a_legal&&a_nonzero)begin a_seen<=1;if(!a_seen||a_exponent>maximum_a)maximum_a<=a_exponent;end
   end
   if(key_begin)begin
    key_active<=1;key_complete<=w_count_bad;bad_key<=w_count_bad;w_seen<=0;maximum_w<=10'sh200;
    expected_w<=key_scale_count;accepted_w<=0;
   end else if(w_take)begin
    accepted_w<=accepted_w+1'b1;if(accepted_w+1'b1==expected_w)key_complete<=1;
    if(!w_legal)bad_key<=1;
    if(w_legal&&w_nonzero)begin w_seen<=1;if(!w_seen||w_exponent>maximum_w)maximum_w<=w_exponent;end
   end
  end
 end
 `ifndef SYNTHESIS
 always @(posedge clk)if(!rst)begin
  if(a_take&&accepted_a>=expected_a)$fatal(1,"point A count overrun");
  if(w_take&&accepted_w>=expected_w)$fatal(1,"point K count overrun");
  if(point_safe&&(!plan_valid||bad_query||bad_key))$fatal(1,"unsafe point guard qualification");
  if(plan_valid&&a_seen&&w_seen&&(minimum_R < -10'sd157||minimum_R>10'sd126))$fatal(1,"point exponent bound outside finite domain");
 end
 `endif
endmodule
