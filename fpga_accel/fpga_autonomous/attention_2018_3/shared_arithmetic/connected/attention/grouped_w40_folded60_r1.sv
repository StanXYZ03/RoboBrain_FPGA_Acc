`timescale 1ns/1ps
// Exact area candidate: two 60-scalar half-beats per original 120-scalar beat.
// The original upstream reservation holds the entire pair_data until high ACK.
// Each logical lane keeps its original G32 rounding and accumulation order.
module grouped_w40_folded60_r1 #(
 parameter integer TM=10,TN=96,PAIRS=60,RB=7,CB=6,PW=106+RB+CB,
 parameter integer DIRECT_FEEDBACK=0,SCALE_IMPL=1
)(input wire clk,input wire rst,input wire begin_valid,output wire begin_ready,
 input wire[8:0]begin_groups,input wire signed[7:0]begin_radix,
 input wire[PAIRS*PW-1:0]pair_data,input wire pair_valid,output wire pair_ready,
 output wire[PAIRS*80-1:0]out_data,output wire out_valid,input wire out_ready,
 output wire[2:0]out_phase,output wire out_last,output wire out_error);
 localparam integer LANES=PAIRS,HALF_WIDTH=PAIRS*40,CLUSTERS=(LANES+4)/5,REGIONS=(CLUSTERS+5)/6;
 reg active=0,invalid=0,all_sent=0,bad=0,audit_done=0,half_in=0;
 reg[8:0]groups=0,group_in=0;reg[2:0]phase_in=0,error_phase=0;
 reg signed[7:0]radix=0;
 wire lane_read[0:LANES-1],lane_write[0:LANES-1];wire[63:0]lane_result[0:LANES-1];
 wire can_feed=active&&!invalid&&!all_sent;
 wire take_half=pair_valid&&can_feed&&!rst&&lane_read[0];
 wire take_pair=pair_valid&&pair_ready,take_result=lane_write[0];
 wire[15:0]result_tag=lane_result[0][56:41];
 reg a_valid=0,b_valid=0,c_valid=0,d_valid=0;
 reg a_last=0,b_final=0,c_final=0,d_final=0;reg[3:0]a_phase=0;
 reg[LANES-1:0]b_bad=0;reg[CLUSTERS-1:0]c_bad=0;reg[REGIONS-1:0]d_bad=0;
 wire[HALF_WIDTH-1:0]updated_data;
 (* ram_style="block" *)reg[HALF_WIDTH-1:0]frame_store[0:15];
 reg[15:0]written=0;reg[2:0]read_phase=0;reg read_half=0,fetched_all=0;
 reg output_valid=0,output_error=0;reg[2:0]output_phase=0;
 reg[PAIRS*80-1:0]output_data;
 wire output_space=!output_valid||out_ready;
 wire[3:0]read_address={read_phase,read_half};
 wire fetch=!rst&&active&&!invalid&&!fetched_all&&output_space&&written[read_address]&&
            (read_address!=15||audit_done);
 assign begin_ready=!rst&&!active;
 assign pair_ready=!rst&&can_feed&&half_in&&lane_read[0];
 assign out_valid=!rst&&active&&(invalid||output_valid);
 assign out_data=invalid?{PAIRS*80{1'b0}}:output_data;
 assign out_phase=invalid?error_phase:output_phase;
 assign out_last=out_phase==7;
 assign out_error=invalid||output_error;
 genvar lane,p,cl,rg;
 generate for(lane=0;lane<LANES;lane=lane+1)begin:L
   localparam integer PAIR=lane/2;
   wire[PW-1:0]packet=half_in?pair_data[(PAIR+PAIRS/2)*PW+:PW]:pair_data[PAIR*PW+:PW];
   wire[RB+CB-1:0]expected_low[0:7],expected_high[0:7];
   for(p=0;p<8;p=p+1)begin:E
     localparam integer LOW_CELL=p*PAIRS+PAIR,HIGH_CELL=p*PAIRS+PAIR+PAIRS/2;
     assign expected_low[p]={CB'(LOW_CELL%(TN/2)),RB'(LOW_CELL/(TN/2))};
     assign expected_high[p]={CB'(HIGH_CELL%(TN/2)),RB'(HIGH_CELL/(TN/2))};
   end
   wire tag_error=packet[106+:RB+CB]!=(half_in?expected_high[phase_in]:expected_low[phase_in]);
   // Bit14 was reserved zero in the baseline; all remaining fields unchanged.
   wire[15:0]tag={tag_error,half_in,group_in,(group_in==groups-1),(group_in==0),phase_in};
   wire signed[20:0]dot=packet[(lane%2)*21+:21];
   wire[15:0]weight_scale=packet[74+(lane%2)*16+:16];
   wire[159:0]request={27'b0,tag,40'sd0,radix,dot,weight_scale,packet[42+:32]};
   if(SCALE_IMPL==0)begin:HLS2
   fixed_scale_right_lane u_scale(.ap_clk(clk),.ap_rst(rst),
     .input_r_dout(request),.input_r_empty_n(pair_valid&&can_feed&&!rst),.input_r_read(lane_read[lane]),
     .output_r_din(lane_result[lane]),.output_r_full_n(1'b1),.output_r_write(lane_write[lane]));
   end else begin:RTL3
   scale_delta_dsp3_r1 u_scale(.ap_clk(clk),.ap_rst(rst),
     .input_r_dout(request),.input_r_empty_n(pair_valid&&can_feed&&!rst),.input_r_read(lane_read[lane]),
     .output_r_din(lane_result[lane]),.output_r_full_n(1'b1),.output_r_write(lane_write[lane]));
   end
   reg signed[39:0]a_delta;reg a_math_valid,a_tag_bad;
   (* KEEP="TRUE",DONT_TOUCH="TRUE" *)reg[3:0]local_phase;
   (* KEEP="TRUE",DONT_TOUCH="TRUE" *)reg local_first;
   (* ram_style="distributed" *)reg signed[39:0]state[0:15];
   wire signed[39:0]old_state=local_first?40'sd0:state[local_phase];
   wire signed[40:0]updated=$signed({old_state[39],old_state})+$signed({a_delta[39],a_delta});
   wire arithmetic_valid=a_math_valid&&(updated[40]==updated[39]);
   assign updated_data[lane*40+:40]=arithmetic_valid?updated[39:0]:40'b0;
   always @(posedge clk)begin
     a_delta<=lane_result[lane][39:0];a_math_valid<=lane_result[lane][40];
     a_tag_bad<=lane_result[lane][56];local_phase<={lane_result[lane][43:41],lane_result[lane][55]};
     local_first<=lane_result[lane][44];
     if(!rst&&a_valid)state[local_phase]<=arithmetic_valid?updated[39:0]:40'b0;
     if(rst)b_bad[lane]<=0;
     else b_bad[lane]<=a_valid&&(!arithmetic_valid||a_tag_bad);
   end
 `ifndef SYNTHESIS
   always @(posedge clk)if(!rst)begin
     if(lane_read[lane]!==lane_read[0]||lane_write[lane]!==lane_write[0])$fatal(1,"fold60 scalar handshake divergence");
     if(take_result&&lane_result[lane][55:41]!==result_tag[14:0])$fatal(1,"fold60 scalar metadata divergence");
     if(a_valid&&local_phase!==a_phase)$fatal(1,"fold60 local phase divergence");
   end
 `endif
 end
 for(cl=0;cl<CLUSTERS;cl=cl+1)begin:C
   localparam integer N=(LANES-cl*5>=5)?5:LANES-cl*5;
   always @(posedge clk)if(rst)c_bad[cl]<=0;else c_bad[cl]<=b_valid&&(|b_bad[cl*5+:N]);
 end
 for(rg=0;rg<REGIONS;rg=rg+1)begin:R
   localparam integer N=(CLUSTERS-rg*6>=6)?6:CLUSTERS-rg*6;
   always @(posedge clk)if(rst)d_bad[rg]<=0;else d_bad[rg]<=c_valid&&(|c_bad[rg*6+:N]);
 end endgenerate
 always @(posedge clk)begin
   if(!rst&&a_valid&&a_last)frame_store[a_phase]<=updated_data;
   if(fetch)begin
     if(read_half)output_data[HALF_WIDTH+:HALF_WIDTH]<=frame_store[read_address];
     else output_data[0+:HALF_WIDTH]<=frame_store[read_address];
   end
   if(rst)begin
     active<=0;invalid<=0;all_sent<=0;bad<=0;audit_done<=0;half_in<=0;
     groups<=0;group_in<=0;phase_in<=0;error_phase<=0;
     a_valid<=0;b_valid<=0;c_valid<=0;d_valid<=0;a_last<=0;b_final<=0;c_final<=0;d_final<=0;a_phase<=0;
     written<=0;read_phase<=0;read_half<=0;fetched_all<=0;output_valid<=0;output_error<=0;output_phase<=0;
   end else begin
     a_valid<=take_result;b_valid<=a_valid;c_valid<=b_valid;d_valid<=c_valid;
     a_last<=result_tag[4];a_phase<={result_tag[2:0],result_tag[14]};
     b_final<=a_valid&&a_last&&a_phase==15;c_final<=b_final;d_final<=c_final;
     if(d_valid)begin if(|d_bad)bad<=1;if(d_final)audit_done<=1;end
     if(a_valid&&a_last)written[a_phase]<=1;
     if(take_half)half_in<=!half_in;
     if(take_pair)begin
       if(phase_in==7)begin phase_in<=0;group_in<=group_in+1'b1;if(group_in==groups-1)all_sent<=1;end
       else phase_in<=phase_in+1'b1;
     end
     if(output_space)output_valid<=fetch&&read_half;
     if(fetch)begin
       read_half<=!read_half;
       if(read_half)begin
         output_phase<=read_phase;output_error<=bad;read_phase<=read_phase+1'b1;
         if(read_phase==7)fetched_all<=1;
       end
     end
     if(out_valid&&out_ready)begin
       if(invalid)error_phase<=error_phase+1'b1;
       if(out_last)begin active<=0;output_valid<=0;end
     end
     if(begin_valid&&begin_ready)begin
       active<=1;invalid<=begin_groups==0||begin_groups>304;all_sent<=0;bad<=0;audit_done<=0;half_in<=0;
       groups<=begin_groups;radix<=begin_radix;group_in<=0;phase_in<=0;error_phase<=0;
       written<=0;read_phase<=0;read_half<=0;fetched_all<=0;output_valid<=0;output_error<=0;
       a_valid<=0;b_valid<=0;c_valid<=0;d_valid<=0;b_final<=0;c_final<=0;d_final<=0;
     end
   end
 end
 `ifndef SYNTHESIS
 reg held=0,input_held=0;reg[PAIRS*80+5-1:0]held_word;reg[PAIRS*PW-1:0]held_input;
 always @(posedge clk)begin
   if(rst)begin held<=0;input_held<=0;end
   else begin
     if(held&&(!out_valid||{out_error,out_last,out_phase,out_data}!==held_word))$fatal(1,"fold60 held result changed");
     held<=out_valid&&!out_ready;if(out_valid&&!out_ready)held_word<={out_error,out_last,out_phase,out_data};
     if(input_held&&(!pair_valid||pair_data!==held_input))$fatal(1,"fold60 upstream released partial packet");
     input_held<=take_half&&!half_in||(input_held&&!take_pair);
     if(take_half&&!half_in)held_input<=pair_data;
     if(a_valid&&a_last&&written[a_phase])$fatal(1,"fold60 reserved half frame overwritten");
     if(out_valid&&out_last&&!invalid&&!audit_done)$fatal(1,"fold60 last before complete audit");
     if(take_result&&!active)$fatal(1,"fold60 result without ownership");
     if(read_half&&output_valid)$fatal(1,"fold60 published incomplete result");
   end
 end
 initial if(DIRECT_FEEDBACK!=0||PAIRS!=60||SCALE_IMPL<0||SCALE_IMPL>1)$fatal(1,"fold60 private geometry unsupported");
 `endif
endmodule
