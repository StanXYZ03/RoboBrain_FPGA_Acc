`timescale 1ns/1ps
// Invalid payload capture is permitted; original bad -> valid and failure
// checks remain exact. No invalid payload is made observable as a valid frame.
module owned_score_frame_diag_r1(
 input wire clk,input wire rst,input wire input_valid,output wire input_ready,
 input wire [15:0]input_tag,input wire [12:0]input_meta,input wire [31:0]input_mask,
 input wire [1279:0]input_scores,input wire signed [39:0]input_local_max,
 input wire [3:0]input_current_shift,input wire [3:0]input_previous_shift,
 input wire input_has_previous,input wire signed [47:0]input_previous,
 input wire signed [8:0]input_exponent,
 output wire output_valid,input wire output_ready,
 output wire [15:0]output_tag,output wire [12:0]output_meta,output wire [31:0]output_mask,
 output wire [1535:0]output_distances,output wire [47:0]output_alpha_distance,
 output wire [47:0]output_beta_distance,output wire signed [47:0]output_maximum,
 output wire output_has_previous,output wire signed [8:0]output_exponent,
 output reg failed=0,output reg [15:0]failed_tag=0,output reg [12:0]failed_meta=0,
 output reg [4:0]failed_code=0
);
 reg v0=0,v1=0;wire ready1=!v1||output_ready;wire ready0=!v0||ready1;
 reg [15:0]tag0,tag1;reg [12:0]meta0,meta1;reg [31:0]mask0,mask1;
 reg [1535:0]aligned0,distances1;
 reg signed [47:0]local0,previous0,maximum1;
 reg has0,has1;reg signed [8:0]exponent0,exponent1;
 reg [47:0]alpha1,beta1;
 wire signed [55:0]wide_previous=$signed({{8{input_previous[47]}},input_previous});
 reg any_equal,any_greater;reg [4:0]bad;
 always @*begin
   any_equal=0;any_greater=0;
   for(integer lane=0;lane<32;lane=lane+1)if(input_mask[lane])begin
     if($signed(input_scores[lane*40+:40])==input_local_max)any_equal=1;
     if($signed(input_scores[lane*40+:40])>input_local_max)any_greater=1;
   end
   bad=0;
   bad[0]=input_current_shift!=0||(input_has_previous&&input_previous_shift!=0);
   bad[1]=input_has_previous&&wide_previous[55:48]!={8{wide_previous[47]}};
   bad[2]=any_greater||!any_equal;
   bad[3]=input_exponent< -131||input_exponent>124;
   bad[4]=input_mask==0;
 end
 assign input_ready=ready0;assign output_valid=v1&&!rst;
 assign output_tag=tag1;assign output_meta=meta1;assign output_mask=mask1;
 assign output_distances=distances1;assign output_alpha_distance=alpha1;assign output_beta_distance=beta1;
 assign output_maximum=maximum1;assign output_has_previous=has1;assign output_exponent=exponent1;
 wire signed [47:0]next_maximum=has0&&previous0>local0?previous0:local0;
 integer lane;
 always @(posedge clk)begin
   failed<=0;
   if(rst)begin v0<=0;v1<=0;failed_code<=0;end
   else begin
     if(ready1)begin
       v1<=v0;
       if(v0)begin
         tag1<=tag0;meta1<=meta0;mask1<=mask0;exponent1<=exponent0;has1<=has0;
         maximum1<=next_maximum;
         alpha1<=has0?$unsigned(next_maximum)-$unsigned(previous0):48'd0;
         beta1<=$unsigned(next_maximum)-$unsigned(local0);
         for(lane=0;lane<32;lane=lane+1)
           distances1[lane*48+:48]<=mask0[lane]?$unsigned(local0)-aligned0[lane*48+:48]:48'd0;
       end
     end
     if(ready0)begin
       v0<=input_valid&&!(|bad);
       if(input_valid&&(|bad))failed<=1;
       if(input_valid)begin
         // Diagnostic payload is speculative; only failed qualifies it.
         failed_tag<=input_tag;failed_meta<=input_meta;failed_code<=bad;
         tag0<=input_tag;meta0<=input_meta;mask0<=input_mask;has0<=input_has_previous;exponent0<=input_exponent;
         local0<=$signed({{8{input_local_max[39]}},input_local_max});
         previous0<=input_has_previous?wide_previous[47:0]:48'd0;
         for(lane=0;lane<32;lane=lane+1)
           aligned0[lane*48+:48]<=$signed({{8{input_scores[lane*40+39]}},input_scores[lane*40+:40]});
       end
     end
   end
 end
`ifndef SYNTHESIS
 always @(posedge clk) if(rst && input_valid) $fatal(1,"PRIVATE_RESET_VALID_RULE_owned_score_frame_diag_r1");
`endif
endmodule
