`timescale 1ns/1ps
// Three elastic stages: classify exponent, shift/round, clamp to ROM address.
module owned_distance_index_r1 #(parameter integer F=10)(
 input wire clk,input wire rst,
 input wire input_valid,output wire input_ready,
 input wire [15:0]input_tag,input wire [31:0]input_mask,
 input wire signed [8:0]input_exponent,input wire [1535:0]input_distances,
 output wire output_valid,input wire output_ready,
 output wire [15:0]output_tag,output wire [31:0]output_mask,
 output wire [511:0]output_addresses,
 output reg failed=0,output reg [15:0]failed_tag=0
);
 localparam [15:0]BOUND=16<<F;
 localparam [1:0]ZERO=0,LEFT=1,RIGHT=2,SATURATE=3;
 reg v0=0,v1=0,v2=0;
 reg [15:0]tag0,tag1,tag2;reg [31:0]mask0,mask1,mask2;
 reg [1535:0]distance0;
 reg [1:0]mode0;reg [5:0]shift0;
 reg [575:0]partial1;reg [511:0]addresses2;
 wire ready2=!v2||output_ready;
 wire ready1=!v1||ready2;
 wire ready0=!v0||ready1;
 wire bad_exponent=$signed(input_exponent)<-131||$signed(input_exponent)>127;
 wire signed [9:0]scaled_shift=$signed(input_exponent)+F;
 wire signed [9:0]right_shift=-scaled_shift;
 assign input_ready=ready0;
 assign output_valid=v2&&!rst;
 assign output_tag=tag2;assign output_mask=mask2;assign output_addresses=addresses2;
 function automatic [17:0]partial_index(input [47:0]distance,input [1:0]mode,input [5:0]amount);
   reg [47:0]kept,half,cap;
   reg saturated,increment;reg [15:0]base;
   begin
     kept=0;half=0;cap=0;saturated=0;increment=0;base=0;
     case(mode)
       LEFT:begin
         cap={32'd0,(BOUND-16'd1)}>>amount;
         saturated=distance>cap;base=distance[15:0]<<amount;
       end
       RIGHT:begin
         kept=distance>>amount;half=48'd1<<(amount-1'b1);
         saturated=kept>=BOUND;base=kept[15:0];
         increment=|(distance&half)&&((|(distance&(half-48'd1)))||kept[0]);
       end
       SATURATE:begin saturated=distance!=0;end
       default:begin end
     endcase
     partial_index={saturated,increment,base};
   end
 endfunction
 integer lane;
 always @(posedge clk)begin
   failed<=0;
   if(rst)begin v0<=0;v1<=0;v2<=0;failed_tag<=0;end
   else begin
     if(ready2)begin
       v2<=v1;
       if(v1)begin
         tag2<=tag1;mask2<=mask1;
         for(lane=0;lane<32;lane=lane+1)begin:CLAMP
           reg [17:0]piece;reg [16:0]rounded;
           piece=partial1[lane*18+:18];rounded={1'b0,piece[15:0]}+piece[16];
           addresses2[lane*16+:16]<=!mask1[lane]?16'd0:
             (piece[17]||rounded>=BOUND)?BOUND:rounded[15:0];
         end
       end
     end
     if(ready1)begin
       v1<=v0;
       if(v0)begin
         tag1<=tag0;mask1<=mask0;
         for(lane=0;lane<32;lane=lane+1)
           partial1[lane*18+:18]<=partial_index(distance0[lane*48+:48],mode0,shift0);
       end
     end
     if(ready0)begin
       v0<=input_valid&&!bad_exponent;
       if(input_valid&&bad_exponent)begin failed<=1;failed_tag<=input_tag;end
       if(input_valid&&!bad_exponent)begin
         tag0<=input_tag;mask0<=input_mask;distance0<=input_distances;
         if(scaled_shift>=0)begin
           mode0<=scaled_shift>=F+4?SATURATE:LEFT;shift0<=scaled_shift[5:0];
         end else begin
           mode0<=right_shift>=49?ZERO:RIGHT;shift0<=right_shift[5:0];
         end
       end
     end
   end
 end
 initial begin if(F!=8&&F!=10)$fatal(1,"qualified grid");end
`ifndef SYNTHESIS
 always @(posedge clk) if(rst && input_valid) $fatal(1,"PRIVATE_RESET_VALID_RULE_owned_distance_index_r1");
`endif
endmodule
