`timescale 1ns/1ps
// All inputs share the request's head-wide radix. Writes remain tentative.
module stream_integer_pv_merge #(
 parameter integer WIDTH=40,parameter integer LANES=16,parameter integer CREDITS=16
)(
 input wire clk,input wire rst,
 input wire command_valid,output wire command_ready,
 input wire [15:0]command_tag,input wire [9:0]command_words,input wire [7:0]command_radix,
 input wire abort_request,
 input wire input_valid,output wire input_ready,
 input wire [15:0]input_tag,input wire [9:0]input_offset,input wire [7:0]input_radix,
 input wire [15:0]gamma,input wire [LANES*WIDTH-1:0]old_values,input wire [LANES*WIDTH-1:0]new_values,
 output wire output_valid,input wire output_ready,
 output wire [15:0]output_tag,output wire [9:0]output_offset,
 output wire [LANES*WIDTH-1:0]output_values,
 output reg done=0,output reg failed=0,output wire busy
);
 localparam integer PTR=$clog2(CREDITS);
 reg active=0;reg [15:0]tag=0;reg [7:0]radix=0;
 reg [9:0]words=0,accepted=0,delivered=0;
 reg [PTR:0]reserved=0,available=0;
 reg [PTR-1:0]issue_ptr=0,return_ptr=0,sink_ptr=0;
 reg [LANES*WIDTH-1:0]contributions[0:CREDITS-1],results[0:CREDITS-1];
 reg [9:0]offsets[0:CREDITS-1];
 wire [LANES-1:0]ready_lanes,done_lanes,valid_add;
 wire [LANES*WIDTH-1:0]scaled,added;
 wire bad_header=active&&input_valid&&(input_tag!=tag||input_radix!=radix||input_offset!=accepted||accepted>=words);
 wire feed=active&&input_valid&&(reserved<CREDITS)&&!bad_header&&!abort_request;
 wire issue=feed&&(&ready_lanes);
 wire returned=active&&(&done_lanes);
 wire pop=output_valid&&output_ready;
 wire fault=bad_header||((|done_lanes)&&!(&done_lanes))||(returned&&(reserved==0||!(&valid_add)));
 wire stop_request=abort_request||fault;
 assign command_ready=!active;
 assign busy=active;
 assign input_ready=active&&(reserved<CREDITS)&&(&ready_lanes)&&!stop_request;
 assign output_valid=active&&(available!=0)&&!stop_request;
 assign output_values=results[sink_ptr];assign output_offset=offsets[sink_ptr];assign output_tag=tag;
 genvar lane;
 generate for(lane=0;lane<LANES;lane=lane+1)begin:L
   if(WIDTH==32)begin:W32
     integer_pv_rescale_32 unit(.ap_clk(clk),.ap_rst(rst||!active||stop_request),
       .ap_start(feed&&!stop_request),.ap_done(done_lanes[lane]),.ap_idle(),.ap_ready(ready_lanes[lane]),
       .state(old_values[lane*WIDTH+:WIDTH]),.gamma(gamma),.ap_return(scaled[lane*WIDTH+:WIDTH]));
   end else begin:W40
     integer_pv_rescale_40 unit(.ap_clk(clk),.ap_rst(rst||!active||stop_request),
       .ap_start(feed&&!stop_request),.ap_done(done_lanes[lane]),.ap_idle(),.ap_ready(ready_lanes[lane]),
       .state(old_values[lane*WIDTH+:WIDTH]),.gamma(gamma),.ap_return(scaled[lane*WIDTH+:WIDTH]));
   end
   wire signed [WIDTH-1:0]left=$signed(scaled[lane*WIDTH+:WIDTH]);
   wire signed [WIDTH-1:0]right=$signed(contributions[return_ptr][lane*WIDTH+:WIDTH]);
   wire signed [WIDTH:0]sum={left[WIDTH-1],left}+{right[WIDTH-1],right};
   assign valid_add[lane]=sum[WIDTH]==sum[WIDTH-1];
   assign added[lane*WIDTH+:WIDTH]=sum[WIDTH-1:0];
 end endgenerate
 always @(posedge clk)begin
   done<=0;failed<=0;
   if(rst)begin active<=0;reserved<=0;available<=0;accepted<=0;delivered<=0;issue_ptr<=0;return_ptr<=0;sink_ptr<=0;end
   else if(active&&stop_request)begin
     active<=0;reserved<=0;available<=0;issue_ptr<=0;return_ptr<=0;sink_ptr<=0;failed<=1;
   end else if(command_valid&&command_ready)begin
     if(command_words==0||command_words>640||command_words%64!=0)failed<=1;
     else begin
       active<=1;tag<=command_tag;words<=command_words;radix<=command_radix;
       reserved<=0;available<=0;accepted<=0;delivered<=0;issue_ptr<=0;return_ptr<=0;sink_ptr<=0;
     end
   end else if(active)begin
     if(issue)begin
       contributions[issue_ptr]<=new_values;offsets[issue_ptr]<=input_offset;
       issue_ptr<=issue_ptr+1'b1;accepted<=accepted+LANES;
     end
     if(returned)begin results[return_ptr]<=added;return_ptr<=return_ptr+1'b1;end
     if(pop)begin sink_ptr<=sink_ptr+1'b1;delivered<=delivered+LANES;end
     case({issue,pop})2'b10:reserved<=reserved+1'b1;2'b01:reserved<=reserved-1'b1;default:begin end endcase
     case({returned,pop})2'b10:available<=available+1'b1;2'b01:available<=available-1'b1;default:begin end endcase
     if(delivered==words&&accepted==words&&reserved==0&&available==0)begin done<=1;active<=0;end
   end
 end
 initial begin
   if(WIDTH!=32&&WIDTH!=40)$fatal(1,"state width");
   if(LANES!=16||CREDITS<2||2**PTR!=CREDITS)$fatal(1,"qualified layout is 16 lanes");
 end
endmodule
