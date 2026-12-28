`timescale 1ns/1ps
// Final row normalization, using the original U25 mass and four-word sink.
// Outputs remain tentative until done; a failed request is discarded upstream.
module pv_final_stream #(parameter integer WIDTH=40)(
 input wire clk,input wire rst,
 input wire command_valid,output wire command_ready,
 input wire [15:0]command_tag,input wire [9:0]command_words,
 input wire [7:0]command_radix,input wire [249:0]command_masses,
 input wire abort_request,
 input wire input_valid,output wire input_ready,
 input wire [15:0]input_tag,input wire [9:0]input_offset,
 input wire [4*WIDTH-1:0]input_values,
 output wire output_valid,input wire output_ready,
 output wire [15:0]output_tag,output wire [9:0]output_offset,output wire [127:0]output_values,
 output wire done,output reg failed=0,output wire busy
);
 reg active=0;reg [15:0]tag=0;reg [9:0]words=0,accepted=0,delivered=0;
 reg [7:0]radix=0;reg [3:0]rows=0,issued_mass=0,encoded_mass=0,returned_inverse=0;
 reg [24:0]masses[0:9];reg [31:0]inverses[0:9];reg [9:0]inverse_ready=0;
 reg [31:0]slot_inverse[0:31];reg [9:0]slot_offset[0:31];reg [127:0]results[0:31];
 reg [4:0]input_ptr=0,convert_ptr=0,return_ptr=0,sink_ptr=0;
 reg [5:0]reserved=0,available=0;
 wire bridge_ready,bridge_failed,bridge_done,bridge_busy;
 wire conversion_input_ready,conversion_valid,conversion_ready;
 wire [127:0]converted;wire [15:0]converted_tag;wire [9:0]converted_offset;
 wire [159:0]wide_values;
 wire code_done,code_ready,inverse_done,inverse_unit_ready;
 wire [63:0]code_result;wire [31:0]inverse_result;
 wire [3:0]multiply_done,multiply_ready,conversion_finite,result_finite;
 wire [127:0]multiplied;
 wire stop_request;
 reg command_mass_bad;
 integer r;
 always @*begin
   command_mass_bad=0;
   for(integer x=0;x<10;x=x+1)
     if(x<(command_words/64)&&(command_masses[x*25+:25]==0||command_masses[x*25+:25]>23068320))command_mass_bad=1;
 end
 wire command_ok=command_words!=0&&command_words<=640&&command_words%64==0&&
   $signed(command_radix)>=-96&&$signed(command_radix)<=64&&!command_mass_bad;
 wire code_start=active&&(issued_mass<rows)&&!abort_request&&!bridge_failed;
 wire inverse_start=active&&code_done&&code_result[32]&&!abort_request&&!bridge_failed;
 wire input_bad=active&&input_valid&&(input_tag!=tag||input_offset!=accepted||accepted>=words);
 wire row_ready=(input_offset<words&&input_offset/64<10)?inverse_ready[input_offset/64]:1'b0;
 wire forward_input=active&&input_valid&&(reserved<32)&&row_ready&&!input_bad&&!stop_request&&!rst;
 wire input_fire=forward_input&&conversion_input_ready;
 wire metadata_bad=active&&conversion_valid&&
   (converted_tag!=tag||converted_offset!=slot_offset[convert_ptr]);
 wire converted_bad=active&&conversion_valid&&!(&conversion_finite);
 wire multiply_start=active&&conversion_valid&&!metadata_bad&&!converted_bad&&!abort_request&&!bridge_failed;
 wire multiply_fire=conversion_valid&&conversion_ready;
 wire returned=active&&(&multiply_done);
 wire pop=output_valid&&output_ready;
 wire scalar_bad=active&&((code_done&&(!code_result[32]||encoded_mass>=rows||!inverse_unit_ready))||
   (inverse_done&&(returned_inverse>=rows||inverse_result[31]||inverse_result[30:23]==0||inverse_result[30:23]==255)));
 wire arithmetic_bad=returned&&(!(&result_finite)||reserved==0);
 wire skew=(|multiply_done)&&!(&multiply_done);
 assign stop_request=abort_request||input_bad||metadata_bad||converted_bad||scalar_bad||arithmetic_bad||skew;
 wire core_reset=rst||!active||stop_request||bridge_failed;
 wire complete_merge=active&&accepted==words&&delivered==words&&reserved==0&&available==0;
 assign command_ready=!active&&bridge_ready&&!rst;
 assign busy=active||bridge_busy;
 assign input_ready=active&&(reserved<32)&&row_ready&&conversion_input_ready&&!input_bad&&!stop_request&&!rst;
 assign conversion_ready=active&&(&multiply_ready)&&!metadata_bad&&!converted_bad&&!stop_request;
 assign output_valid=active&&(available!=0)&&!stop_request&&!bridge_failed&&!rst;
 assign output_values=results[sink_ptr];assign output_tag=tag;assign output_offset=slot_offset[sink_ptr];
 assign done=bridge_done;
 probability_mass_ratio_encoder encoder(.ap_clk(clk),.ap_rst(core_reset),.ap_start(code_start),
   .ap_done(code_done),.ap_idle(),.ap_ready(code_ready),
   .n(issued_mass<rows?{7'd0,masses[issued_mass]}:32'd1),.ap_return(code_result));
 pv_final_reciprocal reciprocal(.ap_clk(clk),.ap_rst(core_reset),.ap_start(inverse_start),
   .ap_done(inverse_done),.ap_idle(),.ap_ready(inverse_unit_ready),
   .denominator(code_result[31:0]),.ap_return(inverse_result));
 stream_retire_bridge #(.LANES(4))convert(.clk(clk),.rst(rst),
   .command_valid(command_valid&&!active&&command_ok),.command_ready(bridge_ready),
   .command_tag(command_tag),.command_words(command_words),.abort_request(stop_request),
   .input_values(wide_values),.input_radix(radix),.input_tag(input_tag),.input_offset(input_offset),
   .input_valid(forward_input),.input_ready(conversion_input_ready),
   .output_values(converted),.output_tag(converted_tag),.output_offset(converted_offset),
   .output_valid(conversion_valid),.output_ready(conversion_ready),
   .merge_complete(complete_merge),.merge_tag(tag),.done(bridge_done),.failed(bridge_failed),.busy(bridge_busy));
 genvar lane;
 generate for(lane=0;lane<4;lane=lane+1)begin:L
   wire signed [WIDTH-1:0]state=$signed(input_values[lane*WIDTH+:WIDTH]);
   wire [31:0]value=converted[lane*32+:32];
   assign wide_values[lane*40+:40]={{(40-WIDTH){state[WIDTH-1]}},state};
   assign conversion_finite[lane]=value[30:23]!=255&&(value[30:23]!=0||value[22:0]==0);
   assign result_finite[lane]=multiplied[lane*32+23+:8]!=255;
   pv_final_multiply unit(.ap_clk(clk),.ap_rst(core_reset),.ap_start(multiply_start),
     .ap_done(multiply_done[lane]),.ap_idle(),.ap_ready(multiply_ready[lane]),
     .value_r(value),.reciprocal(slot_inverse[convert_ptr]),.ap_return(multiplied[lane*32+:32]));
 end endgenerate
 always @(posedge clk)begin
   failed<=0;
   if(rst)begin
     active<=0;inverse_ready<=0;issued_mass<=0;encoded_mass<=0;returned_inverse<=0;
     reserved<=0;available<=0;accepted<=0;delivered<=0;input_ptr<=0;convert_ptr<=0;return_ptr<=0;sink_ptr<=0;
   end else if(active&&(stop_request||bridge_failed))begin
     failed<=1;active<=0;reserved<=0;available<=0;inverse_ready<=0;
   end else if(bridge_done)begin active<=0;end
   else if(command_valid&&command_ready)begin
     if(!command_ok)failed<=1;
     else begin
       active<=1;tag<=command_tag;words<=command_words;radix<=command_radix;rows<=command_words/64;
       for(r=0;r<10;r=r+1)masses[r]<=command_masses[r*25+:25];
       inverse_ready<=0;issued_mass<=0;encoded_mass<=0;returned_inverse<=0;
       reserved<=0;available<=0;accepted<=0;delivered<=0;input_ptr<=0;convert_ptr<=0;return_ptr<=0;sink_ptr<=0;
     end
   end else if(active)begin
     if(code_start&&code_ready)issued_mass<=issued_mass+1'b1;
     if(code_done)encoded_mass<=encoded_mass+1'b1;
     if(inverse_done)begin
       inverses[returned_inverse]<=inverse_result;inverse_ready[returned_inverse]<=1;returned_inverse<=returned_inverse+1'b1;
     end
     if(input_fire)begin
       slot_inverse[input_ptr]<=inverses[input_offset/64];slot_offset[input_ptr]<=input_offset;
       input_ptr<=input_ptr+1'b1;accepted<=accepted+4;
     end
     if(multiply_fire)convert_ptr<=convert_ptr+1'b1;
     if(returned)begin results[return_ptr]<=multiplied;return_ptr<=return_ptr+1'b1;end
     if(pop)begin sink_ptr<=sink_ptr+1'b1;delivered<=delivered+4;end
     case({input_fire,pop})2'b10:reserved<=reserved+1'b1;2'b01:reserved<=reserved-1'b1;default:begin end endcase
     case({returned,pop})2'b10:available<=available+1'b1;2'b01:available<=available-1'b1;default:begin end endcase
   end
 end
 initial begin if(WIDTH!=32&&WIDTH!=40)$fatal(1,"qualified final state widths");end
endmodule
