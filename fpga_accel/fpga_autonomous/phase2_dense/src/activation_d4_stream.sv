`timescale 1ns/1ps
// Candidate FP32 -> actual HLS PWL SiLU/GELU ->32-value rational D4 packet.
// No bias, matrix, cache writeback or model-quality adoption is implied.
module activation_d4_stream(
 input wire clk,input wire rst,
 input wire[127:0]data_in,input wire[31:0]tag_in,input wire first_in,input wire last_in,input wire gelu_in,
 input wire valid_in,output wire ready_in,
 output wire[320:0]packet_out,output wire valid_out,input wire ready_out,output reg protocol_error=0);
 (* ram_style="distributed" *)reg[50:0]metadata[0:63];
 reg[5:0]wp=0,rp=0;reg[6:0]count=0;reg[15:0]sequence_id=0;
 wire[50:0]head=metadata[rp];wire space=count<64,nonempty=count!=0;
 wire[255:0]ip_input={96'b0,sequence_id,15'b0,gelu_in,data_in};wire[255:0]ip_output;
 wire ip_read,ip_write,group_ready;
 wire ip_empty_n=valid_in&&space&&!rst;
 // Do not gate full_n with metadata nonempty: that would prevent the empty
 // pipeline from accepting its first input and creating the first metadata.
 wire ip_full_n=group_ready&&!rst;
 assign ready_in=ip_read&&space&&!rst;
 wire push=valid_in&&ready_in;
 wire pop=ip_write&&ip_full_n&&nonempty;
 wire malformed=ip_output[159:144]!=head[50:35]||ip_output[132]!=head[34]||
   ip_output[255:160]!=0||ip_output[143:133]!=0;
 always @(posedge clk)begin
   if(rst)begin wp<=0;rp<=0;count<=0;sequence_id<=0;protocol_error<=0;end
   else begin
     if(push)begin metadata[wp]<={sequence_id,gelu_in,last_in,first_in,tag_in};wp<=wp+1'b1;sequence_id<=sequence_id+1'b1;end
     if(pop)begin rp<=rp+1'b1;if(malformed)protocol_error<=1;end
     if(ip_write&&ip_full_n&&!nonempty)protocol_error<=1;
     case({push,pop})2'b10:count<=count+1'b1;2'b01:count<=count-1'b1;default:;endcase
   end
 end
 nonlinear4 activation(.ap_clk(clk),.ap_rst(rst),.input_r_dout(ip_input),.input_r_empty_n(ip_empty_n),.input_r_read(ip_read),
   .output_r_din(ip_output),.output_r_full_n(ip_full_n),.output_r_write(ip_write));
 wire[127:0]sanitized;
 genvar lane;
 generate for(lane=0;lane<4;lane=lane+1)begin:S
   // Invalid nonlinear results must NOT silently become zero activations.
   // Re-encode them as NaN for the integer max/gather validator to reject.
   assign sanitized[lane*32+:32]=(!ip_output[128+lane]||malformed||protocol_error)?32'h7fc00000:ip_output[lane*32+:32];
 end endgenerate
 d4_group_quantizer quantizer(clk,rst,sanitized,head[31:0],head[32],head[33],ip_write&&nonempty&&!rst,group_ready,
   packet_out,valid_out,ready_out);
endmodule
