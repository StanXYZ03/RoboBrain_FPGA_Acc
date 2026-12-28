`timescale 1ns/1ps
// Real state RAM feeds the recurrence; export serializes committed state 16->4.
module pv_state_pipeline #(parameter integer WIDTH=40)(
 input wire clk,input wire rst,
 input wire command_valid,output wire command_ready,
 input wire [15:0]command_tag,input wire [15:0]command_head,
 input wire [1:0]command_step,input wire [9:0]command_words,
 input wire [7:0]command_radix,input wire command_export,input wire [249:0]command_masses,
 input wire abort_request,
 input wire input_valid,output wire input_ready,
 input wire [15:0]input_tag,input wire [9:0]input_offset,input wire [7:0]input_radix,
 input wire [15:0]gamma,input wire [16*WIDTH-1:0]new_values,
 output wire output_valid,input wire output_ready,
 output wire [15:0]output_tag,output wire [9:0]output_offset,output wire [127:0]output_values,
 output wire done,output wire committed,output reg failed=0,output reg [3:0]error_code=0,
 output wire busy,output wire front_valid,output wire [15:0]front_head,
 output wire [1:0]front_step,output wire [9:0]front_words,output wire [7:0]front_radix
);
 reg active=0,export_mode=0,response_fault=0;
 reg [15:0]tag=0;reg [7:0]radix=0;reg [9:0]words=0,accepted=0,read_sent=0,read_received=0;
 reg [16*WIDTH-1:0]contributions[0:15];reg [15:0]gammas[0:15];reg [9:0]offsets[0:15];
 reg [3:0]put_ptr=0,get_ptr=0;reg [4:0]queued=0;
 reg write_pending=0,update_finished=0;reg [16*WIDTH-1:0]write_values;
 reg [15:0]write_tag;reg [9:0]write_offset;
 reg serial_valid=0;reg [1:0]serial_part=0;reg [16*WIDTH-1:0]serial_values;
 reg [15:0]serial_tag;reg [9:0]serial_offset;
 wire store_ready,store_read_ready,store_write_ready,store_response_valid,store_response_ready;
 wire [15:0]store_response_tag;wire [9:0]store_response_offset;
 wire [16*WIDTH-1:0]store_response_values;
 wire store_done,store_commit,store_failed,store_busy;wire [3:0]store_error;
 wire merge_ready,merge_input_ready,merge_output_valid,merge_done,merge_failed,merge_busy;
 wire [15:0]merge_output_tag;wire [9:0]merge_output_offset;wire [16*WIDTH-1:0]merge_output_values;
 wire final_ready,final_input_ready,final_done,final_failed,final_busy;
 wire response_mismatch=active&&store_response_valid&&
   (store_response_tag!=tag||store_response_offset!=(export_mode?read_received:offsets[get_ptr])||
    (!export_mode&&queued==0));
 wire input_bad=active&&input_valid&&(export_mode||input_tag!=tag||input_offset!=accepted||
   input_radix!=radix||input_offset%16!=0||accepted>=words);
 wire stop_request=abort_request||store_failed||merge_failed||final_failed||input_bad||response_fault;
 wire start=command_valid&&command_ready;
 assign command_ready=!active&&store_ready&&merge_ready&&final_ready&&!rst;
 assign busy=active||store_busy||merge_busy||final_busy;
 assign input_ready=active&&!export_mode&&queued<16&&!stop_request&&!rst;
 wire input_fire=input_valid&&input_ready;
 wire store_read_valid=active&&!stop_request&&!rst&&
   (export_mode?(read_sent<words):(read_sent<accepted));
 wire store_read_fire=store_read_valid&&store_read_ready;
 wire merge_input_valid=active&&!export_mode&&store_response_valid&&queued!=0&&!response_mismatch&&!stop_request&&!rst;
 wire merge_input_fire=merge_input_valid&&merge_input_ready;
 wire serial_pop=active&&export_mode&&serial_valid&&final_input_ready&&!stop_request&&!rst;
 assign store_response_ready=active&&!response_mismatch&&!stop_request&&!rst&&
   (export_mode?(!serial_valid||(serial_pop&&serial_part==3)):(merge_input_ready&&queued!=0));
 wire response_fire=store_response_valid&&store_response_ready;
 wire write_pop=active&&!export_mode&&write_pending&&store_write_ready&&!stop_request&&!rst;
 wire merge_output_ready=active&&!export_mode&&(!write_pending||store_write_ready)&&!stop_request&&!rst;
 wire write_push=merge_output_valid&&merge_output_ready;
 assign done=store_done;
 assign committed=store_commit;
 pv_state_store #(.WIDTH(WIDTH))state_store(
   .clk(clk),.rst(rst),.command_valid(start),.command_ready(store_ready),
   .command_tag(command_tag),.command_head(command_head),.command_step(command_step),
   .command_words(command_words),.command_radix(command_radix),.command_read_only(command_export),
   .abort_request(active&&stop_request),
   .finish_request(active&&(export_mode?final_done:((merge_done||update_finished)&&!write_pending))),
   .read_valid(store_read_valid),.read_ready(store_read_ready),
   .read_tag(tag),.read_offset(read_sent),
   .response_valid(store_response_valid),.response_ready(store_response_ready),
   .response_tag(store_response_tag),.response_offset(store_response_offset),.response_values(store_response_values),
   .write_valid(active&&!export_mode&&write_pending&&!stop_request&&!rst),.write_ready(store_write_ready),
   .write_tag(write_tag),.write_offset(write_offset),.write_values(write_values),
   .done(store_done),.committed(store_commit),.failed(store_failed),.error_code(store_error),.busy(store_busy),
   .front_valid(front_valid),.front_head(front_head),.front_step(front_step),.front_words(front_words),.front_radix(front_radix));
 stream_integer_pv_merge #(.WIDTH(WIDTH))merge(
   .clk(clk),.rst(rst),.command_valid(start&&!command_export),.command_ready(merge_ready),
   .command_tag(command_tag),.command_words(command_words),.command_radix(command_radix),
   .abort_request(active&&stop_request),.input_valid(merge_input_valid),.input_ready(merge_input_ready),
   .input_tag(store_response_tag),.input_offset(store_response_offset),.input_radix(radix),
   .gamma(gammas[get_ptr]),.old_values(store_response_values),.new_values(contributions[get_ptr]),
   .output_valid(merge_output_valid),.output_ready(merge_output_ready),
   .output_tag(merge_output_tag),.output_offset(merge_output_offset),.output_values(merge_output_values),
   .done(merge_done),.failed(merge_failed),.busy(merge_busy));
 pv_final_stream #(.WIDTH(WIDTH))final_output(
   .clk(clk),.rst(rst),.command_valid(start&&command_export),.command_ready(final_ready),
   .command_tag(command_tag),.command_words(command_words),.command_radix(command_radix),
   .command_masses(command_masses),.abort_request(active&&stop_request),
   .input_valid(active&&export_mode&&serial_valid&&!stop_request&&!rst),.input_ready(final_input_ready),
   .input_tag(serial_tag),.input_offset(serial_offset+{6'd0,serial_part,2'b00}),
   .input_values(serial_values[serial_part*(4*WIDTH)+:4*WIDTH]),
   .output_valid(output_valid),.output_ready(output_ready&&!stop_request&&!rst),
   .output_tag(output_tag),.output_offset(output_offset),.output_values(output_values),
   .done(final_done),.failed(final_failed),.busy(final_busy));
 always @(posedge clk)begin
   failed<=0;
   if(rst)begin
     active<=0;export_mode<=0;response_fault<=0;queued<=0;put_ptr<=0;get_ptr<=0;
     serial_valid<=0;serial_part<=0;accepted<=0;read_sent<=0;read_received<=0;error_code<=0;
     write_pending<=0;update_finished<=0;
   end else if(active&&stop_request)begin
     active<=0;response_fault<=0;queued<=0;serial_valid<=0;write_pending<=0;update_finished<=0;failed<=1;
     error_code<=abort_request?1:input_bad?2:response_fault?3:store_failed?4:merge_failed?5:6;
   end else if(store_done)begin active<=0;end
   else if(start)begin
     active<=1;export_mode<=command_export;tag<=command_tag;radix<=command_radix;words<=command_words;
     response_fault<=0;queued<=0;put_ptr<=0;get_ptr<=0;serial_valid<=0;serial_part<=0;
     accepted<=0;read_sent<=0;read_received<=0;error_code<=0;write_pending<=0;update_finished<=0;
   end else if(active)begin
     if(response_mismatch)response_fault<=1;
     if(merge_done)update_finished<=1;
     if(write_pop)write_pending<=0;
     if(write_push)begin
       write_values<=merge_output_values;write_tag<=merge_output_tag;write_offset<=merge_output_offset;write_pending<=1;
     end
     if(input_fire)begin
       contributions[put_ptr]<=new_values;gammas[put_ptr]<=gamma;offsets[put_ptr]<=input_offset;
       put_ptr<=put_ptr+1'b1;accepted<=accepted+16;
     end
     if(merge_input_fire)get_ptr<=get_ptr+1'b1;
     case({input_fire,merge_input_fire})
       2'b10:queued<=queued+1'b1;2'b01:queued<=queued-1'b1;default:begin end
     endcase
     if(store_read_fire)read_sent<=read_sent+16;
     if(serial_pop)begin
       if(serial_part==3)begin serial_valid<=0;serial_part<=0;end
       else serial_part<=serial_part+1'b1;
     end
     if(response_fire&&export_mode)begin
       serial_values<=store_response_values;serial_tag<=store_response_tag;serial_offset<=store_response_offset;
       serial_valid<=1;serial_part<=0;read_received<=read_received+16;
     end
   end
 end
 initial begin if(WIDTH!=32&&WIDTH!=40)$fatal(1,"qualified state widths");end
endmodule
