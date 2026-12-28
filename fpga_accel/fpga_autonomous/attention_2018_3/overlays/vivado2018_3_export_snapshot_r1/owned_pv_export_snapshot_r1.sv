`timescale 1ns/1ps
// One ingress transaction, two ordered snapshots, one original W40 exporter.
// A snapshot is visible only after a separate producer commit. Data emitted
// before the matching done event remains speculative at the receiving end.
module owned_pv_export_snapshot_r1 #(
 parameter integer TWO_SLOTS=1
)(
 input wire clk,input wire rst,
 input wire begin_valid,output wire begin_ready,input wire[423:0]begin_id,
 input wire[9:0]begin_words,input wire[7:0]begin_radix,input wire[249:0]begin_masses,
 input wire write_valid,output wire write_ready,input wire[423:0]write_id,
 input wire[9:0]write_offset,input wire[639:0]write_values,
 input wire commit_valid,output wire commit_ready,input wire[423:0]commit_id,
 input wire abort_valid,input wire[423:0]abort_id,
 output wire out_valid,input wire out_ready,output wire[423:0]out_id,
 output wire[9:0]out_offset,output wire[127:0]out_values,
 output reg done=0,output reg failed=0,output reg[423:0]event_id
);
 localparam [2:0] EMPTY=0, WRITING=1, READY=2, RUNNING=3, DROPPED=4;
 reg[2:0]state[0:1];
 reg[423:0]identity[0:1];
 reg[9:0]words[0:1];
 reg[7:0]radix[0:1];
 reg[249:0]masses[0:1];
 reg head=0,tail=0,writer=0,writing=0;
 reg[5:0]write_index=0,read_index=0;
 reg[1:0]part=0;
 reg have_read=0,abort_seen=0;

 (* ram_style="block" *) reg[639:0]snapshots[0:(TWO_SLOTS?127:63)];
 reg[639:0]read_word;
 wire[6:0]write_address={writer,write_index};
 wire[6:0]read_address={head,read_index};

 wire cancel_slot0=abort_valid&&state[0]!=EMPTY&&abort_id==identity[0];
 wire cancel_slot1=abort_valid&&state[1]!=EMPTY&&abort_id==identity[1];
 wire cancel_head=head?cancel_slot1:cancel_slot0;
 wire cancel_writer=writer?cancel_slot1:cancel_slot0;
 wire duplicate=(state[0]!=EMPTY&&begin_id==identity[0])||(TWO_SLOTS&&state[1]!=EMPTY&&begin_id==identity[1]);
 assign begin_ready=!rst&&!writing&&state[tail]==EMPTY&&!duplicate&&!(abort_valid&&abort_id==begin_id);
 assign write_ready=!rst&&writing&&!cancel_writer;
 assign commit_ready=write_ready;
 wire write_take=write_valid&&write_ready;
 wire commit_take=commit_valid&&commit_ready;
 wire writer_complete=write_index=={2'b00,words[writer][9:6],2'b00};
 wire good_write=!writer_complete&&write_id==identity[writer]&&write_offset=={write_index,4'b0}&&!commit_valid;
 wire good_commit=writer_complete&&commit_id==identity[writer]&&!write_valid;

 wire core_command_ready,core_input_ready,core_out_valid,core_done,core_failed;
 wire[15:0]core_out_tag;
 wire running=state[head]==RUNNING;
 wire core_start=!rst&&state[head]==READY&&!cancel_head;
 wire core_abort=running&&(cancel_head||abort_seen);
 wire input_valid=running&&have_read&&!core_abort;
 wire take_part=input_valid&&core_input_ready;
 wire refill=!rst&&running&&!core_abort&&read_index<{words[head][9:6],2'b00}&&(!have_read||(take_part&&part==3));
 wire[9:0]input_offset={read_index-6'd1,part,2'b00};
 assign out_id=identity[head];
 assign out_valid=!rst&&running&&!core_abort&&core_out_valid;

 always @(posedge clk)begin
  if(write_take&&good_write)snapshots[write_address]<=write_values;
  if(refill)read_word<=snapshots[read_address];
 end

 pv_final_stream #(.WIDTH(40)) exporter(
  .clk(clk),.rst(rst),.command_valid(core_start),.command_ready(core_command_ready),
  .command_tag(identity[head][15:0]),.command_words(words[head]),.command_radix(radix[head]),
  .command_masses(masses[head]),.abort_request(core_abort),
  .input_valid(input_valid),.input_ready(core_input_ready),.input_tag(identity[head][15:0]),
  .input_offset(input_offset),.input_values(read_word[part*160+:160]),
  .output_valid(core_out_valid),.output_ready(out_ready&&out_valid),.output_tag(core_out_tag),
  .output_offset(out_offset),.output_values(out_values),.done(core_done),.failed(core_failed),.busy());

 always @(posedge clk)begin
  done<=0;failed<=0;
  if(rst)begin
   state[0]<=EMPTY;state[1]<=EMPTY;head<=0;tail<=0;writer<=0;writing<=0;
   write_index<=0;read_index<=0;part<=0;have_read<=0;abort_seen<=0;
  end else begin
   if(begin_valid&&begin_ready)begin
    identity[tail]<=begin_id;words[tail]<=begin_words;radix[tail]<=begin_radix;masses[tail]<=begin_masses;
    if(begin_words==0||begin_words>640||begin_words[5:0]!=0)state[tail]<=DROPPED;
    else begin state[tail]<=WRITING;writer<=tail;writing<=1;write_index<=0;end
    if(TWO_SLOTS)tail<=!tail;
   end
   if(writing)begin
    if(cancel_writer||(write_take&&!good_write)||(commit_take&&!good_commit))begin
     state[writer]<=DROPPED;writing<=0;
    end else if(commit_take)begin state[writer]<=READY;writing<=0;end
    else if(write_take)write_index<=write_index+1'b1;
   end
   if(cancel_slot0&&state[0]==READY)state[0]<=DROPPED;
   if(cancel_slot1&&state[1]==READY)state[1]<=DROPPED;
   if(state[head]==DROPPED||(running&&(core_done||core_failed)))begin
    event_id<=identity[head];done<=running&&core_done&&!core_failed&&!core_abort;
    failed<=state[head]==DROPPED||core_failed||core_abort;
    state[head]<=EMPTY;have_read<=0;abort_seen<=0;
    if(TWO_SLOTS)head<=!head;
   end else if(core_start&&core_command_ready)begin
    state[head]<=RUNNING;have_read<=0;read_index<=0;part<=0;abort_seen<=0;
   end else if(running)begin
    if(cancel_head)abort_seen<=1;
    if(take_part)begin part<=part+1'b1;if(part==3)have_read<=0;end
    if(refill)begin have_read<=1;read_index<=read_index+1'b1;end
   end
  end
 end

`ifndef SYNTHESIS
 always @(posedge clk)if(!rst)begin
  if(running&&writing&&head==writer)$fatal(1,"live exporter overwritten");
  if(refill&&write_take&&good_write&&read_address==write_address)$fatal(1,"snapshot read/write collision");
  if(out_valid&&core_out_tag!==out_id[15:0])$fatal(1,"native exporter tag changed");
  if(done&&failed)$fatal(1,"ambiguous publication outcome");
 end
`endif
endmodule
