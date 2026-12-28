`timescale 1ns/1ps
// Actual source-controlled replacement for the HLS C behavioral bridge.
// Standard ap_ctrl_chain control, finite context count, native ap_fifo ports.
// The raw HLS behavioral implementation is retained in each build artifact.
module resident_gemm_packed_dot_bridge(
 input wire ap_clk,input wire ap_rst,input wire ap_start,output wire ap_done,
 input wire ap_continue,output wire ap_idle,output wire ap_ready,
 input wire[3334:0]contexts_dout,input wire[2:0]contexts_num_data_valid,
 input wire[2:0]contexts_fifo_cap,input wire contexts_empty_n,output wire contexts_read,
 output wire[114:0]pairs_din,input wire[5:0]pairs_num_data_valid,
 input wire[5:0]pairs_fifo_cap,input wire pairs_full_n,output wire pairs_write,
 input wire[31:0]count_dout,input wire[2:0]count_num_data_valid,
 input wire[2:0]count_fifo_cap,input wire count_empty_n,output wire count_read
);
 reg active=0,done_pending=0;
 reg[31:0]expected=0,received=0,produced=0;
 wire core_ready,core_valid;wire[114:0]core_data;
 wire can_input=active&&(received<expected);
 assign contexts_read=can_input&&contexts_empty_n&&core_ready;
 assign pairs_din=core_data;
 assign pairs_write=active&&core_valid&&pairs_full_n;
 assign count_read=!active&&!done_pending&&ap_start&&count_empty_n;
 assign ap_done=done_pending;
 assign ap_ready=done_pending&&ap_continue;
 assign ap_idle=!active&&!done_pending;
 // Actual wait conditions for the simulation-only dataflow observer. The
 // original observer referenced private states of the replaced C pipeline.
 wire contexts_ready_for_monitor=!(can_input&&core_ready)||contexts_empty_n;
 wire pairs_ready_for_monitor=!active||!core_valid||pairs_full_n;
 wire count_ready_for_monitor=active||done_pending||!ap_start||count_empty_n;
 packed_dot_tile core(ap_clk,ap_rst,contexts_dout,can_input&&contexts_empty_n,
                      core_ready,core_data,core_valid,active&&pairs_full_n);
 always @(posedge ap_clk)begin
   if(ap_rst)begin active<=0;done_pending<=0;expected<=0;received<=0;produced<=0;end
   else begin
     if(count_read)begin
       expected<=count_dout;received<=0;produced<=0;
       active<=(count_dout!=0);done_pending<=(count_dout==0);
     end
     if(contexts_read)received<=received+1'b1;
     if(pairs_write)begin
       produced<=produced+1'b1;
       if(produced==expected*16-1)begin active<=0;done_pending<=1;end
     end
     if(done_pending&&ap_continue)done_pending<=0;
   end
 end
endmodule
