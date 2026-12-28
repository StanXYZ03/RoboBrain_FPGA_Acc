`timescale 1ns/1ps
// Exact ports emitted by reuse_r1 HLS. p_read is the task-level, stable
// ceil(M/4) argument, reduced to 30 bits by HLS. It is latched together with
// context_count; the parent owns its task-level FIFO lifecycle.
module resident_gemm_reuse_dot_bridge(
 input wire ap_clk,input wire ap_rst,input wire ap_start,output wire ap_done,
 input wire ap_continue,output wire ap_idle,output wire ap_ready,
 input wire[2175:0]weights_stream_dout,input wire[2:0]weights_stream_num_data_valid,
 input wire[2:0]weights_stream_fifo_cap,input wire weights_stream_empty_n,output wire weights_stream_read,
 input wire[1158:0]contexts_dout,input wire[2:0]contexts_num_data_valid,
 input wire[2:0]contexts_fifo_cap,input wire contexts_empty_n,output wire contexts_read,
 output wire[114:0]pairs_din,input wire[5:0]pairs_num_data_valid,
 input wire[5:0]pairs_fifo_cap,input wire pairs_full_n,output wire pairs_write,
 input wire[31:0]context_count_dout,input wire[2:0]context_count_num_data_valid,
 input wire[2:0]context_count_fifo_cap,input wire context_count_empty_n,output wire context_count_read,
 input wire[29:0]p_read
);
 reuse_bridge_control control(
 .ap_clk(ap_clk),.ap_rst(ap_rst),.ap_start(ap_start),.ap_done(ap_done),.ap_continue(ap_continue),.ap_idle(ap_idle),.ap_ready(ap_ready),
 .weights_dout(weights_stream_dout),.weights_num_data_valid(weights_stream_num_data_valid),.weights_fifo_cap(weights_stream_fifo_cap),
 .weights_empty_n(weights_stream_empty_n),.weights_read(weights_stream_read),
 .contexts_dout(contexts_dout),.contexts_num_data_valid(contexts_num_data_valid),.contexts_fifo_cap(contexts_fifo_cap),
 .contexts_empty_n(contexts_empty_n),.contexts_read(contexts_read),
 .pairs_din(pairs_din),.pairs_num_data_valid(pairs_num_data_valid),.pairs_fifo_cap(pairs_fifo_cap),.pairs_full_n(pairs_full_n),.pairs_write(pairs_write),
 .count_dout(context_count_dout),.count_num_data_valid(context_count_num_data_valid),.count_fifo_cap(context_count_fifo_cap),
 .count_empty_n(context_count_empty_n),.count_read(context_count_read),
 .mblocks_dout({2'b0,p_read}),.mblocks_num_data_valid(3'd1),.mblocks_fifo_cap(3'd2),.mblocks_empty_n(1'b1),.mblocks_read());
 wire weights_ready_for_monitor=control.weights_ready_for_monitor;
 wire contexts_ready_for_monitor=control.contexts_ready_for_monitor;
 wire pairs_ready_for_monitor=control.pairs_ready_for_monitor;
 wire count_ready_for_monitor=control.count_ready_for_monitor;
endmodule
