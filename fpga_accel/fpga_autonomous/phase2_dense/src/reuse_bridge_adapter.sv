`timescale 1ns/1ps
// Finite ap_ctrl_chain wrapper. A weight packet is read once per M sweep,
// not once per context. Parameters arrive atomically through HLS scalar FIFOs.
module resident_gemm_reuse_dot_bridge(
 input wire ap_clk,input wire ap_rst,input wire ap_start,output wire ap_done,
 input wire ap_continue,output wire ap_idle,output wire ap_ready,
 input wire[2175:0]weights_dout,input wire[2:0]weights_num_data_valid,
 input wire[2:0]weights_fifo_cap,input wire weights_empty_n,output wire weights_read,
 input wire[1158:0]contexts_dout,input wire[2:0]contexts_num_data_valid,
 input wire[2:0]contexts_fifo_cap,input wire contexts_empty_n,output wire contexts_read,
 output wire[114:0]pairs_din,input wire[5:0]pairs_num_data_valid,
 input wire[5:0]pairs_fifo_cap,input wire pairs_full_n,output wire pairs_write,
 input wire[31:0]count_dout,input wire[2:0]count_num_data_valid,
 input wire[2:0]count_fifo_cap,input wire count_empty_n,output wire count_read,
 input wire[31:0]mblocks_dout,input wire[2:0]mblocks_num_data_valid,
 input wire[2:0]mblocks_fifo_cap,input wire mblocks_empty_n,output wire mblocks_read
);
 reg active=0,done_pending=0,have_weight=0;
 reg[31:0]expected=0,received=0,produced=0,blocks=0,block_index=0;
 reg[2175:0]held_weight=0;
 wire core_ready,core_valid;wire[114:0]core_data;
 wire can_input=active&&(received<expected)&&have_weight;
 wire can_weight=active&&(received<expected)&&!have_weight;
 wire take_parameters=!active&&!done_pending&&ap_start&&count_empty_n&&mblocks_empty_n;
 assign count_read=take_parameters;assign mblocks_read=take_parameters;
 assign weights_read=can_weight&&weights_empty_n;
 assign contexts_read=can_input&&contexts_empty_n&&core_ready;
 assign pairs_din=core_data;assign pairs_write=active&&core_valid&&pairs_full_n;
 assign ap_done=done_pending;assign ap_ready=done_pending&&ap_continue;
 assign ap_idle=!active&&!done_pending;
 wire contexts_ready_for_monitor=!(can_input&&core_ready)||contexts_empty_n;
 wire weights_ready_for_monitor=!can_weight||weights_empty_n;
 wire pairs_ready_for_monitor=!active||!core_valid||pairs_full_n;
 wire count_ready_for_monitor=active||done_pending||!ap_start||count_empty_n;
 wire mblocks_ready_for_monitor=active||done_pending||!ap_start||mblocks_empty_n;
 wire[3334:0]joined={contexts_dout[1158:1152],held_weight[2175:2048],
                    contexts_dout[1151:1024],held_weight[2047:0],contexts_dout[1023:0]};
 packed_dot_tile core(ap_clk,ap_rst,joined,can_input&&contexts_empty_n,
                      core_ready,core_data,core_valid,active&&pairs_full_n);
 always @(posedge ap_clk)begin
   if(ap_rst)begin
     active<=0;done_pending<=0;have_weight<=0;expected<=0;received<=0;produced<=0;blocks<=0;block_index<=0;
   end else begin
     if(take_parameters)begin
       expected<=count_dout;blocks<=mblocks_dout;received<=0;produced<=0;block_index<=0;have_weight<=0;
       active<=(count_dout!=0);done_pending<=(count_dout==0);
     end
     if(weights_read)begin held_weight<=weights_dout;have_weight<=1;end
     if(contexts_read)begin
       received<=received+1'b1;
       if(block_index==blocks-1)begin block_index<=0;have_weight<=0;end
       else block_index<=block_index+1'b1;
     end
     if(pairs_write)begin
       produced<=produced+1'b1;
       if(produced==expected*16-1)begin active<=0;done_pending<=1;end
     end
     if(done_pending&&ap_continue)done_pending<=0;
   end
 end
endmodule
