`timescale 1ns/1ps
// One physical QK/PV engine, live original native probability/Pcache/V, real W40 state/final.
// Private prototype: real QK RAM/common-point planner and PS/DDR/IO still external.
module live_shared_attention_r1 #(parameter integer RESIDENT_K=0)(
 input wire clk,
 input wire rst,
 input wire begin_valid,
 output wire begin_ready,
 input wire [15:0]begin_tag,
 input wire [187:0]begin_meta,
 output wire output_valid,
 input wire output_ready,
 output wire [15:0]output_tag,
 output wire [187:0]output_native_meta,
 output wire [12:0]output_meta,
 output wire [31:0]output_mask,
 output wire [255:0]output_codes,
 output wire [20:0]output_mass,
 output wire signed[8:0]output_exponent,
 output wire [15:0]output_private_tag,
 output wire coefficient_valid,
 input wire coefficient_ready,
 output wire [15:0]coefficient_tag,
 output wire [187:0]coefficient_native_meta,
 output wire [2:0]coefficient_group,
 output wire [511:0]coefficient_values,
 output wire [31:0]coefficient_mask,
 output wire [15:0]coefficient_private_tag,
 output wire prefix_commit_valid,
 output wire [187:0]prefix_commit_meta,
 output wire [399:0]prefix_commit_maxima,
 output wire [9:0]prefix_commit_mask,
 output wire active,
 output wire done,
 output wire [15:0]done_tag,
 output wire failed,
 output wire [15:0]failed_tag,
 output wire [7:0]failed_code,
 output wire failure_discards_owner,
 output wire source_failed,
 output wire scale_valid,
 input wire scale_ready,
 output wire [15:0]scale_owner_tag,
 output wire [187:0]scale_native_meta,
 output wire [159:0]scale_gamma,
 output wire [959:0]scale_values,
 output wire [479:0]scale_weights,
 output wire [9:0]scale_row_mask,
 output wire [29:0]scale_group_mask,
 output wire context_valid,
 output wire context_ready,
 output wire [2888:0]context_data,
 output wire [187:0]context_native_meta,
 output wire [15:0]context_owner_tag,
 output wire [1:0]context_group,
 output wire [159:0]context_gamma,
 output wire [9:0]context_row_mask,
 output wire context_group_valid,
 output wire context_gamma_valid,
 output wire [249:0]context_mass_values,
 output wire context_mass_valid,
 output wire context_mass_final,
 output wire [7:0]debug_mass_failure_code,
 output wire cache_failed,
 output wire [3:0]cache_error_code,
 output wire [3:0]debug_cache_slot_states,
 output wire [2:0]debug_retired_tiles,
 output wire debug_binding_fault,
 output wire [7:0]debug_binding_fault_reason,
 input wire v_load_begin_valid,
 output wire v_load_begin_ready,
 input wire [15:0]v_load_begin_tag,
 input wire [187:0]v_load_begin_owner,
 input wire [15:0]v_load_begin_generation,
 input wire [15:0]v_load_key_count,
 input wire v_load_valid,
 output wire v_load_ready,
 input wire [15:0]v_load_tag,
 input wire [187:0]v_load_owner,
 input wire [15:0]v_load_generation,
 input wire [9:0]v_load_index,
 input wire [271:0]v_load_data,
 input wire v_load_last,
 output wire v_bank_valid,
 output wire v_bank_loaded,
 output wire [15:0]v_bank_tag,
 output wire [187:0]v_bank_owner,
 output wire [15:0]v_bank_generation,
 output wire [15:0]v_bank_key_count,
 output wire [9:0]v_bank_block_count,
 output wire signed[7:0]v_bank_radix,
 output wire v_bank_zero_head,
 input wire v_acquire_valid,
 output wire v_acquire_ready,
 input wire [15:0]v_acquire_V_tag,
 input wire [187:0]v_acquire_V_owner,
 input wire [15:0]v_acquire_V_generation,
 input wire [15:0]v_acquire_query_tag,
 input wire [187:0]v_acquire_query_owner,
 output wire v_lease_valid,
 output wire v_output_valid,
 output wire [15:0]v_output_query_tag,
 output wire [187:0]v_output_query_owner,
 output wire [15:0]v_output_V_tag,
 output wire [187:0]v_output_V_owner,
 output wire [15:0]v_output_V_generation,
 output wire [9:0]v_output_index,
 output wire v_output_last,
 input wire v_release_valid,
 output wire v_release_ready,
 input wire [15:0]v_release_query_tag,
 input wire [187:0]v_release_query_owner,
 input wire [15:0]v_release_V_tag,
 input wire [187:0]v_release_V_owner,
 input wire [15:0]v_release_V_generation,
 output wire v_lease_released,
 input wire v_retire_valid,
 output wire v_retire_ready,
 input wire [15:0]v_retire_tag,
 input wire [187:0]v_retire_owner,
 input wire [15:0]v_retire_generation,
 output wire v_bank_retired,
 input wire v_cancel_valid,
 input wire v_cancel_is_query,
 input wire [15:0]v_cancel_tag,
 input wire [187:0]v_cancel_owner,
 input wire [15:0]v_cancel_generation,
 output wire v_ignored_cancel,
 output wire v_failed,
 output wire [7:0]v_failed_code,
 output wire [15:0]v_failed_V_tag,
 output wire [187:0]v_failed_V_owner,
 output wire [15:0]v_failed_V_generation,
 output wire v_failed_query_valid,
 output wire [15:0]v_failed_query_tag,
 output wire [187:0]v_failed_query_owner,
 output wire join_ready,
 output wire join_valid,
 output wire join_first_column,
 output wire join_last_column,
 output wire signed[7:0]join_radix,
 output wire join_zero_head,
 output wire [187:0]failed_query_owner,
 input wire qk_load_begin_valid,output wire qk_load_begin_ready,input wire[187:0]qk_load_begin_owner,input wire[15:0]qk_load_begin_tag,
 input wire[1:0]qk_load_K_mode,input wire[219:0]qk_load_K_id,
 input wire qk_retire_K_valid,output wire qk_retire_K_ready,input wire[219:0]qk_retire_K_id,output wire qk_resident_K_valid,
 input wire qk_load_valid,output wire qk_load_ready,input wire[187:0]qk_load_owner,input wire[15:0]qk_load_tag,
 input wire qk_load_is_K,input wire[9:0]qk_load_index,input wire[287:0]qk_load_data,input wire qk_load_last,
 input wire qk_load_cancel_valid,input wire[187:0]qk_load_cancel_owner,input wire[15:0]qk_load_cancel_tag,output wire qk_ignored_cancel,
 input wire qk_release_valid,output wire qk_release_ready,input wire[187:0]qk_release_owner,input wire[15:0]qk_release_tag,output wire qk_ignored_release,
 output wire qk_bank_valid,output wire qk_bank_loaded,output wire[187:0]qk_bank_owner,output wire[15:0]qk_bank_tag,output wire signed[9:0]qk_bank_minimum_R,
 output wire qk_load_failed,output wire[7:0]qk_load_failed_code,output wire[187:0]qk_load_failed_owner,output wire[15:0]qk_load_failed_tag,
 input wire qk_begin_valid,output wire qk_begin_ready,input wire[187:0]qk_begin_meta,input wire[15:0]qk_begin_tag,input wire[8:0]qk_begin_groups,
 input wire qk_context_valid,output wire qk_context_ready,
 input wire[187:0]qk_context_meta,input wire[15:0]qk_context_tag,input wire[8:0]qk_context_group,
 input wire query_cancel_valid,input wire[187:0]query_cancel_owner,input wire[15:0]query_cancel_tag,
 input wire[187:0]query_cancel_V_owner,input wire[15:0]query_cancel_V_tag,input wire[15:0]query_cancel_V_generation,
 output wire ignored_query_cancel,
 output wire final_valid,input wire final_ready,output wire[127:0]final_data,output wire[9:0]final_offset,
 output wire[187:0]final_owner,output wire[15:0]final_tag,output wire[187:0]final_V_owner,
 output wire[15:0]final_V_tag,output wire[15:0]final_V_generation,
 output wire[187:0]event_V_owner,output wire[15:0]event_V_tag,output wire[15:0]event_V_generation
);
wire op_operand_reset,op_preload_clear,op_preload_x_valid,op_preload_x_group,op_preload_w_valid,op_preload_ready,op_zero_initialized,op_preload_w_idle;
wire[3:0]op_preload_x_bank,op_preload_w_address;wire[6:0]op_preload_w_bank;wire[287:0]op_preload_x_data;wire[271:0]op_preload_w_data;
wire qk_data_fault,qk_data_binding,qk_data_safe_load,qk_data_consumer_idle,qk_data_released;

wire n_context_payload_valid;
wire n_begin_valid;
wire n_begin_ready;
wire [15:0]n_begin_tag;
wire [187:0]n_begin_meta;
wire n_tile_begin_valid;
wire n_tile_begin_ready;
wire [187:0]n_tile_begin_meta;
wire [4799:0]n_in_data;
wire n_in_valid;
wire n_in_ready;
wire [2:0]n_in_phase;
wire [31:0]n_in_request_id;
wire [15:0]n_in_epoch;
wire [31:0]n_in_tile_id;
wire n_in_last;
wire n_in_error;
wire n_cancel_valid;
wire [15:0]n_cancel_tag;
wire n_output_valid;
wire n_output_ready;
wire [15:0]n_output_tag;
wire [187:0]n_output_native_meta;
wire [12:0]n_output_meta;
wire [31:0]n_output_mask;
wire [255:0]n_output_codes;
wire [20:0]n_output_mass;
wire signed[8:0]n_output_exponent;
wire [15:0]n_output_private_tag;
wire n_coefficient_valid;
wire n_coefficient_ready;
wire [15:0]n_coefficient_tag;
wire [187:0]n_coefficient_native_meta;
wire [2:0]n_coefficient_group;
wire [511:0]n_coefficient_values;
wire [31:0]n_coefficient_mask;
wire [15:0]n_coefficient_private_tag;
wire n_prefix_commit_valid;
wire [187:0]n_prefix_commit_meta;
wire [399:0]n_prefix_commit_maxima;
wire [9:0]n_prefix_commit_mask;
wire n_active;
wire n_done;
wire [15:0]n_done_tag;
wire n_failed;
wire [15:0]n_failed_tag;
wire [7:0]n_failed_code;
wire n_failure_discards_owner;
wire n_source_failed;
wire n_scale_valid;
wire n_scale_ready;
wire [15:0]n_scale_owner_tag;
wire [187:0]n_scale_native_meta;
wire [159:0]n_scale_gamma;
wire [959:0]n_scale_values;
wire [479:0]n_scale_weights;
wire [9:0]n_scale_row_mask;
wire [29:0]n_scale_group_mask;
wire n_context_valid;
wire n_context_ready;
wire [2888:0]n_context_data;
wire [187:0]n_context_native_meta;
wire [15:0]n_context_owner_tag;
wire [1:0]n_context_group;
wire [159:0]n_context_gamma;
wire [9:0]n_context_row_mask;
wire n_context_group_valid;
wire n_context_gamma_valid;
wire [249:0]n_context_mass_values;
wire n_context_mass_valid;
wire n_context_mass_final;
wire [7:0]n_debug_mass_failure_code;
wire n_cache_failed;
wire [3:0]n_cache_error_code;
wire [3:0]n_debug_cache_slot_states;
wire [2:0]n_debug_retired_tiles;
wire n_debug_binding_fault;
wire [7:0]n_debug_binding_fault_reason;
wire n_v_load_begin_valid;
wire n_v_load_begin_ready;
wire [15:0]n_v_load_begin_tag;
wire [187:0]n_v_load_begin_owner;
wire [15:0]n_v_load_begin_generation;
wire [15:0]n_v_load_key_count;
wire n_v_load_valid;
wire n_v_load_ready;
wire [15:0]n_v_load_tag;
wire [187:0]n_v_load_owner;
wire [15:0]n_v_load_generation;
wire [9:0]n_v_load_index;
wire [271:0]n_v_load_data;
wire n_v_load_last;
wire n_v_bank_valid;
wire n_v_bank_loaded;
wire [15:0]n_v_bank_tag;
wire [187:0]n_v_bank_owner;
wire [15:0]n_v_bank_generation;
wire [15:0]n_v_bank_key_count;
wire [9:0]n_v_bank_block_count;
wire signed[7:0]n_v_bank_radix;
wire n_v_bank_zero_head;
wire n_v_acquire_valid;
wire n_v_acquire_ready;
wire [15:0]n_v_acquire_V_tag;
wire [187:0]n_v_acquire_V_owner;
wire [15:0]n_v_acquire_V_generation;
wire [15:0]n_v_acquire_query_tag;
wire [187:0]n_v_acquire_query_owner;
wire n_v_lease_valid;
wire n_v_output_valid;
wire v_backing_valid,v_backing_ready;
wire[6:0]v_backing_column;wire[4:0]v_backing_address;wire[271:0]v_backing_payload;
reg v_backing_active=0;
wire [15:0]n_v_output_query_tag;
wire [187:0]n_v_output_query_owner;
wire [15:0]n_v_output_V_tag;
wire [187:0]n_v_output_V_owner;
wire [15:0]n_v_output_V_generation;
wire [9:0]n_v_output_index;
wire n_v_output_last;
wire n_v_release_valid;
wire n_v_release_ready;
wire [15:0]n_v_release_query_tag;
wire [187:0]n_v_release_query_owner;
wire [15:0]n_v_release_V_tag;
wire [187:0]n_v_release_V_owner;
wire [15:0]n_v_release_V_generation;
wire n_v_lease_released;
wire n_v_retire_valid;
wire n_v_retire_ready;
wire [15:0]n_v_retire_tag;
wire [187:0]n_v_retire_owner;
wire [15:0]n_v_retire_generation;
wire n_v_bank_retired;
wire n_v_cancel_valid;
wire n_v_cancel_is_query;
wire [15:0]n_v_cancel_tag;
wire [187:0]n_v_cancel_owner;
wire [15:0]n_v_cancel_generation;
wire n_v_ignored_cancel;
wire n_v_failed;
wire [7:0]n_v_failed_code;
wire [15:0]n_v_failed_V_tag;
wire [187:0]n_v_failed_V_owner;
wire [15:0]n_v_failed_V_generation;
wire n_v_failed_query_valid;
wire [15:0]n_v_failed_query_tag;
wire [187:0]n_v_failed_query_owner;
wire n_join_ready;
wire n_join_valid;
wire n_join_first_column;
wire n_join_last_column;
wire signed[7:0]n_join_radix;
wire n_join_zero_head;
wire [187:0]n_failed_query_owner;
wire t_begin_valid;
wire t_begin_ready;
wire t_begin_is_PV;
wire [187:0]t_begin_owner;
wire [15:0]t_begin_tag;
wire signed[7:0]t_begin_radix;
wire [8:0]t_begin_groups;
wire [187:0]t_begin_V_owner;
wire [15:0]t_begin_V_tag;
wire [15:0]t_begin_V_generation;
wire t_context_valid;
wire t_context_ready;
wire t_context_is_PV;
wire [28998:0]t_context_data;
wire [187:0]t_context_owner;
wire [15:0]t_context_tag;
wire [8:0]t_context_group;
wire [187:0]t_context_V_owner;
wire [15:0]t_context_V_tag;
wire [15:0]t_context_V_generation;
wire t_load_begin_valid;
wire t_load_begin_ready;
wire [2879:0]t_load_rows;
wire [187:0]t_load_owner;
wire [15:0]t_load_tag;
wire [8:0]t_load_group;
wire [187:0]t_load_V_owner;
wire [15:0]t_load_V_tag;
wire [15:0]t_load_V_generation;
wire t_column_valid;
wire t_column_ready;
wire [5:0]t_column_index;
wire [271:0]t_column_data;
wire t_column_last;
wire [187:0]t_column_owner;
wire [15:0]t_column_tag;
wire [8:0]t_column_group;
wire [187:0]t_column_V_owner;
wire [15:0]t_column_V_tag;
wire [15:0]t_column_V_generation;
wire t_score_valid;
wire t_score_ready;
wire [4799:0]t_score_data;
wire [2:0]t_score_phase;
wire t_score_last;
wire [187:0]t_score_owner;
wire [15:0]t_score_tag;
wire t_retire_valid;
wire [639:0]t_retire_data;
wire [9:0]t_retire_offset;
wire t_retire_last;
wire [187:0]t_retire_owner;
wire [15:0]t_retire_tag;
wire signed[7:0]t_retire_radix;
wire [187:0]t_retire_V_owner;
wire [15:0]t_retire_V_tag;
wire [15:0]t_retire_V_generation;
wire t_cancel_valid;
wire t_cancel_is_PV;
wire [187:0]t_cancel_owner;
wire [15:0]t_cancel_tag;
wire [187:0]t_cancel_V_owner;
wire [15:0]t_cancel_V_tag;
wire [15:0]t_cancel_V_generation;
wire t_ignored_cancel;
wire t_busy;
wire t_done;
wire t_failed;
wire [7:0]t_failed_code;
wire t_event_is_PV;
wire [187:0]t_event_owner;
wire [15:0]t_event_tag;
wire [187:0]t_event_V_owner;
wire [15:0]t_event_V_tag;
wire [15:0]t_event_V_generation;
wire t_query_valid;
wire t_query_ready;
wire [187:0]t_query_owner;
wire [15:0]t_query_tag;
wire [187:0]t_query_V_owner;
wire [15:0]t_query_V_tag;
wire [15:0]t_query_V_generation;
wire [159:0]t_tile_gamma;
wire [249:0]t_tile_masses;
wire t_tile_mass_final;
wire t_query_cancel_valid;
wire [187:0]t_query_cancel_owner;
wire [15:0]t_query_cancel_tag;
wire [187:0]t_query_cancel_V_owner;
wire [15:0]t_query_cancel_V_tag;
wire [15:0]t_query_cancel_V_generation;
wire t_query_ignored_cancel;
wire t_query_busy;
wire t_final_valid;
wire t_final_ready;
wire [127:0]t_final_data;
wire [9:0]t_final_offset;
wire [187:0]t_final_owner;
wire [15:0]t_final_tag;
wire [187:0]t_final_V_owner;
wire [15:0]t_final_V_tag;
wire [15:0]t_final_V_generation;
wire t_tile_committed;
wire [187:0]t_committed_owner;
wire t_query_done;
wire t_query_failed;
wire [7:0]t_query_failed_code;
wire [187:0]t_query_event_owner;
wire [15:0]t_query_event_tag;
wire [187:0]t_query_event_V_owner;
wire [15:0]t_query_event_V_tag;
wire [15:0]t_query_event_V_generation;
wire l_command_valid;
wire l_command_ready;
wire [187:0]l_command_query_owner;
wire [15:0]l_command_query_tag;
wire [1:0]l_command_tile;
wire [187:0]l_command_V_owner;
wire [15:0]l_command_V_tag;
wire [15:0]l_command_V_generation;
wire l_native_context_valid;
wire l_native_context_ready;
wire [2888:0]l_native_context_data;
wire [187:0]l_native_context_owner;
wire [15:0]l_native_context_tag;
wire [1:0]l_native_context_group;
wire [9:0]l_native_context_row_mask;
wire l_native_context_group_valid;
wire [159:0]l_native_context_gamma;
wire l_native_context_gamma_valid;
wire [249:0]l_native_context_masses;
wire l_native_context_mass_valid;
wire l_native_context_mass_final;
wire l_native_join_valid;
wire l_native_join_ready;
wire [9:0]l_native_V_index;
wire l_native_V_last;
wire l_native_join_first;
wire l_native_join_last;
wire signed[7:0]l_native_join_radix;
wire l_native_join_zero_head;
wire [187:0]l_native_V_query_owner;
wire [15:0]l_native_V_query_tag;
wire [187:0]l_native_V_owner;
wire [15:0]l_native_V_tag;
wire [15:0]l_native_V_generation;
wire l_frame_valid;
wire l_frame_ready;
wire [187:0]l_frame_owner;
wire [15:0]l_frame_tag;
wire [8:0]l_frame_groups;
wire signed[7:0]l_frame_radix;
wire [159:0]l_frame_gamma;
wire [249:0]l_frame_masses;
wire l_frame_mass_final;
wire [187:0]l_frame_V_owner;
wire [15:0]l_frame_V_tag;
wire [15:0]l_frame_V_generation;
wire l_header_valid;
wire l_header_ready;
wire [2879:0]l_header_rows;
wire [8:0]l_header_group;
wire l_column_valid;
wire l_column_ready;
wire [271:0]l_column_data;
wire [5:0]l_column_index;
wire l_column_last;
wire [8:0]l_column_group;
wire l_cancel_valid;
wire [187:0]l_cancel_query_owner;
wire [15:0]l_cancel_query_tag;
wire [187:0]l_cancel_V_owner;
wire [15:0]l_cancel_V_tag;
wire [15:0]l_cancel_V_generation;
wire l_ignored_cancel;
wire l_busy;
wire l_load_done;
wire l_failed;
wire [7:0]l_failed_code;
wire [187:0]l_event_query_owner;
wire [187:0]l_event_frame_owner;
wire [15:0]l_event_query_tag;
wire [187:0]l_event_V_owner;
wire [15:0]l_event_V_tag;
wire [15:0]l_event_V_generation;
 localparam[2:0]QK_NEED=0,QK_WAIT=1,PV_COMMAND=2,PV_RUN=3,WAIT_QUERY=4,IDLE=7;
 reg qk_credit=0,qk_credit_pending=0;
 reg request_pending=0,compute_active=0,cleanup_wait=0,needs_release=0,cancel_pending=0,fault_seen=0;
 reg root_reject=0;reg[7:0]root_reject_code=0;
 reg done_q=0,failed_q=0;reg[7:0]failed_code_q=0;
 reg[2:0]phase=IDLE;reg[1:0]tile_index=0;
 reg[187:0]root=0,Vowner=0;reg[15:0]tag=0,Vtag=0,Vgeneration=0;
 reg native_done_seen=0,state_done_seen=0,load_seen=0,commit_seen=0;
 reg[187:0]expected_frame;reg[15:0]tile_position,tile_remaining;
 wire root_geometry,binding_good,object_binding_good,begin_allow,begin_fire,good_begin,reject_begin;
 wire query_cancel_hit,bank_cancel_hit,cancel_now,all_idle,pv_phase,qk_base,qk_fire,qk_header_good,qk_launch,pv_launch;
 wire wrong_context_phase,score_binding_bad,pv_binding_bad,final_binding_bad,event_binding_bad,local_source_fault,leaf_fault,fault_now;
 wire native_done_ok,state_done_ok,load_done_ok,commit_ok,tile_complete,final_tile,query_complete;
 wire safe_load,safe_acquire,safe_release,safe_retire;

assign output_valid=n_output_valid;
assign n_output_ready=output_ready;
assign output_tag=n_output_tag;
assign output_native_meta=n_output_native_meta;
assign output_meta=n_output_meta;
assign output_mask=n_output_mask;
assign output_codes=n_output_codes;
assign output_mass=n_output_mass;
assign output_exponent=n_output_exponent;
assign output_private_tag=n_output_private_tag;
assign coefficient_valid=n_coefficient_valid;
assign n_coefficient_ready=coefficient_ready;
assign coefficient_tag=n_coefficient_tag;
assign coefficient_native_meta=n_coefficient_native_meta;
assign coefficient_group=n_coefficient_group;
assign coefficient_values=n_coefficient_values;
assign coefficient_mask=n_coefficient_mask;
assign coefficient_private_tag=n_coefficient_private_tag;
assign prefix_commit_valid=n_prefix_commit_valid;
assign prefix_commit_meta=n_prefix_commit_meta;
assign prefix_commit_maxima=n_prefix_commit_maxima;
assign prefix_commit_mask=n_prefix_commit_mask;
assign source_failed=n_source_failed;
assign scale_valid=n_scale_valid;
assign n_scale_ready=scale_ready;
assign scale_owner_tag=n_scale_owner_tag;
assign scale_native_meta=n_scale_native_meta;
assign scale_gamma=n_scale_gamma;
assign scale_values=n_scale_values;
assign scale_weights=n_scale_weights;
assign scale_row_mask=n_scale_row_mask;
assign scale_group_mask=n_scale_group_mask;
assign context_valid=n_context_valid;
assign context_ready=n_context_ready;
assign context_data=n_context_data;
assign context_native_meta=n_context_native_meta;
assign context_owner_tag=n_context_owner_tag;
assign context_group=n_context_group;
assign context_gamma=n_context_gamma;
assign context_row_mask=n_context_row_mask;
assign context_group_valid=n_context_group_valid;
assign context_gamma_valid=n_context_gamma_valid;
assign context_mass_values=n_context_mass_values;
assign context_mass_valid=n_context_mass_valid;
assign context_mass_final=n_context_mass_final;
assign debug_mass_failure_code=n_debug_mass_failure_code;
assign cache_failed=n_cache_failed;
assign cache_error_code=n_cache_error_code;
assign debug_cache_slot_states=n_debug_cache_slot_states;
assign debug_retired_tiles=n_debug_retired_tiles;
assign debug_binding_fault=n_debug_binding_fault;
assign debug_binding_fault_reason=n_debug_binding_fault_reason;
assign n_v_load_begin_tag=v_load_begin_tag;
assign n_v_load_begin_owner=v_load_begin_owner;
assign n_v_load_begin_generation=v_load_begin_generation;
assign n_v_load_key_count=v_load_key_count;
assign n_v_load_tag=v_load_tag;
assign n_v_load_owner=v_load_owner;
assign n_v_load_generation=v_load_generation;
assign n_v_load_index=v_load_index;
assign n_v_load_data=v_load_data;
assign n_v_load_last=v_load_last;
assign v_bank_valid=n_v_bank_valid;
assign v_bank_loaded=n_v_bank_loaded;
assign v_bank_tag=n_v_bank_tag;
assign v_bank_owner=n_v_bank_owner;
assign v_bank_generation=n_v_bank_generation;
assign v_bank_key_count=n_v_bank_key_count;
assign v_bank_block_count=n_v_bank_block_count;
assign v_bank_radix=n_v_bank_radix;
assign v_bank_zero_head=n_v_bank_zero_head;
assign n_v_acquire_V_tag=v_acquire_V_tag;
assign n_v_acquire_V_owner=v_acquire_V_owner;
assign n_v_acquire_V_generation=v_acquire_V_generation;
assign n_v_acquire_query_tag=v_acquire_query_tag;
assign n_v_acquire_query_owner=v_acquire_query_owner;
assign v_lease_valid=n_v_lease_valid;
assign v_output_valid=n_v_output_valid;
assign v_output_query_tag=n_v_output_query_tag;
assign v_output_query_owner=n_v_output_query_owner;
assign v_output_V_tag=n_v_output_V_tag;
assign v_output_V_owner=n_v_output_V_owner;
assign v_output_V_generation=n_v_output_V_generation;
assign v_output_index=n_v_output_index;
assign v_output_last=n_v_output_last;
assign n_v_release_query_tag=v_release_query_tag;
assign n_v_release_query_owner=v_release_query_owner;
assign n_v_release_V_tag=v_release_V_tag;
assign n_v_release_V_owner=v_release_V_owner;
assign n_v_release_V_generation=v_release_V_generation;
assign v_lease_released=n_v_lease_released;
assign n_v_retire_tag=v_retire_tag;
assign n_v_retire_owner=v_retire_owner;
assign n_v_retire_generation=v_retire_generation;
assign v_bank_retired=n_v_bank_retired;
assign v_ignored_cancel=n_v_ignored_cancel;
assign v_failed=n_v_failed;
assign v_failed_code=n_v_failed_code;
assign v_failed_V_tag=n_v_failed_V_tag;
assign v_failed_V_owner=n_v_failed_V_owner;
assign v_failed_V_generation=n_v_failed_V_generation;
assign v_failed_query_valid=n_v_failed_query_valid;
assign v_failed_query_tag=n_v_failed_query_tag;
assign v_failed_query_owner=n_v_failed_query_owner;
assign join_ready=n_join_ready;
assign join_valid=n_join_valid;
assign join_first_column=n_join_first_column;
assign join_last_column=n_join_last_column;
assign join_radix=n_join_radix;
assign join_zero_head=n_join_zero_head;
assign t_begin_valid=qk_launch||pv_launch;
assign t_begin_is_PV=pv_phase;
assign t_begin_owner=pv_phase?l_frame_owner:expected_frame;
assign t_begin_tag=pv_phase?l_frame_tag:tag;
assign t_begin_radix=pv_phase?l_frame_radix:$signed(expected_frame[7:0]);
assign t_begin_groups=pv_phase?l_frame_groups:9'd2;
assign t_begin_V_owner=pv_phase?Vowner:188'd0;
assign t_begin_V_tag=pv_phase?Vtag:16'd0;
assign t_begin_V_generation=pv_phase?Vgeneration:16'd0;
assign t_context_valid=qk_context_valid&&request_pending&&compute_active&&phase==QK_WAIT;
assign t_context_is_PV=1'b0;
assign t_context_data=28999'd0;
assign t_context_owner=qk_context_meta;
assign t_context_tag=qk_context_tag;
assign t_context_group=qk_context_group;
assign t_context_V_owner=188'd0;
assign t_context_V_tag=16'd0;
assign t_context_V_generation=16'd0;
assign t_load_begin_valid=l_header_valid&&pv_phase&&request_pending&&!cancel_now;
assign t_load_rows=l_header_rows;
assign t_load_owner=l_frame_owner;
assign t_load_tag=l_frame_tag;
assign t_load_group=l_header_group;
assign t_load_V_owner=Vowner;
assign t_load_V_tag=Vtag;
assign t_load_V_generation=Vgeneration;
assign t_column_valid=l_column_valid&&pv_phase&&request_pending&&!cancel_now;
assign t_column_index=l_column_index;
assign t_column_data=l_column_data;
assign t_column_last=l_column_last;
assign t_column_owner=l_frame_owner;
assign t_column_tag=l_frame_tag;
assign t_column_group=l_column_group;
assign t_column_V_owner=Vowner;
assign t_column_V_tag=Vtag;
assign t_column_V_generation=Vgeneration;
assign t_score_ready=n_in_ready&&request_pending&&compute_active&&phase==QK_WAIT&&!cancel_now;
assign t_cancel_valid=1'b0;
assign t_cancel_is_PV=1'b0;
assign t_cancel_owner=188'd0;
assign t_cancel_tag=16'd0;
assign t_cancel_V_owner=188'd0;
assign t_cancel_V_tag=16'd0;
assign t_cancel_V_generation=16'd0;
assign t_query_valid=good_begin;
assign t_query_owner=begin_meta;
assign t_query_tag=begin_tag;
assign t_query_V_owner=n_v_bank_owner;
assign t_query_V_tag=n_v_bank_tag;
assign t_query_V_generation=n_v_bank_generation;
assign t_tile_gamma=l_frame_gamma;
assign t_tile_masses=l_frame_masses;
assign t_tile_mass_final=l_frame_mass_final;
assign t_query_cancel_valid=1'b0;
assign t_query_cancel_owner=188'd0;
assign t_query_cancel_tag=16'd0;
assign t_query_cancel_V_owner=188'd0;
assign t_query_cancel_V_tag=16'd0;
assign t_query_cancel_V_generation=16'd0;
// Internal final progress may consume one speculative beat on an abort edge.
// Public final_valid retains the full same-edge fault mask; failure wins root
// completion and flushes the complete owner, including any emitted prefix.
assign t_final_ready=final_ready&&request_pending;
assign l_command_valid=request_pending&&compute_active&&phase==PV_COMMAND&&!cancel_now;
assign l_command_query_owner=root;
assign l_command_query_tag=tag;
assign l_command_tile=tile_index;
assign l_command_V_owner=Vowner;
assign l_command_V_tag=Vtag;
assign l_command_V_generation=Vgeneration;
assign l_native_context_valid=n_context_payload_valid;
assign l_native_context_data=n_context_data;
assign l_native_context_owner=n_context_native_meta;
assign l_native_context_tag=n_context_owner_tag;
assign l_native_context_group=n_context_group;
assign l_native_context_row_mask=n_context_row_mask;
assign l_native_context_group_valid=n_context_group_valid;
assign l_native_context_gamma=n_context_gamma;
assign l_native_context_gamma_valid=n_context_gamma_valid;
assign l_native_context_masses=n_context_mass_values;
assign l_native_context_mass_valid=n_context_mass_valid;
assign l_native_context_mass_final=n_context_mass_final;
assign l_native_join_valid=n_join_valid;
assign l_native_V_index=n_v_output_index;
assign l_native_V_last=n_v_output_last;
assign l_native_join_first=n_join_first_column;
assign l_native_join_last=n_join_last_column;
assign l_native_join_radix=n_join_radix;
assign l_native_join_zero_head=n_join_zero_head;
assign l_native_V_query_owner=n_v_output_query_owner;
assign l_native_V_query_tag=n_v_output_query_tag;
assign l_native_V_owner=n_v_output_V_owner;
assign l_native_V_tag=n_v_output_V_tag;
assign l_native_V_generation=n_v_output_V_generation;
assign l_frame_ready=t_begin_ready&&pv_phase&&request_pending&&!cancel_now&&!pv_binding_bad;
assign l_header_ready=t_load_begin_ready&&pv_phase&&request_pending&&!cancel_now;
assign l_column_ready=t_column_ready&&pv_phase&&request_pending&&!cancel_now;
assign l_cancel_valid=1'b0;
assign l_cancel_query_owner=188'd0;
assign l_cancel_query_tag=16'd0;
assign l_cancel_V_owner=188'd0;
assign l_cancel_V_tag=16'd0;
assign l_cancel_V_generation=16'd0;
 always @*begin
  tile_position=({14'd0,tile_index}<<6)+({14'd0,tile_index}<<5);
  tile_remaining=root[34:19]-tile_position;
  expected_frame=root;expected_frame[130:99]=root[130:99]+{30'd0,tile_index};
  expected_frame[66:51]=tile_position;expected_frame[14:8]=tile_remaining>=96?7'd96:tile_remaining[6:0];
 end
 assign root_geometry=begin_meta[187:180]==2&&begin_meta[179]&&begin_meta[98:91]<24&&begin_meta[90:83]<16&&
  begin_meta[18:15]>=1&&begin_meta[18:15]<=10&&begin_meta[50:35]>=1&&begin_meta[50:35]<=352&&
  ({1'b0,begin_meta[82:67]}+begin_meta[18:15])<={1'b0,begin_meta[50:35]}&&
  begin_meta[66:51]==0&&begin_meta[14:8]==96&&(begin_meta[34:19]==128||begin_meta[34:19]==320||begin_meta[34:19]==352);
 assign binding_good=begin_meta==n_v_output_query_owner&&begin_tag==n_v_output_query_tag;
 assign object_binding_good=n_v_bank_valid&&n_v_lease_valid&&n_v_output_V_owner==n_v_bank_owner&&n_v_output_V_tag==n_v_bank_tag&&
  n_v_output_V_generation==n_v_bank_generation&&n_v_bank_key_count==begin_meta[34:19];
 assign all_idle=!t_busy&&!t_query_busy&&!l_busy&&!n_active;
 assign begin_allow=!request_pending&&!cleanup_wait&&!needs_release&&t_query_ready&&!t_busy&&!l_busy&&!n_active&&!rst&&qk_bank_loaded&&!qk_data_fault;
 assign begin_ready=begin_allow&&n_begin_ready;
 assign begin_fire=begin_valid&&begin_ready;
 assign good_begin=begin_fire&&binding_good&&root_geometry&&object_binding_good&&qk_data_binding;
 assign reject_begin=begin_fire&&binding_good&&(!root_geometry||!object_binding_good||!qk_data_binding);
 assign n_begin_valid=begin_valid&&begin_allow&&(!binding_good||(root_geometry&&object_binding_good&&qk_data_binding));
 assign n_begin_meta=begin_meta;assign n_begin_tag=begin_tag;
 // Only this qualified, single active query generates the legacy private tag cancel.
 assign query_cancel_hit=request_pending&&query_cancel_valid&&query_cancel_owner==root&&query_cancel_tag==tag&&
  query_cancel_V_owner==Vowner&&query_cancel_V_tag==Vtag&&query_cancel_V_generation==Vgeneration;
 assign bank_cancel_hit=request_pending&&v_cancel_valid&&v_cancel_generation==Vgeneration&&
  (v_cancel_is_query?(v_cancel_owner==root&&v_cancel_tag==tag):(v_cancel_owner==Vowner&&v_cancel_tag==Vtag));
 assign cancel_now=query_cancel_hit||bank_cancel_hit;
 assign ignored_query_cancel=query_cancel_valid&&!query_cancel_hit&&!rst;
 // qualified_parent_abort already owns the complete captured root/V tuple
 // and reaches the same native cancel and leased-bank kill. Do not re-enter
 // the redundant legacy tag-only compare with a mux of our own identity.
 assign n_cancel_valid=1'b0;assign n_cancel_tag=16'd0;
 assign n_v_cancel_valid=v_cancel_valid;
 assign n_v_cancel_is_query=v_cancel_is_query;
 assign n_v_cancel_tag=v_cancel_tag;
 assign n_v_cancel_owner=v_cancel_owner;
 assign n_v_cancel_generation=v_cancel_generation;
 assign safe_load=!request_pending&&!cleanup_wait&&!needs_release&&!n_v_lease_valid&&!qk_bank_valid;
 wire v_ingress_begin=n_v_load_begin_valid&&n_v_load_begin_ready;
 assign v_backing_ready=v_backing_active&&op_preload_ready&&!op_operand_reset;
 always @(posedge clk)begin
  if(rst||n_v_bank_loaded||n_v_failed)v_backing_active<=0;
  else if(v_ingress_begin)v_backing_active<=1;
 end
 assign n_v_load_begin_valid=v_load_begin_valid&&safe_load&&!n_v_bank_valid;
 assign v_load_begin_ready=n_v_load_begin_ready&&safe_load&&!n_v_bank_valid;
 assign n_v_load_valid=v_load_valid&&safe_load;assign v_load_ready=n_v_load_ready&&safe_load;
 assign safe_acquire=!request_pending&&!cleanup_wait&&!needs_release;
 assign n_v_acquire_valid=v_acquire_valid&&safe_acquire;assign v_acquire_ready=n_v_acquire_ready&&safe_acquire;
 assign safe_release=!request_pending&&!cleanup_wait&&!t_busy&&!t_query_busy&&!l_busy;
 assign n_v_release_valid=v_release_valid&&safe_release;assign v_release_ready=n_v_release_ready&&safe_release;
 assign safe_retire=safe_release&&!n_v_lease_valid&&!needs_release;
 assign n_v_retire_valid=v_retire_valid&&safe_retire;assign v_retire_ready=n_v_retire_ready&&safe_retire;
 assign pv_phase=phase==PV_RUN;
 assign qk_base=request_pending&&compute_active&&phase==QK_NEED&&!cancel_now&&!fault_seen&&!rst;
 assign qk_begin_ready=qk_base&&n_tile_begin_ready&&qk_credit;
 assign qk_fire=qk_begin_valid&&qk_begin_ready;
 assign qk_header_good=qk_begin_meta==expected_frame&&qk_begin_tag==tag&&qk_begin_groups==2;
 assign qk_launch=qk_begin_valid&&qk_base&&n_tile_begin_ready&&qk_header_good&&qk_credit;
 assign n_tile_begin_valid=qk_begin_valid&&qk_base&&qk_credit&&qk_header_good;
 assign n_tile_begin_meta=expected_frame;
 assign pv_binding_bad=l_frame_valid&&(l_frame_owner!=expected_frame||l_frame_tag!=tag||l_frame_V_owner!=Vowner||
  l_frame_V_tag!=Vtag||l_frame_V_generation!=Vgeneration);
 assign pv_launch=l_frame_valid&&pv_phase&&request_pending&&!cancel_now&&!pv_binding_bad&&!rst;
 assign qk_context_ready=t_context_ready&&request_pending&&compute_active&&phase==QK_WAIT&&!cancel_now&&!rst;
 assign wrong_context_phase=qk_context_valid&&compute_active&&phase!=QK_WAIT&&!(phase==QK_NEED&&qk_fire&&qk_header_good);
 assign score_binding_bad=t_score_valid&&(phase!=QK_WAIT||t_score_owner!=expected_frame||t_score_tag!=tag);
 assign n_in_valid=t_score_valid&&request_pending&&compute_active&&phase==QK_WAIT&&!cancel_now&&!score_binding_bad;
 assign n_in_data=t_score_data;assign n_in_phase=t_score_phase;assign n_in_last=t_score_last;assign n_in_error=1'b0;
 assign n_in_request_id=t_score_owner[178:147];assign n_in_epoch=t_score_owner[146:131];assign n_in_tile_id=t_score_owner[130:99];
 assign n_context_ready=l_native_context_ready;assign n_join_ready=l_native_join_ready;
 assign native_done_ok=n_done&&n_done_tag==tag;
 assign state_done_ok=t_query_done&&t_query_event_owner==root&&t_query_event_tag==tag&&t_query_event_V_owner==Vowner&&
  t_query_event_V_tag==Vtag&&t_query_event_V_generation==Vgeneration;
 assign load_done_ok=l_load_done&&l_event_query_owner==root&&l_event_frame_owner==expected_frame&&l_event_query_tag==tag&&
  l_event_V_owner==Vowner&&l_event_V_tag==Vtag&&l_event_V_generation==Vgeneration;
 assign commit_ok=t_tile_committed&&t_committed_owner==expected_frame;
 assign final_binding_bad=compute_active&&(t_final_owner!=root||t_final_tag!=tag||t_final_V_owner!=Vowner||
  t_final_V_tag!=Vtag||t_final_V_generation!=Vgeneration);
 assign event_binding_bad=compute_active&&((n_done&&!native_done_ok)||(t_query_done&&!state_done_ok)||
  (l_load_done&&!load_done_ok)||(t_tile_committed&&!commit_ok));
 assign local_source_fault=qk_data_fault||(qk_fire&&!qk_header_good)||wrong_context_phase||score_binding_bad||pv_binding_bad||final_binding_bad||event_binding_bad;
 assign leaf_fault=(n_failed&&n_failure_discards_owner)||l_failed||t_query_failed||t_failed;
 assign fault_now=request_pending&&!fault_seen&&(cancel_now||root_reject||local_source_fault||leaf_fault);
 assign final_tile=({1'b0,expected_frame[66:51]}+expected_frame[14:8])=={1'b0,root[34:19]};
 assign tile_complete=phase==PV_RUN&&(load_seen||load_done_ok)&&(commit_seen||commit_ok)&&!t_busy&&!l_busy;
 assign query_complete=request_pending&&compute_active&&phase==WAIT_QUERY&&(native_done_seen||native_done_ok)&&
  (state_done_seen||state_done_ok)&&!t_busy&&!t_query_busy&&!l_busy&&!fault_now;
 assign final_valid=t_final_valid&&request_pending&&!fault_now&&!rst;
 assign final_data=t_final_data;assign final_offset=t_final_offset;assign final_owner=t_final_owner;assign final_tag=t_final_tag;
 assign final_V_owner=t_final_V_owner;assign final_V_tag=t_final_V_tag;assign final_V_generation=t_final_V_generation;
 assign active=request_pending||cleanup_wait;assign done=done_q;assign done_tag=tag;
 assign failed=failed_q;assign failed_code=failed_code_q;assign failed_tag=tag;assign failure_discards_owner=failed_q;assign failed_query_owner=root;
 assign event_V_owner=Vowner;assign event_V_tag=Vtag;assign event_V_generation=Vgeneration;
 always @(posedge clk)begin
  done_q<=0;failed_q<=0;cancel_pending<=0;root_reject<=0;
  if(rst)begin
   qk_credit<=0;qk_credit_pending<=0;
   request_pending<=0;compute_active<=0;cleanup_wait<=0;needs_release<=0;fault_seen<=0;phase<=IDLE;tile_index<=0;
   native_done_seen<=0;state_done_seen<=0;load_seen<=0;commit_seen<=0;
  end else begin
   if(qk_credit_pending)begin qk_credit<=1;qk_credit_pending<=0;end
   if(needs_release&&(!n_v_lease_valid||n_v_lease_released))needs_release<=0;
   if(cleanup_wait&&all_idle&&!n_v_lease_valid&&!cancel_pending)cleanup_wait<=0;
   if(begin_fire)begin
    qk_credit<=0;qk_credit_pending<=good_begin;
    request_pending<=1;compute_active<=good_begin;fault_seen<=0;needs_release<=0;tile_index<=0;
    root<=n_v_output_query_owner;tag<=n_v_output_query_tag;Vowner<=n_v_bank_owner;Vtag<=n_v_bank_tag;Vgeneration<=n_v_bank_generation;
    native_done_seen<=0;state_done_seen<=0;load_seen<=0;commit_seen<=0;phase<=good_begin?QK_NEED:IDLE;
    root_reject<=reject_begin;root_reject_code<=!root_geometry?8'he4:8'hd0;
   end else if(fault_now)begin
    qk_credit<=0;qk_credit_pending<=0;
    request_pending<=0;compute_active<=0;cleanup_wait<=1;needs_release<=0;fault_seen<=1;cancel_pending<=1;failed_q<=1;phase<=IDLE;
    failed_code_q<=cancel_now?8'h04:root_reject?root_reject_code:local_source_fault?8'he2:
      (n_failed&&n_failure_discards_owner)?n_failed_code:l_failed?l_failed_code:t_query_failed?t_query_failed_code:t_failed_code;
   end else if(request_pending&&compute_active)begin
    if(native_done_ok)native_done_seen<=1;
    if(state_done_ok)state_done_seen<=1;
    if(load_done_ok)load_seen<=1;
    if(commit_ok)commit_seen<=1;
    case(phase)
     QK_NEED:if(qk_fire&&qk_header_good)begin qk_credit<=0;phase<=QK_WAIT;end
     QK_WAIT:if(t_done&&!t_event_is_PV)phase<=PV_COMMAND;
     PV_COMMAND:if(l_command_valid&&l_command_ready)begin phase<=PV_RUN;load_seen<=0;commit_seen<=0;end
     PV_RUN:if(tile_complete)begin
      if(final_tile)phase<=WAIT_QUERY;
      else begin qk_credit<=1;tile_index<=tile_index+1'b1;phase<=QK_NEED;end
     end
     default:begin end
    endcase
    if(query_complete)begin qk_credit<=0;qk_credit_pending<=0;request_pending<=0;compute_active<=0;needs_release<=1;done_q<=1;phase<=IDLE;end
   end
  end
 end

native_vbank_join_r1 #(.F(8),.SOURCE_RADIX_KIND(1),.CACHE_USE_BRAM(1)) native(
 .clk(clk),
 .rst(rst),
 .begin_valid(n_begin_valid),
 .begin_ready(n_begin_ready),
 .begin_tag(n_begin_tag),
 .begin_meta(n_begin_meta),
 .tile_begin_valid(n_tile_begin_valid),
 .tile_begin_ready(n_tile_begin_ready),
 .tile_begin_meta(n_tile_begin_meta),
 .in_data(n_in_data),
 .in_valid(n_in_valid),
 .in_ready(n_in_ready),
 .in_phase(n_in_phase),
 .in_request_id(n_in_request_id),
 .in_epoch(n_in_epoch),
 .in_tile_id(n_in_tile_id),
 .in_last(n_in_last),
 .in_error(n_in_error),
 .cancel_valid(n_cancel_valid),
 .qualified_parent_abort(cancel_pending),
 .cancel_tag(n_cancel_tag),
 .output_valid(n_output_valid),
 .output_ready(n_output_ready),
 .output_tag(n_output_tag),
 .output_native_meta(n_output_native_meta),
 .output_meta(n_output_meta),
 .output_mask(n_output_mask),
 .output_codes(n_output_codes),
 .output_mass(n_output_mass),
 .output_exponent(n_output_exponent),
 .output_private_tag(n_output_private_tag),
 .coefficient_valid(n_coefficient_valid),
 .coefficient_ready(n_coefficient_ready),
 .coefficient_tag(n_coefficient_tag),
 .coefficient_native_meta(n_coefficient_native_meta),
 .coefficient_group(n_coefficient_group),
 .coefficient_values(n_coefficient_values),
 .coefficient_mask(n_coefficient_mask),
 .coefficient_private_tag(n_coefficient_private_tag),
 .prefix_commit_valid(n_prefix_commit_valid),
 .prefix_commit_meta(n_prefix_commit_meta),
 .prefix_commit_maxima(n_prefix_commit_maxima),
 .prefix_commit_mask(n_prefix_commit_mask),
 .active(n_active),
 .done(n_done),
 .done_tag(n_done_tag),
 .failed(n_failed),
 .failed_tag(n_failed_tag),
 .failed_code(n_failed_code),
 .failure_discards_owner(n_failure_discards_owner),
 .source_failed(n_source_failed),
 .scale_valid(n_scale_valid),
 .scale_ready(n_scale_ready),
 .scale_owner_tag(n_scale_owner_tag),
 .scale_native_meta(n_scale_native_meta),
 .scale_gamma(n_scale_gamma),
 .scale_values(n_scale_values),
 .scale_weights(n_scale_weights),
 .scale_row_mask(n_scale_row_mask),
 .scale_group_mask(n_scale_group_mask),
 .context_valid(n_context_valid),
 .context_payload_valid(n_context_payload_valid),
 .context_ready(n_context_ready),
 .context_data(n_context_data),
 .context_native_meta(n_context_native_meta),
 .context_owner_tag(n_context_owner_tag),
 .context_group(n_context_group),
 .context_gamma(n_context_gamma),
 .context_row_mask(n_context_row_mask),
 .context_group_valid(n_context_group_valid),
 .context_gamma_valid(n_context_gamma_valid),
 .context_mass_values(n_context_mass_values),
 .context_mass_valid(n_context_mass_valid),
 .context_mass_final(n_context_mass_final),
 .debug_mass_failure_code(n_debug_mass_failure_code),
 .cache_failed(n_cache_failed),
 .cache_error_code(n_cache_error_code),
 .debug_cache_slot_states(n_debug_cache_slot_states),
 .debug_retired_tiles(n_debug_retired_tiles),
 .debug_binding_fault(n_debug_binding_fault),
 .debug_binding_fault_reason(n_debug_binding_fault_reason),
 .v_load_begin_valid(n_v_load_begin_valid),
 .v_load_begin_ready(n_v_load_begin_ready),
 .v_load_begin_tag(n_v_load_begin_tag),
 .v_load_begin_owner(n_v_load_begin_owner),
 .v_load_begin_generation(n_v_load_begin_generation),
 .v_load_key_count(n_v_load_key_count),
 .v_load_valid(n_v_load_valid),
 .v_load_ready(n_v_load_ready),
 .v_load_tag(n_v_load_tag),
 .v_load_owner(n_v_load_owner),
 .v_load_generation(n_v_load_generation),
 .v_load_index(n_v_load_index),
 .v_load_data(n_v_load_data),
 .v_load_last(n_v_load_last),
 .v_bank_valid(n_v_bank_valid),
 .v_bank_loaded(n_v_bank_loaded),
 .v_bank_tag(n_v_bank_tag),
 .v_bank_owner(n_v_bank_owner),
 .v_bank_generation(n_v_bank_generation),
 .v_bank_key_count(n_v_bank_key_count),
 .v_bank_block_count(n_v_bank_block_count),
 .v_bank_radix(n_v_bank_radix),
 .v_bank_zero_head(n_v_bank_zero_head),
 .v_acquire_valid(n_v_acquire_valid),
 .v_acquire_ready(n_v_acquire_ready),
 .v_acquire_V_tag(n_v_acquire_V_tag),
 .v_acquire_V_owner(n_v_acquire_V_owner),
 .v_acquire_V_generation(n_v_acquire_V_generation),
 .v_acquire_query_tag(n_v_acquire_query_tag),
 .v_acquire_query_owner(n_v_acquire_query_owner),
 .v_lease_valid(n_v_lease_valid),
 .v_output_valid(n_v_output_valid),
 .v_backing_ready(v_backing_ready),.v_backing_idle(op_preload_w_idle),
 .v_backing_valid(v_backing_valid),.v_backing_column(v_backing_column),
 .v_backing_address(v_backing_address),.v_backing_payload(v_backing_payload),
 .v_output_query_tag(n_v_output_query_tag),
 .v_output_query_owner(n_v_output_query_owner),
 .v_output_V_tag(n_v_output_V_tag),
 .v_output_V_owner(n_v_output_V_owner),
 .v_output_V_generation(n_v_output_V_generation),
 .v_output_index(n_v_output_index),
 .v_output_last(n_v_output_last),
 .v_release_valid(n_v_release_valid),
 .v_release_ready(n_v_release_ready),
 .v_release_query_tag(n_v_release_query_tag),
 .v_release_query_owner(n_v_release_query_owner),
 .v_release_V_tag(n_v_release_V_tag),
 .v_release_V_owner(n_v_release_V_owner),
 .v_release_V_generation(n_v_release_V_generation),
 .v_lease_released(n_v_lease_released),
 .v_retire_valid(n_v_retire_valid),
 .v_retire_ready(n_v_retire_ready),
 .v_retire_tag(n_v_retire_tag),
 .v_retire_owner(n_v_retire_owner),
 .v_retire_generation(n_v_retire_generation),
 .v_bank_retired(n_v_bank_retired),
 .v_cancel_valid(n_v_cancel_valid),
 .v_cancel_is_query(n_v_cancel_is_query),
 .v_cancel_tag(n_v_cancel_tag),
 .v_cancel_owner(n_v_cancel_owner),
 .v_cancel_generation(n_v_cancel_generation),
 .v_ignored_cancel(n_v_ignored_cancel),
 .v_failed(n_v_failed),
 .v_failed_code(n_v_failed_code),
 .v_failed_V_tag(n_v_failed_V_tag),
 .v_failed_V_owner(n_v_failed_V_owner),
 .v_failed_V_generation(n_v_failed_V_generation),
 .v_failed_query_valid(n_v_failed_query_valid),
 .v_failed_query_tag(n_v_failed_query_tag),
 .v_failed_query_owner(n_v_failed_query_owner),
 .join_ready(n_join_ready),
 .join_valid(n_join_valid),
 .join_first_column(n_join_first_column),
 .join_last_column(n_join_last_column),
 .join_radix(n_join_radix),
 .join_zero_head(n_join_zero_head),
 .failed_query_owner(n_failed_query_owner)
);
typed_pv_state_join_r1  matrix_state(
 .clk(clk),
 .operand_reset(op_operand_reset),.preload_clear(op_preload_clear),.preload_x_valid(op_preload_x_valid),.preload_x_bank(op_preload_x_bank),.preload_x_group(op_preload_x_group),.preload_x_data(op_preload_x_data),.preload_w_valid(v_backing_active?v_backing_valid:op_preload_w_valid),
 .preload_w_bank(v_backing_active?v_backing_column:op_preload_w_bank),
 .preload_w_address(v_backing_active?v_backing_address:{1'b0,op_preload_w_address}),
 .preload_w_data(v_backing_active?v_backing_payload:op_preload_w_data),.preload_ready(op_preload_ready),.zero_initialized(op_zero_initialized),.preload_w_idle(op_preload_w_idle),
 .rst(rst||cancel_pending),
 .begin_valid(t_begin_valid),
 .begin_ready(t_begin_ready),
 .begin_is_PV(t_begin_is_PV),
 .begin_owner(t_begin_owner),
 .begin_tag(t_begin_tag),
 .begin_radix(t_begin_radix),
 .begin_groups(t_begin_groups),
 .begin_V_owner(t_begin_V_owner),
 .begin_V_tag(t_begin_V_tag),
 .begin_V_generation(t_begin_V_generation),
 .context_valid(t_context_valid),
 .context_ready(t_context_ready),
 .context_is_PV(t_context_is_PV),
 .context_data(t_context_data),
 .context_owner(t_context_owner),
 .context_tag(t_context_tag),
 .context_group(t_context_group),
 .context_V_owner(t_context_V_owner),
 .context_V_tag(t_context_V_tag),
 .context_V_generation(t_context_V_generation),
 .load_begin_valid(t_load_begin_valid),
 .load_begin_ready(t_load_begin_ready),
 .load_rows(t_load_rows),
 .load_owner(t_load_owner),
 .load_tag(t_load_tag),
 .load_group(t_load_group),
 .load_V_owner(t_load_V_owner),
 .load_V_tag(t_load_V_tag),
 .load_V_generation(t_load_V_generation),
 .column_valid(t_column_valid),
 .column_ready(t_column_ready),
 .column_index(t_column_index),
 .column_data(t_column_data),
 .column_last(t_column_last),
 .column_owner(t_column_owner),
 .column_tag(t_column_tag),
 .column_group(t_column_group),
 .column_V_owner(t_column_V_owner),
 .column_V_tag(t_column_V_tag),
 .column_V_generation(t_column_V_generation),
 .score_valid(t_score_valid),
 .score_ready(t_score_ready),
 .score_data(t_score_data),
 .score_phase(t_score_phase),
 .score_last(t_score_last),
 .score_owner(t_score_owner),
 .score_tag(t_score_tag),
 .retire_valid(t_retire_valid),
 .retire_data(t_retire_data),
 .retire_offset(t_retire_offset),
 .retire_last(t_retire_last),
 .retire_owner(t_retire_owner),
 .retire_tag(t_retire_tag),
 .retire_radix(t_retire_radix),
 .retire_V_owner(t_retire_V_owner),
 .retire_V_tag(t_retire_V_tag),
 .retire_V_generation(t_retire_V_generation),
 .cancel_valid(t_cancel_valid),
 .cancel_is_PV(t_cancel_is_PV),
 .cancel_owner(t_cancel_owner),
 .cancel_tag(t_cancel_tag),
 .cancel_V_owner(t_cancel_V_owner),
 .cancel_V_tag(t_cancel_V_tag),
 .cancel_V_generation(t_cancel_V_generation),
 .ignored_cancel(t_ignored_cancel),
 .busy(t_busy),
 .done(t_done),
 .failed(t_failed),
 .failed_code(t_failed_code),
 .event_is_PV(t_event_is_PV),
 .event_owner(t_event_owner),
 .event_tag(t_event_tag),
 .event_V_owner(t_event_V_owner),
 .event_V_tag(t_event_V_tag),
 .event_V_generation(t_event_V_generation),
 .query_valid(t_query_valid),
 .query_ready(t_query_ready),
 .query_owner(t_query_owner),
 .query_tag(t_query_tag),
 .query_V_owner(t_query_V_owner),
 .query_V_tag(t_query_V_tag),
 .query_V_generation(t_query_V_generation),
 .tile_gamma(t_tile_gamma),
 .tile_masses(t_tile_masses),
 .tile_mass_final(t_tile_mass_final),
 .query_cancel_valid(t_query_cancel_valid),
 .query_cancel_owner(t_query_cancel_owner),
 .query_cancel_tag(t_query_cancel_tag),
 .query_cancel_V_owner(t_query_cancel_V_owner),
 .query_cancel_V_tag(t_query_cancel_V_tag),
 .query_cancel_V_generation(t_query_cancel_V_generation),
 .query_ignored_cancel(t_query_ignored_cancel),
 .query_busy(t_query_busy),
 .final_valid(t_final_valid),
 .final_ready(t_final_ready),
 .final_data(t_final_data),
 .final_offset(t_final_offset),
 .final_owner(t_final_owner),
 .final_tag(t_final_tag),
 .final_V_owner(t_final_V_owner),
 .final_V_tag(t_final_V_tag),
 .final_V_generation(t_final_V_generation),
 .tile_committed(t_tile_committed),
 .committed_owner(t_committed_owner),
 .query_done(t_query_done),
 .query_failed(t_query_failed),
 .query_failed_code(t_query_failed_code),
 .query_event_owner(t_query_event_owner),
 .query_event_tag(t_query_event_tag),
 .query_event_V_owner(t_query_event_V_owner),
 .query_event_V_tag(t_query_event_V_tag),
 .query_event_V_generation(t_query_event_V_generation)
);
pcache_v_typed_loader_r1  loader(
 .clk(clk),
 .rst(rst||cancel_pending),
 .command_valid(l_command_valid),
 .command_ready(l_command_ready),
 .command_query_owner(l_command_query_owner),
 .command_query_tag(l_command_query_tag),
 .command_tile(l_command_tile),
 .command_V_owner(l_command_V_owner),
 .command_V_tag(l_command_V_tag),
 .command_V_generation(l_command_V_generation),
 .native_context_valid(l_native_context_valid),
 .native_context_ready(l_native_context_ready),
 .native_context_data(l_native_context_data),
 .native_context_owner(l_native_context_owner),
 .native_context_tag(l_native_context_tag),
 .native_context_group(l_native_context_group),
 .native_context_row_mask(l_native_context_row_mask),
 .native_context_group_valid(l_native_context_group_valid),
 .native_context_gamma(l_native_context_gamma),
 .native_context_gamma_valid(l_native_context_gamma_valid),
 .native_context_masses(l_native_context_masses),
 .native_context_mass_valid(l_native_context_mass_valid),
 .native_context_mass_final(l_native_context_mass_final),
 .native_join_valid(l_native_join_valid),
 .native_join_ready(l_native_join_ready),
 .native_V_index(l_native_V_index),
 .native_V_last(l_native_V_last),
 .native_join_first(l_native_join_first),
 .native_join_last(l_native_join_last),
 .native_join_radix(l_native_join_radix),
 .native_join_zero_head(l_native_join_zero_head),
 .native_V_query_owner(l_native_V_query_owner),
 .native_V_query_tag(l_native_V_query_tag),
 .native_V_owner(l_native_V_owner),
 .native_V_tag(l_native_V_tag),
 .native_V_generation(l_native_V_generation),
 .frame_valid(l_frame_valid),
 .frame_ready(l_frame_ready),
 .frame_owner(l_frame_owner),
 .frame_tag(l_frame_tag),
 .frame_groups(l_frame_groups),
 .frame_radix(l_frame_radix),
 .frame_gamma(l_frame_gamma),
 .frame_masses(l_frame_masses),
 .frame_mass_final(l_frame_mass_final),
 .frame_V_owner(l_frame_V_owner),
 .frame_V_tag(l_frame_V_tag),
 .frame_V_generation(l_frame_V_generation),
 .header_valid(l_header_valid),
 .header_ready(l_header_ready),
 .header_rows(l_header_rows),
 .header_group(l_header_group),
 .column_valid(l_column_valid),
 .column_ready(l_column_ready),
 .column_data(l_column_data),
 .column_index(l_column_index),
 .column_last(l_column_last),
 .column_group(l_column_group),
 .cancel_valid(l_cancel_valid),
 .cancel_query_owner(l_cancel_query_owner),
 .cancel_query_tag(l_cancel_query_tag),
 .cancel_V_owner(l_cancel_V_owner),
 .cancel_V_tag(l_cancel_V_tag),
 .cancel_V_generation(l_cancel_V_generation),
 .ignored_cancel(l_ignored_cancel),
 .busy(l_busy),
 .load_done(l_load_done),
 .failed(l_failed),
 .failed_code(l_failed_code),
 .event_query_owner(l_event_query_owner),
 .event_frame_owner(l_event_frame_owner),
 .event_query_tag(l_event_query_tag),
 .event_V_owner(l_event_V_owner),
 .event_V_tag(l_event_V_tag),
 .event_V_generation(l_event_V_generation)
);
`ifndef SYNTHESIS
 always @(posedge clk)if(!rst)begin
  if(qk_launch&&!fault_now&&!t_begin_ready)$fatal(1,"registered QK reservation credit violated");
  if(qk_credit&&(!request_pending||!compute_active||phase!=QK_NEED))$fatal(1,"QK credit escaped its idle owner phase");
  if(v_backing_valid&&(!v_backing_active||!v_backing_ready||op_preload_clear||op_preload_x_valid||op_preload_w_valid))
    $fatal(1,"Q/K and V overlapped on the single physical write port");
  if(cancel_pending&&native.v_lease_allocated&&(root!=n_v_output_query_owner||tag!=n_v_output_query_tag||
     Vowner!=n_v_bank_owner||Vtag!=n_v_bank_tag||Vgeneration!=n_v_bank_generation))$fatal(1,"qualified parent abort lost complete lease identity");
 end
`endif

// Q/K bank lifetime is distinct from arithmetic pipeline flush at query_begin.
assign qk_data_binding=qk_bank_owner==begin_meta&&qk_bank_tag==begin_tag;
assign qk_data_safe_load=!request_pending&&!cleanup_wait&&!needs_release&&all_idle&&!rst;
wire qk_accept_header=qk_data_safe_load&&!v_backing_active&&!v_ingress_begin;
assign qk_data_consumer_idle=qk_data_safe_load;
wire qk_guard_header_ready;
assign qk_load_begin_ready=qk_guard_header_ready&&qk_accept_header;
qk_operand_load_guard_r1 #(.RESIDENT_K(RESIDENT_K)) qk_loader(
 .clk(clk),.rst(rst),.header_valid(qk_load_begin_valid&&qk_accept_header),.header_ready(qk_guard_header_ready),.header_owner(qk_load_begin_owner),.header_tag(qk_load_begin_tag),
 .word_valid(qk_load_valid),.word_ready(qk_load_ready),.word_owner(qk_load_owner),.word_tag(qk_load_tag),.word_is_K(qk_load_is_K),.word_index(qk_load_index),.word_data(qk_load_data),.word_last(qk_load_last),
 .cancel_valid(qk_load_cancel_valid),.cancel_owner(qk_load_cancel_owner),.cancel_tag(qk_load_cancel_tag),.ignored_cancel(qk_ignored_cancel),
 .release_valid(qk_release_valid),.release_ready(qk_release_ready),.release_owner(qk_release_owner),.release_tag(qk_release_tag),.ignored_release(qk_ignored_release),.consumer_idle(qk_data_consumer_idle),.qualified_parent_abort(cancel_pending),
 .header_K_mode(qk_load_K_mode),.header_K_id(qk_load_K_id),.retire_K_valid(qk_retire_K_valid),
 .retire_K_ready(qk_retire_K_ready),.retire_K_id(qk_retire_K_id),.resident_K_valid(qk_resident_K_valid),.preload_w_idle(op_preload_w_idle),
 .preload_ready(op_preload_ready),.zero_initialized(op_zero_initialized),.preload_clear(op_preload_clear),.x_write_valid(op_preload_x_valid),.x_write_bank(op_preload_x_bank),.x_write_group(op_preload_x_group),.x_write_data(op_preload_x_data),
 .w_write_valid(op_preload_w_valid),.w_write_bank(op_preload_w_bank),.w_write_address(op_preload_w_address),.w_write_data(op_preload_w_data),
 .owner_valid(qk_bank_valid),.loaded(qk_bank_loaded),.owner(qk_bank_owner),.tag(qk_bank_tag),.minimum_R(qk_bank_minimum_R),.fault_now(qk_data_fault),.flush(op_operand_reset),
 .failed(qk_load_failed),.failed_code(qk_load_failed_code),.failed_owner(qk_load_failed_owner),.failed_tag(qk_load_failed_tag),.released(qk_data_released));
endmodule
