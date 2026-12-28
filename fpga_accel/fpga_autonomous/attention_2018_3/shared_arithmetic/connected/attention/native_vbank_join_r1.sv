`timescale 1ns/1ps
module native_vbank_join_r1 #(parameter integer F=8,SOURCE_RADIX_KIND=1,CACHE_USE_BRAM=1)(
 input wire clk,input wire rst,input wire begin_valid,output wire begin_ready,input wire[15:0]begin_tag,input wire[187:0]begin_meta,
 input wire tile_begin_valid,output wire tile_begin_ready,input wire[187:0]tile_begin_meta,
 input wire[4799:0]in_data,input wire in_valid,output wire in_ready,input wire[2:0]in_phase,
 input wire[31:0]in_request_id,input wire[15:0]in_epoch,input wire[31:0]in_tile_id,input wire in_last,input wire in_error,
 input wire cancel_valid,input wire[15:0]cancel_tag,
 input wire qualified_parent_abort,
 output wire output_valid,input wire output_ready,output wire[15:0]output_tag,output wire[187:0]output_native_meta,
 output wire[12:0]output_meta,output wire[31:0]output_mask,output wire[255:0]output_codes,output wire[20:0]output_mass,
 output wire signed[8:0]output_exponent,output wire[15:0]output_private_tag,
 output wire coefficient_valid,input wire coefficient_ready,output wire[15:0]coefficient_tag,output wire[187:0]coefficient_native_meta,
 output wire[2:0]coefficient_group,output wire[511:0]coefficient_values,output wire[31:0]coefficient_mask,output wire[15:0]coefficient_private_tag,
 output wire prefix_commit_valid,output wire[187:0]prefix_commit_meta,output wire[399:0]prefix_commit_maxima,output wire[9:0]prefix_commit_mask,
 output wire active,output wire done,output wire[15:0]done_tag,
 output wire failed,output wire[15:0]failed_tag,output wire[7:0]failed_code,output wire failure_discards_owner,
 output wire source_failed,
 output wire scale_valid,input wire scale_ready,output wire[15:0]scale_owner_tag,
 output wire[187:0]scale_native_meta,output wire[159:0]scale_gamma,
 output wire[959:0]scale_values,output wire[479:0]scale_weights,
 output wire[9:0]scale_row_mask,output wire[29:0]scale_group_mask,
 output wire context_valid,output wire context_payload_valid,input wire context_ready,output wire[2888:0]context_data,
 output wire[187:0]context_native_meta,output wire[15:0]context_owner_tag,
 output wire[1:0]context_group,output wire[159:0]context_gamma,
 output wire[9:0]context_row_mask,output wire context_group_valid,output wire context_gamma_valid,
 output wire[249:0]context_mass_values,output wire context_mass_valid,output wire context_mass_final,
 output wire[7:0]debug_mass_failure_code,
 output wire cache_failed,output wire[3:0]cache_error_code,output wire[3:0]debug_cache_slot_states,
 output wire[2:0]debug_retired_tiles,output wire debug_binding_fault,output wire[7:0]debug_binding_fault_reason,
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
input wire v_backing_ready,input wire v_backing_idle,
output wire v_backing_valid,output wire[6:0]v_backing_column,output wire[4:0]v_backing_address,
output wire[271:0]v_backing_payload,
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
input wire join_ready,
output wire join_valid,
output wire join_first_column,
output wire join_last_column,
output wire signed[7:0]join_radix,
output wire join_zero_head,
output wire[187:0]failed_query_owner
);

 wire v_lease_allocated;
 wire native_begin_ready,native_active,native_done,native_failed,native_discards,native_context_valid,native_context_ready;
 wire[15:0]native_done_tag,native_failed_tag;wire[7:0]native_failed_code;
 wire native_binding_fault;wire[7:0]native_binding_code;
 wire native_cancel_valid;wire[15:0]native_cancel_tag;
 wire v_release_ready_internal,v_release_valid_internal;
 wire v_cancel_valid_internal,v_cancel_is_query_internal;wire[15:0]v_cancel_tag_internal,v_cancel_generation_internal;wire[187:0]v_cancel_owner_internal;
 wire v_read_valid;
wire v_read_ready;
wire [15:0]v_read_query_tag;
wire [187:0]v_read_query_owner;
wire [15:0]v_read_V_generation;
wire [9:0]v_read_index;
wire v_output_ready;
 reg lease_claimed=0,native_done_seen=0,joining=0,context_acked=0,last_column_acked=0;
 reg[6:0]issued_columns=0,consumed_columns=0;reg[4:0]context_sequence=0;
 reg bridge_fault=0;reg[7:0]bridge_fault_code=0;
 wire native_fatal=native_failed&&native_discards;
 wire V_query_fatal=v_failed&&v_failed_query_valid;
 wire public_cancel_match=cancel_valid&&v_lease_allocated&&lease_claimed&&cancel_tag==v_output_query_tag;
 wire abort_gate=rst||public_cancel_match||native_fatal||V_query_fatal||bridge_fault||qualified_parent_abort;
 wire begin_binding_good=begin_tag==v_output_query_tag&&begin_meta==v_output_query_owner;
 assign begin_ready=!rst&&native_begin_ready&&v_lease_valid&&!lease_claimed&&!abort_gate;
 wire public_begin_fire=begin_valid&&begin_ready;
 wire qualified_native_begin=public_begin_fire&&begin_binding_good;
 assign active=native_active;assign done=native_done&&!abort_gate;assign done_tag=native_done_tag;
 reg failed_q=0,discard_q=0,fatal_reported=0;
 reg[15:0]failed_tag_q=0;reg[7:0]failed_code_q=0;reg[187:0]failed_owner_q=0;
 wire fatal_candidate=native_fatal||bridge_fault||V_query_fatal;
 assign failed=failed_q;assign failed_tag=failed_tag_q;assign failed_code=failed_code_q;
 assign failure_discards_owner=discard_q;assign failed_query_owner=failed_owner_q;
 always @(posedge clk)begin
  failed_q<=0;discard_q<=0;
  if(rst)fatal_reported<=0;
  else begin
   if(public_begin_fire)fatal_reported<=0;
   if(fatal_candidate&&!fatal_reported)begin
    fatal_reported<=1;failed_q<=1;discard_q<=1;
    failed_tag_q<=native_fatal?native_failed_tag:v_output_query_tag;
    failed_code_q<=native_fatal?native_failed_code:bridge_fault?bridge_fault_code:v_failed_code;
    failed_owner_q<=V_query_fatal?v_failed_query_owner:v_output_query_owner;
   end else if(native_failed&&!native_discards&&!fatal_reported&&!bridge_fault&&!V_query_fatal)begin
    failed_q<=1;failed_tag_q<=native_failed_tag;failed_code_q<=native_failed_code;failed_owner_q<=v_output_query_owner;
   end
  end
 end
 assign debug_binding_fault=native_binding_fault||bridge_fault;
 assign debug_binding_fault_reason=bridge_fault?bridge_fault_code:native_binding_code;
 assign native_cancel_valid=cancel_valid||bridge_fault||V_query_fatal||qualified_parent_abort;
 assign native_cancel_tag=(bridge_fault||V_query_fatal||qualified_parent_abort)?v_output_query_tag:cancel_tag;
 wire core_V_cancel=v_lease_allocated&&(public_cancel_match||native_fatal||bridge_fault);
 assign v_cancel_valid_internal=v_cancel_valid;
 assign v_cancel_is_query_internal=v_cancel_is_query;
 assign v_cancel_tag_internal=v_cancel_tag;
 assign v_cancel_owner_internal=v_cancel_owner;
 assign v_cancel_generation_internal=v_cancel_generation;
 assign v_release_valid_internal=v_release_valid&&native_done_seen&&!native_active&&!joining;
 assign v_release_ready=v_release_ready_internal&&native_done_seen&&!native_active&&!joining;
 wire[2:0]expected_tiles=v_bank_key_count<=96?3'd1:v_bank_key_count<=192?3'd2:v_bank_key_count<=288?3'd3:3'd4;
 wire[15:0]expected_key_start=context_sequence[3:2]==0?16'd0:context_sequence[3:2]==1?16'd96:context_sequence[3:2]==2?16'd192:16'd288;
 wire[15:0]remaining_keys=v_bank_key_count-expected_key_start;
 wire[6:0]expected_keys=remaining_keys>96?7'd96:remaining_keys[6:0];
 wire[10:0]absolute_group=context_native_meta[66:56]+{9'd0,context_group};
 wire expected_group_valid=context_group<expected_keys[6:5];
`ifndef SYNTHESIS
 reg[187:0]sim_context_meta_seen;always @* sim_context_meta_seen=context_native_meta;
 wire context_binding_good=
  context_owner_tag==v_output_query_tag&&sim_context_meta_seen[187:179]==v_output_query_owner[187:179]&&
  sim_context_meta_seen[178:131]==v_output_query_owner[178:131]&&
  sim_context_meta_seen[98:67]==v_output_query_owner[98:67]&&
  sim_context_meta_seen[50:15]==v_output_query_owner[50:15]&&
  sim_context_meta_seen[66:51]==expected_key_start&&sim_context_meta_seen[14:8]==expected_keys&&
  context_group==context_sequence[1:0]&&context_group_valid==expected_group_valid&&
  context_sequence<{expected_tiles,2'b00}&&context_data[2888:2880]==0;
`else
 wire context_binding_good=
  context_owner_tag==v_output_query_tag&&context_native_meta[187:179]==v_output_query_owner[187:179]&&
  context_native_meta[178:131]==v_output_query_owner[178:131]&&
  context_native_meta[98:67]==v_output_query_owner[98:67]&&
  context_native_meta[50:15]==v_output_query_owner[50:15]&&
  context_native_meta[66:51]==expected_key_start&&context_native_meta[14:8]==expected_keys&&
  context_group==context_sequence[1:0]&&context_group_valid==expected_group_valid&&
  context_sequence<{expected_tiles,2'b00}&&context_data[2888:2880]==0;
`endif
 wire current_is_padding=!context_group_valid;
`ifndef SYNTHESIS
 reg[9:0]sim_V_index_seen;always @* sim_V_index_seen=v_output_index;
 wire V_output_binding_good=v_output_query_tag==context_owner_tag&&
  v_output_V_tag==v_bank_tag&&v_output_V_owner==v_bank_owner&&v_output_V_generation==v_bank_generation&&
  absolute_group<({1'b0,v_bank_block_count}>>6)&&
  sim_V_index_seen=={absolute_group[3:0],6'd63};
`else
 wire V_output_binding_good=v_output_query_tag==context_owner_tag&&
  v_output_V_tag==v_bank_tag&&v_output_V_owner==v_bank_owner&&v_output_V_generation==v_bank_generation&&
  absolute_group<({1'b0,v_bank_block_count}>>6)&&
  v_output_index=={absolute_group[3:0],6'd63};
`endif
 assign v_read_valid=joining&&issued_columns==0&&native_context_valid&&context_binding_good&&!abort_gate&&v_lease_valid;
 assign v_read_query_tag=v_output_query_tag;assign v_read_query_owner=v_output_query_owner;
 assign v_read_V_generation=v_bank_generation;
 assign v_read_index={absolute_group[3:0],6'd0};
 wire read_request_fire=v_read_valid&&v_read_ready;
 assign join_valid=joining&&native_context_valid&&context_binding_good&&v_output_valid&&V_output_binding_good&&
  !last_column_acked&&!abort_gate&&v_lease_valid;
 assign join_first_column=1'b1;assign join_last_column=1'b1;
 assign join_radix=v_bank_radix;assign join_zero_head=v_bank_zero_head;
 assign v_output_ready=join_valid&&join_ready;
 wire joined_fire=join_valid&&join_ready;
 wire joined_last_fire=joined_fire&&join_last_column;
 // Original one-context completion and new 64-column stream acknowledge
 // independently. Neither valid depends on the other consumer's ready.
 wire last_column_present=joining&&v_output_valid&&V_output_binding_good;
 // Private early availability, no payload copy; public valid remains the final-column completion port.
 assign context_payload_valid=native_context_valid&&context_binding_good&&v_lease_valid&&!abort_gate&&!context_acked;
 assign context_valid=native_context_valid&&context_binding_good&&v_lease_valid&&!abort_gate&&!context_acked&&
  (current_is_padding||last_column_acked||last_column_present);
 wire public_context_fire=context_valid&&context_ready;
 assign native_context_ready=native_context_valid&&context_binding_good&&v_lease_valid&&!abort_gate&&
  (context_acked||public_context_fire)&&(current_is_padding||last_column_acked||joined_last_fire);
 wire native_context_pop=native_context_valid&&native_context_ready;
 always @(posedge clk)begin
  if(rst)begin
   lease_claimed<=0;native_done_seen<=0;joining<=0;context_acked<=0;last_column_acked<=0;
   issued_columns<=0;consumed_columns<=0;context_sequence<=0;bridge_fault<=0;bridge_fault_code<=0;
  end else begin
   if(!v_lease_valid&&!native_active)begin lease_claimed<=0;bridge_fault<=0;native_done_seen<=0;end
   if(public_begin_fire)begin
    lease_claimed<=1;native_done_seen<=0;context_sequence<=0;joining<=0;
    context_acked<=0;last_column_acked<=0;issued_columns<=0;consumed_columns<=0;
    if(!begin_binding_good)begin bridge_fault<=1;bridge_fault_code<=8'hd0;end
   end
   if(native_done)native_done_seen<=1;
   if(native_context_valid&&!context_binding_good&&lease_claimed&&!abort_gate)begin bridge_fault<=1;bridge_fault_code<=8'hd1;end
   if(joining&&v_output_valid&&!V_output_binding_good&&!abort_gate)begin bridge_fault<=1;bridge_fault_code<=8'hd2;end
   if(abort_gate||!v_lease_valid)begin joining<=0;context_acked<=0;last_column_acked<=0;issued_columns<=0;consumed_columns<=0;end
   else if(native_context_pop)begin
    context_sequence<=context_sequence+1'b1;joining<=0;context_acked<=0;last_column_acked<=0;issued_columns<=0;consumed_columns<=0;
   end else begin
    if(native_context_valid&&context_binding_good&&!current_is_padding&&!joining)begin joining<=1;issued_columns<=0;consumed_columns<=0;end
    if(read_request_fire)issued_columns<=issued_columns+1'b1;
    if(joined_fire)consumed_columns<=consumed_columns+1'b1;
    if(public_context_fire)context_acked<=1;
    if(joined_last_fire)last_column_acked<=1;
   end
  end
 end
 native_mass_cache_r1 #(.F(F),.SOURCE_RADIX_KIND(SOURCE_RADIX_KIND),.CACHE_USE_BRAM(CACHE_USE_BRAM)) native(
.clk(clk),
.rst(rst),
.begin_valid(qualified_native_begin),
.begin_ready(native_begin_ready),
.begin_tag(begin_tag),
.begin_meta(begin_meta),
.tile_begin_valid(tile_begin_valid),
.tile_begin_ready(tile_begin_ready),
.tile_begin_meta(tile_begin_meta),
.in_data(in_data),
.in_valid(in_valid),
.in_ready(in_ready),
.in_phase(in_phase),
.in_request_id(in_request_id),
.in_epoch(in_epoch),
.in_tile_id(in_tile_id),
.in_last(in_last),
.in_error(in_error),
.cancel_valid(native_cancel_valid),
.cancel_tag(native_cancel_tag),
.output_valid(output_valid),
.output_ready(output_ready),
.output_tag(output_tag),
.output_native_meta(output_native_meta),
.output_meta(output_meta),
.output_mask(output_mask),
.output_codes(output_codes),
.output_mass(output_mass),
.output_exponent(output_exponent),
.output_private_tag(output_private_tag),
.coefficient_valid(coefficient_valid),
.coefficient_ready(coefficient_ready),
.coefficient_tag(coefficient_tag),
.coefficient_native_meta(coefficient_native_meta),
.coefficient_group(coefficient_group),
.coefficient_values(coefficient_values),
.coefficient_mask(coefficient_mask),
.coefficient_private_tag(coefficient_private_tag),
.prefix_commit_valid(prefix_commit_valid),
.prefix_commit_meta(prefix_commit_meta),
.prefix_commit_maxima(prefix_commit_maxima),
.prefix_commit_mask(prefix_commit_mask),
.active(native_active),
.done(native_done),
.done_tag(native_done_tag),
.failed(native_failed),
.failed_tag(native_failed_tag),
.failed_code(native_failed_code),
.failure_discards_owner(native_discards),
.source_failed(source_failed),
.scale_valid(scale_valid),
.scale_ready(scale_ready),
.scale_owner_tag(scale_owner_tag),
.scale_native_meta(scale_native_meta),
.scale_gamma(scale_gamma),
.scale_values(scale_values),
.scale_weights(scale_weights),
.scale_row_mask(scale_row_mask),
.scale_group_mask(scale_group_mask),
.context_valid(native_context_valid),
.context_ready(native_context_ready),
.context_data(context_data),
.context_native_meta(context_native_meta),
.context_owner_tag(context_owner_tag),
.context_group(context_group),
.context_gamma(context_gamma),
.context_row_mask(context_row_mask),
.context_group_valid(context_group_valid),
.context_gamma_valid(context_gamma_valid),
.context_mass_values(context_mass_values),
.context_mass_valid(context_mass_valid),
.context_mass_final(context_mass_final),
.debug_mass_failure_code(debug_mass_failure_code),
.cache_failed(cache_failed),
.cache_error_code(cache_error_code),
.debug_cache_slot_states(debug_cache_slot_states),
.debug_retired_tiles(debug_retired_tiles),
.debug_binding_fault(native_binding_fault),
.debug_binding_fault_reason(native_binding_code));
 vbank_resident_group_provider_r1 vbank(
.clk(clk),
.rst(rst),
.load_begin_valid(v_load_begin_valid),
.load_begin_ready(v_load_begin_ready),
.load_begin_tag(v_load_begin_tag),
.load_begin_owner(v_load_begin_owner),
.load_begin_generation(v_load_begin_generation),
.load_key_count(v_load_key_count),
.load_valid(v_load_valid),
.load_ready(v_load_ready),
.load_tag(v_load_tag),
.load_owner(v_load_owner),
.load_generation(v_load_generation),
.load_index(v_load_index),
.load_data(v_load_data),
.load_last(v_load_last),
.backing_write_ready(v_backing_ready),.backing_write_empty(v_backing_idle),
.backing_write_valid(v_backing_valid),.backing_write_column(v_backing_column),
.backing_write_address(v_backing_address),.backing_write_payload(v_backing_payload),
.bank_valid(v_bank_valid),
.bank_loaded(v_bank_loaded),
.bank_tag(v_bank_tag),
.bank_owner(v_bank_owner),
.bank_generation(v_bank_generation),
.bank_key_count(v_bank_key_count),
.bank_block_count(v_bank_block_count),
.bank_radix(v_bank_radix),
.bank_zero_head(v_bank_zero_head),
.acquire_valid(v_acquire_valid),
.acquire_ready(v_acquire_ready),
.acquire_V_tag(v_acquire_V_tag),
.acquire_V_owner(v_acquire_V_owner),
.acquire_V_generation(v_acquire_V_generation),
.acquire_query_tag(v_acquire_query_tag),
.acquire_query_owner(v_acquire_query_owner),
.lease_valid(v_lease_valid),
.lease_allocated(v_lease_allocated),
.read_valid(v_read_valid),
.read_ready(v_read_ready),
.read_query_tag(v_read_query_tag),
.read_query_owner(v_read_query_owner),
.read_V_generation(v_read_V_generation),.read_V_owner(v_bank_owner),.read_V_tag(v_bank_tag),
.read_index(v_read_index),
.output_valid(v_output_valid),
.output_ready(v_output_ready),
.output_group(),
.output_query_tag(v_output_query_tag),
.output_query_owner(v_output_query_owner),
.output_V_tag(v_output_V_tag),
.output_V_owner(v_output_V_owner),
.output_V_generation(v_output_V_generation),
.output_index(v_output_index),
.output_last(v_output_last),
.release_valid(v_release_valid_internal),
.release_ready(v_release_ready_internal),
.release_query_tag(v_release_query_tag),
.release_query_owner(v_release_query_owner),
.release_V_tag(v_release_V_tag),
.release_V_owner(v_release_V_owner),
.release_V_generation(v_release_V_generation),
.lease_released(v_lease_released),
.retire_valid(v_retire_valid),
.retire_ready(v_retire_ready),
.retire_tag(v_retire_tag),
.retire_owner(v_retire_owner),
.retire_generation(v_retire_generation),
.bank_retired(v_bank_retired),
.cancel_valid(v_cancel_valid_internal),
 .qualified_query_abort(core_V_cancel||(qualified_parent_abort&&v_lease_allocated)),
.cancel_is_query(v_cancel_is_query_internal),
.cancel_tag(v_cancel_tag_internal),
.cancel_owner(v_cancel_owner_internal),
.cancel_generation(v_cancel_generation_internal),
.ignored_cancel(v_ignored_cancel),
.failed(v_failed),
.failed_code(v_failed_code),
.failed_V_tag(v_failed_V_tag),
.failed_V_owner(v_failed_V_owner),
.failed_V_generation(v_failed_V_generation),
.failed_query_valid(v_failed_query_valid),
.failed_query_tag(v_failed_query_tag),
.failed_query_owner(v_failed_query_owner));
`ifndef SYNTHESIS
 wire[3518:0]native_bundle={context_data,context_native_meta,context_owner_tag,context_group,context_gamma,context_row_mask,
 context_group_valid,context_gamma_valid,context_mass_values,context_mass_valid,context_mass_final};
 reg prior_joining=0;reg[3518:0]fixed_native_bundle;
 wire[3963:0]joined_bundle={native_bundle,v_output_query_tag,v_output_query_owner,v_output_V_tag,v_output_V_owner,v_output_V_generation,v_output_index,join_first_column,join_last_column,join_radix,join_zero_head};
 reg joined_held=0;reg[3963:0]fixed_joined_bundle;
 always @(posedge clk)begin
  if(rst||abort_gate||!v_lease_valid||(native_context_valid&&!context_binding_good)||(joining&&v_output_valid&&!V_output_binding_good))begin prior_joining<=0;joined_held<=0;end
  else begin
   if(prior_joining&&native_bundle!==fixed_native_bundle)$fatal(1,"native P8 context changed before both joined consumers acknowledged");
   prior_joining<=joining&&!native_context_pop;
   if(joining)fixed_native_bundle<=native_bundle;
   if(joined_held&&(!join_valid||joined_bundle!==fixed_joined_bundle))$fatal(1,"held complete P8+V+both-owner stream changed");
   joined_held<=join_valid&&!join_ready;if(join_valid&&!join_ready)fixed_joined_bundle<=joined_bundle;
   if(native_done&&(joining||v_output_valid||({1'b0,v_output_index}+11'd1)!={1'b0,v_bank_block_count}))$fatal(1,"native fragment done before all real V blocks consumed");
   if(native_context_pop&&!current_is_padding&&!(last_column_acked||joined_last_fire))$fatal(1,"native cache freed before V columns retired");
  end
 end
`endif
endmodule
