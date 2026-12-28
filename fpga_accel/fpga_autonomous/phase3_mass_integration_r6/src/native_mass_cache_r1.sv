`timescale 1ns/1ps
module native_mass_cache_r1 #(parameter integer F=8,SOURCE_RADIX_KIND=1,CACHE_USE_BRAM=1)(
 input wire clk,input wire rst,input wire begin_valid,output wire begin_ready,input wire[15:0]begin_tag,input wire[187:0]begin_meta,
 input wire tile_begin_valid,output wire tile_begin_ready,input wire[187:0]tile_begin_meta,
 input wire[4799:0]in_data,input wire in_valid,output wire in_ready,input wire[2:0]in_phase,
 input wire[31:0]in_request_id,input wire[15:0]in_epoch,input wire[31:0]in_tile_id,input wire in_last,input wire in_error,
 input wire cancel_valid,input wire[15:0]cancel_tag,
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
 output wire context_valid,input wire context_ready,output wire[2888:0]context_data,
 output wire[187:0]context_native_meta,output wire[15:0]context_owner_tag,
 output wire[1:0]context_group,output wire[159:0]context_gamma,
 output wire[9:0]context_row_mask,output wire context_group_valid,output wire context_gamma_valid,
 output wire[249:0]context_mass_values,output wire context_mass_valid,output wire context_mass_final,
 output wire[7:0]debug_mass_failure_code,
 output wire cache_failed,output wire[3:0]cache_error_code,output wire[3:0]debug_cache_slot_states,
 output wire[2:0]debug_retired_tiles,output wire debug_binding_fault,output wire[7:0]debug_binding_fault_reason
);
 // Cache addresses are local to this <=10-row query. The full native
 // descriptor, including global query_start (7 in the frozen fixtures), is
 // carried separately. No global row number is truncated into row_base.
 wire core_tile_begin_valid,core_tile_begin_ready,core_output_valid,core_output_ready;
 wire core_scale_valid,core_scale_ready,core_cancel_valid;wire[15:0]core_cancel_tag;
 wire downstream_retire_ready;
 wire coefficient_payload_present;
 wire mass_fatal,mass_idle;wire[7:0]mass_fatal_code;
 wire[1:0]mass_known;wire[499:0]mass_snapshots;
 wire mass_debug_issue,mass_debug_return;wire[8:0]mass_debug_ticket;
 wire[24:0]mass_debug_updated;
 reg[249:0]active_mass=0;
 reg[7:0]mass_failure_code=0;
 assign debug_mass_failure_code=mass_failure_code;
 // Keep the reason through the controller's flush and public owner failure.
 // It is diagnostic only; never feed this sticky copy back into cancellation.
 always @(posedge clk)begin
  if(rst||(begin_valid&&begin_ready))mass_failure_code<=0;
  else if(mass_fatal)mass_failure_code<=mass_fatal_code;
 end

 reg[15:0]owner_tag=0;reg[187:0]owner_meta=0;
 reg[2:0]expected_tiles=0,retired_tiles=0;reg[1:0]emit_next=0;
 reg[187:0]cache_owners[0:1];reg[1:0]cache_owner_valid=0,scale_known=0;
 reg[959:0]cached_scales[0:1];reg[159:0]cached_gamma[0:1];
 reg emitting=0,active_slot=0;reg[187:0]active_meta=0;reg[159:0]active_gamma=0;
 reg[1:0]expected_context_group=0;reg binding_fault=0;reg[7:0]binding_fault_reason=0;
 wire cache_begin_ready,cache_write_ready,cache_emit_ready;wire debug_ram_write;
 wire cache_context_valid,cache_done;wire[2888:0]cache_context_data;
 wire[15:0]cache_context_tag;wire[3:0]cache_context_head;
 wire[1:0]cache_context_tile,cache_context_group,cache_slot_valid;
 wire[3:0]cache_slot_states;
 function automatic[1:0]cache_tile_index(input[15:0]key_start);
 begin case(key_start)0:cache_tile_index=0;96:cache_tile_index=1;192:cache_tile_index=2;default:cache_tile_index=3;endcase end endfunction

 // Complete logical P8 tickets cross a registered two-entry boundary.
 // Capacity depends only on the registered count, never cache readiness.
 (* ram_style="registers" *)reg[550:0]p8_queue[0:1];
 reg p8_head=0,p8_tail=0;reg[1:0]p8_count=0;reg[1:0]p8_owner_verified=0;
 reg[15:0]next_write_private_tag=16'hfff0;
 reg[1:0]origin_slot_valid=0,origin_slots=0;
 wire[15:0]queued_owner_tag,queued_private_tag;
 wire[187:0]queued_native_meta;wire[12:0]queued_source_meta;
 wire[31:0]queued_mask;wire[255:0]queued_codes;wire[20:0]queued_mass;
 wire signed[8:0]queued_exponent;
 wire[550:0]p8_incoming={output_tag,output_native_meta,output_meta,output_mask,output_codes,output_mass,output_exponent,output_private_tag};
 wire[550:0]p8_payload=p8_queue[p8_head];
 assign {queued_owner_tag,queued_native_meta,queued_source_meta,queued_mask,queued_codes,queued_mass,queued_exponent,queued_private_tag}=p8_payload;
 wire p8_push,p8_pop;
 wire[1:0]incoming_tile=cache_tile_index(output_native_meta[66:51]);
 wire incoming_owner_good=cache_owner_valid[incoming_tile[0]]&&cache_owners[incoming_tile[0]]==output_native_meta&&output_tag==owner_tag;
 wire[187:0]queued_forward_meta;wire signed[8:0]queued_expected_exponent;wire[4:0]queued_header_error;
 qk_score_header_to_exponent_r1 queue_header_contract(SOURCE_RADIX_KIND[1:0],queued_native_meta,queued_forward_meta,queued_expected_exponent,queued_header_error);

 wire[1:0]begin_tile_index=cache_tile_index(tile_begin_meta[66:51]);
 wire begin_cache_slot=begin_tile_index[0];
 wire[1:0]write_tile_index=cache_tile_index(queued_native_meta[66:51]);
 wire write_cache_slot=write_tile_index[0];
 wire[3:0]write_row=queued_source_meta[5:2];wire[1:0]write_group=queued_source_meta[1:0];
 wire write_owner_good=cache_owner_valid[write_cache_slot]&&cache_owners[write_cache_slot]==queued_native_meta&&queued_owner_tag==owner_tag;
 wire write_scale_available=scale_known[write_cache_slot];
 wire[5:0]write_scale_index=write_row*3+write_group;
 wire[31:0]write_scale=cached_scales[write_cache_slot][write_scale_index*32+:32];
 wire[1:0]scale_tile_index=cache_tile_index(scale_native_meta[66:51]);wire scale_cache_slot=scale_tile_index[0];
 wire scale_owner_good=cache_owner_valid[scale_cache_slot]&&cache_owners[scale_cache_slot]==scale_native_meta&&scale_owner_tag==owner_tag;
 wire scale_store_ready=scale_owner_good&&!scale_known[scale_cache_slot];
 wire external_cancel=active&&cancel_valid&&cancel_tag==owner_tag;
 wire discard_owner=(failed&&failure_discards_owner)||external_cancel;
 wire drop_cache=rst||discard_owner||cache_failed||binding_fault||mass_fatal;
 wire cache_begin_valid=tile_begin_valid&&core_tile_begin_ready&&!drop_cache;
 wire cache_begin_fire=cache_begin_valid&&cache_begin_ready;
 wire cache_write_valid=p8_count!=0&&p8_owner_verified[p8_head]&&!drop_cache;
 wire cache_emit_valid=!emitting&&cache_slot_valid[emit_next[0]]&&cache_owner_valid[emit_next[0]]&&scale_known[emit_next[0]]&&mass_known[emit_next[0]]&&
   cache_tile_index(cache_owners[emit_next[0]][66:51])==emit_next&&!drop_cache;
 wire cache_emit_fire=cache_emit_valid&&cache_emit_ready;
 wire cache_context_ready=context_ready&&!drop_cache;
 wire cache_context_fire=cache_context_valid&&cache_context_ready;
 wire cache_context_bad=cache_context_valid&&
  (cache_context_tag!=owner_tag||cache_context_head!=active_meta[86:83]||cache_context_tile!=cache_tile_index(active_meta[66:51])||
   cache_context_group!=expected_context_group||cache_context_data[2888:2880]!=0);
 assign core_cancel_valid=cancel_valid||(active&&(cache_failed||binding_fault||mass_fatal));
 assign core_cancel_tag=active&&(cache_failed||binding_fault||mass_fatal)?owner_tag:cancel_tag;
 assign tile_begin_ready=core_tile_begin_ready&&cache_begin_ready&&!drop_cache;
 assign core_tile_begin_valid=tile_begin_valid&&cache_begin_ready&&!drop_cache;
 assign output_valid=core_output_valid&&p8_count<2&&!drop_cache;
 assign core_output_ready=output_ready&&p8_count<2;
 assign scale_valid=core_scale_valid&&scale_store_ready&&!drop_cache;
 assign core_scale_ready=scale_ready&&scale_store_ready&&!drop_cache;
 assign downstream_retire_ready=p8_count==0&&retired_tiles==expected_tiles&&!emitting&&cache_slot_states==0&&!cache_context_valid&&mass_idle;
 assign context_valid=cache_context_valid&&!drop_cache;
 assign context_data=cache_context_data;assign context_native_meta=active_meta;
 assign context_owner_tag=cache_context_tag;assign context_group=cache_context_group;
 assign context_gamma=active_gamma;assign context_group_valid=cache_context_group<active_meta[14:13];
 assign context_gamma_valid=cache_context_group==0;
 assign context_mass_values=active_mass;
 assign context_mass_valid=cache_context_group==0;
 assign context_mass_final=cache_context_group==0&&
   ({1'b0,active_meta[66:51]}+{10'd0,active_meta[14:8]}=={1'b0,active_meta[34:19]});
 assign debug_cache_slot_states=cache_slot_states;assign debug_retired_tiles=retired_tiles;
 assign debug_binding_fault=binding_fault;assign debug_binding_fault_reason=binding_fault_reason;
 genvar cr;
 generate for(cr=0;cr<10;cr=cr+1)begin:CONTEXT_MASK
  assign context_row_mask[cr]=cr<active_meta[18:15];
 end endgenerate

 assign p8_push=core_output_valid&&core_output_ready&&!drop_cache;
 assign p8_pop=cache_write_valid&&cache_write_ready;
 always @(posedge clk)begin
  if(drop_cache)begin
   p8_head<=0;p8_tail<=0;p8_count<=0;p8_owner_verified<=0;next_write_private_tag<=16'hfff0;origin_slot_valid<=0;origin_slots<=0;
  end else begin
   if(cache_begin_fire)origin_slot_valid[begin_cache_slot]<=0;
   if(p8_push)begin p8_queue[p8_tail]<=p8_incoming;p8_owner_verified[p8_tail]<=incoming_owner_good;p8_tail<=~p8_tail;end
   if(p8_pop)begin
    p8_owner_verified[p8_head]<=0;p8_head<=~p8_head;next_write_private_tag<=next_write_private_tag+1'b1;
    if(!origin_slot_valid[write_cache_slot])begin origin_slot_valid[write_cache_slot]<=1;origin_slots[write_cache_slot]<=queued_source_meta[12];end
   end
   case({p8_push,p8_pop})2'b10:p8_count<=p8_count+1'b1;2'b01:p8_count<=p8_count-1'b1;default:begin end endcase
  end
 end
`ifndef SYNTHESIS
 // Verification is registered beside its complete ticket. The existing
 // full queued-owner comparator still poisons any later mismatch. A cache
 // slot cannot be reused while a normal validated ticket still refers to it.
 always @(posedge clk)if(!drop_cache)begin
  if(debug_ram_write&&(!write_owner_good||!p8_owner_verified[p8_head]))$fatal(1,"validated P8 owner reference changed before cache write");
  if(cache_begin_fire&&p8_count!=0&&write_cache_slot==begin_cache_slot)$fatal(1,"cache owner reused while head ticket live");
  if(cache_begin_fire&&p8_count==2&&((cache_tile_index(p8_queue[~p8_head][413:398])&2'd1)==begin_cache_slot))$fatal(1,"cache owner reused while second ticket live");
 end
 reg queue_held=0;reg[550:0]held_ticket;
 always @(posedge clk)begin
  if(drop_cache)queue_held<=0;
  else begin
   if(queue_held&&p8_payload!==held_ticket)$fatal(1,"held full P8 ticket changed");
   queue_held<=p8_count!=0&&!p8_pop;
   if(p8_count!=0&&!p8_pop)held_ticket<=p8_payload;
  end
 end
`endif

 probability_cache_payload_guard_r1 #(.USE_BRAM(CACHE_USE_BRAM))cache(
  .payload_ram_write(debug_ram_write),
  .clk(clk),.rst(drop_cache),.begin_valid(cache_begin_valid),.begin_ready(cache_begin_ready),.begin_slot(begin_cache_slot),
  .begin_tag(owner_tag),.begin_head(tile_begin_meta[86:83]),.begin_tile(begin_tile_index),.begin_rows(tile_begin_meta[18:15]),
  .begin_groups(tile_begin_meta[14:13]),.begin_row_base(9'd0),
  .write_valid(cache_write_valid),.write_ready(cache_write_ready),.write_slot(write_cache_slot),
  .write_tag(queued_owner_tag),.write_head(queued_native_meta[86:83]),.write_tile(write_tile_index),.write_row(write_row),.write_group(write_group),
  .write_codes(queued_codes),.owned_scale_table(cached_scales[emit_next[0]]),
  .emit_valid(cache_emit_valid),.emit_ready(cache_emit_ready),.emit_slot(emit_next[0]),
  .emit_tag(owner_tag),.emit_head(cache_owners[emit_next[0]][86:83]),.emit_tile(emit_next),
  .abort_valid(1'b0),.abort_slot(1'b0),.abort_tag(16'd0),.abort_head(4'd0),.abort_tile(2'd0),
  .context_valid(cache_context_valid),.context_ready(cache_context_ready),.context_data(cache_context_data),
  .context_tag(cache_context_tag),.context_head(cache_context_head),.context_tile(cache_context_tile),.context_group(cache_context_group),
  .done(cache_done),.failed(cache_failed),.error_code(cache_error_code),.slot_valid(cache_slot_valid),.slot_states(cache_slot_states));
 always @(posedge clk)begin
  if(rst||discard_owner)begin
   owner_tag<=0;owner_meta<=0;expected_tiles<=0;retired_tiles<=0;emit_next<=0;cache_owner_valid<=0;scale_known<=0;
   emitting<=0;active_meta<=0;active_gamma<=0;active_mass<=0;expected_context_group<=0;binding_fault<=0;binding_fault_reason<=0;
  end else begin
   if(begin_valid&&begin_ready)begin
    owner_tag<=begin_tag;owner_meta<=begin_meta;retired_tiles<=0;emit_next<=0;cache_owner_valid<=0;scale_known<=0;
    expected_tiles<=begin_meta[34:19]<=96?1:begin_meta[34:19]<=192?2:begin_meta[34:19]<=288?3:4;
   end
   if(cache_begin_fire)begin
    cache_owners[begin_cache_slot]<=tile_begin_meta;cache_owner_valid[begin_cache_slot]<=1;scale_known[begin_cache_slot]<=0;
   end
   if(scale_valid&&scale_ready)begin
    cached_scales[scale_cache_slot]<=scale_values;cached_gamma[scale_cache_slot]<=scale_gamma;scale_known[scale_cache_slot]<=1;
   end
   if(cache_emit_fire)begin
    emitting<=1;active_slot<=emit_next[0];active_meta<=cache_owners[emit_next[0]];active_gamma<=cached_gamma[emit_next[0]];active_mass<=mass_snapshots[emit_next[0]*250+:250];expected_context_group<=0;
   end
   if(cache_context_fire)expected_context_group<=expected_context_group+1'b1;
   if(cache_done)begin emitting<=0;emit_next<=emit_next+1'b1;retired_tiles<=retired_tiles+1'b1;end
   if(core_output_valid&&!incoming_owner_good)begin binding_fault<=1;binding_fault_reason<=8'h81;end
   if(p8_count!=0&&!write_owner_good)begin binding_fault<=1;binding_fault_reason<=8'h84;end
   if(p8_count!=0&&(queued_private_tag!=next_write_private_tag||queued_mask!=32'hffffffff||
     queued_source_meta[11:8]!=queued_native_meta[86:83]||queued_source_meta[7:6]!=write_tile_index||
     write_row>=queued_native_meta[18:15]||write_group>=queued_native_meta[14:13]))begin binding_fault<=1;binding_fault_reason<=8'h85;end
   if(p8_count!=0&&(queued_mass<21'd65535||queued_mass>21'd2097120))begin binding_fault<=1;binding_fault_reason<=8'h86;end
   if(p8_count!=0&&((|queued_header_error)||queued_exponent!=queued_expected_exponent))begin binding_fault<=1;binding_fault_reason<=8'h87;end
   if(p8_count!=0&&origin_slot_valid[write_cache_slot]&&origin_slots[write_cache_slot]!=queued_source_meta[12])begin binding_fault<=1;binding_fault_reason<=8'h88;end
   if(core_scale_valid&&(!scale_owner_good||scale_known[scale_cache_slot]))begin binding_fault<=1;binding_fault_reason<=8'h82;end
   if(cache_context_bad)begin binding_fault<=1;binding_fault_reason<=8'h83;end
  end
 end
`ifndef SYNTHESIS
 reg cache_held=0;reg[3518:0]held_context;
 wire[3518:0]all_context={context_data,context_native_meta,context_owner_tag,context_group,context_gamma,context_row_mask,context_group_valid,context_gamma_valid,context_mass_values,context_mass_valid,context_mass_final};
 always @(posedge clk)begin
  if(drop_cache)cache_held<=0;
  else begin
   if(cache_held&&all_context!==held_context)$fatal(1,"held full-owner cache context changed");
   cache_held<=context_valid&&!context_ready;
   if(context_valid&&!context_ready)held_context<=all_context;
  end
 end
`endif

 // The local mass operand is accepted exactly once at LA/p8_pop.
 // Probability payload PW may prewrite or repeat, and must never drive this.
 native_u25_mass_state_r2 mass_unit(
  .clk(clk),.rst(drop_cache),
  .query_begin(begin_valid&&begin_ready),.query_tag(begin_tag),.query_meta(begin_meta),
  .allocate(cache_begin_fire),.allocate_slot(begin_cache_slot),.allocate_tag(owner_tag),.allocate_meta(tile_begin_meta),
  .release_valid(cache_done),.release_slot(active_slot),
  .coefficient_payload_present(coefficient_payload_present),
  .coefficient_fire(coefficient_valid&&coefficient_ready&&!drop_cache),
  .coefficient_tag(coefficient_tag),.coefficient_meta(coefficient_native_meta),
  .coefficient_group(coefficient_group),.coefficient_values(coefficient_values),.coefficient_mask(coefficient_mask),
  .local_fire(p8_pop),.local_tag(queued_owner_tag),.local_meta(queued_native_meta),
  .local_row(write_row),.local_group(write_group),.local_mass(queued_mass),
  .snapshot_known(mass_known),.snapshot_values(mass_snapshots),.idle(mass_idle),
  .fatal_error(mass_fatal),.fatal_code(mass_fatal_code),
  .debug_issue(mass_debug_issue),.debug_return(mass_debug_return),
  .debug_ticket(mass_debug_ticket),.debug_updated_mass(mass_debug_updated));
`ifndef SYNTHESIS
 always @(posedge clk)if(!drop_cache)begin
  if(cache_emit_fire&&!mass_known[emit_next[0]])$fatal(1,"cache emitted before actual U25 snapshot");
  if(done&&!mass_idle)$fatal(1,"local done before actual mass returns drained");
 end
`endif

 native_read_capacity_scale_r1 #(.F(F),.SOURCE_RADIX_KIND(SOURCE_RADIX_KIND))base(
  .downstream_retire_ready(downstream_retire_ready),
  .clk(clk),
  .rst(rst),
  .begin_valid(begin_valid),
  .begin_ready(begin_ready),
  .begin_tag(begin_tag),
  .begin_meta(begin_meta),
  .tile_begin_valid(core_tile_begin_valid),
  .tile_begin_ready(core_tile_begin_ready),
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
  .cancel_valid(core_cancel_valid),
  .cancel_tag(core_cancel_tag),
  .output_valid(core_output_valid),
  .output_ready(core_output_ready),
  .output_tag(output_tag),
  .output_native_meta(output_native_meta),
  .output_meta(output_meta),
  .output_mask(output_mask),
  .output_codes(output_codes),
  .output_mass(output_mass),
  .output_exponent(output_exponent),
  .output_private_tag(output_private_tag),
  .coefficient_payload_present(coefficient_payload_present),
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
  .active(active),
  .done(done),
  .done_tag(done_tag),
  .failed(failed),
  .failed_tag(failed_tag),
  .failed_code(failed_code),
  .failure_discards_owner(failure_discards_owner),
  .source_failed(source_failed),
  .scale_valid(core_scale_valid),
  .scale_ready(core_scale_ready),
  .scale_owner_tag(scale_owner_tag),
  .scale_native_meta(scale_native_meta),
  .scale_gamma(scale_gamma),
  .scale_values(scale_values),
  .scale_weights(scale_weights),
  .scale_row_mask(scale_row_mask),
  .scale_group_mask(scale_group_mask)
 );
endmodule
