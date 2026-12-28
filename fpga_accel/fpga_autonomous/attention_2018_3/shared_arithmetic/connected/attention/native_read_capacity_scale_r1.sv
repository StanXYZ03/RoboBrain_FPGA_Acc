`timescale 1ns/1ps
// Private actual native-W40/one-EXP/P8/coefficients/FP32-scale composition.
module native_read_capacity_scale_r1 #(parameter integer F=8,SOURCE_RADIX_KIND=1)(
 input wire clk,input wire rst,input wire begin_valid,output wire begin_ready,input wire[15:0]begin_tag,input wire[187:0]begin_meta,
 input wire tile_begin_valid,output wire tile_begin_ready,input wire[187:0]tile_begin_meta,
 input wire[4799:0]in_data,input wire in_valid,output wire in_ready,input wire[2:0]in_phase,
 input wire[31:0]in_request_id,input wire[15:0]in_epoch,input wire[31:0]in_tile_id,input wire in_last,input wire in_error,
 input wire cancel_valid,input wire[15:0]cancel_tag,
 output wire output_valid,input wire output_ready,output wire[15:0]output_tag,output wire[187:0]output_native_meta,
 output wire[12:0]output_meta,output wire[31:0]output_mask,output wire[255:0]output_codes,output wire[20:0]output_mass,
 output wire signed[8:0]output_exponent,output wire[15:0]output_private_tag,
 output wire coefficient_payload_present,output wire coefficient_valid,input wire coefficient_ready,output wire[15:0]coefficient_tag,output wire[187:0]coefficient_native_meta,
 output wire[2:0]coefficient_group,output wire[511:0]coefficient_values,output wire[31:0]coefficient_mask,output wire[15:0]coefficient_private_tag,
 output wire prefix_commit_valid,output wire[187:0]prefix_commit_meta,output wire[399:0]prefix_commit_maxima,output wire[9:0]prefix_commit_mask,
 output wire active,output wire done,output wire[15:0]done_tag,
 output wire failed,output wire[15:0]failed_tag,output wire[7:0]failed_code,output wire failure_discards_owner,
 output wire source_failed,
 output wire scale_valid,input wire scale_ready,output wire[15:0]scale_owner_tag,
 output wire[187:0]scale_native_meta,output wire[159:0]scale_gamma,
 output wire[959:0]scale_values,output wire[479:0]scale_weights,
 output wire[9:0]scale_row_mask,output wire[29:0]scale_group_mask,
 input wire downstream_retire_ready
);

 reg[15:0]owner_tag=0;reg[187:0]owner_meta=0;reg[3:0]scales_retired=0,expected_scales=0;
 wire base_begin_valid,base_begin_ready,base_cancel_valid;
 wire[15:0]base_cancel_tag;wire base_output_valid,base_output_ready;
 wire base_coefficient_valid,base_coefficient_ready;wire[7:0]base_failed_code;
 wire folder_owned_transport_ready,folder_input_ready,folder_valid,folder_busy,folder_fatal;wire[7:0]folder_code;
 wire[187:0]folder_owner_meta,folder_received_meta;
 wire external_cancel=active&&cancel_valid&&cancel_tag==owner_tag;
 wire discard_now=(failed&&failure_discards_owner)||external_cancel;
 function automatic[123:0]query_owner(input[187:0]h);
 begin query_owner={h[178:131],h[98:67],h[50:15],h[7:0]};end endfunction
 function automatic[1:0]tile_index(input[15:0]key_start);
 begin case(key_start)0:tile_index=0;96:tile_index=1;192:tile_index=2;default:tile_index=3;endcase end endfunction
 wire[1:0]scale_index=tile_index(scale_native_meta[66:51]);
 wire bad_scale_identity=folder_valid&&(query_owner(scale_native_meta)!=query_owner(owner_meta)||
   scale_owner_tag!=owner_tag||scales_retired[scale_index]||!expected_scales[scale_index]);
 reg scale_fault_pending=0;reg[7:0]scale_fault_code=0;
 wire scale_bad_now=folder_fatal||bad_scale_identity;
 wire scale_fault=scale_fault_pending;
 wire all_scales_retired=scales_retired==expected_scales;
 wire last_P8=({1'b0,output_native_meta[66:51]}+{10'd0,output_native_meta[14:8]}=={1'b0,output_native_meta[34:19]})&&
   output_meta[5:2]+1==output_native_meta[18:15]&&output_meta[1:0]+1==output_native_meta[14:13];
 assign begin_ready=base_begin_ready&&!folder_busy&&!folder_fatal;
 assign base_begin_valid=begin_valid&&!folder_busy&&!folder_fatal;
 assign base_cancel_valid=cancel_valid||(active&&scale_fault);assign base_cancel_tag=scale_fault?owner_tag:cancel_tag;
 assign failed_code=scale_fault_pending?scale_fault_code:base_failed_code;
 assign output_valid=base_output_valid&&!scale_fault;
 assign base_output_ready=output_ready;
 assign coefficient_valid=base_coefficient_valid&&folder_owned_transport_ready&&!discard_now&&!scale_fault;
 assign base_coefficient_ready=coefficient_ready&&folder_owned_transport_ready;
 assign scale_valid=folder_valid&&!discard_now&&!scale_bad_now&&!scale_fault;
 coefficient_scale_repeat_r1 folder(
  .owned_transport_ready(folder_owned_transport_ready),
  .clk(clk),.rst(rst||discard_now||scale_fault),.input_valid(base_coefficient_valid&&coefficient_ready&&!discard_now&&!scale_fault),.input_ready(folder_input_ready),
  .input_owner_tag(coefficient_tag),.input_meta(coefficient_native_meta),.input_group(coefficient_group),
  .input_values(coefficient_values),.input_mask(coefficient_mask),.input_private_tag(coefficient_private_tag),
  .output_valid(folder_valid),.output_ready(scale_ready&&!discard_now&&!scale_bad_now&&!scale_fault),.output_owner_tag(scale_owner_tag),.output_meta(scale_native_meta),
  .output_gamma(scale_gamma),.output_scales(scale_values),.output_weights(scale_weights),.output_row_mask(scale_row_mask),.output_group_mask(scale_group_mask),
  .busy(folder_busy),.fatal_error(folder_fatal),.fatal_code(folder_code),.fatal_owner_meta(folder_owner_meta),.fatal_received_meta(folder_received_meta));
 always @(posedge clk)begin
  if(rst||discard_now)begin scales_retired<=0;expected_scales<=0;end
  else if(begin_valid&&begin_ready)begin
   owner_tag<=begin_tag;owner_meta<=begin_meta;scales_retired<=0;
   expected_scales<=begin_meta[34:19]<=96?4'b0001:begin_meta[34:19]<=192?4'b0011:begin_meta[34:19]<=288?4'b0111:4'b1111;
  end else if(scale_valid&&scale_ready)scales_retired[scale_index]<=1;
 end

 // Bad scale descriptors are never dispatched. Poison is registered before
 // aborting the owner, so cancel -> validity -> descriptor checks cannot feed
 // back through the same combinational cancellation and READY network.
 always @(posedge clk)begin
  if(rst||discard_now||(begin_valid&&begin_ready))begin scale_fault_pending<=0;scale_fault_code<=0;end
  else if(scale_bad_now)begin scale_fault_pending<=1;scale_fault_code<=folder_fatal?folder_code:8'h65;end
 end
`ifndef SYNTHESIS
 always @(posedge clk)begin
  if(!rst&&!discard_now&&!scale_fault&&base_coefficient_valid&&base_coefficient_ready&&!folder_input_ready)
   $fatal(1,"owned coefficient VALID acknowledged without folder acceptance");
  if(scale_valid&&scale_bad_now)$fatal(1,"invalid scale owner escaped before poison");
 end
`endif

 native_read_capacity_retire_r1 #(.F(F),.SOURCE_RADIX_KIND(SOURCE_RADIX_KIND))base(
  .downstream_retire_ready(downstream_retire_ready),
  .clk(clk),
  .rst(rst),
  .begin_valid(base_begin_valid),
  .begin_ready(base_begin_ready),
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
  .cancel_valid(base_cancel_valid),
  .cancel_tag(base_cancel_tag),
  .output_valid(base_output_valid),
  .output_ready(base_output_ready),
  .output_tag(output_tag),
  .output_native_meta(output_native_meta),
  .output_meta(output_meta),
  .output_mask(output_mask),
  .output_codes(output_codes),
  .output_mass(output_mass),
  .output_exponent(output_exponent),
  .output_private_tag(output_private_tag),
  .coefficient_payload_present(coefficient_payload_present),
  .coefficient_valid(base_coefficient_valid),
  .coefficient_ready(base_coefficient_ready),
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
  .failed_code(base_failed_code),
  .failure_discards_owner(failure_discards_owner),
  .source_failed(source_failed)
 );
endmodule
