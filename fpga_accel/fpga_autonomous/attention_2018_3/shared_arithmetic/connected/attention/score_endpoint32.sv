`timescale 1ns/1ps
// New versioned internal score endpoint. Original buffer and maximum source
// bytes remain unchanged. Does not compute/quantize QK, softmax, or PV.
module score_endpoint32 #(
 parameter MEMORY_STYLE="block",parameter[15:0]INITIAL_TRANSPORT_TAG=16'hfffe
)(input wire clk,input wire rst,input wire begin_valid,output wire begin_ready,
 input wire[7:0]begin_version,input wire begin_final_score,
 input wire[31:0]begin_request_id,input wire[15:0]begin_epoch,input wire[31:0]begin_tile_id,
 input wire[7:0]begin_layer,input wire[7:0]begin_head,
 input wire[15:0]begin_query_start,input wire[15:0]begin_key_start,
 input wire[15:0]begin_query_total,input wire[15:0]begin_key_total,
 input wire[3:0]begin_rows,input wire[6:0]begin_keys,input wire signed[7:0]begin_radix,
 input wire[4799:0]in_data,input wire in_valid,output wire in_ready,
 input wire[2:0]in_phase,input wire[31:0]in_request_id,input wire[15:0]in_epoch,
 input wire[31:0]in_tile_id,input wire in_last,input wire in_error,
 output wire front_valid,output wire[187:0]front_meta,output wire[1199:0]front_group_maxima,
 output wire[29:0]front_group_mask,output wire[4:0]front_error_flags,
 input wire read_valid,output wire read_ready,input wire[3:0]read_row,input wire[2:0]read_block,
 output wire response_valid,input wire response_ready,output wire[187:0]response_meta,
 output wire[1279:0]response_data,output wire[31:0]response_mask,
 output wire[3:0]response_row,output wire[2:0]response_block,output wire response_error,
 input wire release_valid,output wire release_ready,output reg fatal_error=0);
 wire[16:0]qe={1'b0,begin_query_start}+{13'b0,begin_rows};
 wire[16:0]ke={1'b0,begin_key_start}+{10'b0,begin_keys};
 wire header_legal=begin_version==2&&begin_final_score&&begin_layer<24&&begin_head<16&&
   begin_rows>=1&&begin_rows<=10&&(begin_keys==32||begin_keys==64||begin_keys==96)&&
   begin_query_total>=1&&begin_query_total<=352&&qe<=begin_query_total&&
   begin_key_total>=32&&begin_key_total<=352&&begin_key_total[4:0]==0&&
   (begin_key_start==0||begin_key_start==96||begin_key_start==192||begin_key_start==288)&&
   ke<=begin_key_total&&(begin_keys==96||ke==begin_key_total);
 wire max_begin_ready,buffer_begin_ready,max_in_ready,buffer_in_ready;
 wire max_begin_valid=begin_valid&&!fatal_error&&(!header_legal||buffer_begin_ready);
 wire buffer_begin_valid=begin_valid&&!fatal_error&&header_legal&&max_begin_ready;
 assign begin_ready=!fatal_error&&max_begin_ready&&(!header_legal||buffer_begin_ready);
 wire max_in_valid=in_valid&&!fatal_error&&buffer_in_ready;
 wire buffer_in_valid=in_valid&&!fatal_error&&max_in_ready;
 assign in_ready=!fatal_error&&max_in_ready&&buffer_in_ready;
 reg[1:0]owned=0,has_buffer=0,status_seen=0,buffer_error=0;
 reg head=0,tail=0;reg[15:0]transport_counter=INITIAL_TRANSPORT_TAG,active_tag=0;
 reg[15:0]tags[0:1];reg[79:0]identity[0:1];reg[79:0]active_identity=0;
 wire identity_error={in_request_id,in_epoch,in_tile_id}!=active_identity;
 wire max_valid,max_ready;wire[187:0]max_meta;wire[1199:0]max_values;wire[29:0]max_mask;wire[4:0]max_flags;
 score_ingest_max_r1 u_max(.begin_valid(max_begin_valid),.begin_ready(max_begin_ready),
   .in_valid(max_in_valid),.in_ready(max_in_ready),.out_valid(max_valid),.out_ready(max_ready),
   .out_meta(max_meta),.out_group_maxima(max_values),.out_group_mask(max_mask),.out_error_flags(max_flags),.*);
 wire buffer_status_valid,buffer_status_error,buffer_front_valid;
 wire[15:0]buffer_status_id,buffer_front_id;wire[3:0]buffer_front_rows;wire[6:0]buffer_front_keys;
 wire buffer_read_valid,buffer_read_ready,buffer_response_valid,buffer_release_ready,buffer_release_valid;
 wire[15:0]buffer_response_id;
 score_tile_buffer32 #(.MEMORY_STYLE(MEMORY_STYLE))u_buffer(
   .clk(clk),.rst(rst),.begin_valid(buffer_begin_valid),.begin_ready(buffer_begin_ready),
   .begin_id(transport_counter),.begin_rows(begin_rows),.begin_keys(begin_keys),
   .in_data(in_data),.in_valid(buffer_in_valid),.in_ready(buffer_in_ready),.in_phase(in_phase),
   .in_id(active_tag),.in_last(in_last),.in_error(in_error||identity_error),
   .status_valid(buffer_status_valid),.status_ready(!fatal_error),.status_id(buffer_status_id),.status_error(buffer_status_error),
   .front_valid(buffer_front_valid),.front_id(buffer_front_id),.front_rows(buffer_front_rows),.front_keys(buffer_front_keys),
   .read_valid(buffer_read_valid),.read_ready(buffer_read_ready),.read_id(tags[head]),.read_row(read_row),.read_block(read_block),
   .response_valid(buffer_response_valid),.response_ready(response_ready&&!fatal_error&&!rst),
   .response_data(response_data),.response_mask(response_mask),.response_id(buffer_response_id),
   .response_row(response_row),.response_block(response_block),.response_error(response_error),
   .release_valid(buffer_release_valid),.release_ready(buffer_release_ready),.release_id(tags[head]));
 wire status_match0=owned[0]&&has_buffer[0]&&tags[0]==buffer_status_id;
 wire status_match1=owned[1]&&has_buffer[1]&&tags[1]==buffer_status_id;
 wire front_data_match=buffer_front_valid&&buffer_front_id==tags[head];
 assign front_valid=!rst&&!fatal_error&&max_valid&&owned[head]&&
   (!has_buffer[head]||status_seen[head])&&((|max_flags)||front_data_match);
 assign front_meta=max_meta;assign front_group_maxima=max_values;assign front_group_mask=max_mask;assign front_error_flags=max_flags;
 assign buffer_read_valid=read_valid&&front_valid&&max_flags==0;
 assign read_ready=front_valid&&max_flags==0&&buffer_read_ready;
 assign response_valid=!rst&&!fatal_error&&buffer_response_valid;
 // Front ownership is retained until every buffer response has drained.
 assign response_meta=front_meta;
 assign release_ready=front_valid&&((|max_flags)||buffer_release_ready);
 assign buffer_release_valid=release_valid&&front_valid&&max_flags==0;
 assign max_ready=release_valid&&release_ready;
 always @(posedge clk)begin
   if(rst)begin
     owned<=0;has_buffer<=0;status_seen<=0;buffer_error<=0;head<=0;tail<=0;
     transport_counter<=INITIAL_TRANSPORT_TAG;active_tag<=0;active_identity<=0;fatal_error<=0;
   end else if(!fatal_error)begin
     if(max_ready&&max_valid)begin owned[head]<=0;status_seen[head]<=0;has_buffer[head]<=0;head<=!head;end
     if(begin_valid&&begin_ready)begin
       owned[tail]<=1;has_buffer[tail]<=header_legal;status_seen[tail]<=!header_legal;buffer_error[tail]<=0;
       tags[tail]<=transport_counter;identity[tail]<={begin_request_id,begin_epoch,begin_tile_id};tail<=!tail;
       if(header_legal)begin
         active_tag<=transport_counter;active_identity<={begin_request_id,begin_epoch,begin_tile_id};transport_counter<=transport_counter+1'b1;
       end
     end
     if(buffer_status_valid)begin
       if(status_match0&&!status_match1)begin status_seen[0]<=1;buffer_error[0]<=buffer_status_error;end
       else if(status_match1&&!status_match0)begin status_seen[1]<=1;buffer_error[1]<=buffer_status_error;end
       else fatal_error<=1;
     end
     if(max_valid)begin
       if(!owned[head]||max_meta[178:99]!=identity[head])fatal_error<=1;
       if(owned[head]&&!has_buffer[head]&&max_flags!=1)fatal_error<=1;
       if(owned[head]&&has_buffer[head]&&status_seen[head]&&buffer_error[head]!=(|max_flags))fatal_error<=1;
       if(owned[head]&&has_buffer[head]&&status_seen[head]&&max_flags==0&&buffer_front_valid&&!front_data_match)fatal_error<=1;
     end
   end
 end
 `ifndef SYNTHESIS
 always @(posedge clk)if(!rst)begin
   if(fatal_error)$fatal(1,"bridge internal consistency failure requires reset");
   if(begin_valid&&begin_ready&&owned[tail])$fatal(1,"descriptor slot overwrite");
   if(in_valid&&in_ready&&!(max_in_valid&&max_in_ready&&buffer_in_valid&&buffer_in_ready))$fatal(1,"non-atomic score input");
   if(response_valid&&(!front_valid||max_flags!=0||buffer_response_id!=tags[head]))$fatal(1,"response without live full identity");
 end
 `endif
endmodule
