`timescale 1ns/1ps
// 60 pairs =480B =30 AXI128 beats per result vector. Preserve padded rows
// and columns. Any numeric error invalidates the WHOLE command's output.
module dense_result_words(
 input wire clk,input wire rst,input wire start,input wire[5:0]mblocks,input wire[6:0]ntiles,
 input wire[3839:0]data_in,input wire valid_in,output wire ready_in,
 input wire[8:0]address_in,input wire[15:0]tag_in,
 input wire last_in,input wire has_data_in,input wire error_in,
 output wire[127:0]data_out,output wire valid_out,input wire ready_out,
 output reg done=0,output reg numeric_error=0,output reg protocol_error=0);
 reg active=0,holding=0;reg[3839:0]payload;reg[4:0]word_index=0;
 reg[8:0]address=0,last_address=0;reg[15:0]tag=0;reg[6:0]tiles=0;reg last_record=0;
 assign valid_out=active&&holding;assign data_out=payload[127:0];
 // A new vector can replace the old vector on its last consumed beat.
 assign ready_in=active&&(!holding||(ready_out&&word_index==29));
 wire take_in=valid_in&&ready_in;wire take_out=valid_out&&ready_out;
 always @(posedge clk)begin
   done<=0;
   if(rst)begin active<=0;holding<=0;word_index<=0;address<=0;tag<=0;tiles<=0;done<=0;numeric_error<=0;protocol_error<=0;last_record<=0;last_address<=0;end
   else if(start)begin
     active<=1;holding<=0;word_index<=0;address<=0;tag<=0;tiles<=ntiles;
     last_address<=mblocks*8-1'b1;numeric_error<=0;protocol_error<=0;last_record<=0;
   end else begin
     if(take_out)begin
       if(word_index==29)begin
         holding<=0;word_index<=0;
         if(last_record)begin active<=0;done<=1;end
       end else begin payload<=payload>>128;word_index<=word_index+1'b1;end
     end
     if(take_in)begin
       payload<=has_data_in?data_in:3840'b0;holding<=1;word_index<=0;
       if(error_in)numeric_error<=1;
       if(!has_data_in||address_in!=address||tag_in!=tag||last_in!=(address==last_address))protocol_error<=1;
       last_record<=address==last_address&&tag==tiles-1;
       if(address==last_address)begin address<=0;tag<=tag+1'b1;end else address<=address+1'b1;
     end
   end
 end
endmodule
