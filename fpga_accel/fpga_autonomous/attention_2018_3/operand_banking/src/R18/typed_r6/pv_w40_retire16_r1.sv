`timescale 1ns/1ps
// Private typed PV numerator retirement. The 188-bit frame owner is opaque;
// the PV common radix is a separate field, with no QK / sqrt(head_dim) shift.
// Reads the producer's held 120-word beat, retaining only an 8-word carry
// and one 16-word elastic output. No second full burst/frame payload copy.
module pv_w40_retire16_r1(
 input wire clk,input wire rst,
 input wire begin_valid,output wire begin_ready,input wire[187:0]begin_owner,
 input wire[15:0]begin_tag,input wire signed[7:0]begin_radix,
 input wire input_valid,output wire input_ready,input wire[4799:0]input_data,
 input wire[187:0]input_owner,input wire[15:0]input_tag,input wire signed[7:0]input_radix,
 input wire[2:0]input_phase,input wire input_last,input wire input_error,
 output wire output_valid,input wire output_ready,output wire[639:0]output_data,
 output wire[187:0]output_owner,output wire[15:0]output_tag,
 output wire signed[7:0]output_radix,output wire[9:0]output_offset,output wire output_last,
 input wire cancel_valid,input wire[187:0]cancel_owner,input wire[15:0]cancel_tag,
 output wire ignored_cancel,output wire busy,
 output reg done=0,output reg failed=0,output reg[7:0]failed_code=0,
 output reg[187:0]retired_owner=0,output reg[15:0]retired_tag=0
);
 reg active=0,input_done=0,carry_valid=0,out_valid=0;
 reg[187:0]owner=0;reg[15:0]tag=0;reg signed[7:0]radix=0;
 reg[3:0]rows=0,row=0;reg[2:0]chunk=0,phase=0;reg[6:0]position=0;
 reg[9:0]total_words=0,emitted_words=0,out_offset=0;
 reg[319:0]carry;reg[639:0]out_data;
 wire cancel_hit=active&&cancel_valid&&cancel_owner==owner&&cancel_tag==tag;
 wire binding_bad=input_owner!=owner||input_tag!=tag||input_radix!=radix;
 wire sequence_bad=input_phase!=phase||input_last!=(phase==7);
 wire fault_now=active&&!input_done&&input_valid&&(binding_bad||sequence_bad||input_error);
 wire stop=cancel_hit||fault_now;
 wire space=!out_valid||output_ready;
 wire consume=active&&!input_done&&!rst&&!stop&&input_valid&&space;
 wire capture_tail=!carry_valid&&position==112;
 wire finish_beat=!carry_valid&&(position==112||position==104);
 wire assemble=consume&&!capture_tail;
 wire keep_chunk=row<rows&&chunk<4;
 wire[639:0]assembled=carry_valid?{input_data[319:0],carry}:input_data[position*40+:640];
 assign begin_ready=!rst&&!active;
 assign input_ready=!rst&&active&&!input_done&&!stop&&space&&finish_beat;
 assign output_valid=!rst&&active&&!stop&&out_valid;
 assign output_data=out_data;assign output_owner=owner;assign output_tag=tag;
 assign output_radix=radix;assign output_offset=out_offset;
 assign output_last=out_offset+10'd16==total_words;
 assign ignored_cancel=!rst&&cancel_valid&&!cancel_hit;
 assign busy=active;
 always @(posedge clk)begin
  done<=0;failed<=0;
  if(rst)begin
   active<=0;input_done<=0;carry_valid<=0;out_valid<=0;
   rows<=0;row<=0;chunk<=0;phase<=0;position<=0;emitted_words<=0;total_words<=0;
  end else if(active&&stop)begin
   active<=0;input_done<=0;carry_valid<=0;out_valid<=0;failed<=1;
   failed_code<=cancel_hit?8'h04:binding_bad?8'ha1:sequence_bad?8'ha2:8'ha3;
   retired_owner<=owner;retired_tag<=tag;
  end else if(begin_valid&&begin_ready)begin
   if(begin_owner[18:15]<1||begin_owner[18:15]>10)begin
    failed<=1;failed_code<=8'ha0;retired_owner<=begin_owner;retired_tag<=begin_tag;
   end else begin
    active<=1;owner<=begin_owner;tag<=begin_tag;radix<=begin_radix;rows<=begin_owner[18:15];
    total_words<={6'b0,begin_owner[18:15]}<<6;
    input_done<=0;carry_valid<=0;out_valid<=0;row<=0;chunk<=0;phase<=0;position<=0;emitted_words<=0;
   end
  end else if(active)begin
   if(space)out_valid<=0;
   if(consume)begin
    if(capture_tail)begin
     carry<=input_data[4799:4480];carry_valid<=1;position<=0;phase<=phase+1'b1;
    end else begin
     if(keep_chunk)begin
      out_data<=assembled;out_offset<=emitted_words;out_valid<=1;emitted_words<=emitted_words+10'd16;
     end
     if(chunk==5)begin chunk<=0;row<=row+1'b1;end else chunk<=chunk+1'b1;
     if(carry_valid)begin carry_valid<=0;position<=8;end
     else if(position==104)begin
      position<=0;
      if(phase==7)input_done<=1;else phase<=phase+1'b1;
     end else position<=position+7'd16;
    end
   end
   if(input_done&&!out_valid)begin
    active<=0;retired_owner<=owner;retired_tag<=tag;
    if(emitted_words==total_words&&!carry_valid)done<=1;
    else begin failed<=1;failed_code<=8'ha4;end
   end
  end
 end
 `ifndef SYNTHESIS
 reg held_input=0,held_output=0;
 reg[5016:0]held_i;reg[862:0]held_o;
 always @(posedge clk)begin
  if(rst||stop||!active)begin held_input<=0;held_output<=0;end
  else begin
   if(held_input&&(!input_valid||{input_owner,input_tag,input_radix,input_phase,input_last,input_error,input_data}!==held_i))$fatal(1,"PV raw beat changed before retirement");
   if(held_output&&(!output_valid||{output_owner,output_tag,output_radix,output_offset,output_last,output_data}!==held_o))$fatal(1,"PV contribution changed while held");
   held_input<=input_valid&&!input_ready;
   if(input_valid&&!input_ready)held_i<={input_owner,input_tag,input_radix,input_phase,input_last,input_error,input_data};
   held_output<=output_valid&&!output_ready;
   if(output_valid&&!output_ready)held_o<={output_owner,output_tag,output_radix,output_offset,output_last,output_data};
   if(assemble&&chunk>5)$fatal(1,"PV physical chunk cursor");
   if(input_done&&(row!=10||chunk!=0||carry_valid))$fatal(1,"PV complete physical shape");
  end
 end
 `endif
endmodule
