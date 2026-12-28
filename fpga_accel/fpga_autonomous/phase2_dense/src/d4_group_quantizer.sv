`timescale 1ns/1ps
// Candidate streaming32-value gather/max -> exact rational quantizer ->packet.
// Eight128b beats per group; two input buffers overlap gathering and reading.
// Output321b: q[255:0],FP32scale[287:256],tag[319:288],invalid[320].
// First/last/tag framing errors invalidate that whole fixed32-value group.
module d4_group_quantizer(
 input wire clk,input wire rst,
 input wire[127:0]data_in,input wire[31:0]tag_in,input wire first_in,input wire last_in,
 input wire valid_in,output wire ready_in,
 output reg[320:0]packet_out,output reg valid_out=0,input wire ready_out);
 (* ram_style="distributed" *)reg[127:0]mem[0:15];
 reg[1:0]full=0;reg write_bank=0,read_bank=0;reg[2:0]wp=0,rp=0;reg reading=0;
 reg[30:0]max_acc=0;reg[31:0]tag_acc=0;reg error_acc=0;
 reg[30:0]bank_max[0:1];reg[31:0]bank_tag[0:1];reg bank_error[0:1];
 reg[30:0]current_max=0;reg[31:0]current_tag=0;reg current_error=0;
 wire[2:0]read_part=reading?rp:3'b0;
 wire[30:0]read_max=reading?current_max:bank_max[read_bank];
 wire[31:0]read_tag=reading?current_tag:bank_tag[read_bank];
 wire read_error=reading?current_error:bank_error[read_bank];
 reg[127:0]read_data;reg[31:0]max_reg=0,tag_reg=0;reg[2:0]part_reg=0;reg error_reg=0,read_valid=0;
 wire processor_ready,processor_valid,processor_sink_ready;wire[31:0]qs,ds,tag;wire[2:0]part;wire bad;
 wire refill=!read_valid||processor_ready;
 wire read_enable=!rst&&refill&&(reading||full[read_bank]);
 wire read_last=read_enable&&read_part==7;
 assign ready_in=!rst&&(!full[write_bank]||(read_last&&read_bank==write_bank));
 wire take=valid_in&&ready_in;
 wire write_last=take&&wp==7;
 wire[30:0]p0=data_in[30:0],p1=data_in[62:32],p2=data_in[94:64],p3=data_in[126:96];
 wire[30:0]max01=p0>p1?p0:p1,max23=p2>p3?p2:p3;
 wire[30:0]max4=max01>max23?max01:max23;
 wire[30:0]next_max=wp==0?max4:(max4>max_acc?max4:max_acc);
 wire bad_values=data_in[30:23]==255||data_in[62:55]==255||data_in[94:87]==255||data_in[126:119]==255;
 wire framing_bad=first_in!=(wp==0)||last_in!=(wp==7)||(wp!=0&&tag_in!=tag_acc);
 wire next_error=bad_values||framing_bad||(wp!=0&&error_acc);
 integer bank;
 always @(posedge clk)begin
   if(take)mem[{write_bank,wp}]<=data_in;
   if(read_enable)read_data<=mem[{read_bank,read_part}];
   if(rst)begin
     full<=0;write_bank<=0;read_bank<=0;wp<=0;rp<=0;reading<=0;max_acc<=0;tag_acc<=0;error_acc<=0;
     read_valid<=0;current_max<=0;current_tag<=0;current_error<=0;max_reg<=0;tag_reg<=0;part_reg<=0;error_reg<=0;
   end else begin
     for(bank=0;bank<2;bank=bank+1)begin
       if(write_last&&write_bank==bank)full[bank]<=1;
       else if(read_last&&read_bank==bank)full[bank]<=0;
     end
     if(take)begin
       max_acc<=next_max;error_acc<=next_error;if(wp==0)tag_acc<=tag_in;
       if(wp==7)begin
         bank_max[write_bank]<=next_max;bank_tag[write_bank]<=tag_acc;bank_error[write_bank]<=next_error;
         wp<=0;write_bank<=~write_bank;
       end else wp<=wp+1'b1;
     end
     if(refill)begin
       read_valid<=reading||full[read_bank];
       if(read_enable)begin
         max_reg<={1'b0,read_max};tag_reg<=read_tag;error_reg<=read_error;part_reg<=read_part;
         if(!reading)begin current_max<=bank_max[read_bank];current_tag<=bank_tag[read_bank];current_error<=bank_error[read_bank];end
         if(read_part==7)begin rp<=0;reading<=0;read_bank<=~read_bank;end
         else begin rp<=read_part+1'b1;reading<=1;end
       end
     end
   end
 end
 d4_quant4_pipe processor(clk,rst,read_data,max_reg,tag_reg,part_reg,error_reg,read_valid,processor_ready,
   qs,ds,tag,part,bad,processor_valid,processor_sink_ready);
 reg[255:0]partial_q;reg[31:0]partial_scale=0,partial_tag=0;reg partial_bad=0;reg[2:0]expected_part=0;
 assign processor_sink_ready=!processor_valid||part!=7||!valid_out||ready_out;
 wire consume=processor_valid&&processor_sink_ready;
 wire collector_bad=bad||(part!=expected_part)||(part!=0&&(partial_bad||partial_tag!=tag||partial_scale!=ds));
 always @(posedge clk)begin
   if(rst)begin valid_out<=0;partial_bad<=0;expected_part<=0;partial_scale<=0;partial_tag<=0;end
   else begin
     if(valid_out&&ready_out)valid_out<=0;
     if(consume)begin
       partial_q<={qs,partial_q[255:32]};expected_part<=part+1'b1;
       if(part==0)begin partial_tag<=tag;partial_scale<=ds;end
       partial_bad<=collector_bad;
       if(part==7)begin
         packet_out<={collector_bad,tag,ds,collector_bad?256'b0:{qs,partial_q[255:32]}};valid_out<=1;
       end
     end
   end
 end
endmodule
