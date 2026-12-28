`timescale 1ns/1ps
// NEW internal protocol: commands may overlap draining an older command.
// On the last K group, FP writebacks also enter a reserved result FIFO.
// This removes the serial reread/drain of the accumulation BRAM. There is
// no bandwidth multiplication: the consumer may stall indefinitely, and
// reservations stop new last-group inputs before any FIFO overflow.
// Last packet carries authoritative whole-command status. Data received
// before an error trailer is INVALID and must not be consumed as a result.
module banked_accumulator_stream #(
 parameter integer PAIRS=2,MAX_ADDR=128,AB=7,DEPTH=64,AW=6,
 parameter integer DW=PAIRS*64,FW=DW+16+AB+3
)(input wire clk,input wire rst,
 input wire command_valid,output wire command_ready,input wire[AB:0]addresses,
 input wire[8:0]groups,input wire[15:0]command_tag,
 input wire[PAIRS*106-1:0]data_in,input wire valid_in,output wire ready_in,
 output wire[DW-1:0]data_out,output wire valid_out,input wire ready_out,
 output wire[AB-1:0]address_out,output wire[15:0]tag_out,
 output wire last_out,output wire has_data_out,output wire error_out);
 reg active=0,all_inputs_sent=0,bad=0,stage_valid=0,stage_first=0,stage_last_group=0;
 reg[AB:0]limit=0;reg[8:0]group_limit=0,group_index=0;
 reg[AB-1:0]next_address=0,stage_address=0;
 reg[15:0]tag=0;reg[31:0]total=0,writes=0;
 reg[MAX_ADDR-1:0]busy=0;reg[PAIRS*106-1:0]stage_data;
 reg[AW:0]reserved=0,written=0;reg[AW-1:0]write_pointer=0,read_pointer=0;
 (* ram_style="block" *)reg[FW-1:0]fifo[0:DEPTH-1];
 reg[FW-1:0]fifo_out;reg output_valid=0;
 wire pop=output_valid&&ready_out;
 wire space=(reserved<DEPTH)||pop;
 assign command_ready=!active&&space;
 wire take_command=command_valid&&command_ready;
 wire legal=addresses>0&&addresses<=MAX_ADDR&&groups>0&&groups<=304;
 wire invalid_command=take_command&&!legal;
 wire[PAIRS-1:0]fp_read,fp_write;wire[127:0]fp_result[0:PAIRS-1];wire[DW-1:0]fp_data;
 wire take_fp=stage_valid&&fp_read[0];
 wire final_group=(group_index==group_limit-1);
 assign ready_in=active&&!all_inputs_sent&&(!stage_valid||take_fp)&&!busy[next_address]&&(!final_group||space);
 wire accept=valid_in&&ready_in;
 wire reserve=invalid_command||(accept&&final_group);
 wire last_group_write=fp_write[0]&&fp_result[0][66+AB];
 wire final_write=fp_write[0]&&(writes==total-1);
 wire fifo_write=invalid_command||last_group_write;
 wire fifo_read=!output_valid&&(written!=0);
 wire[AB-1:0]write_address=invalid_command?{AB{1'b0}}:fp_result[0][66+:AB];
 wire write_last=invalid_command||final_write;
 wire[15:0]write_tag=invalid_command?command_tag:tag;
 reg any_invalid;integer j;
 always @*begin any_invalid=0;for(integer z=0;z<PAIRS;z=z+1)if(fp_result[z][65:64]!=2'b11)any_invalid=1;end
 wire write_error=invalid_command||(final_write&&(bad||any_invalid));
 wire[FW-1:0]fifo_word={write_error,!invalid_command,write_last,write_address,write_tag,fp_data};
 assign data_out=fifo_out[DW-1:0];assign tag_out=fifo_out[DW+:16];
 assign address_out=fifo_out[DW+16+:AB];assign last_out=fifo_out[DW+16+AB];
 assign has_data_out=fifo_out[DW+17+AB];assign error_out=fifo_out[DW+18+AB];assign valid_out=output_valid;
 genvar lane;
 generate for(lane=0;lane<PAIRS;lane=lane+1)begin:B
   (* ram_style="block" *)reg[63:0]mem[0:MAX_ADDR-1];reg[63:0]read_data;
   wire[105:0]p=stage_data[lane*106+:106];
   wire[255:0]request={70'b0,{{(15-AB){1'b0}},stage_last_group,stage_address},
       (stage_first?64'b0:read_data),p[41:0],p[105:74],p[73:42]};
   fp_pair_unit fp(.ap_clk(clk),.ap_rst(rst),.input_V_V_dout(request),.input_V_V_empty_n(stage_valid),
       .input_V_V_read(fp_read[lane]),.output_V_V_din(fp_result[lane]),.output_V_V_full_n(1'b1),.output_V_V_write(fp_write[lane]));
   always @(posedge clk)begin
     if(accept)read_data<=mem[next_address];
     if(!rst&&fp_write[lane])mem[fp_result[lane][66+:AB]]<=fp_result[lane][63:0];
   end
   assign fp_data[lane*64+:64]=fp_result[lane][63:0];
`ifndef SYNTHESIS
   always @(posedge clk)if(!rst)begin
     if(fp_read[lane]!==fp_read[0]||fp_write[lane]!==fp_write[0])$fatal(1,"stream FP lockstep");
     if(fp_write[lane]&&fp_result[lane][81:66]!==fp_result[0][81:66])$fatal(1,"stream FP tag divergence");
   end
`endif
 end endgenerate
 always @(posedge clk)begin
   if(rst)begin
     active<=0;all_inputs_sent<=0;stage_valid<=0;busy<=0;bad<=0;reserved<=0;written<=0;
     write_pointer<=0;read_pointer<=0;output_valid<=0;writes<=0;
   end else begin
     case({reserve,pop})2'b10:reserved<=reserved+1'b1;2'b01:reserved<=reserved-1'b1;default:reserved<=reserved;endcase
     case({fifo_write,fifo_read})2'b10:written<=written+1'b1;2'b01:written<=written-1'b1;default:written<=written;endcase
     if(fifo_write)begin fifo[write_pointer]<=fifo_word;write_pointer<=write_pointer+1'b1;end
     if(fifo_read)begin fifo_out<=fifo[read_pointer];read_pointer<=read_pointer+1'b1;output_valid<=1;end
     else if(pop)output_valid<=0;
     if(take_fp)stage_valid<=0;
     if(take_command&&legal)begin
       active<=1;all_inputs_sent<=0;bad<=0;stage_valid<=0;busy<=0;writes<=0;
       limit<=addresses;group_limit<=groups;group_index<=0;next_address<=0;tag<=command_tag;total<=addresses*groups;
     end
     if(accept)begin
       stage_valid<=1;stage_first<=(group_index==0);stage_last_group<=final_group;
       stage_data<=data_in;stage_address<=next_address;busy[next_address]<=1;
       if(next_address==limit-1)begin
         next_address<=0;group_index<=group_index+1'b1;
         if(final_group)all_inputs_sent<=1;
       end else next_address<=next_address+1'b1;
     end
     if(fp_write[0])begin
       writes<=writes+1'b1;busy[fp_result[0][66+:AB]]<=0;if(any_invalid)bad<=1;
       if(final_write)active<=0;
     end
   end
 end
`ifndef SYNTHESIS
 always @(posedge clk)if(!rst)begin
   if(reserved>DEPTH||written>reserved||written+output_valid>reserved)$fatal(1,"FIFO reservation accounting");
   if(fp_write[0]&&(!active||!busy[fp_result[0][66+:AB]]))$fatal(1,"unreserved stream FP write");
   if(final_write&&(!last_group_write||write_address!=limit-1))$fatal(1,"final write order");
   if(fifo_write&&fifo_read&&write_pointer==read_pointer)$fatal(1,"FIFO read/write collision");
   if(invalid_command&&last_group_write)$fatal(1,"duplicate FIFO writers");
 end
`endif
 initial if(PAIRS<1||AB>15||MAX_ADDR!=(1<<AB)||DEPTH!=(1<<AW))$fatal(1,"stream geometry");
endmodule
