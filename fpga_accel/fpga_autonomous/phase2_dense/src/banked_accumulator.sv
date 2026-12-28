`timescale 1ns/1ps
// Paired FP32 accumulators with explicit synchronous BRAM and address hazards.
// Input order: groups outer, address inner; each vector updates every bank at
// one common address. The bank address maps the integer array's Mblock/phase.
// First group starts at +0, so uninitialized RAM is never semantically read.
// Actual verified fp_pair_unit RTL is instantiated, not a behavioral float.
// One bank set in this prototype: output draining is explicitly SERIAL.
module banked_accumulator #(
 parameter integer PAIRS=2,MAX_ADDR=128,AB=7
)(input wire clk,input wire rst,
 input wire start,output wire ready,input wire[AB:0]addresses,input wire[8:0]groups,
 input wire[PAIRS*106-1:0]data_in,input wire valid_in,output wire ready_in,
 output wire[PAIRS*64-1:0]data_out,output wire valid_out,input wire ready_out,
 output wire[AB-1:0]address_out,output wire done,input wire resume,output wire error);
 localparam IDLE=0,RUN=1,DRAIN=2,FLUSH=3,DONE=4;
 reg[2:0]state=IDLE;reg[AB:0]limit=0,issued=0,emitted=0;
 reg[8:0]group_limit=0,group_index=0;reg[AB-1:0]next_address=0;
 reg[MAX_ADDR-1:0]busy=0;
 reg stage_valid=0,stage_first=0,out_valid=0,bad=0;
 reg[PAIRS*106-1:0]stage_data=0;reg[AB-1:0]stage_address=0,out_address=0;
 reg[31:0]total=0,write_count=0;
 wire[PAIRS-1:0]fp_read,fp_write;wire[127:0]fp_result[0:PAIRS-1];
 wire take_fp=stage_valid&&fp_read[0];
 wire accept=valid_in&&ready_in;
 wire flush_read=(state==FLUSH)&&(!out_valid||ready_out)&&(issued<limit);
 assign ready=(state==IDLE);assign done=(state==DONE);assign error=bad;
 assign ready_in=(state==RUN)&&(!stage_valid||take_fp)&&!busy[next_address];
 assign valid_out=out_valid;assign address_out=out_address;
 genvar lane;
 generate for(lane=0;lane<PAIRS;lane=lane+1)begin:B
   (* ram_style="block" *)reg[63:0]mem[0:MAX_ADDR-1];
   reg[63:0]read_data;
   wire[105:0]p=stage_data[lane*106+:106];
   wire[255:0]request={70'b0,{{(16-AB){1'b0}},stage_address},
                     (stage_first?64'b0:read_data),p[41:0],p[105:74],p[73:42]};
   fp_pair_unit fp(.ap_clk(clk),.ap_rst(rst),.input_r_dout(request),.input_r_empty_n(stage_valid),
     .input_r_read(fp_read[lane]),.output_r_din(fp_result[lane]),.output_r_full_n(1'b1),.output_r_write(fp_write[lane]));
   always @(posedge clk)begin
     if(accept)read_data<=mem[next_address];
     else if(flush_read)read_data<=mem[issued[AB-1:0]];
     if(!rst&&fp_write[lane])mem[fp_result[lane][66+:AB]]<=fp_result[lane][63:0];
   end
   assign data_out[lane*64+:64]=read_data;
`ifndef SYNTHESIS
   always @(posedge clk)if(!rst)begin
     if(fp_read[lane]!==fp_read[0]||fp_write[lane]!==fp_write[0])$fatal(1,"FP lanes lost lockstep");
     if(fp_write[lane]&&fp_result[lane][81:66]!==fp_result[0][81:66])$fatal(1,"FP address tags diverged");
   end
`endif
 end endgenerate
 integer i;
 always @(posedge clk)begin
   if(rst)begin
     state<=IDLE;busy<=0;stage_valid<=0;out_valid<=0;bad<=0;write_count<=0;issued<=0;emitted<=0;
   end else begin
     if(take_fp)stage_valid<=0;
     if(state==IDLE&&start)begin
       bad<=0;stage_valid<=0;out_valid<=0;busy<=0;group_index<=0;next_address<=0;
       write_count<=0;issued<=0;emitted<=0;
       limit<=addresses;group_limit<=groups;total<=addresses*groups;
       if(addresses==0||addresses>MAX_ADDR||groups==0||groups>304)begin bad<=1;state<=DONE;end
       else state<=RUN;
     end
     if(accept)begin
       stage_valid<=1;stage_first<=(group_index==0);stage_data<=data_in;stage_address<=next_address;busy[next_address]<=1;
       if(next_address==limit-1)begin
         next_address<=0;group_index<=group_index+1'b1;
         if(group_index==group_limit-1)state<=DRAIN;
       end else next_address<=next_address+1'b1;
     end
     if(fp_write[0])begin
       busy[fp_result[0][66+:AB]]<=0;write_count<=write_count+1'b1;
       for(i=0;i<PAIRS;i=i+1)if(fp_result[i][65:64]!=2'b11)bad<=1;
       if(write_count==total-1)state<=FLUSH;
     end
     if(flush_read)begin issued<=issued+1'b1;out_address<=issued[AB-1:0];out_valid<=1;end
     else if(out_valid&&ready_out)out_valid<=0;
     if(out_valid&&ready_out)begin
       emitted<=emitted+1'b1;
       if(emitted==limit-1)begin state<=DONE;out_valid<=0;end
     end
     if(state==DONE&&resume)state<=IDLE;
   end
 end
`ifndef SYNTHESIS
 always @(posedge clk)if(!rst)begin
   if(fp_write[0]&&(!busy[fp_result[0][66+:AB]]||!(state==RUN||state==DRAIN)))$fatal(1,"unreserved FP writeback");
   if(accept&&busy[next_address])$fatal(1,"read-after-write hazard");
 end
`endif
 initial if(PAIRS<1||AB>16||MAX_ADDR!=(1<<AB))$fatal(1,"geometry");
endmodule
