`timescale 1ns/1ps
module tb_dense_tile_engine;
 localparam CW=28999,PAIRS=60;
 reg clk=0;always #2.5 clk=~clk;
 reg rst=1,start=0,cv=0,rout=0,resume=0,checking=0;
 reg[3:0]mblocks=0;reg[8:0]groups=0;reg[CW-1:0]cd=0;
 wire ready,cr,ov,done,error;wire[3839:0]od;wire[6:0]address;
 dense_tile_engine dut(clk,rst,start,ready,mblocks,groups,cd,cv,cr,od,ov,rout,address,done,resume,error);
 reg[CW-1:0]vectors[0:2199];reg[3839:0]gold[0:127];
 reg[31:0]lfsr=32'h69c235a7;reg ctaken=0,held_valid=0,full_input=0;reg[3839:0]held;reg[6:0]held_address;
 integer taken=0,returned=0,cycles=0,input_stalls=0,output_stalls=0,total_values=0,requests=0,last_accept=-1,fh;
 integer timeout,i;
 always @(posedge clk)begin
   ctaken=cv&&cr;
   if(!rst&&checking)begin
     cycles=cycles+1;
     if(cv&&!cr)input_stalls=input_stalls+1;if(ov&&!rout)output_stalls=output_stalls+1;
     if(held_valid&&(!ov||od!==held||address!==held_address))$fatal(1,"engine drain changed under backpressure");
     held_valid=ov&&!rout;held=od;held_address=address;
     if(cv&&cr)begin
       if(full_input&&last_accept>=0&&(cycles-last_accept)!=8)$fatal(1,"M70 sustained context gap=%0d",cycles-last_accept);
       last_accept=cycles;taken=taken+1;
     end
     if(ov&&rout)begin
       if(address!==returned[6:0]||od!==gold[returned])begin
         $display("FAIL engine vector=%0d expected_address=%0d got_address=%0d got_low=%h expected_low=%h",returned,returned,address,od[127:0],gold[returned][127:0]);
         $fatal(1,"real Q8/D4 -> integer -> FP32 BRAM mismatch");
       end
       returned=returned+1;total_values=total_values+120;
     end
   end
 end
 task clear_done;
   begin
     repeat(11)begin @(negedge clk);if(!done||ov||cr)$fatal(1,"engine done hold");end
     resume=1;@(negedge clk);resume=0;repeat(3)@(negedge clk);if(!ready||done)$fatal(1,"engine resume");
   end
 endtask
 task request(input integer id,input integer mb,input integer kg,input integer fullrate);
   begin
     $readmemh($sformatf("vectors/case%0d.contexts.hex",id),vectors,0,mb*kg-1);
     $readmemh($sformatf("vectors/case%0d.gold.hex",id),gold,0,mb*8-1);
     @(negedge clk);mblocks=mb;groups=kg;start=1;cv=0;rout=0;taken=0;returned=0;cycles=0;input_stalls=0;output_stalls=0;
     held_valid=0;last_accept=-1;full_input=fullrate;checking=1;
     @(negedge clk);start=0;timeout=0;
     while(!done)begin
       lfsr={lfsr[30:0],lfsr[31]^lfsr[21]^lfsr[1]^lfsr[0]};
       if(!cv||ctaken)begin cv=(taken<mb*kg)&&(fullrate||(lfsr[1:0]!=0));if(taken<mb*kg)cd=vectors[taken];end
       // Each vector is480bytes. One vector every30 clocks models only the
       // payload service of a PS128/200MHz output port, not actual AXI/DDR.
       rout=(timeout%30==29)&&((fullrate)||(timeout%241>61));
       @(posedge clk);@(negedge clk);timeout=timeout+1;if(timeout>250000)$fatal(1,"engine watchdog taken=%0d returned=%0d",taken,returned);
     end
     cv=0;rout=0;checking=0;
     if(taken!=mb*kg||returned!=mb*8||error)$fatal(1,"engine request counts/status");
     $fwrite(fh,"%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d\n",id,mb,kg,fullrate,cycles,input_stalls,output_stalls,returned*120);$fflush(fh);
     $display("PASS engine_case=%0d Mblocks=%0d Kgroups=%0d cycles=%0d padded_exact_values=%0d fullrate=%0d",id,mb,kg,cycles,returned*120,fullrate);
     clear_done();requests=requests+1;
   end
 endtask
 initial begin
   fh=$fopen("engine_cycles.csv","w");if(!fh)$fatal(1,"cycles file");
   $fwrite(fh,"case,mblocks,groups,full_input,cycles,input_stalls,output_stalls,padded_exact_values\n");
   repeat(20)@(negedge clk);rst=0;
   mblocks=1;groups=4;start=1;@(negedge clk);start=0;cv=1;cd=0;
   @(posedge clk);while(!cr)@(posedge clk);@(negedge clk);cv=0;repeat(3)@(negedge clk);
   rst=1;repeat(10)@(negedge clk);rst=0;repeat(3)@(negedge clk);
   request(0,1,4,0);request(1,7,16,0);request(2,7,128,1);
   for(i=0;i<4;i=i+1)begin
     @(negedge clk);mblocks=(i==0)?0:((i==1)?11:1);groups=(i==2)?0:((i==3)?305:4);start=1;cv=1;cd=0;
     @(negedge clk);start=0;if(!done||!error||cr||ov)$fatal(1,"engine invalid configuration");cv=0;clear_done();
   end
   request(0,1,4,0);
   if(total_values!=15360)$fatal(1,"engine coverage values=%0d",total_values);
   $display("PASS dense_tile_engine requests=%0d exact_padded_F32_outputs=%0d invalid_shapes=4 reset_inflight=1 real_weight_rows=96 native_D4_pattern=1",requests,total_values);
   $fclose(fh);$finish;
 end
 initial begin #10000000;$fatal(1,"engine global watchdog");end
endmodule
