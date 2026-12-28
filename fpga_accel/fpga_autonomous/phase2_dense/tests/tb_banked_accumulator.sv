`timescale 1ns/1ps
module tb_banked_accumulator;
 reg clk=0;always #2.5 clk=~clk;
 reg rst=1,start=0,vin=0,rout=0,resume=0,checking=0;
 reg[7:0]addresses=0;reg[8:0]groups=0;reg[211:0]din=0;
 wire ready,rin,vout,done,error;wire[127:0]dout;wire[6:0]addrout;
 banked_accumulator dut(clk,rst,start,ready,addresses,groups,din,vin,rin,dout,vout,rout,addrout,done,resume,error);
 reg[211:0]vectors[0:4095];reg[127:0]gold[0:127];
 integer taken=0,returned=0,input_stalls=0,output_stalls=0,cycles=0,total_values=0,requests=0;
 integer timeout,caseid,i,expect_in;reg[31:0]lfsr=32'h4c8b319f;reg itaken=0,held_valid=0;reg[127:0]held;reg[6:0]held_address;
 always @(posedge clk)begin
   itaken=vin&&rin;
   if(!rst&&checking)begin
     cycles=cycles+1;
     if(vin&&!rin)input_stalls=input_stalls+1;if(vout&&!rout)output_stalls=output_stalls+1;
     if(held_valid&&(!vout||dout!==held||addrout!==held_address))$fatal(1,"drain output changed under backpressure");
     held_valid=vout&&!rout;held=dout;held_address=addrout;
     if(vin&&rin)taken=taken+1;
     if(vout&&rout)begin
       if(addrout!==returned[6:0]||dout!==gold[returned])begin
         $display("FAIL address=%0d expected=%0d got=%h expected=%h",addrout,returned,dout,gold[returned]);$fatal(1,"BRAM FP32 accumulation mismatch");
       end
       returned=returned+1;total_values=total_values+4;
     end
   end
 end
 task clear_done;
   begin
     repeat(11)begin @(negedge clk);if(!done||vout||rin)$fatal(1,"done did not hold");end
     resume=1;@(negedge clk);resume=0;repeat(3)@(negedge clk);if(!ready||done)$fatal(1,"resume protocol");
   end
 endtask
 task request(input integer id,input integer a,input integer g,input integer expected_error);
   begin
     $readmemh($sformatf("vectors/case%0d.input.hex",id),vectors,0,a*g-1);
     $readmemh($sformatf("vectors/case%0d.gold.hex",id),gold,0,a-1);
     @(negedge clk);addresses=a;groups=g;start=1;vin=0;rout=0;taken=0;returned=0;held_valid=0;checking=1;
     @(negedge clk);start=0;timeout=0;
     while(!done)begin
       lfsr={lfsr[30:0],lfsr[31]^lfsr[21]^lfsr[1]^lfsr[0]};
       if(!vin||itaken)begin vin=(taken<a*g)&&(lfsr[1:0]!=0);if(taken<a*g)din=vectors[taken];end
       rout=(timeout%229>93)&&(lfsr[3:2]!=0);
       @(posedge clk);@(negedge clk);timeout=timeout+1;if(timeout>150000)$fatal(1,"request watchdog");
     end
     vin=0;rout=0;checking=0;
     if(taken!=a*g||returned!=a||error!=expected_error)$fatal(1,"request counts/status in=%0d out=%0d err=%b",taken,returned,error);
     clear_done();requests=requests+1;
   end
 endtask
 initial begin
   repeat(15)@(negedge clk);rst=0;
   // Abandon a valid in-flight FP request and reset both RAM controller and IP.
   addresses=1;groups=4;start=1;@(negedge clk);start=0;vin=1;din=0;
   @(posedge clk);while(!rin)@(posedge clk);@(negedge clk);vin=0;repeat(4)@(negedge clk);
   rst=1;repeat(10)@(negedge clk);rst=0;repeat(3)@(negedge clk);
   request(0,1,41,0);request(1,3,37,0);request(2,56,12,0);request(3,80,17,0);request(4,3,4,1);
   for(i=0;i<4;i=i+1)begin
     @(negedge clk);addresses=(i==0)?0:((i==1)?129:1);groups=(i==2)?0:((i==3)?305:1);start=1;
     @(negedge clk);start=0;if(!done||!error||vout||rin)$fatal(1,"invalid geometry");clear_done();
   end
   if(input_stalls==0||output_stalls==0||total_values!=572)$fatal(1,"coverage values=%0d",total_values);
   $display("PASS banked_accumulator requests=%0d exact_F32_outputs=%0d invalid_shapes=4 explicit_domain_error=1 reset_inflight=1 input_stalls=%0d output_stalls=%0d cycles=%0d",requests,total_values,input_stalls,output_stalls,cycles);$finish;
 end
 initial begin #5000000;$fatal(1,"global watchdog");end
endmodule
