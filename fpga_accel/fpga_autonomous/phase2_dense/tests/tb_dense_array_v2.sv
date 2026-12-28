`timescale 1ns/1ps
`ifndef TEST_TM
`define TEST_TM 4
`define TEST_TN 8
`define TEST_KL 2
`define TEST_COUNT 200
`define TEST_STALL 1
`endif
module tb_dense_array;
 localparam integer TM=`TEST_TM,TN=`TEST_TN,KL=`TEST_KL,COUNT=`TEST_COUNT,STALL=`TEST_STALL;
 localparam integer S=32/KL,PL=TM*TN/S/2,CB=(TN>2)?$clog2(TN/2):1,RB=7;
 localparam integer DX=(TM+TN)*256,DW=DX+TM*32,ROW=DW+TN*16,CW=ROW+RB,PW=106+RB+CB,VW=PL*PW;
 reg clk=0;always #2.5 clk=~clk;
 reg rst=1,cv=0,pr=0,checking=0;reg[CW-1:0]cd=0;
 wire cr,pv;wire[VW-1:0]pd;dense_dot_array_v2 #(.TM(TM),.TN(TN),.KL(KL))dut(clk,rst,cd,cv,cr,pd,pv,pr);
 reg[VW-1:0]expected[0:COUNT*S-1],held;reg was_stalled=0;
 integer enqueued=0,received=0,contexts=0,cycles=0,input_stalls=0,output_stalls=0,last_accept=-1;
 integer i,j,k,mi,np,phase,lane,sum0,sum1,seed=32'h6842149b;reg[31:0]lfsr=32'h32a1947b;
 reg signed[7:0]x,w0,w1;reg[VW-1:0]vector;reg[PW-1:0]word;
 always @(negedge clk)if(!rst&&checking)begin
   lfsr={lfsr[30:0],lfsr[31]^lfsr[21]^lfsr[1]^lfsr[0]};
   pr=(!STALL)||((cycles%257>=73)&&(lfsr[1:0]!=0));
 end
 always @(posedge clk)if(!rst&&checking)begin
   cycles=cycles+1;if(cv&&!cr)input_stalls=input_stalls+1;if(pv&&!pr)output_stalls=output_stalls+1;
   if(was_stalled&&(!pv||pd!==held))$fatal(1,"output changed under backpressure");was_stalled=pv&&!pr;held=pd;
   if(cv&&cr)begin
     if(!STALL&&last_accept>=0&&(cycles-last_accept)!=S)$fatal(1,"unexpected context gap=%0d expected=%0d",cycles-last_accept,S);
     last_accept=cycles;
     for(phase=0;phase<S;phase=phase+1)begin
       vector=0;
       for(lane=0;lane<PL;lane=lane+1)begin
         mi=(phase*PL+lane)/(TN/2);np=(phase*PL+lane)%(TN/2);sum0=0;sum1=0;
         for(k=0;k<32;k=k+1)begin
           x=cd[mi*256+k*8+:8];w0=cd[TM*256+np*512+k*8+:8];w1=cd[TM*256+np*512+256+k*8+:8];
           sum0=sum0+$signed(x)*$signed(w0);sum1=sum1+$signed(x)*$signed(w1);
         end
         word=0;word[20:0]=sum0;word[41:21]=sum1;word[73:42]=cd[DX+mi*32+:32];
         word[89:74]=cd[DW+np*32+:16];word[105:90]=cd[DW+np*32+16+:16];
         word[106+:RB]=cd[ROW+:RB]+mi;word[106+RB+:CB]=np;vector[lane*PW+:PW]=word;
       end
       expected[enqueued]=vector;enqueued=enqueued+1;
     end
     contexts=contexts+1;
   end
   if(pv&&pr)begin
     if(received>=enqueued||pd!==expected[received])begin $display("FAIL vector=%0d geometry=%0d,%0d,%0d",received,TM,TN,KL);$fatal(1,"integer/metadata mismatch");end
     received=received+1;
   end
 end
 initial begin
   repeat(25)@(negedge clk);rst=0;cd=0;cv=1;@(posedge clk);while(!cr)@(posedge clk);
   @(negedge clk);cv=0;repeat(2)@(negedge clk);rst=1;repeat(5)@(negedge clk);rst=0;checking=1;
   for(i=0;i<COUNT;i=i+1)begin
     @(negedge clk);cd=0;
     for(j=0;j<(TM+TN)*32;j=j+1)cd[j*8+:8]=(i%5==0)?8'h80:$random(seed);
     for(j=0;j<TM;j=j+1)cd[DX+j*32+:32]=32'h3f000000+i*32+j;
     for(j=0;j<TN;j=j+1)cd[DW+j*16+:16]=16'h0400+i*128+j;
     cd[ROW+:RB]=(i*7)%80;cv=1;@(posedge clk);while(!cr)@(posedge clk);@(negedge clk);cv=0;
   end
   wait(received==COUNT*S);repeat(10)@(negedge clk);
   if(contexts!=COUNT||enqueued!=COUNT*S||(STALL&&(input_stalls==0||output_stalls==0)))$fatal(1,"coverage");
   $display("PASS dense_array TM=%0d TN=%0d KL=%0d contexts=%0d exact_dot_values=%0d vectors=%0d input_stalls=%0d output_stalls=%0d no_stall_context_interval=%0d reset_mid_compute=1 cycles=%0d",TM,TN,KL,contexts,received*PL*2,received,input_stalls,output_stalls,STALL?0:S,cycles);$finish;
 end
 initial begin #2000000;$fatal(1,"watchdog");end
endmodule

