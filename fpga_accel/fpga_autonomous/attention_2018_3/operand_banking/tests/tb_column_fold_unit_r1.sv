`timescale 1ns/1ps
module tb_column_fold_unit_r1;
 reg clk=0;always #2.5 clk=~clk;
 reg rst=1,operand_reset=1;
 reg qk_read_valid=0;wire qk_read_ready;reg[1:0]qk_read_tile=0;
 reg qk_read_group=0;reg[3:0]qk_read_rows=0;reg[6:0]qk_read_columns=96;
 reg preload_clear=0,preload_x_valid=0,preload_x_group=0,preload_w_valid=0;
 reg[3:0]preload_x_bank=0,preload_w_address=0;
 reg[287:0]preload_x_data=0;reg[6:0]preload_w_bank=0;reg[271:0]preload_w_data=0;
 wire preload_ready,zero_initialized;
 wire[7139:0]pair_data;wire pair_valid;reg pair_ready=0;
 reg pv_begin_valid=0;wire pv_begin_ready;reg[2879:0]pv_rows=0;reg[3:0]pv_read_rows=0;
 reg pv_column_valid=0;wire pv_column_ready;reg[5:0]pv_column_index=0;
 reg[271:0]pv_column_data=0;reg pv_column_last=0;wire pv_fault;
 banked_dot_array_live_r1 dut(.*);
 integer cycle=0,pattern=0,fd;
 reg stall_all=0;
 integer mode_q[0:127],group_q[0:127],rows_q[0:127],cols_q[0:127],pattern_q[0:127],accept_q[0:127];
 integer queue_write=0,queue_read=0,expected_phase=0;
 integer lifetime_accepts=0,lifetime_packets=0,completed_contexts=0;
 reg held=0;reg[7139:0]held_data;
 function automatic signed[7:0]xbyte(input integer p,r,g,k);
  integer value;
  begin
   if(p==0)case(r%4)0:value=-128;1:value=127;2:value=-1;default:value=0;endcase
   else value=((r*17+g*31+k*7)%256)-128;
   xbyte=value;
  end
 endfunction
 function automatic signed[7:0]wbyte(input integer p,c,g,k);
  integer value;
  begin
   if(p==0)case(c%4)0:value=-128;1:value=127;2:value=0;default:value=-1;endcase
   else value=((c*19+g*43+k*11)%256)-128;
   wbyte=value;
  end
 endfunction
 function automatic signed[7:0]pbyte(input integer r,k);begin pbyte=(r*3+k*5)%128;end endfunction
 function automatic signed[7:0]vbyte(input integer c,k);begin vbyte=((c*29+k*13)%256)-128;end endfunction
 function automatic[31:0]xs(input integer r,g);begin xs=32'h3f000000+r*32768+g*65536;end endfunction
 function automatic[15:0]ws(input integer c,g);begin ws=16'h3000+c*3+g*256;end endfunction
 function automatic[31:0]ps(input integer r);begin ps=32'h3e800000+r*4096;end endfunction
 function automatic[15:0]vs(input integer c);begin vs=16'h3400+c*3;end endfunction
 always @(negedge clk)pair_ready=!rst&&!stall_all&&(cycle%17>=6);
 always @(posedge clk)begin:CHECK
  integer m,g,nr,nc,pat,cell_index,row,col,k,lane,actual,expected,ax,bw;
  reg[118:0]packet;reg[31:0]as;reg[15:0]bs;
  cycle=cycle+1;
  if(cycle>20000)$fatal(1,"array unit watchdog");
  if(rst)begin queue_write=0;queue_read=0;expected_phase=0;held<=0;end
  else begin
   if(pv_fault)$fatal(1,"unexpected private PV fault");
   if(qk_read_valid&&qk_read_ready)begin
    mode_q[queue_write]=0;group_q[queue_write]=qk_read_group;rows_q[queue_write]=qk_read_rows;
    cols_q[queue_write]=qk_read_columns;pattern_q[queue_write]=pattern;accept_q[queue_write]=cycle;
    queue_write=queue_write+1;lifetime_accepts=lifetime_accepts+1;
   end
   if(pv_column_valid&&pv_column_ready&&pv_column_last)begin
    mode_q[queue_write]=1;group_q[queue_write]=0;rows_q[queue_write]=pv_read_rows;
    cols_q[queue_write]=64;pattern_q[queue_write]=pattern;accept_q[queue_write]=cycle;
    queue_write=queue_write+1;lifetime_accepts=lifetime_accepts+1;
   end
   if(held&&(!pair_valid||pair_data!==held_data))$fatal(1,"private pair changed during backpressure");
   held<=pair_valid&&!pair_ready;if(pair_valid&&!pair_ready)held_data<=pair_data;
   if(pair_valid&&pair_ready)begin
    if(queue_read>=queue_write)$fatal(1,"output without accepted context");
    m=mode_q[queue_read];g=group_q[queue_read];nr=rows_q[queue_read];nc=cols_q[queue_read];pat=pattern_q[queue_read];
    for(integer i=0;i<60;i=i+1)begin
     cell_index=expected_phase*60+i;row=cell_index/48;col=(cell_index%48)*2;packet=pair_data[i*119+:119];
     if(packet[112:106]!==7'(row)||packet[118:113]!==6'(col/2))$fatal(1,"logical packet tag order");
     as=row<nr?(m?ps(row):xs(row,g)):0;
     if(packet[73:42]!==as)$fatal(1,"row scale mismatch");
     for(lane=0;lane<2;lane=lane+1)begin
      bs=(col+lane)<nc?(m?vs(col+lane):ws(col+lane,g)):0;
      if(packet[74+lane*16+:16]!==bs)$fatal(1,"column scale mismatch");
      expected=0;
      if(row<nr&&(col+lane)<nc)for(k=0;k<32;k=k+1)begin
       ax=m?$signed(pbyte(row,k)):$signed(xbyte(pat,row,g,k));
       bw=m?$signed(vbyte(col+lane,k)):$signed(wbyte(pat,col+lane,g,k));
       expected=expected+ax*bw;
      end
      actual=$signed(packet[lane*21+:21]);
      if(actual!==expected)$fatal(1,"dot mismatch context%0d phase%0d row%0d col%0d got%0d expected%0d",queue_read,expected_phase,row,col+lane,actual,expected);
     end
    end
    lifetime_packets=lifetime_packets+1;
    if(expected_phase==7)begin
     $fdisplay(fd,"C %0d %0d %0d %0d %0d %0d %0d",completed_contexts,m,nr,nc,accept_q[queue_read],cycle,cycle-accept_q[queue_read]);
     completed_contexts=completed_contexts+1;queue_read=queue_read+1;expected_phase=0;
    end else expected_phase=expected_phase+1;
   end
  end
 end
 task automatic reset_array;
  begin
   @(negedge clk);rst=1;operand_reset=1;qk_read_valid=0;pv_begin_valid=0;pv_column_valid=0;
   preload_x_valid=0;preload_w_valid=0;preload_clear=0;
   repeat(4)@(negedge clk);rst=0;operand_reset=0;
   @(negedge clk);preload_clear=1;
   @(negedge clk);preload_clear=0;
   wait(zero_initialized);
  end
 endtask
 task automatic load_qk;
  reg[287:0]qword;reg[271:0]kword;
  begin
   for(integer r=0;r<10;r=r+1)for(integer g=0;g<2;g=g+1)begin
    qword=0;for(integer k=0;k<32;k=k+1)qword[k*8+:8]=xbyte(pattern,r,g,k);qword[287:256]=xs(r,g);
    @(negedge clk);preload_x_valid=1;preload_x_bank=4'(r);preload_x_group=1'(g);preload_x_data=qword;
    @(posedge clk);while(!preload_ready)@(posedge clk);
    @(negedge clk);preload_x_valid=0;
   end
   for(integer c=0;c<96;c=c+1)for(integer g=0;g<2;g=g+1)begin
    kword=0;for(integer k=0;k<32;k=k+1)kword[k*8+:8]=wbyte(pattern,c,g,k);kword[271:256]=ws(c,g);
    @(negedge clk);preload_w_valid=1;preload_w_bank=7'(c);preload_w_address=4'(g);preload_w_data=kword;
    @(posedge clk);while(!preload_ready)@(posedge clk);
    @(negedge clk);preload_w_valid=0;
   end
  end
 endtask
 task automatic issue_qk(input integer nr,nc,g);
  begin
   @(negedge clk);qk_read_valid=1;qk_read_rows=4'(nr);qk_read_columns=7'(nc);qk_read_group=1'(g);
   @(posedge clk);while(!qk_read_ready)@(posedge clk);
   @(negedge clk);qk_read_valid=0;
  end
 endtask
 task automatic issue_pv(input integer nr);
  begin
   @(negedge clk);pv_rows=0;pv_read_rows=4'(nr);
   for(integer r=0;r<10;r=r+1)begin
    for(integer k=0;k<32;k=k+1)pv_rows[r*256+k*8+:8]=pbyte(r,k);
    pv_rows[2560+r*32+:32]=ps(r);
   end
   pv_begin_valid=1;@(posedge clk);while(!pv_begin_ready)@(posedge clk);
   @(negedge clk);pv_begin_valid=0;
   for(integer c=0;c<64;c=c+1)begin
    pv_column_valid=1;pv_column_index=6'(c);pv_column_last=c==63;
    for(integer k=0;k<32;k=k+1)pv_column_data[k*8+:8]=vbyte(c,k);
    pv_column_data[271:256]=vs(c);
    @(posedge clk);while(!pv_column_ready)@(posedge clk);
    @(negedge clk);
   end
   pv_column_valid=0;pv_column_last=0;
  end
 endtask
 initial begin
  fd=$fopen("context_cycles.tsv","w");
  for(integer p=0;p<2;p=p+1)begin
   pattern=p;reset_array();load_qk();
   for(integer n=0;n<12;n=n+1)issue_qk(1+n%10,32*(1+n%3),n%2);
   issue_pv(1);issue_pv(5);issue_pv(10);
   issue_qk(10,96,0);issue_qk(2,32,1);issue_qk(7,64,0);
   wait(completed_contexts==(p+1)*18);repeat(5)@(negedge clk);
  end
  // Cancel three full reservations under output backpressure, then recover.
  stall_all=1;issue_qk(10,96,0);issue_qk(10,96,1);issue_qk(10,96,0);
  repeat(60)@(negedge clk);
  reset_array();stall_all=0;load_qk();issue_qk(10,96,1);
  wait(completed_contexts==37);repeat(10)@(negedge clk);
  if(lifetime_accepts!=40||lifetime_packets!=296||pair_valid)$fatal(1,"unit final coverage %0d %0d",lifetime_accepts,lifetime_packets);
  $display("PASS_COLUMN_FOLD_ARRAY_UNIT accepts%0d completed%0d packets%0d cycles%0d",lifetime_accepts,completed_contexts,lifetime_packets,cycle);
  $fclose(fd);$finish;
 end
endmodule
