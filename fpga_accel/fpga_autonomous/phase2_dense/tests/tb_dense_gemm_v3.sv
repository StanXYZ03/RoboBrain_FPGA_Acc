`timescale 1ns/1ps
module tb_dense_gemm_v3 #(parameter integer PIPELINED_WRITE=0,STATIC_WEIGHT_BANKS=0);
 reg clk=0;always #2.5 clk=~clk;reg rst=1;
 reg cv=0,rr=0,load_x=1;wire cr,rv;reg[8:0]m=0;reg[13:0]n=0,k=0;
 reg[63:0]key=0,ybase=64'h300010ff0;reg[319:0]bases=0;
 wire[2:0]status;wire hit;wire[63:0]xb,yb,cycles;wire[255:0]wb;
 wire[319:0]araddr;wire[39:0]arlen;wire[14:0]arsize;wire[9:0]arburst;wire[4:0]arvalid,rready;
 reg[4:0]arready=0,rvalid=0,rlast=0;reg[639:0]rdata=0;reg[9:0]rresp=0;
 wire[63:0]awaddr;wire[7:0]awlen;wire[2:0]awsize;wire[1:0]awburst;wire awvalid;
 reg awready=0,wready=0,bvalid=0;reg[1:0]bresp=0;
 wire[127:0]wdata;wire[15:0]wstrb;wire wlast,wvalid,bready;
 dense_gemm_v3 #(.PIPELINED_WRITE(PIPELINED_WRITE),.STATIC_WEIGHT_BANKS(STATIC_WEIGHT_BANKS))dut(clk,rst,cv,cr,m,n,k,load_x,key,bases,ybase,
   rv,rr,status,hit,xb,wb,yb,cycles,araddr,arlen,arsize,arburst,arvalid,arready,rdata,rresp,rlast,rvalid,rready,
   awaddr,awlen,awsize,awburst,awvalid,awready,wdata,wstrb,wlast,wvalid,wready,bresp,bvalid,bready);
 reg[127:0]xm[0:3999],w0[0:15999],w1[0:15999],w2[0:15999],w3[0:15999],gold[0:8999];
 reg[29000:0]gold_context[0:511];
 function automatic[127:0]read_word(input integer port,input integer index);
   case(port)0:read_word=xm[index];1:read_word=w0[index];2:read_word=w1[index];3:read_word=w2[index];4:read_word=w3[index];endcase
 endfunction
 reg[63:0]qa[0:4][0:15];integer ql[0:4][0:15];integer qw[0:4],qr[0:4],qn[0:4],rbeat[0:4];
 integer issued[0:4],returned[0:4],bursts[0:4],expected_reads[0:4];
 integer cyc=0,mode=0,test_id=0,commands=0,verified_words=0,verified_contexts=0;
 integer received=0,write_length=0,write_beat=0,bdelay=0,wbursts=0;
 integer expected_y=0,expected_contexts=0,context_index=0;
 reg write_active=0,compare_y=1,compare_contexts=1,inject_read=0,inject_write=0,stop_w=0;
 reg[31:0]rng=32'h9ba67251;
 reg[4:0]prev_ar=0;reg[319:0]saved_ar=0;reg[39:0]saved_arlen=0;
 reg prev_aw=0,prev_w=0;reg[63:0]saved_aw;reg[7:0]saved_awlen;reg[127:0]saved_w;reg saved_wlast;
 integer p,index;
 always @(negedge clk)begin
   rng={rng[30:0],rng[31]^rng[21]^rng[1]^rng[0]};
   for(integer t=0;t<5;t=t+1)begin
     arready[t]=!rst&&qn[t]<8&&(rng[t*3]||rng[t*3+1]);
     if(rst)rvalid[t]=0;
     else if(!rvalid[t]&&qn[t]>0&&(rng[15+t]||rng[20+t]))begin
       index=(qa[t][qr[t]]-bases[t*64+:64])/16+rbeat[t];
       if(index<0||index>=expected_reads[t])$fatal(1,"read memory extent port=%0d index=%0d",t,index);
       rdata[t*128+:128]=read_word(t,index);rlast[t]=rbeat[t]==ql[t][qr[t]]-1;
       rresp[t*2+:2]=inject_read&&t==2&&returned[t]==0?2'b10:0;rvalid[t]=1;
     end
   end
   awready=!rst&&!write_active&&!bvalid&&bdelay==0&&(rng[2]||rng[3]);
   wready=!rst&&write_active&&!stop_w&&(rng[6]||rng[7]);
   if(rst)bvalid=0;
   else if(bdelay>0)begin bdelay=bdelay-1;if(bdelay==0)begin bvalid=1;bresp=inject_write&&wbursts==1?2'b10:0;end end
 end
 always @(posedge clk)begin
   cyc=cyc+1;if(cyc>110000)$fatal(1,"dense v3 watchdog mode=%0d test=%0d state=%0d gotY=%0d ctx=%0d",mode,test_id,dut.state,received,context_index);
   if(rst)begin
     for(integer t=0;t<5;t=t+1)begin qw[t]=0;qr[t]=0;qn[t]=0;rbeat[t]=0;issued[t]=0;returned[t]=0;bursts[t]=0;end
     received=0;write_length=0;write_beat=0;bdelay=0;write_active=0;wbursts=0;
     context_index=0;prev_ar=0;prev_aw=0;prev_w=0;
   end else begin
     if(cv&&cr)begin
       for(integer t=0;t<5;t=t+1)begin issued[t]=0;returned[t]=0;bursts[t]=0;end
       received=0;wbursts=0;context_index=0;
     end
     for(integer t=0;t<5;t=t+1)begin
       if(prev_ar[t]&&(!arvalid[t]||araddr[t*64+:64]!==saved_ar[t*64+:64]||arlen[t*8+:8]!==saved_arlen[t*8+:8]))$fatal(1,"stalled AR changed port=%0d",t);
       prev_ar[t]=arvalid[t]&&!arready[t];saved_ar[t*64+:64]=araddr[t*64+:64];saved_arlen[t*8+:8]=arlen[t*8+:8];
       if(arvalid[t]&&arready[t])begin
         if(araddr[t*64+:64]!==bases[t*64+:64]+issued[t]*16||arsize[t*3+:3]!=4||arburst[t*2+:2]!=1||arlen[t*8+:8]>=64||
           araddr[t*64+:12]+(arlen[t*8+:8]+1)*16>4096||issued[t]+arlen[t*8+:8]+1>expected_reads[t])
           $fatal(1,"AR boundary/count test=%0d port=%0d issued=%0d expected=%0d",test_id,t,issued[t],expected_reads[t]);
         qa[t][qw[t]]=araddr[t*64+:64];ql[t][qw[t]]=arlen[t*8+:8]+1;qw[t]=(qw[t]+1)%16;qn[t]=qn[t]+1;
         issued[t]=issued[t]+arlen[t*8+:8]+1;bursts[t]=bursts[t]+1;
       end
       if(rvalid[t]&&rready[t])begin
         returned[t]=returned[t]+1;rvalid[t]<=0;
         if(rlast[t])begin qr[t]=(qr[t]+1)%16;qn[t]=qn[t]-1;rbeat[t]=0;end else rbeat[t]=rbeat[t]+1;
       end
     end
     if(prev_aw&&(!awvalid||awaddr!==saved_aw||awlen!==saved_awlen))$fatal(1,"stalled AW changed");
     if(prev_w&&(!wvalid||wdata!==saved_w||wlast!==saved_wlast))$fatal(1,"stalled W changed");
     prev_aw=awvalid&&!awready;saved_aw=awaddr;saved_awlen=awlen;
     prev_w=wvalid&&!wready;saved_w=wdata;saved_wlast=wlast;
     if(awvalid&&awready)begin
       if(awaddr!==ybase+received*16||awsize!=4||awburst!=1||awlen>=64||awaddr[11:0]+(awlen+1)*16>4096||write_active||received+awlen+1>expected_y)
         $fatal(1,"AW boundary/count test=%0d received=%0d",test_id,received);
       write_active=1;write_length=awlen+1;write_beat=0;wbursts=wbursts+1;
     end
     if(wvalid&&wready)begin
       if(wstrb!==16'hffff||wlast!==(write_beat==write_length-1))$fatal(1,"W strobe/last");
       if(compare_y&&wdata!==gold[received])$fatal(1,"F32 mismatch test=%0d word=%0d got=%h expected=%h",test_id,received,wdata,gold[received]);
       received=received+1;write_beat=write_beat+1;
       if(wlast)begin write_active=0;bdelay=5;end
     end
     if(bvalid&&bready)bvalid<=0;
     if(dut.ec_valid&&dut.ec_ready)begin
       if(context_index>=expected_contexts)$fatal(1,"extra context test=%0d",test_id);
       if(compare_contexts&&dut.ec!==gold_context[context_index])$fatal(1,"context join/cache mismatch test=%0d context=%0d",test_id,context_index);
       context_index=context_index+1;
     end
   end
 end
 task automatic fixtures(input integer id);
   integer cx,xwords,w_port_words,ywords;
   begin
     case(id)
       0:begin m=3;n=13;k=128;xwords=27;w_port_words=204;ywords=240;cx=4;end
       1:begin m=70;n=104;k=512;xwords=2520;w_port_words=1632;ywords=3360;cx=224;end
       2:begin m=70;n=96;k=512;xwords=2520;w_port_words=816;ywords=1680;cx=112;end
       3:begin m=1;n=1;k=9728;xwords=684;w_port_words=15504;ywords=240;cx=304;end
       4:begin m=352;n=96;k=128;xwords=3168;w_port_words=204;ywords=8640;cx=144;end
       default:$fatal(1,"fixture id");
     endcase
     $readmemh($sformatf("vectors/case%0d.x.hex",id),xm,0,xwords-1);
     $readmemh($sformatf("vectors/case%0d.w0.hex",id),w0,0,w_port_words-1);
     $readmemh($sformatf("vectors/case%0d.w1.hex",id),w1,0,w_port_words-1);
     $readmemh($sformatf("vectors/case%0d.w2.hex",id),w2,0,w_port_words-1);
     $readmemh($sformatf("vectors/case%0d.w3.hex",id),w3,0,w_port_words-1);
     $readmemh($sformatf("vectors/case%0d.y.hex",id),gold,0,ywords-1);
     $readmemh($sformatf("vectors/case%0d.contexts.hex",id),gold_context,0,cx-1);
     expected_reads[0]=xwords;
     for(integer t=1;t<5;t=t+1)expected_reads[t]=w_port_words;
     expected_y=ywords;expected_contexts=cx;compare_y=1;compare_contexts=1;inject_read=0;inject_write=0;
   end
 endtask
 task automatic launch;
   begin wait(cr);@(negedge clk);cv=1;@(negedge clk);cv=0;end
 endtask
 integer report;
 task automatic finish_request(input integer want_status,input integer want_hit);
   reg[63:0]saved_cycles;
   begin
     wait(rv);@(negedge clk);saved_cycles=cycles;
     if(status!==want_status[2:0]||hit!==want_hit[0]||received!=expected_y||context_index!=expected_contexts)
       $fatal(1,"completion test=%0d status=%0d hit=%0d Y=%0d/%0d context=%0d/%0d",test_id,status,hit,received,expected_y,context_index,expected_contexts);
     for(integer t=0;t<5;t=t+1)begin
       if(issued[t]!=expected_reads[t]||returned[t]!=expected_reads[t]||qn[t]!=0)$fatal(1,"actual read count test=%0d port=%0d",test_id,t);
       if(t>0&&wb[(t-1)*64+:64]!=expected_reads[t]*16)$fatal(1,"reported W bytes");
     end
     if(xb!=expected_reads[0]*16||yb!=expected_y*16)$fatal(1,"reported X/Y bytes");
     repeat(7)begin @(negedge clk);if(!rv||cr||cycles!=saved_cycles||status!=want_status)$fatal(1,"completion not held");end
     $display("PASS dense_v3 test=%0d status=%0d cache_hit=%0d cycles=%0d Ywords=%0d contexts=%0d",test_id,status,hit,cycles,received,context_index);
     $fdisplay(report,"%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d",test_id,status,hit,cycles,xb,wb[63:0],yb,received,context_index);
     commands=commands+1;if(compare_y)verified_words=verified_words+received;
     if(compare_contexts)verified_contexts=verified_contexts+context_index;
     rr=1;@(negedge clk);rr=0;test_id=test_id+1;
   end
 endtask
 task automatic no_io;
   begin for(integer t=0;t<5;t=t+1)expected_reads[t]=0;expected_y=0;expected_contexts=0;end
 endtask
 initial begin
   if(!$value$plusargs("MODE=%d",mode))mode=0;
   report=$fopen("axi_cycles.csv","w");$fdisplay(report,"test,status,cache_hit,cycles,activation_bytes,weight_bytes_each_port,output_bytes,output_words,contexts");
   for(integer t=0;t<5;t=t+1)begin bases[t*64+:64]=64'h200001ff0+t*64'h10000000;expected_reads[t]=0;end
   repeat(6)@(negedge clk);rst=0;
   if(mode==0)begin
     fixtures(0);key=10;load_x=1;launch();finish_request(0,0);
     fixtures(1);key=11;load_x=1;launch();
     // Reserved result queue and upstream AXI must tolerate a stopped sink.
     wait(received>=10);@(negedge clk);stop_w=1;repeat(1500)@(negedge clk);stop_w=0;
     finish_request(0,0);
     fixtures(2);key=11;load_x=0;expected_reads[0]=0;launch();finish_request(0,1);
     key=12;no_io();launch();finish_request(3,0);
     fixtures(0);key=20;load_x=1;xm[0][31:0]=1;
     for(integer t=1;t<5;t=t+1)expected_reads[t]=0;expected_y=0;expected_contexts=0;
     launch();finish_request(2,0);
     load_x=0;no_io();launch();finish_request(3,0);
     // Shape/product/alignment errors perform no AXI accesses.
     fixtures(0);load_x=1;no_io();m=0;launch();finish_request(1,0);
     m=353;launch();finish_request(1,0);m=3;k=129;launch();finish_request(1,0);
     m=352;k=9728;launch();finish_request(1,0);
     fixtures(0);no_io();bases[3:0]=1;launch();finish_request(1,0);bases[3:0]=0;
     bases[63:0]=64'hfffffffffffffff0;launch();finish_request(1,0);bases[63:0]=64'h200001ff0;
     fixtures(0);key=30;load_x=1;w0[48][15:0]=16'h7c00;compare_y=0;compare_contexts=0;
     launch();finish_request(2,0);
     fixtures(0);key=30;load_x=0;expected_reads[0]=0;launch();finish_request(0,1);
     fixtures(0);key=30;load_x=0;expected_reads[0]=0;inject_read=1;
     launch();finish_request(5,1);
     fixtures(0);key=30;load_x=0;expected_reads[0]=0;inject_write=1;
     launch();finish_request(5,1);
     fixtures(1);key=40;load_x=1;launch();repeat(25)@(negedge clk);
     rst=1;repeat(6)@(negedge clk);rst=0;load_x=0;no_io();launch();finish_request(3,0);
   end else if(mode==1)begin fixtures(3);key=50;load_x=1;launch();finish_request(0,0);end
   else if(mode==2)begin fixtures(4);key=60;load_x=1;launch();finish_request(0,0);end
   else $fatal(1,"mode");
   $fclose(report);
   $display("PASS dense_v3 MODE=%0d commands=%0d exact_AXI128_words=%0d exact_contexts=%0d PIPELINED_WRITE=%0d STATIC_WEIGHT_BANKS=%0d",mode,commands,verified_words,verified_contexts,PIPELINED_WRITE,STATIC_WEIGHT_BANKS);$finish;
 end
endmodule
