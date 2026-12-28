`timescale 1ns/1ps
module tb_fullwidth_shared_array_r1;
  reg clk=0; always #5 clk=~clk;
  reg rst=1,operand_reset=1;
  reg qk_read_valid=0; wire qk_read_ready;
  reg [1:0] qk_read_tile=0;
  reg qk_read_group=0;
  reg [3:0] qk_read_rows=0;
  reg [6:0] qk_read_columns=0;
  reg preload_clear=0,preload_x_valid=0,preload_x_group=0,preload_w_valid=0;
  reg [3:0] preload_x_bank=0;
  reg [4:0] preload_w_address=0;
  reg [6:0] preload_w_bank=0;
  reg [287:0] preload_x_data=0;
  reg [271:0] preload_w_data=0;
  wire preload_ready,zero_initialized;
  reg pv_begin_valid=0,pv_resident=1;
  reg [3:0] pv_group=0,pv_read_rows=10;
  reg [2879:0] pv_rows=0;
  reg pv_column_valid=0,pv_column_last=0;
  reg [5:0] pv_column_index=0;
  reg [271:0] pv_column_data=0;
  wire pv_begin_ready,pv_column_ready,pv_fault;
  reg static_mode=0,static_x_write_valid=0,static_w_write_valid=0;
  reg [3:0] static_row_block=0,static_x_write_bank=0,static_x_write_block=0;
  reg [1:0] static_group=0,static_x_write_group=0,static_w_write_group=0;
  reg [287:0] static_x_write_data=0;
  reg [6:0] static_w_write_bank=0;
  reg static_w_write_slot=0;
  reg [271:0] static_w_write_data=0;
  wire static_w_write_ready,array_idle;
  wire [7139:0] pair_data;
  wire pair_valid;
  reg attention_pair_ready=1;
  reg fp_command=0;wire fp_command_ready,fp_pair_ready;
  reg [15:0] fp_command_tag=0;
  wire [3839:0] fp_data;
  wire fp_valid,fp_last,fp_has_data,fp_error;
  reg fp_ready=1;
  wire [6:0] fp_address;
  wire [15:0] fp_tag;
  wire pair_ready=static_mode?fp_pair_ready:attention_pair_ready;
  wire [6359:0] fp_payload;
  genvar p;
  generate for(p=0;p<60;p=p+1)begin:PACK
    assign fp_payload[p*106+:106]=pair_data[p*119+:106];
  end endgenerate
  banked_accumulator_stream #(.PAIRS(60),.MAX_ADDR(128),.AB(7),.DEPTH(128),.AW(7)) static_fp(
     .clk(clk),.rst(rst),.command_valid(fp_command),.command_ready(fp_command_ready),
     .addresses(8'd104),.groups(9'd4),.command_tag(fp_command_tag),
     .data_in(fp_payload),.valid_in(static_mode&&pair_valid),.ready_in(fp_pair_ready),
     .data_out(fp_data),.valid_out(fp_valid),.ready_out(fp_ready),
     .address_out(fp_address),.tag_out(fp_tag),.last_out(fp_last),.has_data_out(fp_has_data),.error_out(fp_error));
  banked_dot_array_live_r1 dut(.*);

  function automatic signed [7:0] xv(input integer kind,row,g,k);
    xv=8'((kind*71+row*29+g*43+k*(11+(row%5)))%256-128);
  endfunction
  function automatic signed [7:0] wv(input integer kind,slot,col,g,k);
    wv=8'((kind*47+slot*101+col*17+g*37+k*(9+(col%7)))%256-128);
  endfunction
  function automatic [31:0] sx(input integer kind,row,g);
    sx=32'h3d000000+32'(kind*523+row*13+g*71);
  endfunction
  function automatic [15:0] sw(input integer kind,slot,col,g);
    sw=16'h3400+16'(kind*121+slot*201+col*3+g*41);
    if(kind==2&&col%19==0)sw=16'h8001+16'(g);
    else if(kind==2&&col%13==0)sw=sw|16'h8000;
  endfunction
  function automatic [287:0] xword(input integer kind,row,g);
    integer k;
    begin
      xword[287:256]=sx(kind,row,g);
      for(k=0;k<32;k=k+1)xword[k*8+:8]=xv(kind,row,g,k);
    end
  endfunction
  function automatic [271:0] wword(input integer kind,slot,col,g);
    integer k;
    begin
      wword[271:256]=sw(kind,slot,col,g);
      for(k=0;k<32;k=k+1)wword[k*8+:8]=wv(kind,slot,col,g,k);
    end
  endfunction

  integer tick=0,submitted=0,retired=0,phase=0,packet_count=0,dots=0;
  integer writes=0,overlap=0,static_commands=0;
  integer first0=0,first1=0,previous_command=0,last_command=0,boundary=0,last_retired=0;
  integer qkind[0:107],qslot[0:107],qblock[0:107],qgroup[0:107],qrows[0:107],qcols[0:107];
  reg [3839:0] fp_gold[0:207];
  reg fp_held=0;
  reg [3865:0] fp_saved;
  integer fp_count=0,first_fp_read=0,last_fp_read=0,fp_wait=0,long_gaps=0,fp_lane;
  reg was_held=0;reg [7139:0] held;
  integer lane,i,j,r,c,k,l,g,kind,slot,a,b,expected_dot;
  reg [118:0] packet;
  reg [31:0] want_sx;
  reg [15:0] want_sw;
  always @(posedge clk)begin
    tick=tick+1;
    if(!rst)begin
      if(fp_held&&(!fp_valid||{fp_data,fp_address,fp_tag,fp_last,fp_has_data,fp_error}!==fp_saved))
        $fatal(1,"held static FP output changed");
      fp_held=fp_valid&&!fp_ready;
      if(fp_held)begin
        fp_saved={fp_data,fp_address,fp_tag,fp_last,fp_has_data,fp_error};fp_wait=fp_wait+1;
      end
      if(fp_valid&&fp_ready)begin
        if(!static_mode||fp_count>=208||fp_error||!fp_has_data||fp_address!==7'(fp_count%104)||
           fp_tag!==((fp_count<104)?16'hffff:16'h0000)||fp_last!==(fp_count%104==103))
          $fatal(1,"FP output control count%0d addr%0d tag%h err%0d",fp_count,fp_address,fp_tag,fp_error);
        if(fp_data!==fp_gold[fp_count])begin
          for(fp_lane=0;fp_lane<120;fp_lane=fp_lane+1)
            if(fp_data[fp_lane*32+:32]!==fp_gold[fp_count][fp_lane*32+:32])
              $fatal(1,"FP output value count%0d lane%0d obs%h exp%h",fp_count,fp_lane,
                     fp_data[fp_lane*32+:32],fp_gold[fp_count][fp_lane*32+:32]);
        end
        if(fp_count==0)first_fp_read=tick;
        last_fp_read=tick;fp_count=fp_count+1;
      end
      if(pv_fault)$fatal(1,"unexpected PV fault");
      if(static_w_write_valid&&static_w_write_ready)begin
        writes=writes+1;
        if(static_commands>0&&static_commands<=52)overlap=overlap+1;
      end
      if(was_held&&(!pair_valid||pair_data!==held))$fatal(1,"stalled output changed");
      was_held=pair_valid&&!pair_ready;
      if(was_held)held=pair_data;
      if(qk_read_valid&&qk_read_ready)begin
        qkind[submitted]=static_mode?2:0;
        qslot[submitted]=int'(qk_read_tile);
        qblock[submitted]=static_mode?int'(static_row_block):0;
        qgroup[submitted]=static_mode?int'(static_group):int'(qk_read_group);
        qrows[submitted]=int'(qk_read_rows);
        qcols[submitted]=int'(qk_read_columns);
        submitted=submitted+1;
        if(static_mode)begin
          static_commands=static_commands+1;
          if(static_commands==1)first0=tick;
          if(static_commands==53)begin first1=tick;boundary=tick-previous_command;end
          if(static_commands>1&&tick-previous_command>8)long_gaps=long_gaps+1;
          previous_command=tick;last_command=tick;
        end
      end
      if(pv_begin_valid&&pv_begin_ready)begin
        qkind[submitted]=1;qslot[submitted]=0;qblock[submitted]=0;qgroup[submitted]=int'(pv_group);
        qrows[submitted]=int'(pv_read_rows);qcols[submitted]=64;
        submitted=submitted+1;
      end
      if(pair_valid&&pair_ready)begin
        if(retired>=submitted)$fatal(1,"unexpected result context");
        kind=qkind[retired];slot=qslot[retired];g=qgroup[retired];
        for(lane=0;lane<60;lane=lane+1)begin
          i=(phase*60+lane)/48;j=(phase*60+lane)%48;
          packet=pair_data[lane*119+:119];
          r=qblock[retired]*10+i;
          if(packet[112:106]!==7'(i)||packet[118:113]!==6'(j))
            $fatal(1,"tag at retired%0d phase%0d lane%0d",retired,phase,lane);
          want_sx=(i<qrows[retired])?sx(kind,r,g):32'd0;
          if(packet[73:42]!==want_sx)$fatal(1,"row scale mismatch");
          for(l=0;l<2;l=l+1)begin
            c=j*2+l;
            want_sw=(c<qcols[retired])?sw(kind,slot,c,g):16'd0;
            if(packet[74+l*16+:16]!==want_sw)$fatal(1,"column scale mismatch");
            expected_dot=0;
            if(i<qrows[retired]&&c<qcols[retired])
              for(k=0;k<32;k=k+1)begin
                a=int'($signed(xv(kind,r,g,k)));b=int'($signed(wv(kind,slot,c,g,k)));
                expected_dot=expected_dot+a*b;
              end
            if($signed(packet[l*21+:21])!==21'(expected_dot))
              $fatal(1,"dot context%0d row%0d column%0d observed%0d expected%0d",retired,r,c,
                     $signed(packet[l*21+:21]),expected_dot);
            dots=dots+1;
          end
        end
        packet_count=packet_count+1;
        if(phase==7)begin
          retired=retired+1;phase=0;
          if(kind==2)last_retired=tick;
        end else phase=phase+1;
      end
    end
    if(tick>5000)$fatal(1,"fixture timeout");
  end

  task automatic static_weight(input integer slot);
    integer g,c;
    begin
      for(g=0;g<4;g=g+1)for(c=0;c<96;c=c+1)begin
        @(negedge clk);
        static_w_write_valid=1;static_w_write_slot=1'(slot);static_w_write_bank=7'(c);
        static_w_write_group=2'(g);static_w_write_data=wword(2,slot,c,g);
        @(posedge clk);while(!static_w_write_ready)@(posedge clk);
      end
      @(negedge clk);static_w_write_valid=0;
    end
  endtask

  task automatic start_fp(input integer slot);
    begin
      @(negedge clk);fp_command=1;fp_command_tag=slot?16'h0000:16'hffff;
      @(posedge clk);while(!fp_command_ready)@(posedge clk);
      @(negedge clk);fp_command=0;
    end
  endtask
  task automatic matrices(input integer slot,columns);
    integer block_id,group_id;
    begin
      for(group_id=0;group_id<4;group_id=group_id+1)
        for(block_id=0;block_id<13;block_id=block_id+1)begin
          @(negedge clk);
          qk_read_valid=1;qk_read_tile=2'(slot);static_row_block=4'(block_id);static_group=2'(group_id);
          qk_read_rows=(block_id==12)?8:10;qk_read_columns=7'(columns);
          @(posedge clk);while(!qk_read_ready)@(posedge clk);
        end
    end
  endtask

  task automatic attention_qk;
    begin
      @(negedge clk);qk_read_valid=1;qk_read_tile=0;qk_read_group=0;qk_read_rows=10;qk_read_columns=96;
      @(posedge clk);while(!qk_read_ready)@(posedge clk);
      @(negedge clk);qk_read_valid=0;
      wait(array_idle);
    end
  endtask

  task automatic attention_pv;
    begin
      @(negedge clk);pv_begin_valid=1;
      @(posedge clk);while(!pv_begin_ready)@(posedge clk);
      @(negedge clk);pv_begin_valid=0;
      wait(array_idle);
    end
  endtask

  integer row,col,k_idx,block_idx,g_idx;
  reg [287:0] payload;
  initial begin
    $readmemh("fp_gold.mem",fp_gold);
    repeat(20)@(negedge clk);
    rst=0;operand_reset=0;preload_clear=1;
    @(negedge clk);preload_clear=0;
    for(row=0;row<10;row=row+1)begin
      preload_x_valid=1;preload_x_bank=4'(row);preload_x_data=xword(0,row,0);
      payload=xword(1,row,0);
      pv_rows[row*256+:256]=payload[255:0];pv_rows[2560+row*32+:32]=payload[287:256];
      @(negedge clk);
    end
    preload_x_valid=0;
    for(col=0;col<96;col=col+1)begin
      preload_w_valid=1;preload_w_bank=7'(col);preload_w_address=0;preload_w_data=wword(0,0,col,0);
      @(negedge clk);
    end
    for(col=0;col<64;col=col+1)begin
      preload_w_bank=7'(col);preload_w_address=8;preload_w_data=wword(1,0,col,0);
      @(negedge clk);
    end
    preload_w_valid=0;
    attention_qk();
    attention_pv();
    @(negedge clk);static_mode=1;
    for(block_idx=0;block_idx<13;block_idx=block_idx+1)
      for(g_idx=0;g_idx<4;g_idx=g_idx+1)
        for(row=0;row<((block_idx==12)?8:10);row=row+1)begin
          static_x_write_valid=1;static_x_write_bank=4'(row);static_x_write_block=4'(block_idx);
          static_x_write_group=2'(g_idx);static_x_write_data=xword(2,block_idx*10+row,g_idx);
          @(negedge clk);
        end
    static_x_write_valid=0;
    static_weight(0);
    fork
      begin
        start_fp(0);matrices(0,96);
        @(negedge clk);qk_read_valid=0;
        start_fp(1);matrices(1,64);
        @(negedge clk);qk_read_valid=0;
      end
      begin
        wait(static_commands==1);
        static_weight(1);
      end
      begin
        wait(fp_valid);@(negedge clk);fp_ready=0;
        repeat(21)@(negedge clk);fp_ready=1;
      end
    join
    wait(array_idle&&fp_count==208);
    @(negedge clk);static_mode=0;
    attention_qk();
    fork
      attention_pv();
      begin
        @(negedge clk);attention_pair_ready=0;
        repeat(26)@(negedge clk);
        attention_pair_ready=1;
      end
    join
    if(submitted!=108||retired!=108||static_commands!=104||writes!=768||overlap!=384)
      $fatal(1,"coverage commands%0d retire%0d static%0d weight%0d overlap%0d",submitted,retired,static_commands,writes,overlap);
    $display("SHARED_ARRAY_STATIC tile0 %0d tile1 %0d windows %0d gaps %0d tail %0d",
             first0,first1,last_command-first0+8,boundary,last_retired-last_command);
    $display("SHARED_ARRAY_PASS commands%0d packets%0d dots%0d write%0d overlap%0d",
             retired,packet_count,dots,writes,overlap);
    if(fp_count!=208||fp_wait!=21)$fatal(1,"missing FP result or pause coverage");
    $display("SHARED_STATIC_FP_PASS packets%0d scalar%0d stalls%0d first%0d final%0d long_gaps%0d",
             fp_count,fp_count*120,fp_wait,first_fp_read,last_fp_read,long_gaps);
    $finish;
  end
endmodule
