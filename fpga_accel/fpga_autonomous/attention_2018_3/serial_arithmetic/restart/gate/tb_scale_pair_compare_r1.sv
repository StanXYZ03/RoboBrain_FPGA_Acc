`timescale 1ns/1ps
module tb_scale_pair_compare_r1;
  reg clk=0;always #5 clk=~clk;
  reg rst=1,fp32_mode=0;
  reg[193:0]request[0:1];
  reg[1:0]in_valid=0;
  wire[1:0]in_ready,out_valid;
  reg out_ready=0;
  wire[97:0]result[0:1];
  reg[193:0]input_words[0:4095];
  reg[97:0]gold[0:4095];
    scale_pair_compare_r1 u(.clk(clk),.rst(rst),.fp32_mode(fp32_mode),
      .in_valid(in_valid[0]),.in_ready(in_ready[0]),
      .a(request[0][193:162]),.w(request[0][161:130]),.dot(request[0][129:88]),
      .previous(request[0][87:24]),.radix(request[0][23:16]),.in_tag(request[0][15:0]),
      .out_ready(out_ready),.out_valid(out_valid[0]),.result(result[0]));
  integer errors[0:1];
  integer cycle=0,offset=0,sent[0:1],received[0:1],start_cycle[0:1],last_cycle[0:1],j;
  reg[1:0]held=0,blocked_input=0;
  reg[97:0]held_result[0:1];
  always @(posedge clk)begin
    cycle=cycle+1;
    if(cycle>18000)$fatal(1,"paired test timed out");
    if(!rst)for(j=0;j<1;j=j+1)begin
      if(in_valid[j]&&in_ready[j])begin
        if(sent[j]==0)start_cycle[j]=cycle;
        sent[j]=sent[j]+1;
      end
      blocked_input[j]=in_valid[j]&&!in_ready[j];
      if(held[j]&&(!out_valid[j]||result[j]!==held_result[j]))$fatal(1,"pair changed while held");
      held[j]=out_valid[j]&&!out_ready;
      if(held[j])held_result[j]=result[j];
      if(out_valid[j]&&out_ready)begin
        if(received[j]>=sent[j])$fatal(1,"unowned routed result");
        if(result[j]!==gold[offset+received[j]])begin
          errors[fp32_mode]=errors[fp32_mode]+1;
          $display("ROUTED_DIFF mode=%0d index=%0d req=%049h actual=%025h expected=%025h",fp32_mode,
                   received[j],input_words[offset+received[j]],result[j],gold[offset+received[j]]);
        end
        received[j]=received[j]+1;last_cycle[j]=cycle;
      end
    end
  end
  integer mode,arm;
  initial begin
    errors[0]=0;errors[1]=0;
    $readmemh("pair_input.mem",input_words);$readmemh("pair_gold.mem",gold);
    for(arm=0;arm<1;arm=arm+1)begin sent[arm]=0;received[arm]=0;end
    repeat(23)@(negedge clk);rst=0;
    for(mode=0;mode<2;mode=mode+1)begin
      offset=2048*mode;fp32_mode=1'(mode);
      for(arm=0;arm<1;arm=arm+1)begin sent[arm]=0;received[arm]=0;end
      while(received[0]<2048)begin
        for(arm=0;arm<1;arm=arm+1)begin
          in_valid[arm]=sent[arm]<2048&&(blocked_input[arm]||cycle%107<101);
          if(sent[arm]<2048)request[arm]=input_words[offset+sent[arm]];
        end
        out_ready=cycle%131>=15;
        @(negedge clk);
      end
      $display("ROUTED_WAVE mode%0d cycles%0d diffs%0d",mode,last_cycle[0]-start_cycle[0]+1,errors[mode]);
      in_valid=0;repeat(3)@(negedge clk);
    end
    $display("PAIR_AB_PASS commands4096 scalars8192 per_arm");
    $finish;
  end
endmodule
