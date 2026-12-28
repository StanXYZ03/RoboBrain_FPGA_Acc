`timescale 1ns/1ps
module tb_serialized_abort_r3;
  reg clk=0;
  always #5 clk=~clk;
  reg rst=1,fp32_mode=1,in_valid=0,out_ready=0;
  reg [193:0] request=0;
  wire in_ready,out_valid;
  wire [97:0] result;
  reg [193:0] inputs[0:4095];
  reg [97:0] gold[0:4095];
  scale_pair_compare_r1 dut(.clk(clk),.rst(rst),.fp32_mode(fp32_mode),
    .in_valid(in_valid),.in_ready(in_ready),.out_ready(out_ready),.out_valid(out_valid),.result(result),
    .a(request[193:162]),.w(request[161:130]),.dot(request[129:88]),
    .previous(request[87:24]),.radix(request[23:16]),.in_tag(request[15:0]));

  task automatic launch(input integer index,input [15:0] tag);
    begin
      request={inputs[index][193:16],tag};
      in_valid=1;
      do @(posedge clk); while(!in_ready);
      @(negedge clk);in_valid=0;
    end
  endtask

  task automatic response(input integer index,input [15:0] tag);
    begin
      do @(posedge clk); while(!out_valid);
      if(result!=={tag,gold[index][81:0]}) $fatal(1,"post-reset or mode-switch identity/value mismatch");
      @(negedge clk);
    end
  endtask

  task automatic reset_and_switch(input reg new_mode);
    begin
      rst=1;
      repeat(2)@(negedge clk);
      if(out_valid||in_ready) $fatal(1,"transaction exposed during reset");
      fp32_mode=new_mode;
      rst=0;
    end
  endtask

  initial begin
    $readmemh("pair_input.mem",inputs);
    $readmemh("pair_gold.mem",gold);
    repeat(25) @(negedge clk);
    rst=0;
    launch(2048,16'h1234);
    reset_and_switch(1'b0);  // The upper FP32 half had not been issued.
    out_ready=1;
    launch(1,16'hfffe);
    response(1,16'hfffe);

    fp32_mode=1;
    out_ready=0;
    launch(2049,16'h9876);
    do @(posedge clk); while(!out_valid);
    @(negedge clk);
    repeat(9)begin
      if(!out_valid||result!=={16'h9876,gold[2049][81:0]}) $fatal(1,"paused completed pair changed");
      @(negedge clk);
    end
    reset_and_switch(1'b1);  // Discard the already joined, unretired pair.
    out_ready=1;
    launch(2050,16'hffff);
    response(2050,16'hffff);
    launch(2051,16'h0000);
    response(2051,16'h0000);

    fp32_mode=0;
    launch(2,16'h0001);
    response(2,16'h0001);
    repeat(38)begin
      @(posedge clk);
      if(out_valid) $fatal(1,"stale transaction after reset or drain");
    end
    $display("SERIAL_PAIR_RESTART_PASS interrupted_second=1 cancelled_held=1 paused=9 wrapped_tag=1 modes=2");
    $finish;
  end
  initial #20000 $fatal(1,"serialized restart timed out");
endmodule
