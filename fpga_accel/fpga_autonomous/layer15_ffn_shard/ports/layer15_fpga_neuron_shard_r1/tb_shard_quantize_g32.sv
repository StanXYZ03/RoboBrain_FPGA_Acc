`timescale 1ns/1ps

module tb_shard_quantize_g32;
    reg clk=0;
    always #5 clk=~clk;
    reg rst=1,in_valid=0,out_ready=0;
    reg [1023:0] in_values;
    reg [31:0] in_tag;
    wire in_ready,out_valid,out_error;
    wire [255:0] out_q8;
    wire [31:0] out_scale,out_tag;
    reg [1023:0] cases[0:703];
    reg [287:0] gold[0:703];
    integer retired=0,paused=0,shortest=10000,longest=0;

    shard_quantize_g32 dut(.*);

    task issue(input [1023:0] data,input [31:0] tag);
        @(negedge clk);
        while(!in_ready) @(negedge clk);
        in_values=data;
        in_tag=tag;
        in_valid=1;
        @(negedge clk);in_valid=0;
    endtask

    task compare(input [1023:0] data,input [287:0] expected,input [31:0] tag,input integer pause,input integer error);
        time started;
        integer cycles;
        issue(data,tag);started=$time-5;
        wait(out_valid);#1;
        cycles=($time-started)/10;
        if(!error && expected!=0)begin
            if(cycles<shortest)shortest=cycles;
            if(cycles>longest)longest=cycles;
        end
        if(out_tag!==tag || {out_scale,out_q8}!==expected || out_error!==error[0])
            $fatal(1,"Q8 group differs tag=%h result=%h/%h expected=%h err=%b",tag,out_scale,out_q8,expected,out_error);
        repeat(pause)begin
            @(posedge clk);#1;
            if(!out_valid || in_ready || out_tag!==tag || {out_scale,out_q8}!==expected)
                $fatal(1,"Q8 group changed while paused");
            paused=paused+1;
        end
        @(negedge clk);out_ready=1;
        @(negedge clk);out_ready=0;
        if(out_valid || !in_ready) $fatal(1,"Q8 response not released");
        retired=retired+1;
    endtask

    initial begin
        $readmemh("quant_groups.hex",cases);
        $readmemh("quant_groups_gold.hex",gold);
        repeat(3) @(negedge clk);rst=0;
        for(integer i=0;i<704;i=i+1)
            compare(cases[i],gold[i],32'hb1070000|i,(i%47==0)?3:0,0);
        compare(0,0,32'ha0000001,4,0);
        compare({992'd0,32'h7fc00000},0,32'ha0000002,2,1);
        issue(cases[0],32'ha0000003);
        repeat(14) @(negedge clk);
        rst=1;
        repeat(2) @(negedge clk);rst=0;
        repeat(20)begin
            @(posedge clk);#1;
            if(out_valid) $fatal(1,"stale quant result after reset");
        end
        compare(cases[1],gold[1],32'ha0000004,3,0);
        $display("SHARD_QUANT_G32_PASS groups=704 bytes=22528 retired=%0d paused=%0d min=%0d max=%0d",retired,paused,shortest,longest);
        $finish;
    end

    initial begin
        #1500000;
        $fatal(1,"Q8 simulation deadline");
    end
endmodule
