`timescale 1ns/1ps

module tb_shard_swiglu;
    reg clk=0;
    always #5 clk=~clk;
    reg rst=1,in_valid=0,out_ready=0;
    reg [31:0] in_gate,in_up,in_tag;
    wire in_ready,out_valid,out_error;
    wire [31:0] out_value,out_tag;
    reg [95:0] cases [0:2047];
    integer retirements=0,stall_cycles=0,minimum=100000,maximum=0;

    shard_swiglu dut(.*);

    task issue_one(input [31:0] gate_value,input [31:0] up_value,input [31:0] tag);
        @(negedge clk);
        while(!in_ready) @(negedge clk);
        in_gate=gate_value;
        in_up=up_value;
        in_tag=tag;
        in_valid=1;
        @(negedge clk);in_valid=0;
    endtask

    task check(input [31:0] gate_value,input [31:0] up_value,input [31:0] expected,input [31:0] tag,
               input integer stalled,input integer bad);
        time issue_time;
        integer latency;
        issue_one(gate_value,up_value,tag);
        issue_time=$time-5;
        wait(out_valid);#1;
        latency=($time-issue_time)/10;
        if(!bad)begin
            if(latency<minimum)minimum=latency;
            if(latency>maximum)maximum=latency;
        end
        if(out_value!==expected || out_tag!==tag || out_error!==bad[0])
            $fatal(1,"SwiGLU value differs tag=%h actual=%h expected=%h",tag,out_value,expected);
        repeat(stalled) begin
            @(posedge clk);#1;
            if(!out_valid || in_ready || out_value!==expected || out_tag!==tag)
                $fatal(1,"SwiGLU stalled response changed");
            stall_cycles=stall_cycles+1;
        end
        @(negedge clk);out_ready=1;
        @(negedge clk);out_ready=0;
        if(out_valid || !in_ready) $fatal(1,"SwiGLU response release");
        retirements=retirements+1;
    endtask

    initial begin
        $readmemh("swiglu_cases.hex",cases);
        repeat(3) @(negedge clk);rst=0;
        for(integer i=0;i<2048;i=i+1)
            check(cases[i][95:64],cases[i][63:32],cases[i][31:0],32'ha1250000|i,(i%127==0)?4:0,0);
        check(32'h7fc00000,32'h3f800000,0,32'hbeef0001,2,1);
        check(32'h3f800000,32'h7f800000,0,32'hbeef0002,2,1);
        issue_one(cases[0][95:64],cases[0][63:32],32'hbeef0003);
        repeat(4) @(negedge clk);
        rst=1;
        repeat(2) @(negedge clk);rst=0;
        repeat(11) begin
            @(posedge clk);#1;
            if(out_valid) $fatal(1,"pre-reset SwiGLU leaked");
        end
        check(cases[1][95:64],cases[1][63:32],cases[1][31:0],32'hbeef0004,1,0);
        $display("SHARD_SWIGLU_PASS real_channels=2048 retired=%0d paused=%0d latency_min=%0d latency_max=%0d",
                 retirements,stall_cycles,minimum,maximum);
        $finish;
    end

    initial begin
        #2000000;
        $fatal(1,"SwiGLU simulation deadline");
    end
endmodule
