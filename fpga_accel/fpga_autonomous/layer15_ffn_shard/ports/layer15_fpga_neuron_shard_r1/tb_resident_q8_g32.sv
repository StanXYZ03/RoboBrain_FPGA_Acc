`timescale 1ns/1ps

module tb_resident_q8_g32;
    reg clk=0;
    always #5 clk=~clk;
    reg rst=1,load_valid=0,req_valid=0,result_ready=0;
    reg [1087:0] load_words;
    reg [7:0] req_address;
    reg [31:0] req_tag,req_activation_scale;
    reg [255:0] req_activation;
    wire load_ready,weights_ready,req_ready,result_valid,result_bad_address;
    wire [31:0] result_tag,result_activation_scale;
    wire [63:0] result_weight_scales;
    wire [83:0] result_dots;
    wire [211:0] response = {result_tag,result_activation_scale,result_weight_scales,result_dots};
    reg [1087:0] weight_cases [0:167];
    reg [327:0] requests [0:1343];
    reg [211:0] gold [0:1343];
    integer stalled_cycles=0, transactions=0;
    integer fastest=10000, slowest=0;

    resident_q8_g32 dut(.*);

    task load_bank(input integer corner);
        for (integer group=0; group<168; group=group+1) begin
            @(negedge clk);
            if (!load_ready || req_ready) $fatal(1,"early commit at group %0d",group);
            load_valid=1;
            load_words=(corner && group==0) ? {4{{32{8'h80}},16'h3c00}} : weight_cases[group];
        end
        @(negedge clk);
        load_valid=0;
        if (load_ready || !req_ready || !weights_ready) $fatal(1,"bank not committed");
    endtask

    task issue(input [327:0] stimulus);
        @(negedge clk);
        if (!req_ready) $fatal(1,"request lacks credit");
        {req_tag,req_address,req_activation_scale,req_activation}=stimulus;
        req_valid=1;
        @(negedge clk);
        req_valid=0;
    endtask

    task check(input [327:0] stimulus,input [211:0] expected,input integer stall,input integer bad);
        time issued;
        integer delay_cycles;
        issue(stimulus);
        issued=$time-5;
        wait(result_valid);
        #1;
        delay_cycles=($time-issued)/10;
        if (!bad) begin
            if (delay_cycles<fastest) fastest=delay_cycles;
            if (delay_cycles>slowest) slowest=delay_cycles;
        end
        if (response!==expected || result_bad_address!==bad[0])
            $fatal(1,"response differs tag=%h actual=%h expected=%h bad=%b",stimulus[327:296],response,expected,result_bad_address);
        repeat(stall) begin
            @(posedge clk); #1;
            if (!result_valid || req_ready || response!==expected) $fatal(1,"stalled response changed");
            stalled_cycles=stalled_cycles+1;
        end
        @(negedge clk); result_ready=1;
        @(posedge clk); #1;
        if (result_valid) $fatal(1,"duplicate response after consume");
        @(negedge clk); result_ready=0;
        transactions=transactions+1;
    endtask

    initial begin
        $readmemh("weights.hex",weight_cases);
        $readmemh("requests.hex",requests);
        $readmemh("gold.hex",gold);
        repeat(3) @(negedge clk);
        rst=0;
        load_bank(0);
        for(integer sample=0;sample<1344;sample=sample+1)
            check(requests[sample],gold[sample],(sample%71==0)?3:0,0);
        check({32'hbad30001,8'hff,32'h11223344,256'h0},{32'hbad30001,32'h11223344,148'd0},2,1);

        issue(requests[0]);
        repeat(4) @(negedge clk);
        rst=1;
        repeat(2) @(negedge clk);
        rst=0;
        repeat(20) begin
            @(posedge clk); #1;
            if (result_valid || req_ready || weights_ready) $fatal(1,"stale weight or reply after reset");
        end
        load_bank(1);
        check({32'hffff0001,8'h00,32'h3f800000,{32{8'h80}}},
              {32'hffff0001,32'h3f800000,{4{16'h3c00}},{4{21'h080000}}},8,0);
        check(requests[1],gold[1],1,0);
        $display("RESIDENT_Q8_G32_PASS actual_groups=1344 actual_dots=5376 transactions=%0d stall_cycles=%0d shortest=%0d longest=%0d",transactions,stalled_cycles,fastest,slowest);
        $finish;
    end

    initial begin
        #1000000;
        $fatal(1,"simulation deadline");
    end
endmodule
