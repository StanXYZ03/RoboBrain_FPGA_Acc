`timescale 1ns/1ps

module tb_resident_q8_projection;
    reg clk=0;
    always #5 clk=~clk;
    reg rst=1,load_valid=0,start_valid=0,group_valid=0,result_ready=0;
    reg [31:0] load_word;
    reg [7:0] start_base;
    reg [6:0] start_groups;
    reg [31:0] start_tag,group_activation_scale;
    reg [255:0] group_activation;
    wire load_ready,weights_ready,start_ready,group_ready,result_valid,result_error;
    wire [31:0] result_tag;
    wire [127:0] result_values;
    reg [1087:0] weight_cases [0:167];
    reg [327:0] requests [0:1343];
    reg [127:0] gold [0:23];
    integer returned=0;
    integer hold_cycles=0;
    integer gate_min_cycles=100000,gate_max_cycles=0;
    integer down_min_cycles=100000,down_max_cycles=0;

    tiled_q8_projection #(.LANES(4), .DEPTH(168)) dut(.*);

    task load_bank;
        for(integer tile=0;tile<168;tile=tile+1) begin
            for(integer word=0;word<34;word=word+1) begin
                @(negedge clk);
                load_word=weight_cases[tile][word*32+:32];
                load_valid=1;
                @(posedge clk);
                while(!load_ready) @(posedge clk);
            end
        end
        @(negedge clk);load_valid=0;
        wait(weights_ready);
        @(negedge clk);
        if(!start_ready || load_ready) $fatal(1,"missing serial weight commit");
    endtask

    task start(input [1:0] projection,input [31:0] tag);
        @(negedge clk);
        if (!start_ready) $fatal(1,"start credit missing");
        start_base=projection==0?0:projection==1?80:projection==2?160:168;
        start_groups=projection<2?80:projection==2?8:1;
        start_tag=tag;
        start_valid=1;
        @(negedge clk);
        start_valid=0;
    endtask

    task group(input [287:0] stimulus);
        while(!group_ready) @(negedge clk);
        {group_activation_scale,group_activation}=stimulus;
        group_valid=1;
        @(negedge clk);
        group_valid=0;
    endtask

    task output_check(input [31:0] tag,input [127:0] gold_values,input integer error,input integer pause);
        wait(result_valid); #1;
        if (result_tag!==tag || result_values!==gold_values || result_error!==error[0])
            $fatal(1,"projection output differs tag=%h got=%h expect=%h error=%b",tag,result_values,gold_values,result_error);
        repeat(pause) begin
            @(posedge clk); #1;
            if (!result_valid || result_tag!==tag || result_values!==gold_values || start_ready)
                $fatal(1,"projection output changed under backpressure");
            hold_cycles=hold_cycles+1;
        end
        @(negedge clk); result_ready=1;
        @(negedge clk); result_ready=0;
        if (result_valid) $fatal(1,"result failed to release");
        wait(start_ready);
        returned=returned+1;
    endtask

    task full_projection(input integer query,input integer projection,input integer pause);
        integer base,count;
        time first_edge;
        integer delta;
        reg [31:0] tag;
        base=query*168+(projection==0?0:projection==1?80:160);
        count=(projection==2)?8:80;
        tag=32'h80b51000 | (query<<4) | projection;
        start(projection[1:0],tag);
        first_edge=$time-5;
        for(integer g=0;g<count;g=g+1) group(requests[base+g][287:0]);
        wait(result_valid);#1;
        delta=($time-first_edge)/10;
        if(projection==2)begin
            if(delta<down_min_cycles)down_min_cycles=delta;
            if(delta>down_max_cycles)down_max_cycles=delta;
        end else begin
            if(delta<gate_min_cycles)gate_min_cycles=delta;
            if(delta>gate_max_cycles)gate_max_cycles=delta;
        end
        output_check(tag,gold[query*3+projection],0,pause);
    endtask

    initial begin
        $readmemh("weights.hex",weight_cases);
        $readmemh("requests.hex",requests);
        $readmemh("projection_gold.hex",gold);
        repeat(3) @(negedge clk); rst=0;
        load_bank();
        for(integer sample=0;sample<8;sample=sample+1)
            for(integer projection=0;projection<3;projection=projection+1)
                full_projection(sample,projection,(sample%2)?4:0);

        start(3,32'h80700000);
        output_check(32'h80700000,128'd0,1,2);
        start(0,32'h80700001);
        group({32'hbf800000,requests[0][255:0]});
        group(requests[1][287:0]);
        output_check(32'h80700001,128'd0,1,3);

        start(0,32'h80600000);
        group(requests[0][287:0]);
        repeat(21) @(negedge clk);
        rst=1;
        repeat(2) @(negedge clk);rst=0;
        repeat(32) begin
            @(posedge clk); #1;
            if(result_valid || start_ready || weights_ready) $fatal(1,"pre-reset reply survived");
        end
        load_bank();
        full_projection(0,0,5);
        $display("RESIDENT_Q8_PROJECTION_PASS true_vectors=24 true_values=96 retired=%0d paused=%0d gate_min=%0d gate_max=%0d down_min=%0d down_max=%0d",
            returned,hold_cycles,gate_min_cycles,gate_max_cycles,down_min_cycles,down_max_cycles);
        $finish;
    end

    initial begin
        #1500000;
        $fatal(1,"projection simulation deadline");
    end
endmodule
