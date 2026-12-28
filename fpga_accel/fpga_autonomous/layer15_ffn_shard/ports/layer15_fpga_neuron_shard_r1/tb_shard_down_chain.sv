`timescale 1ns/1ps

module tb_shard_down_chain;
    reg clk=0;
    always #5 clk=~clk;
    reg rst=1;
    reg load_valid=0,start_valid=0,result_ready=0;
    reg [1087:0] load_words;
    reg [31:0] start_tag;
    wire load_ready,weights_ready,start_ready,group_ready,result_valid,result_error;
    wire [31:0] result_tag;
    wire [127:0] result_values;

    reg group_in_valid=0;
    reg [1023:0] gate_values,up_values;
    reg [31:0] group_tag;
    reg send_to_down=0, fault_ready=0;
    wire group_in_ready,quant_valid,quant_error;
    wire [255:0] quant_activation;
    wire [31:0] quant_scale,quant_tag;
    wire quant_ready = (send_to_down && group_ready) || fault_ready;
    reg [1087:0] weights[0:167];
    reg [2047:0] inputs[0:63];
    reg [287:0] expected_groups[0:63];
    reg [127:0] expected_down[0:7];
    integer groups=0,outputs=0,checks=0;
    integer min_cycles=100000,max_cycles=0;

    shard_swiglu_quantized_group nonlinear(
        .clk(clk),.rst(rst),.in_valid(group_in_valid),.in_ready(group_in_ready),.in_gate(gate_values),.in_up(up_values),.in_tag(group_tag),
        .out_valid(quant_valid),.out_ready(quant_ready),.out_error(quant_error),.out_activation(quant_activation),.out_scale(quant_scale),.out_tag(quant_tag)
    );
    resident_q8_projection down(
        .clk(clk),.rst(rst),.load_valid(load_valid),.load_ready(load_ready),.load_words(load_words),.weights_ready(weights_ready),
        .start_valid(start_valid),.start_ready(start_ready),.start_projection(2'd2),.start_tag(start_tag),
        .group_valid(quant_valid && send_to_down && !quant_error && quant_tag==start_tag),.group_ready(group_ready),
        .group_activation(quant_activation),.group_activation_scale(quant_scale),.result_valid(result_valid),.result_ready(result_ready),
        .result_error(result_error),.result_tag(result_tag),.result_values(result_values)
    );

    task push_group(input [2047:0] item,input [31:0] tag);
        @(negedge clk);
        if(!group_in_ready) $fatal(1,"SwiGLU group credit missing");
        {up_values,gate_values}=item;
        group_tag=tag;
        group_in_valid=1;
        @(negedge clk);group_in_valid=0;
    endtask

    task check_quant_valid(input [287:0] expected,input integer pause);
        wait(quant_valid);#1;
        repeat(pause)begin
            if(!quant_valid || quant_error || quant_tag!==start_tag || {quant_scale,quant_activation}!==expected)
                $fatal(1,"re-quantized feature or tag differs");
            checks=checks+1;
            @(posedge clk);#1;
        end
        @(negedge clk);send_to_down=1;
        do @(posedge clk); while(!quant_ready);
        @(negedge clk);send_to_down=0;
        groups=groups+1;
    endtask

    initial begin
        $readmemh("weights.hex",weights);
        $readmemh("down_chain_inputs.hex",inputs);
        $readmemh("down_chain_groups.hex",expected_groups);
        $readmemh("down_chain_gold.hex",expected_down);
        repeat(3)@(negedge clk);rst=0;
        for(integer g=0;g<168;g=g+1)begin
            @(negedge clk);load_valid=0;
            while(!load_ready)@(negedge clk);
            load_valid=1;load_words=weights[g];
        end
        @(negedge clk);load_valid=0;while(!weights_ready)@(negedge clk);
        for(integer row=0;row<8;row=row+1)begin
            time start_time;
            integer elapsed;
            @(negedge clk);
            if(!start_ready)$fatal(1,"down projection start credit missing");
            start_tag=32'h158bc000|row;
            start_valid=1;
            @(negedge clk);start_valid=0;start_time=$time-5;
            for(integer group=0;group<8;group=group+1)begin
                push_group(inputs[row*8+group],start_tag);
                check_quant_valid(expected_groups[row*8+group],group%2?3:1);
            end
            wait(result_valid);#1;
            elapsed=($time-start_time)/10;
            if(elapsed<min_cycles)min_cycles=elapsed;
            if(elapsed>max_cycles)max_cycles=elapsed;
            repeat(4)begin
                if(!result_valid || result_error || result_tag!==start_tag || result_values!==expected_down[row])
                    $fatal(1,"down result mismatch row %0d actual=%h expected=%h",row,result_values,expected_down[row]);
                @(posedge clk);#1;
            end
            @(negedge clk);result_ready=1;
            @(negedge clk);result_ready=0;
            outputs=outputs+1;
        end
        push_group({inputs[0][2047:32],32'h7fc00000},32'hbadf1000);
        wait(quant_valid);#1;
        if(!quant_error || quant_tag!==32'hbadf1000 || quant_activation!==0 || quant_scale!==0 || result_valid)
            $fatal(1,"bad SwiGLU request escaped the chain");
        @(negedge clk);fault_ready=1;
        @(negedge clk);fault_ready=0;
        $display("SHARD_DOWN_CHAIN_PASS group_transfers=%0d vectors=%0d outputs=32 paused=%0d shortest=%0d longest=%0d",
                 groups,outputs,checks,min_cycles,max_cycles);
        $finish;
    end

    initial begin #2500000; $fatal(1,"down chain simulation deadline"); end
endmodule
