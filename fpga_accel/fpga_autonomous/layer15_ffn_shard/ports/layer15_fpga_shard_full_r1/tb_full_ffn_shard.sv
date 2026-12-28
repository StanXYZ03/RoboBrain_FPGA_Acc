`timescale 1ns/1ps

module tb_full_ffn_shard #(
    parameter integer LANES=64
);
    localparam integer DOWN_TILES=2560/LANES;
    localparam integer TILE_BITS=$clog2(DOWN_TILES);
    localparam integer DEPTH=2*(256/LANES)*80+DOWN_TILES*8;
    reg clk=0;
    always #5 clk=~clk;
    reg rst=1,load_valid=0,start_valid=0,in_valid=0,out_ready=0;
    reg [LANES*272-1:0] load_words;
    reg [31:0] start_tag,in_tag,in_scale;
    reg [6:0] in_group;
    reg [255:0] in_activation;
    wire load_ready,weights_ready,start_ready,in_ready,out_valid,out_last,out_error;
    wire [31:0] out_tag;
    wire [TILE_BITS-1:0] out_tile;
    wire [LANES*32-1:0] out_data;
    reg [LANES*272-1:0] weights [0:DEPTH-1];
    reg [287:0] row_input [0:159];
    reg [8191:0] gate_gold [0:1],up_gold [0:1];
    reg [287:0] quant_gold [0:15];
    reg [LANES*32-1:0] down_gold [0:2*DOWN_TILES-1];
    integer normal_requests=0,fault_requests=0,values_checked=0,pauses=0;
    integer load_cycles=0;

    full_ffn_shard #(.LANES(LANES)) dut(.*);

    task load_bank;
        time beginning;
        beginning=$time;
        for(integer i=0;i<DEPTH;i=i+1)begin
            @(negedge clk);load_valid=0;
            while(!load_ready)@(negedge clk);
            if(start_ready || weights_ready)$fatal(1,"weight commit occurred before the last bank write");
            load_words=weights[i];load_valid=1;
        end
        @(negedge clk);load_valid=0;
        while(!weights_ready)@(negedge clk);
        if(!start_ready || load_ready)$fatal(1,"weight arena did not enter read-only service");
        load_cycles=($time-beginning)/10;
    endtask

    task open_request(input [31:0] tag);
        @(negedge clk);
        if(!start_ready)$fatal(1,"row start credit missing");
        start_tag=tag;start_valid=1;
        @(negedge clk);start_valid=0;
    endtask

    task feed_group(input [31:0] tag,input [6:0] group_no,input [287:0] data);
        while(!in_ready)@(negedge clk);
        in_tag=tag;in_group=group_no;{in_scale,in_activation}=data;in_valid=1;
        @(negedge clk);in_valid=0;
    endtask

    task compare_row(input integer row,input [31:0] tag,input integer stress_pause);
        time started;
        integer to_first,to_last;
        open_request(tag);started=$time-5;
        for(integer g=0;g<80;g=g+1)begin
            if(stress_pause && g%19==0) repeat(2)@(negedge clk);
            feed_group(tag,g[6:0],row_input[row*80+g]);
        end
        wait(dut.state==dut.ACT_START);#1;
        if(dut.gate_values!==gate_gold[row] || dut.up_values!==up_gold[row])
            $fatal(1,"full gate/up values differ at tag %h",tag);
        wait(dut.state==dut.PROJ_START && dut.phase==dut.DOWN);#1;
        for(integer g=0;g<8;g=g+1)if(dut.activated[g]!==quant_gold[row*8+g])
            $fatal(1,"full SwiGLU/G32 output differs at tag %h group %0d",tag,g);
        for(integer t=0;t<DOWN_TILES;t=t+1)begin
            wait(out_valid);#1;
            if(t==0)to_first=($time-started)/10;
            if(t==DOWN_TILES-1)to_last=($time-started)/10;
            if(out_error || out_tag!==tag || out_tile!==t[TILE_BITS-1:0] || out_last!==(t==DOWN_TILES-1) ||
               out_data!==down_gold[row*DOWN_TILES+t])$fatal(1,"down tile mismatch tag=%h tile=%0d",tag,t);
            if(stress_pause && t%13==0)repeat(5)begin
                @(posedge clk);#1;
                if(!out_valid || start_ready || out_tag!==tag || out_tile!==t[TILE_BITS-1:0] || out_data!==down_gold[row*DOWN_TILES+t])
                    $fatal(1,"down tile or identity changed under backpressure");
                pauses=pauses+1;
            end
            @(negedge clk);out_ready=1;
            @(negedge clk);out_ready=0;
            values_checked=values_checked+LANES;
        end
        if(!start_ready || out_valid)$fatal(1,"request did not release after the transaction's last tile");
        normal_requests=normal_requests+1;
        $display("FULL_SHARD_ROW row=%0d tag=%h first=%0d last=%0d",row,tag,to_first,to_last);
    endtask

    task reject(input [31:0] tag,input [31:0] bad_tag,input [6:0] bad_index);
        open_request(tag);
        feed_group(bad_tag,bad_index,row_input[0]);
        wait(out_valid);#1;
        if(!out_error || !out_last || out_tag!==tag || out_data!==0 || in_ready)
            $fatal(1,"bad input group did not produce an isolated failure");
        repeat(3)@(posedge clk);
        @(negedge clk);out_ready=1;
        @(negedge clk);out_ready=0;
        if(!start_ready || out_valid)$fatal(1,"bad request still owns the service");
        fault_requests=fault_requests+1;
    endtask

    initial begin
        $readmemh("weights.hex",weights);
        $readmemh("input_g32.hex",row_input);
        $readmemh("gate_gold.hex",gate_gold);
        $readmemh("up_gold.hex",up_gold);
        $readmemh("quant_gold.hex",quant_gold);
        $readmemh("down_gold.hex",down_gold);
        repeat(3)@(negedge clk);rst=0;
        load_bank();
        compare_row(0,32'hffffffff,0);
        reject(32'hfaa00001,32'hfaa00002,0);
        reject(32'hfaa00002,32'hfaa00002,1);
        compare_row(1,32'h00000000,1);

        open_request(32'h800100ff);
        for(integer g=0;g<80;g=g+1)feed_group(32'h800100ff,g[6:0],row_input[g]);
        repeat(32)@(negedge clk);
        rst=1;
        repeat(2)@(negedge clk);rst=0;
        repeat(32)begin
            @(posedge clk);#1;
            if(out_valid || start_ready || weights_ready)$fatal(1,"request or weight epoch survived reset");
        end
        load_bank();
        compare_row(0,32'h80020000,0);
        $display("FULL_FPGA_SHARD_PASS lanes=%0d rows=%0d failures=%0d down_values=%0d hold_cycles=%0d load_cycles=%0d",
            LANES,normal_requests,fault_requests,values_checked,pauses,load_cycles);
        $finish;
    end

    initial begin #8000000; $fatal(1,"complete shard test deadline");end
endmodule
