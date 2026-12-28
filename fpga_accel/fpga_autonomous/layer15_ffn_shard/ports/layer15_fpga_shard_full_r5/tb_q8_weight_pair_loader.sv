`timescale 1ns/1ps
module tb_q8_weight_pair_loader;
    localparam WORDS=522240, PAIR_WRITES=245760;
    reg clk=0;
    always #5 clk=~clk;
    reg rst=1, word_valid=0;
    reg [31:0] word_data;
    wire word_ready, write_valid, weights_ready;
    wire [4:0] write_pair;
    wire [9:0] tile_address;
    wire [2:0] write_beat;
    wire [33:0] even_lane, odd_lane;
    reg [31:0] words [0:WORDS-1];
    reg [17407:0] tiles [0:959];
    integer accepted=0, writes=0, cycles=0;
    reg checking=0;
    q8_weight_pair_loader dut(.*);

    function automatic [33:0] expected(input [271:0] lane, input integer beat);
        reg [15:0] scale;
        reg [255:0] components;
        begin
            scale=lane[15:0];
            components=lane[271:16];
            expected={scale[beat*2+:2],components[(beat+24)*8+:8],components[(beat+16)*8+:8],
                      components[(beat+8)*8+:8],components[beat*8+:8]};
        end
    endfunction

    task send(input [31:0] value);
        word_valid=1;
        word_data=value;
        @(posedge clk);
        while (!word_ready) @(posedge clk);
        @(negedge clk);word_valid=0;
    endtask

    always @(posedge clk) if (checking) begin
        if (word_valid && word_ready) accepted<=accepted+1;
        if (write_valid) begin
            if (tile_address!=writes/256 || write_pair!=(writes/8)%32 || write_beat!=writes%8)
                $fatal(1,"cold loader write index mismatch at %0d",writes);
            if (even_lane!==expected(tiles[writes/256][((writes/8)%32)*544+:272],writes%8) ||
                odd_lane!==expected(tiles[writes/256][((writes/8)%32)*544+272+:272],writes%8))
                $fatal(1,"cold loader bank data mismatch at %0d",writes);
            writes<=writes+1;
        end
        if (weights_ready && (accepted!=WORDS || writes!=PAIR_WRITES)) $fatal(1,"premature load completion");
        cycles<=cycles+1;
    end

    initial begin
        $readmemh("words.hex",words);
        $readmemh("weights.hex",tiles);
        repeat(3) @(negedge clk);rst=0;
        for (integer i=0;i<17;i=i+1) send(~words[i]);
        @(negedge clk);
        if (!write_valid || weights_ready) $fatal(1,"partial cold stream failed to enter write");
        rst=1;
        repeat(2) @(negedge clk);rst=0;checking=1;
        for (integer i=0;i<WORDS;i=i+1) begin
            if (i%12347==12346) repeat(7) @(negedge clk);
            send(words[i]);
        end
        wait(weights_ready);
        @(negedge clk);
        if (write_valid || word_ready || accepted!=WORDS || writes!=PAIR_WRITES)
            $fatal(1,"incorrect final loader ownership");
        $display("Q8_COLD_PAIR_LOAD_PASS words=%0d pair_writes=%0d cycles=%0d",accepted,writes,cycles);
        $finish;
    end

    initial begin #9000000; $fatal(1,"cold loader deadline"); end
endmodule
