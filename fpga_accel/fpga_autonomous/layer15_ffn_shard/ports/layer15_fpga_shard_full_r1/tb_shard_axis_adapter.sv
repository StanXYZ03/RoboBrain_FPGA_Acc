`timescale 1ns/1ps

module tb_shard_axis_adapter;
`ifdef SHARD_AXIS_FIXTURE_ONLY
    localparam integer FIXTURE_ONLY=1;
`else
    localparam integer FIXTURE_ONLY=0;
`endif
    localparam integer LANES=64, DEPTH=960, WORDS_PER_BANK=544, TOTAL_WEIGHT_WORDS=522240;
    localparam [31:0] Q=32'h53464252,A=32'h52464252;
    reg clk=0;
    always #5 clk=~clk;
    reg rst=1,s_valid=0,s_last=0,m_ready=0;
    reg [31:0] s_data;
    wire s_ready,m_valid,m_last,weights_ready;
    wire [31:0] m_data;
`ifdef SHARD_AXIS_SEED_BANK
    reg seed_valid=0;
    reg [17407:0] seed_record;
`endif
    reg [17407:0] weights[0:DEPTH-1];
    reg [287:0] activations[0:159];
    reg [2047:0] results[0:79];
    integer returned_words=0,invalid_frames=0,pause_count=0;
    integer row_core_cycles[0:1];

    shard_axis_adapter dut(.*);

`ifdef SHARD_AXIS_SEED_BANK
    // Only the cold serializer is bypassed here. Its complete input and handshake
    // are checked in the wire fixture run. The real bank writes every record.
    task seed_bank;
        force dut.shard.load_valid=seed_valid;
        force dut.shard.load_words=seed_record;
        for(integer bank=0;bank<DEPTH;bank=bank+1) begin
            while(!dut.core_weight_ready) @(negedge clk);
            seed_record=weights[bank];seed_valid=1;
            @(negedge clk);seed_valid=0;
        end
        while(!weights_ready) @(negedge clk);
        release dut.shard.load_valid;
        release dut.shard.load_words;
        $display("SHARD_BANK_SEEDED entries=%0d",DEPTH);
    endtask
`endif

    task send(input [31:0] value,input integer last);
        while(!s_ready) @(negedge clk);
        s_data=value;s_last=last[0];s_valid=1;
        @(negedge clk);s_valid=0;s_last=0;
    endtask

    task header(input [31:0] command,input [31:0] tag,input [31:0] words);
        send(Q,0);send(command,0);send(tag,0);send(words,0);
    endtask

    task receive(input integer last,output [31:0] word);
        while(!m_valid)@(negedge clk);
        if(m_last!==last[0]) $fatal(1,"incorrect TLAST for lane packet");
        word=m_data;
        m_ready=1;
        @(negedge clk);m_ready=0;
    endtask

    task expect_word(input [31:0] expected,input integer last);
        reg [31:0] word;
        receive(last,word);
        if(word!==expected) $fatal(1,"wire word mismatch actual=%h expected=%h",word,expected);
    endtask

    task response_header(input [31:0] command,input [31:0] tag,input [31:0] words);
        expect_word(A,0);expect_word(tag,0);expect_word(command,0);expect_word(words,0);
    endtask

    task failure(input [31:0] command,input [31:0] tag,input [31:0] status);
        reg [31:0] unused_cycles;
        response_header(command,tag,command==2?2560:0);
        expect_word(status,0);
        receive(1,unused_cycles);
        invalid_frames=invalid_frames+1;
    endtask

    task row_payload(input integer row,input integer bad_scale);
        reg [287:0] block;
        for(integer g=0;g<80;g=g+1)begin
            block=activations[row*80+g];
            send(bad_scale && g==0 ? 32'hbf800000 : block[287:256],0);
            for(integer i=0;i<8;i=i+1)send(block[i*32+:32],g==79 && i==7);
        end
    endtask

    task check_row(input integer row,input [31:0] tag);
        reg [31:0] cycles,held;
        header(2,tag,720);row_payload(row,0);
        response_header(2,tag,2560);
        for(integer i=0;i<2560;i=i+1)begin
            if(i%647==17)begin
                while(!m_valid)@(negedge clk);
                held=m_data;
                repeat(8)begin
                    @(negedge clk);
                    if(!m_valid || m_data!==held || m_last)$fatal(1,"stream backpressure corrupted a sample");
                    pause_count=pause_count+1;
                end
            end
            expect_word(results[row*40+i/64][(i%64)*32+:32],0);
            returned_words=returned_words+1;
        end
        expect_word(0,0);
        receive(1,cycles);
        if(!FIXTURE_ONLY && (cycles<20000 || cycles>40000)) $fatal(1,"unexpected measured FPGA service window %0d",cycles);
        row_core_cycles[row]=cycles;
        $display("SHARD_WIRE_COMPLETE row=%0d tag=%h cycles=%0d",row,tag,cycles);
    endtask

    initial begin
        $readmemh("weights.hex",weights);
        $readmemh("input_g32.hex",activations);
        $readmemh("down_gold.hex",results);
        repeat(3)@(negedge clk);rst=0;
        header(2,32'hcabe0001,720);send(0,1);
        failure(2,32'hcabe0001,2);
        header(1,32'hcabe0002,TOTAL_WEIGHT_WORDS);send(0,1);
        failure(1,32'hcabe0002,1);
        header(1,32'hcabe0003,TOTAL_WEIGHT_WORDS);send(0,1);
        failure(1,32'hcabe0003,2);
        repeat(2)@(negedge clk);rst=1;
        repeat(3)@(negedge clk);rst=0;

`ifdef SHARD_AXIS_SEED_BANK
        seed_bank();
`else
        header(1,32'hf0ff0123,TOTAL_WEIGHT_WORDS);
        for(integer b=0;b<DEPTH;b=b+1)
            for(integer w=0;w<WORDS_PER_BANK;w=w+1)
                send(weights[b][w*32+:32],b==DEPTH-1 && w==WORDS_PER_BANK-1);
        response_header(1,32'hf0ff0123,0);expect_word(0,0);expect_word(0,1);
        if(!weights_ready)$fatal(1,"successful DMA load did not commit weights");
        $display("SHARD_WIRE_WEIGHTS_LOADED words=%0d",TOTAL_WEIGHT_WORDS);
`endif

        header(2,32'hcabe0004,720);send(0,1);
        failure(2,32'hcabe0004,1);
        check_row(0,32'hffffffff);
        header(2,32'hcabe0005,720);row_payload(0,1);
        failure(2,32'hcabe0005,3);
        check_row(1,32'h00000000);

        $display("SHARD_AXIS_PASS words=%0d faults=%0d paused=%0d cycles0=%0d cycles1=%0d",
                 returned_words,invalid_frames,pause_count,row_core_cycles[0],row_core_cycles[1]);
        $finish;
    end

    initial begin #10000000; $fatal(1,"stream integration test deadline");end
endmodule
