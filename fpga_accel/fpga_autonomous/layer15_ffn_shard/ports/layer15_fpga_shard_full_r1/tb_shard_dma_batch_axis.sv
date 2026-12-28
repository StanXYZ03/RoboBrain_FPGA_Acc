`timescale 1ns/1ps

module tb_shard_dma_batch_axis;
    localparam [31:0] Q=32'h53464252,A=32'h52464252,B=32'h42464252;
    reg clk=0,rst=1,s_valid=0,s_last=0,m_ready=0;
    reg [31:0] s_data;
    wire s_ready,m_valid,m_last;
    wire [31:0] m_data;
    wire request_valid,request_ready,request_last,reply_valid,reply_ready,reply_last,weights_ready;
    wire [31:0] request_data,reply_data;
    reg [17407:0] weights[0:959];
    reg [287:0] activations[0:159];
    reg [2047:0] results[0:79];
    integer core_frames=0, returned_words=0, outer_batches=0, fails=0, pauses=0;
    integer tick=0, start_first_batch=0, first_batch_cycles=0;
    integer start_cold_load=0, cold_words=0;
`ifdef SHARD_BATCH_SEED_BANK
    reg seed_valid=0;
    reg [17407:0] seed_record;
`endif

    always #5 clk=~clk;
    always @(posedge clk) tick<=tick+1;
    always @(posedge clk) if(!rst && request_valid && request_ready && request_last) core_frames<=core_frames+1;

    shard_dma_batch_axis batch(.*);
    shard_axis_adapter compute(.clk(clk),.rst(rst),.weights_ready(weights_ready),
        .s_valid(request_valid),.s_ready(request_ready),.s_last(request_last),.s_data(request_data),
        .m_valid(reply_valid),.m_ready(reply_ready),.m_last(reply_last),.m_data(reply_data));

`ifdef SHARD_BATCH_SEED_BANK
    task seed_bank;
        force compute.shard.load_valid=seed_valid;
        force compute.shard.load_words=seed_record;
        for(integer bank=0;bank<960;bank=bank+1) begin
            while(!compute.core_weight_ready) @(negedge clk);
            seed_record=weights[bank];seed_valid=1;
            @(negedge clk);seed_valid=0;
        end
        while(!weights_ready) @(negedge clk);
        release compute.shard.load_valid;
        release compute.shard.load_words;
        $display("SHARD_BATCH_BANK_SEEDED entries=960");
    endtask
`endif

    task send(input [31:0] value,input integer last);
        s_data=value;s_last=last[0];s_valid=1;
        @(posedge clk);
        while(!s_ready) @(posedge clk);
        @(negedge clk);s_valid=0;s_last=0;
    endtask

    task recv(input integer last,output [31:0] value);
        m_ready=1;
        @(posedge clk);
        while(!m_valid)@(posedge clk);
        if(m_last!==last[0])$fatal(1,"incorrect outer TLAST");
        value=m_data;
        @(negedge clk);m_ready=0;
    endtask

    task expect_word(input [31:0] expected,input integer last);
        reg [31:0] value;
        recv(last,value);
        if(value!==expected)$fatal(1,"expected %h got %h",expected,value);
    endtask

    task send_row(input integer row,input [31:0] tag,input integer last,input integer bad_scale);
        reg [287:0] block;
        send(Q,0);send(2,0);send(tag,0);send(720,0);
        for(integer g=0;g<80;g=g+1)begin
            block=activations[row*80+g];
            send(bad_scale && g==0 ? 32'hbf800000 : block[287:256],0);
            for(integer i=0;i<8;i=i+1)send(block[i*32+:32],last && g==79 && i==7);
        end
    endtask

    task receive_row(input integer row,input [31:0] tag,input integer last,input integer status);
        reg [31:0] cycles;
        expect_word(A,0);expect_word(tag,0);expect_word(2,0);expect_word(2560,0);
        if(status==0)begin
            for(integer i=0;i<2560;i=i+1)begin
                if(i==16)begin
                    while(!m_valid)@(negedge clk);
                    repeat(7)begin
                        @(negedge clk);
                        if(!m_valid || m_last || m_data!==results[row*40][16*32+:32])$fatal(1,"paused batch lost payload");
                        pauses=pauses+1;
                    end
                end
                expect_word(results[row*40+i/64][(i%64)*32+:32],0);
                returned_words=returned_words+1;
            end
        end
        expect_word(status,0);recv(last,cycles);
        if(last)outer_batches=outer_batches+1;
    endtask

    initial begin
        $readmemh("weights.hex",weights);
        $readmemh("input_g32.hex",activations);
        $readmemh("down_gold.hex",results);
        repeat(3)@(negedge clk);rst=0;
        send(B,0);send(1,0);send(32'hbad00bad,1);expect_word(32'h45524252,1);fails=fails+1;

`ifdef SHARD_BATCH_SEED_BANK
        seed_bank();
`else
        start_cold_load=tick;
        send(Q,0);send(1,0);send(32'h5a,0);send(522240,0);
        for(integer b=0;b<960;b=b+1)begin
            for(integer w=0;w<544;w=w+1)begin
                send(weights[b][w*32+:32],b==959 && w==543);
                cold_words=cold_words+1;
            end
            if((b+1)%240==0)$display("SHARD_BATCH_COLD_PROGRESS words=%0d",cold_words);
        end
        expect_word(A,0);expect_word(32'h5a,0);expect_word(1,0);expect_word(0,0);
        expect_word(0,0);expect_word(0,1);
        if(!weights_ready)$fatal(1,"direct cold frame failed");
        $display("SHARD_BATCH_COLD_PASS words=%0d cycles=%0d",cold_words,tick-start_cold_load);
`endif

        start_first_batch=tick;
        fork
            begin send(B,0);send(2,0);send_row(0,32'hffffffff,0,0);send_row(1,0,1,0);end
            begin receive_row(0,32'hffffffff,0,0);receive_row(1,0,1,0);end
        join
        first_batch_cycles=tick-start_first_batch;

`ifdef SHARD_BATCH_FIXTURE
        fork
            begin send(B,0);send(3,0);send_row(0,10,0,0);send_row(0,32'hcabe0005,0,1);send_row(1,12,1,0);end
            begin receive_row(0,10,0,0);receive_row(0,32'hcabe0005,1,3);end
        join
        fails=fails+1;

        fork
            begin send(B,0);send(1,0);send(Q,0);send(2,0);send(13,0);send(720,0);send(0,1);end
            begin receive_row(0,13,1,1);end
        join
        fails=fails+1;

        send(B,0);send(97,0);send(32'hbad00bad,1);expect_word(32'h45524252,1);fails=fails+1;
        send_row(1,0,1,0);receive_row(1,0,1,0);

        fork
            begin
                send(B,0);send(96,0);
                for(integer i=0;i<96;i=i+1)send_row(0,100+i,i==95,0);
            end
            begin
                for(integer i=0;i<96;i=i+1)receive_row(0,100+i,i==95,0);
            end
        join
        if(core_frames!=103)$fatal(1,"drained row reached the projection core");
`endif
        $display("SHARD_BATCH_PASS words=%0d fails=%0d outer=%0d pauses=%0d core_frames=%0d first_cycles=%0d",
                 returned_words,fails,outer_batches,pauses,core_frames,first_batch_cycles);
        $finish;
    end

    initial begin #10000000; $fatal(1,"batch integration test deadline"); end
endmodule
