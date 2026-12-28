`timescale 1ns/1ps

module tb_warm_chunks;
    localparam integer ROWS=15, REQ_WORDS=724, REPLY_WORDS=2566;
    reg clk=0, rst=1, s_valid=0, s_last=0, m_ready=0;
    reg [31:0] s_data;
    wire s_ready, m_valid, m_last;
    wire [31:0] m_data;
    wire request_valid, request_ready, request_last, reply_valid, reply_ready, reply_last, weights_ready;
    wire [31:0] request_data, reply_data;
    reg [31:0] requests [0:ROWS*REQ_WORDS-1];
    reg [31:0] replies [0:ROWS*REPLY_WORDS-1];
    integer tick=0, checked_values=0;

    always #5 clk=~clk;
    always @(posedge clk) tick<=tick+1;

    shard_dma_batch_axis batch(.*);
    shard_axis_adapter compute(.clk(clk),.rst(rst),.weights_ready(weights_ready),
        .s_valid(request_valid),.s_ready(request_ready),.s_last(request_last),.s_data(request_data),
        .m_valid(reply_valid),.m_ready(reply_ready),.m_last(reply_last),.m_data(reply_data));

    // The same full wire image was already tested through the cold serializer.
    // Load the corresponding physical bank words here to isolate warm scheduling.
    for(genvar lane=0; lane<64; lane=lane+1) begin: warm_banks
        initial $readmemh($sformatf("bank%02d.hex",lane), compute.shard.projection.dot_array.bank[lane].memory);
    end

    task send(input [31:0] value,input bit last);
        s_data=value;
        s_last=last;
        s_valid=1;
        @(posedge clk);
        while(!s_ready) @(posedge clk);
        @(negedge clk);
        s_valid=0;
    endtask

    task run_chunk(input integer first,input integer count);
        integer started, previous;
        started=tick;
        previous=started;
        fork
            begin
                send(32'h42464252,0);
                send(count,0);
                for(integer n=0;n<count*REQ_WORDS;n=n+1)
                    send(requests[first*REQ_WORDS+n],n==count*REQ_WORDS-1);
            end
            begin
                m_ready=1;
                for(integer row=0;row<count;row=row+1) begin
                    for(integer n=0;n<REPLY_WORDS;n=n+1) begin
                        @(posedge clk);
                        while(!m_valid) @(posedge clk);
                        if(m_last!==(row==count-1 && n==REPLY_WORDS-1)) $fatal(1,"chunk boundary mismatch");
                        if(n==REPLY_WORDS-1) begin
                            if(m_data==0 || (^m_data)==1'bx) $fatal(1,"missing measured service cycles");
                        end else if(m_data!==replies[(first+row)*REPLY_WORDS+n])
                            $fatal(1,"FP32 or identity mismatch case row=%0d word=%0d expected=%h observed=%h",
                                   first+row,n,replies[(first+row)*REPLY_WORDS+n],m_data);
                        if(n>=4 && n<2564) checked_values=checked_values+1;
                    end
                    $display("WARM_ROW chunk=%0d rank=%0d cycles_since_previous=%0d frame_core_cycles=%0d",
                             count,row,tick-previous+1,m_data);
                    previous=tick+1;
                end
                @(negedge clk);
                m_ready=0;
            end
        join
        $display("WARM_CHUNK rows=%0d cycles=%0d",count,tick-started);
        repeat(4) @(negedge clk);
    endtask

    initial begin
        $readmemh("warm_requests.hex",requests);
        $readmemh("warm_replies.hex",replies);
        repeat(3) @(negedge clk);
        rst=0;
        force compute.shard.projection.dot_array.loader.weights_ready=1'b1;
        if(!weights_ready) begin
            #1;
            if(!weights_ready) $fatal(1,"warm loader gate mismatch");
        end
        @(negedge clk);
        run_chunk(0,1);
        run_chunk(1,2);
        run_chunk(3,4);
        run_chunk(7,8);
        if(checked_values!=38400) $fatal(1,"coverage mismatch");
        $display("WARM_SCHEDULE_PASS rows=15 fp32_words=%0d",checked_values);
        $finish;
    end

    initial begin
        #4000000;
        $fatal(1,"warm schedule deadline");
    end
endmodule
