`timescale 1ns/1ps
`include "reply_counts.vh"

module tb_lossless_reply;
    reg clk=0;
    always #5 clk=~clk;
    reg rst=1, s_valid=0, s_last=0, m_ready=0, priming=1;
    reg [31:0] s_data=0;
    wire s_ready,m_valid,m_last;
    wire [31:0] m_data;
    reg [32:0] request [0:`INPUT_WORDS-1], expected [0:`OUTPUT_WORDS-1];
    integer sent=0, receiving_input=-1, received=0, wall=0, stalls=0;
    reg holding=0;
    reg [32:0] held_word;
    shard_lossless_reply_axis dut(.*);

    task prime_word(input [32:0] word);
        {s_last,s_data}=word;
        s_valid=1;
        @(posedge clk);
        while (!s_ready) @(posedge clk);
        @(negedge clk);
        s_valid=0;
    endtask

    always @(negedge clk) if (!rst && !priming) begin
        if (sent!=receiving_input) begin
`ifdef NO_PAUSE
            s_valid=sent<`INPUT_WORDS;
`else
            s_valid=sent<`INPUT_WORDS && wall%17!=0;
`endif
            if (s_valid) begin
                receiving_input=sent;
                {s_last,s_data}=request[sent];
            end
        end
`ifdef NO_PAUSE
        m_ready=1;
`else
        m_ready=wall%13>1;
`endif
    end

    always @(posedge clk) if (!rst && !priming) begin
        if (s_valid && s_ready) sent<=sent+1;
        if (m_valid && !m_ready) stalls<=stalls+1;
        if (holding && (!m_valid || {m_last,m_data}!==held_word))
            $fatal(1,"lossless reply changed under output backpressure");
        holding<=m_valid && !m_ready;
        if (m_valid && !m_ready) held_word<={m_last,m_data};
        if (m_valid && m_ready) begin
            if (received>=`OUTPUT_WORDS || {m_last,m_data}!==expected[received])
                $fatal(1,"reply word %0d differs (%h / %h)",received,{m_last,m_data},expected[received]);
            received<=received+1;
        end
        wall<=wall+1;
        if (wall>35000) $fatal(1,"reply adapter deadline");
    end

    initial begin
        $readmemh("in.hex",request);
        $readmemh("out.hex",expected);
        repeat (3) @(negedge clk);
        rst=0;
        m_ready=1;
        for (integer i=6;i<10;i=i+1) prime_word(request[i]);
        m_ready=0;
        for (integer i=10;i<74;i=i+1) prime_word(request[i]);
        repeat (8) @(negedge clk);
        if (!m_valid) $fatal(1,"reset probe needs a real held output");
        rst=1;
        repeat (3) @(negedge clk);
        rst=0;
        @(posedge clk);
        if (m_valid) $fatal(1,"an output survived reset");
        priming<=0;
        wait(sent==`INPUT_WORDS && received==`OUTPUT_WORDS);
        repeat(10) @(posedge clk);
        $display("LOSSLESS_REPLY_AXIS_PASS input=%0d output=%0d stalls=%0d elapsed=%0d",sent,received,stalls,wall);
        $finish;
    end
endmodule
