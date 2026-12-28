`timescale 1ns/1ps
`include "reply_counts.vh"

module tb_lossless_reply;
    reg clk=0;
    always #5 clk=~clk;
    reg rst=1, s_valid=0, s_last=0, m_ready=0;
    reg [31:0] s_data=0;
    wire s_ready,m_valid,m_last;
    wire [31:0] m_data;
    reg [32:0] request [0:`INPUT_WORDS-1], expected [0:`OUTPUT_WORDS-1];
    integer sent=0, receiving_input=-1, received=0, wall=0, stalls=0;
    reg holding=0;
    reg [32:0] held_word;
    shard_lossless_reply_axis dut(.*);

    always @(negedge clk) if (!rst) begin
        if (sent!=receiving_input) begin
            s_valid=sent<`INPUT_WORDS && wall%17!=0;
            if (s_valid) begin
                receiving_input=sent;
                {s_last,s_data}=request[sent];
            end
        end
        m_ready=wall%13>1;
    end

    always @(posedge clk) if (!rst) begin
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
        $readmemh("in.hex", request);
        $readmemh("out.hex", expected);
        repeat(3) @(posedge clk);
        rst<=0;
        wait(sent==`INPUT_WORDS && received==`OUTPUT_WORDS);
        repeat(10) @(posedge clk);
        $display("LOSSLESS_REPLY_AXIS_PASS input=%0d output=%0d stalls=%0d elapsed=%0d",sent,received,stalls,wall);
        $finish;
    end
endmodule
