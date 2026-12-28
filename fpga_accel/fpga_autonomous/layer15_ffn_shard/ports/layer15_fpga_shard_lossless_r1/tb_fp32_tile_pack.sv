`timescale 1ns/1ps

module tb_fp32_tile_pack;
    reg clk=0,rst=1,in_valid=0,out_ready=0,in_last=0;
    reg [2047:0] in_values;
    reg [31:0] in_tag;
    reg [7:0] in_tile;
    wire in_ready,out_valid,out_last;
    wire [31:0] out_data,out_tag;
    reg [2047:0] actual_outputs[0:79];
    integer values_checked=0,bytes_on_wire=0,pauses=0,fallback=0;
    fp32_tile_pack dut(.*);

    always #5 clk=~clk;

    task submit(input [2047:0] tile,input [31:0] owner,input [7:0] index,input bit last);
        while(!in_ready)@(negedge clk);
        in_values=tile;in_tag=owner;in_tile=index;in_last=last;in_valid=1;
        @(negedge clk);in_valid=0;
    endtask

    task receive(input [31:0] owner,input bit last,output [31:0] word);
        while(!out_valid)@(negedge clk);
        if(out_tag!==owner || out_last!==last)$fatal(1,"output framing or owner mismatch");
        word=out_data;
        out_ready=1;
        @(negedge clk);out_ready=0;
    endtask

    task check_tile(input [2047:0] tile,input [31:0] owner,input [7:0] index,input bit last,input bit counted);
        reg [31:0] header,word,hold_word,result;
        reg [2047:0] payload;
        reg [27:0] compact;
        reg [8:0] exponent;
        integer words;
        submit(tile,owner,index,last);
        receive(owner,0,header);
        if(header[31:18]!==0 || header[17]!==last || header[15:8]!==index)
            $fatal(1,"compressed tile header mismatch");
        words=header[16]?56:64;
        for(integer w=0;w<words;w=w+1) begin
            if(w==5) begin
                while(!out_valid)@(negedge clk);
                hold_word=out_data;
                repeat(4)begin
                    @(negedge clk);
                    if(!out_valid || out_data!==hold_word || out_tag!==owner || out_last)$fatal(1,"data changed under pause");
                    pauses=pauses+1;
                end
            end
            receive(owner,last && w==words-1,word);
            payload[w*32+:32]=word;
        end
        for(integer lane=0;lane<64;lane=lane+1) begin
            if(header[16]) begin
                compact=payload[lane*28+:28];
                exponent={1'b0,header[7:0]}+{5'b0,compact[27:24]};
                if(exponent>255)$fatal(1,"invalid exponent");
                result={compact[23],exponent[7:0],compact[22:0]};
            end else result=payload[lane*32+:32];
            if(result!==tile[lane*32+:32]) $fatal(1,"changed an FP32 encoding");
            values_checked=values_checked+1;
        end
        if(!header[16])fallback=fallback+1;
        if(counted)bytes_on_wire=bytes_on_wire+4+words*4;
    endtask

    initial begin
        reg [2047:0] extremes;
        $readmemh("down_gold.hex",actual_outputs);
        repeat(3)@(negedge clk);rst=0;
        for(integer tile=0;tile<80;tile=tile+1)
            check_tile(actual_outputs[tile],tile<40?32'hffffffff:32'b0,tile%40,tile%40==39,1);
        extremes={16{32'hff800000,32'h7fc00001,32'h80000000,32'h007fffff}};
        check_tile(extremes,32'h01,8'hff,1,0);
        submit(actual_outputs[0],32'h02,0,0);
        wait(out_valid);@(negedge clk);rst=1;
        repeat(3)@(negedge clk);rst=0;
        if(out_valid)$fatal(1,"cancelled owner survived reset");
        check_tile(actual_outputs[1],32'h03,0,1,0);
        $display("LOSSLESS_TILE_PACK_PASS values=%0d payload_bytes=%0d fallback=%0d pauses=%0d",
                 values_checked,bytes_on_wire,fallback,pauses);
        $finish;
    end

    initial begin #1000000; $fatal(1,"lossless tile simulation deadline");end
endmodule
