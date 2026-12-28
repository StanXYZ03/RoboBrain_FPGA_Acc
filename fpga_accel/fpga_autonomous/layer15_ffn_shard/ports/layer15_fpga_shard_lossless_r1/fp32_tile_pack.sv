`timescale 1ns/1ps

// Whole-tile fallback preserves every IEEE binary32 bit pattern. The first
// stream word is {14'b0, tile_last, compressed, tile_index[7:0], exponent_base}.
module fp32_tile_pack (
    input wire clk,
    input wire rst,
    input wire in_valid,
    output wire in_ready,
    input wire [2047:0] in_values,
    input wire [31:0] in_tag,
    input wire [7:0] in_tile,
    input wire in_last,
    output wire out_valid,
    input wire out_ready,
    output reg [31:0] out_data,
    output reg [31:0] out_tag,
    output wire out_last
);
    localparam [2:0] IDLE=0, SPAN=1, PACK=2, HEADER=3, WORDS=4;
    reg [2:0] state;
    reg [2047:0] values;
    reg [7:0] minimum_bank [0:7];
    reg [7:0] maximum_bank [0:7];
    reg [7:0] base,tile_index;
    reg compressed,tile_last;
    reg [5:0] index;
    reg [1791:0] payload;
    wire [7:0] minimum,maximum;
    wire [7:0] bank_min_wire [0:7];
    wire [7:0] bank_max_wire [0:7];

    function automatic [7:0] min2(input [7:0] a,input [7:0] b);
        min2=(a<b)?a:b;
    endfunction

    function automatic [7:0] max2(input [7:0] a,input [7:0] b);
        max2=(a>b)?a:b;
    endfunction

    generate
        for(genvar bank=0;bank<8;bank=bank+1) begin: bank_span
            wire [7:0] a=in_values[(bank*8+0)*32+23+:8], b=in_values[(bank*8+1)*32+23+:8];
            wire [7:0] c=in_values[(bank*8+2)*32+23+:8], d=in_values[(bank*8+3)*32+23+:8];
            wire [7:0] e=in_values[(bank*8+4)*32+23+:8], f=in_values[(bank*8+5)*32+23+:8];
            wire [7:0] g=in_values[(bank*8+6)*32+23+:8], h=in_values[(bank*8+7)*32+23+:8];
            assign bank_min_wire[bank]=min2(min2(min2(a,b),min2(c,d)),min2(min2(e,f),min2(g,h)));
            assign bank_max_wire[bank]=max2(max2(max2(a,b),max2(c,d)),max2(max2(e,f),max2(g,h)));
        end
    endgenerate

    assign minimum=min2(min2(min2(minimum_bank[0],minimum_bank[1]),min2(minimum_bank[2],minimum_bank[3])),
                        min2(min2(minimum_bank[4],minimum_bank[5]),min2(minimum_bank[6],minimum_bank[7])));
    assign maximum=max2(max2(max2(maximum_bank[0],maximum_bank[1]),max2(maximum_bank[2],maximum_bank[3])),
                        max2(max2(maximum_bank[4],maximum_bank[5]),max2(maximum_bank[6],maximum_bank[7])));
    assign in_ready=!rst && state==IDLE;
    assign out_valid=!rst && (state==HEADER || state==WORDS);
    assign out_last=state==WORDS && index==(compressed?55:63) && tile_last;

    always @* begin
        if(state==HEADER) out_data={14'b0,tile_last,compressed,tile_index,compressed?base:8'd0};
        else if(compressed) out_data=payload[index*32+:32];
        else out_data=values[index*32+:32];
    end

    always @(posedge clk) begin
        if(rst) begin state<=IDLE; index<=0; end
        else case(state)
            IDLE: if(in_valid) begin
                values<=in_values;
                out_tag<=in_tag;
                tile_index<=in_tile;
                tile_last<=in_last;
                for(integer bank=0;bank<8;bank=bank+1) begin
                    minimum_bank[bank]<=bank_min_wire[bank];
                    maximum_bank[bank]<=bank_max_wire[bank];
                end
                state<=SPAN;
            end
            SPAN: begin
                base<=minimum;
                compressed<=(maximum-minimum)<=15;
                state<=PACK;
            end
            PACK: begin
                for(integer lane=0;lane<64;lane=lane+1) begin
                    payload[lane*28+:24]<={values[lane*32+31],values[lane*32+:23]};
                    payload[lane*28+24+:4]<=values[lane*32+23+:4]-base[3:0];
                end
                state<=HEADER;
            end
            HEADER: if(out_ready) begin index<=0;state<=WORDS;end
            WORDS: if(out_ready) begin
                if(index==(compressed?55:63))state<=IDLE;
                else index<=index+1'b1;
            end
            default: state<=IDLE;
        endcase
    end
endmodule
