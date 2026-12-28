`timescale 1ns/1ps
// Preserve the frozen U16 -> nonnegative INT8 probability rounding rule.
// The U21 sum remains unnormalized; cross-group state and beta are external.
module owned_probability_code_r1(
 input wire clk,input wire rst,
 input wire input_valid,output wire input_ready,
 input wire [15:0]input_tag,input wire [12:0]input_meta,
 input wire [31:0]input_mask,input wire [511:0]input_exp,
 output wire output_valid,input wire output_ready,
 output wire [15:0]output_tag,output wire [12:0]output_meta,
 output wire [31:0]output_mask,output wire [255:0]output_codes,
 output wire [20:0]output_mass
);
 reg [4:0]valid=0;wire [4:0]advance;
 reg [15:0]tags[0:4];reg [12:0]meta[0:4];reg [31:0]masks[0:4];
 reg [22:0]numerators[0:31];reg [255:0]codes[1:4];
 reg [16:0]s0[0:15];reg [17:0]s1[0:7];reg [18:0]s2[0:3];
 reg [19:0]s3[0:1];reg [20:0]s4;
 assign advance[4]=!valid[4]||output_ready;
 genvar stage;
 generate for(stage=0;stage<4;stage=stage+1)begin:A
   assign advance[stage]=!valid[stage]||advance[stage+1];
 end endgenerate
 assign input_ready=advance[0];
 assign output_valid=valid[4]&&!rst;
 assign output_tag=tags[4];assign output_meta=meta[4];assign output_mask=masks[4];
 assign output_codes=codes[4];assign output_mass=s4;
 function automatic [7:0]quantize(input [22:0]n);
   reg [23:0]fold;
   begin
     // floor(n/65535) for this bounded numerator, without a generic divider.
     fold={1'b0,n}+24'd1+{17'd0,n[22:16]};
     quantize={1'b0,fold[22:16]};
   end
 endfunction
 integer i;
 always @(posedge clk)begin
   if(rst)valid<=0;
   else begin
     if(advance[0])begin
       valid[0]<=input_valid;
       if(input_valid)begin
         tags[0]<=input_tag;meta[0]<=input_meta;masks[0]<=input_mask;
         for(i=0;i<32;i=i+1)
           numerators[i]<=input_mask[i]?({input_exp[i*16+:16],7'd0}-{7'd0,input_exp[i*16+:16]}+23'd32767):23'd0;
         for(i=0;i<16;i=i+1)
           s0[i]<=(input_mask[2*i]?{1'b0,input_exp[2*i*16+:16]}:17'd0)+
                  (input_mask[2*i+1]?{1'b0,input_exp[(2*i+1)*16+:16]}:17'd0);
       end
     end
     for(i=1;i<5;i=i+1)if(advance[i])begin
       valid[i]<=valid[i-1];
       if(valid[i-1])begin tags[i]<=tags[i-1];meta[i]<=meta[i-1];masks[i]<=masks[i-1];end
     end
     if(advance[1]&&valid[0])begin
       for(i=0;i<32;i=i+1)codes[1][i*8+:8]<=masks[0][i]?quantize(numerators[i]):8'd0;
       for(i=0;i<8;i=i+1)s1[i]<={1'b0,s0[2*i]}+{1'b0,s0[2*i+1]};
     end
     if(advance[2]&&valid[1])begin
       codes[2]<=codes[1];for(i=0;i<4;i=i+1)s2[i]<={1'b0,s1[2*i]}+{1'b0,s1[2*i+1]};
     end
     if(advance[3]&&valid[2])begin
       codes[3]<=codes[2];for(i=0;i<2;i=i+1)s3[i]<={1'b0,s2[2*i]}+{1'b0,s2[2*i+1]};
     end
     if(advance[4]&&valid[3])begin codes[4]<=codes[3];s4<={1'b0,s3[0]}+{1'b0,s3[1]};end
   end
 end
`ifndef SYNTHESIS
 always @(posedge clk) if(rst && input_valid) $fatal(1,"PRIVATE_RESET_VALID_RULE_owned_probability_code_r1");
`endif
endmodule
