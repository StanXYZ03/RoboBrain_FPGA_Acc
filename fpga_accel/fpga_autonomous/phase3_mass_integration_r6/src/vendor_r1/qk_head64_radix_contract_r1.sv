`timescale 1ns/1ps
// Head64 has the exact scale 1/sqrt(64)=2^-3. These are distinct typed
// contracts; the V2/final-score header bits alone cannot distinguish them.
module qk_raw_plan_to_final_header_r1(
 input wire signed[7:0]raw_accumulation_radix,
 output wire representable,output wire signed[7:0]final_logit_header_radix);
 wire signed[8:0]scaled=$signed({raw_accumulation_radix[7],raw_accumulation_radix})-9'sd3;
 assign representable=scaled>=-9'sd128&&scaled<=9'sd124;
 assign final_logit_header_radix=representable?scaled[7:0]:8'sd0;
endmodule

module qk_score_header_to_exponent_r1(
 input wire[1:0]source_radix_kind,
 input wire[187:0]source_meta,
 output wire[187:0]forward_meta,
 output wire signed[8:0]logit_exponent,
 output wire[4:0]format_error);
 // KIND1: raw W40 accumulation radix, apply -3 here.
 // KIND2: producer has put -3 in the header already; pass it through.
 wire signed[8:0]radix=$signed({source_meta[7],source_meta[7:0]});
 wire signed[8:0]exponent=radix-((source_radix_kind==1)?9'sd3:9'sd0);
 assign format_error[0]=source_radix_kind!=1&&source_radix_kind!=2;
 assign format_error[1]=source_meta[187:180]!=2;
 assign format_error[2]=!source_meta[179];
 assign format_error[3]=exponent< -9'sd131||exponent>9'sd124;
 assign format_error[4]=source_radix_kind==2&&radix>9'sd124;
 assign logit_exponent=(|format_error)?9'sd0:exponent;
 assign forward_meta=source_meta;
endmodule
