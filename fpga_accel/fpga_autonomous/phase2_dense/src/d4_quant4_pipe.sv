`timescale 1ns/1ps
// NEW rational-D4 candidate. Four F32 values/cycle, provided group absmax.
// Exact127*x/amax ties-away q; exact RNE_FP32(amax/127) normal scale.
// Caller must gather the complete32-value max before submitting8 tokens.
// Global elastic CE stalls on output only: empty input never traps old work.
module d4_quant4_pipe(
 input wire clk,input wire rst,
 input wire[127:0]data_in,input wire[31:0]amax_in,input wire[31:0]tag_in,
 input wire[2:0]part_in,input wire error_in,input wire valid_in,output wire ready_in,
 output wire[31:0]quants_out,output wire[31:0]scale_out,output wire[31:0]tag_out,
 output wire[2:0]part_out,output wire error_out,output wire valid_out,input wire ready_out);
 reg[7:0]v=0;wire advance=!v[7]||ready_out;assign ready_in=advance;
 reg[31:0]remainder[0:7][0:3],denominator[0:7][0:3];
 reg[6:0]quotient[0:7][0:3];reg[3:0]negative[0:7],zero_value[0:7];
 reg[31:0]tag[0:7],scale[0:7];reg[2:0]part[0:7];reg[7:0]bad=0;
 wire[7:0]me=amax_in[30:23];wire[23:0]mm={1'b1,amax_in[22:0]};
 wire high=mm>=24'd16646144;
 wire signed[9:0]de=$signed({2'b0,me})-10'sd7+(high?10'sd1:10'sd0);
 wire scale_ok=!amax_in[31]&&(amax_in==0||(me!=0&&me!=255&&de>=1&&de<=254));
 wire[30:0]scale_numerator=high?({7'b0,mm}<<6):({7'b0,mm}<<7);
 wire[6:0]a0=scale_numerator[6:0],a1=scale_numerator[13:7],a2=scale_numerator[20:14],a3=scale_numerator[27:21];
 wire[2:0]a4=scale_numerator[30:28];
 wire[7:0]s1={5'b0,a4}+{1'b0,a3};
 wire[8:0]s2={1'b0,s1}+{2'b0,a2},s3=s2+{2'b0,a1};
 wire[9:0]digit_sum={1'b0,s3}+{3'b0,a0};
 wire[24:0]base_quotient=({22'b0,a4}<<21)+({17'b0,s1}<<14)+({16'b0,s2}<<7)+{16'b0,s3};
 reg[24:0]base_q0=0;reg[9:0]sum0=0;reg signed[9:0]exp0=0;reg scale_zero0=0,scale_valid0=0;
 wire[2:0]correction_count=sum0>=508?4:sum0>=381?3:sum0>=254?2:sum0>=127?1:0;
 wire[9:0]scale_rem=sum0-(({7'b0,correction_count}<<7)-correction_count);
 wire[24:0]rounded_mant=base_q0+correction_count+(scale_rem>=64?1'b1:1'b0);
 wire[23:0]normalized_mant=rounded_mant[24]?rounded_mant[24:1]:rounded_mant[23:0];
 wire[7:0]normalized_exp=exp0+(rounded_mant[24]?1:0);
 wire[31:0]computed_scale=scale_valid0&&!scale_zero0?{1'b0,normalized_exp,normalized_mant[22:0]}:32'b0;
 reg invalid_token;reg[7:0]xe;reg[8:0]effective,delta;reg[23:0]mx;reg[30:0]num;
 integer lane,stage;
 always @*begin
   invalid_token=error_in||!scale_ok;
   for(integer i=0;i<4;i=i+1)
     if(data_in[i*32+23+:8]==255||{1'b0,data_in[i*32+:31]}>amax_in)invalid_token=1;
 end
 always @(posedge clk)begin
   if(rst)begin v<=0;bad<=0;end
   else if(advance)begin
     v<={v[6:0],valid_in};bad[0]<=invalid_token;
     if(valid_in)begin
       tag[0]<=tag_in;part[0]<=part_in;base_q0<=base_quotient;sum0<=digit_sum;
       exp0<=de;scale_zero0<=amax_in==0;scale_valid0<=scale_ok;
       for(lane=0;lane<4;lane=lane+1)begin
         xe=data_in[lane*32+23+:8];effective=xe==0?9'd1:{1'b0,xe};delta={1'b0,me}-effective;
         mx={xe!=0,data_in[lane*32+:23]};num=({7'b0,mx}<<7)-mx;
         negative[0][lane]<=data_in[lane*32+31];quotient[0][lane]<=0;
         zero_value[0][lane]<=data_in[lane*32+:31]==0||delta>=9||invalid_token;
         if(data_in[lane*32+:31]==0||delta>=9||invalid_token)begin remainder[0][lane]<=0;denominator[0][lane]<=1;end
         else begin remainder[0][lane]<={1'b0,num};denominator[0][lane]<={8'b0,mm}<<delta[3:0];end
       end
     end
     if(v[0])scale[1]<=computed_scale;
     for(stage=0;stage<7;stage=stage+1)begin
       bad[stage+1]<=bad[stage];
       if(v[stage])begin
         tag[stage+1]<=tag[stage];part[stage+1]<=part[stage];negative[stage+1]<=negative[stage];zero_value[stage+1]<=zero_value[stage];
         if(stage>=1)scale[stage+1]<=scale[stage];
         for(lane=0;lane<4;lane=lane+1)begin
           denominator[stage+1][lane]<=denominator[stage][lane];
           if({7'b0,remainder[stage][lane]}>=({7'b0,denominator[stage][lane]}<<(6-stage)))begin
             remainder[stage+1][lane]<=remainder[stage][lane]-(denominator[stage][lane]<<(6-stage));
             quotient[stage+1][lane]<=quotient[stage][lane]|(7'b1<<(6-stage));
           end else begin remainder[stage+1][lane]<=remainder[stage][lane];quotient[stage+1][lane]<=quotient[stage][lane];end
         end
       end
     end
   end
 end
 genvar j;
 generate for(j=0;j<4;j=j+1)begin:OUT
   wire[7:0]rounded={1'b0,quotient[7][j]}+((({1'b0,remainder[7][j]}<<1)>={1'b0,denominator[7][j]})?1'b1:1'b0);
   wire[7:0]signed_q=negative[7][j]?(~rounded+1'b1):rounded;
   assign quants_out[j*8+:8]=(bad[7]||zero_value[7][j])?8'b0:signed_q;
 end endgenerate
 assign scale_out=scale[7];assign tag_out=tag[7];assign part_out=part[7];assign error_out=bad[7];assign valid_out=v[7];
endmodule
