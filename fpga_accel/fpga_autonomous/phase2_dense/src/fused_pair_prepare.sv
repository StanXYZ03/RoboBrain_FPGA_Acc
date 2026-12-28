`timescale 1ns/1ps
// Registered descriptor/guard. Replaces command divide/multiply/64b-range
// chains by bounded small additions. No multi-cycle/false-path exceptions.
// Raw command low->high: M9,K14,H14,N14,GELU1,bias1,id14,Y64,bases640.
// Geometry low->high: mb6,upNT7,downNT7,Xwords18,upWwords21,downWwords21,Ywords20.
module fused_pair_prepare(
 input wire clk,input wire rst,input wire[770:0]command_data,input wire command_valid,output wire command_ready,
 output wire[770:0]prepared_command,output wire[99:0]geometry,output wire prepared_invalid,
 output wire prepared_valid,input wire prepared_ready);
 localparam IDLE=0,STRIDE17=1,STRIDE51=2,GEOM=3,LENGTH=4,MINUS=5,SUM=6,CHECK=7,HOLD=8;
 reg[3:0]state=IDLE;reg[770:0]raw=0;reg invalid=0;
 wire[8:0]m=raw[8:0];wire[13:0]k=raw[22:9],h=raw[36:23],n=raw[50:37];
 wire bias_enable=raw[52];wire[63:0]ybase=raw[130:67];wire[639:0]bases=raw[770:131];
 wire[8:0]gin=k>>5,gout=h>>5;
 wire simple_ok=m>=1&&m<=352&&k>=128&&k<=9728&&k[6:0]==0&&h>=128&&h<=9728&&h[6:0]==0&&n>=1&&n<=9728;
 reg[5:0]mb=0;reg[6:0]up_nt=0,down_nt=0,up_left=0,down_left=0;
 reg[8:0]mleft=0;reg[13:0]hleft=0,nleft=0;reg[3:0]row_mod=0;
 reg[9:0]xstride=0,gsum=0;reg[12:0]up17=0,down17=0;reg[14:0]up51=0,down51=0,capacity=0;
 reg[13:0]ystride=0;reg[17:0]xwords=0;reg[20:0]upwords=0,downwords=0;reg[19:0]ywords=0;
 reg[24:0]xm1=0,bm1=0,um1=0,dm1=0,ym1=0;reg[25:0]sum[0:10];reg[10:0]high_ones=0;
 wire[10:0]range_bad,alignment_bad;
 genvar i;
 generate for(i=0;i<10;i=i+1)begin:B
   assign range_bad[i]=high_ones[i]&&sum[i][25]&&!(i==1&&!bias_enable);
   assign alignment_bad[i]=(bases[i*64+:4]!=0)&&!(i==1&&!bias_enable);
 end endgenerate
 assign range_bad[10]=high_ones[10]&&sum[10][25];assign alignment_bad[10]=ybase[3:0]!=0;
 assign prepared_command=raw;assign prepared_invalid=invalid;assign prepared_valid=state==HOLD&&!rst;
 assign command_ready=state==IDLE&&!rst;
 assign geometry={ywords,downwords,upwords,xwords,down_nt,up_nt,mb};
 integer p;
 always @(posedge clk)begin
   if(rst)begin
     state<=IDLE;raw<=0;invalid<=0;mb<=0;up_nt<=0;down_nt<=0;up_left<=0;down_left<=0;
     mleft<=0;hleft<=0;nleft<=0;row_mod<=0;xstride<=0;gsum<=0;up17<=0;down17<=0;up51<=0;down51<=0;
     capacity<=0;ystride<=0;xwords<=0;upwords<=0;downwords<=0;ywords<=0;
     xm1<=0;bm1<=0;um1<=0;dm1<=0;ym1<=0;high_ones<=0;for(p=0;p<11;p=p+1)sum[p]<=0;
   end else case(state)
     IDLE:if(command_valid&&command_ready)begin
       raw<=command_data;invalid<=0;mb<=0;up_nt<=0;down_nt<=0;row_mod<=0;capacity<=0;ystride<=0;
       xwords<=0;upwords<=0;downwords<=0;ywords<=0;state<=STRIDE17;
     end
     STRIDE17:begin
       if(!simple_ok)begin invalid<=1;state<=HOLD;end
       else begin
         up17<=gin+(gin<<4);down17<=gout+(gout<<4);xstride<=(gin>>2)+((gin>>2)<<3);gsum<={1'b0,gin}+{1'b0,gout};
         mleft<=m;hleft<=h;nleft<=n;state<=STRIDE51;
         for(p=0;p<10;p=p+1)high_ones[p]<=&bases[p*64+25+:39];high_ones[10]<=&ybase[63:25];
       end
     end
     STRIDE51:begin up51<=up17+(up17<<1);down51<=down17+(down17<<1);state<=GEOM;end
     GEOM:begin
       if(mleft!=0)begin
         mleft<=mleft-1'b1;xwords<=xwords+xstride;
         if(row_mod==0)begin mb<=mb+1'b1;capacity<=capacity+gsum;ystride<=ystride+240;end
         if(row_mod==9)row_mod<=0;else row_mod<=row_mod+1'b1;
       end
       if(hleft!=0)begin hleft<=hleft>96?hleft-96:0;up_nt<=up_nt+1'b1;end
       if(nleft!=0)begin nleft<=nleft>96?nleft-96:0;down_nt<=down_nt+1'b1;end
       if(mleft==0&&hleft==0&&nleft==0)begin up_left<=up_nt;down_left<=down_nt;state<=LENGTH;end
     end
     LENGTH:begin
       if(up_left!=0)begin up_left<=up_left-1'b1;upwords<=upwords+up51;end
       if(down_left!=0)begin down_left<=down_left-1'b1;downwords<=downwords+down51;ywords<=ywords+ystride;end
       if(up_left==0&&down_left==0)state<=MINUS;
     end
     MINUS:begin
       xm1<={3'b0,xwords,4'b0}-1'b1;bm1<={9'b0,h,2'b0}-1'b1;
       um1<={upwords,4'b0}-1'b1;dm1<={downwords,4'b0}-1'b1;ym1<={1'b0,ywords,4'b0}-1'b1;state<=SUM;
     end
     SUM:begin
       sum[0]<={1'b0,bases[24:0]}+{1'b0,xm1};sum[1]<={1'b0,bases[88:64]}+{1'b0,bm1};
       for(p=2;p<6;p=p+1)sum[p]<={1'b0,bases[p*64+:25]}+{1'b0,um1};
       for(p=6;p<10;p=p+1)sum[p]<={1'b0,bases[p*64+:25]}+{1'b0,dm1};
       sum[10]<={1'b0,ybase[24:0]}+{1'b0,ym1};state<=CHECK;
     end
     CHECK:begin invalid<=capacity>5760||(|range_bad)||(|alignment_bad);state<=HOLD;end
     HOLD:if(prepared_valid&&prepared_ready)state<=IDLE;
     default:state<=IDLE;
   endcase
 end
endmodule
