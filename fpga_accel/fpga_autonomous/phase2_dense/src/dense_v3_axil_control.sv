`timescale 1ns/1ps
// V3-only AXI-Lite32 register bank, independent AW/W channels, single response.
// START snapshots by locking configuration until a latched completion is ACKed.
// It is a new interface, not a replacement for any existing NX/PL contract.
module dense_v3_axil_control(
 input wire clk,input wire rst,
 input wire[7:0]s_awaddr,input wire s_awvalid,output wire s_awready,
 input wire[31:0]s_wdata,input wire[3:0]s_wstrb,input wire s_wvalid,output wire s_wready,
 output reg[1:0]s_bresp=0,output reg s_bvalid=0,input wire s_bready,
 input wire[7:0]s_araddr,input wire s_arvalid,output wire s_arready,
 output reg[31:0]s_rdata=0,output reg[1:0]s_rresp=0,output reg s_rvalid=0,input wire s_rready,
 output reg command_valid=0,input wire command_ready,
 output wire[8:0]command_m,output wire[13:0]command_n,output wire[13:0]command_k,
 output wire command_load_activation,output wire[63:0]command_cache_key,
 output wire[319:0]command_read_bases,output wire[63:0]command_write_base,
 input wire result_valid,output wire result_ready,input wire[2:0]result_status,
 input wire result_cache_hit,input wire[63:0]activation_bytes,input wire[255:0]weight_bytes,
 input wire[63:0]output_bytes,input wire[63:0]cycles);
 reg aw_held=0,w_held=0,running=0,completion=0;
 reg[7:0]aw=0;reg[31:0]wd=0;reg[3:0]ws=0;
 reg[31:0]m=0,n=0,k=0,flags=0;reg[63:0]key=0,ybase=0;reg[319:0]bases=0;
 reg[2:0]saved_status=0;reg saved_hit=0;
 reg[63:0]saved_x=0,saved_y=0,saved_cycles=0;reg[255:0]saved_weights=0;
 assign s_awready=!aw_held&&!s_bvalid;assign s_wready=!w_held&&!s_bvalid;
 assign s_arready=!s_rvalid||s_rready;
 assign command_m=m[8:0];assign command_n=n[13:0];assign command_k=k[13:0];
 assign command_load_activation=flags[0];assign command_cache_key=key;
 assign command_read_bases=bases;assign command_write_base=ybase;
 assign result_ready=running&&!completion;
 wire locked=command_valid||running||completion;
 function automatic[31:0]merge(input[31:0]old_value,input[31:0]new_value,input[3:0]strobe);
   integer j;begin merge=old_value;for(j=0;j<4;j=j+1)if(strobe[j])merge[j*8+:8]=new_value[j*8+:8];end
 endfunction
 reg[31:0]read_value;reg read_known;
 integer i;
 always @*begin
   read_known=1;read_value=0;
   case(s_araddr)
     8'h00:read_value={29'b0,completion,running,command_valid};
     8'h04:read_value={23'b0,saved_hit,5'b0,saved_status};
     8'h08:read_value=32'h44335633;
     8'h0c:read_value=32'h00030001;
     8'h10:read_value=m;8'h14:read_value=n;8'h18:read_value=k;8'h1c:read_value=flags;
     8'h20:read_value=key[31:0];8'h24:read_value=key[63:32];
     8'h58:read_value=ybase[31:0];8'h5c:read_value=ybase[63:32];
     8'h60:read_value=saved_x[31:0];8'h64:read_value=saved_x[63:32];
     8'h88:read_value=saved_y[31:0];8'h8c:read_value=saved_y[63:32];
     8'h90:read_value=saved_cycles[31:0];8'h94:read_value=saved_cycles[63:32];
     default:begin
       read_known=0;
       for(integer j=0;j<10;j=j+1)if(s_araddr==8'h30+j*4)begin read_known=1;read_value=bases[j*32+:32];end
       for(integer j=0;j<8;j=j+1)if(s_araddr==8'h68+j*4)begin read_known=1;read_value=saved_weights[j*32+:32];end
     end
   endcase
 end
 reg write_known;reg[31:0]merged;
 always @(posedge clk)begin
   if(rst)begin
     aw_held<=0;w_held<=0;running<=0;completion<=0;command_valid<=0;
     s_bvalid<=0;s_bresp<=0;s_rvalid<=0;s_rresp<=0;s_rdata<=0;
     aw<=0;wd<=0;ws<=0;m<=0;n<=0;k<=0;flags<=0;key<=0;ybase<=0;bases<=0;
     saved_status<=0;saved_hit<=0;saved_x<=0;saved_y<=0;saved_cycles<=0;saved_weights<=0;
   end else begin
     if(s_bvalid&&s_bready)s_bvalid<=0;
     if(s_awvalid&&s_awready)begin aw<=s_awaddr;aw_held<=1;end
     if(s_wvalid&&s_wready)begin wd<=s_wdata;ws<=s_wstrb;w_held<=1;end
     if(command_valid&&command_ready)command_valid<=0;
     if(result_valid&&result_ready)begin
       running<=0;completion<=1;saved_status<=result_status;saved_hit<=result_cache_hit;
       saved_x<=activation_bytes;saved_weights<=weight_bytes;saved_y<=output_bytes;saved_cycles<=cycles;
     end
     if(s_rvalid&&s_rready)s_rvalid<=0;
     if(s_arvalid&&s_arready)begin s_rvalid<=1;s_rdata<=read_value;s_rresp<=read_known?0:2;end
     if(aw_held&&w_held&&!s_bvalid)begin
       aw_held<=0;w_held<=0;s_bvalid<=1;s_bresp<=0;write_known=0;
       if(aw==0)begin
         write_known=1;merged=merge(32'b0,wd,ws);
         if(merged==1&&!locked)begin command_valid<=1;running<=1;end
         else if(merged==2&&completion)completion<=0;
         else if(merged!=0)s_bresp<=2;
       end else if(!locked)begin
         case(aw)
           8'h10:begin write_known=1;merged=merge(m,wd,ws);if(merged<=511)m<=merged;else s_bresp<=2;end
           8'h14:begin write_known=1;merged=merge(n,wd,ws);if(merged<=16383)n<=merged;else s_bresp<=2;end
           8'h18:begin write_known=1;merged=merge(k,wd,ws);if(merged<=16383)k<=merged;else s_bresp<=2;end
           8'h1c:begin write_known=1;merged=merge(flags,wd,ws);if(merged<=1)flags<=merged;else s_bresp<=2;end
           8'h20:begin write_known=1;key[31:0]<=merge(key[31:0],wd,ws);end
           8'h24:begin write_known=1;key[63:32]<=merge(key[63:32],wd,ws);end
           8'h58:begin write_known=1;ybase[31:0]<=merge(ybase[31:0],wd,ws);end
           8'h5c:begin write_known=1;ybase[63:32]<=merge(ybase[63:32],wd,ws);end
           default:for(i=0;i<10;i=i+1)if(aw==8'h30+i*4)begin write_known=1;bases[i*32+:32]<=merge(bases[i*32+:32],wd,ws);end
         endcase
       end
       if(!write_known)s_bresp<=2;
     end
   end
 end
endmodule
