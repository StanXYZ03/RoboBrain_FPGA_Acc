`timescale 1ns/1ps
// Fixed 4-token x 8-output x 32-K exact dot stage. This replaces neither the
// complete matrix kernel nor its FP32 scale consumer until integration passes.
// Context: X[4][32] bytes, W[8][32] bytes, dx[4] FP32, dw[8] FP16, row0[7].
// All fields little-endian by lane. Two K lanes use 32 physical DSP48E2s.
module packed_dot_tile(
    input wire clk,input wire rst,
    input wire [3334:0] context_data,input wire context_valid,output wire context_ready,
    output wire [114:0] pair_data,output wire pair_valid,input wire pair_ready
);
    // Hold the context and select its current bytes. A parallel-load shifting
    // register otherwise costs a load/shift mux for almost every stored bit.
    reg [255:0] xhold[0:3],whold[0:7];
    reg busy=0;reg [3:0] step=0;
    reg [1:0] write_slot=0,read_slot=0,active_slot=0;
    reg reserved[0:2],completed[0:2];reg [3:0] emit_pos=0;
    reg [1:0] slot_delay[0:3];
    reg [31:0] dx[0:2][0:3];reg [15:0] dw[0:2][0:7];reg [6:0] row0[0:2];
    reg signed[20:0] result[0:2][0:3][0:7];
    wire valid_dot[0:3][0:3][0:1];
    wire signed[20:0] dot_low[0:3][0:3][0:1],dot_high[0:3][0:3][0:1];
    assign context_ready=!busy&&!reserved[write_slot];
    assign pair_valid=completed[read_slot];
    wire [1:0] emit_mi=emit_pos[3:2],emit_np=emit_pos[1:0];
    assign pair_data={emit_np,(row0[read_slot]+{5'd0,emit_mi}),
        dw[read_slot][{emit_np,1'b1}],dw[read_slot][{emit_np,1'b0}],dx[read_slot][emit_mi],
        result[read_slot][emit_mi][{emit_np,1'b1}],result[read_slot][emit_mi][{emit_np,1'b0}]};
    genvar mi,np,kl;
    generate for(mi=0;mi<4;mi=mi+1)begin:M
      for(np=0;np<4;np=np+1)begin:N
        for(kl=0;kl<2;kl=kl+1)begin:K
          packed_mac_probe mac(clk,rst,busy,(step==0),(step==15),
            xhold[mi][step*16+kl*8+:8],whold[np*2][step*16+kl*8+:8],whold[np*2+1][step*16+kl*8+:8],
            valid_dot[mi][np][kl],dot_low[mi][np][kl],dot_high[mi][np][kl]);
        end
      end
    end endgenerate
    integer a,b,c;
    always @(posedge clk)begin
        if(rst)begin
            busy<=0;step<=0;write_slot<=0;read_slot<=0;active_slot<=0;emit_pos<=0;
            for(a=0;a<3;a=a+1)begin reserved[a]<=0;completed[a]<=0;end
            for(a=0;a<4;a=a+1)slot_delay[a]<=0;
        end else begin
            slot_delay[0]<=active_slot;
            for(a=1;a<4;a=a+1)slot_delay[a]<=slot_delay[a-1];
            if(context_valid&&context_ready)begin
                for(a=0;a<4;a=a+1)begin
                    xhold[a]<=context_data[a*256+:256];dx[write_slot][a]<=context_data[3072+a*32+:32];
                end
                for(a=0;a<8;a=a+1)begin
                    whold[a]<=context_data[1024+a*256+:256];dw[write_slot][a]<=context_data[3200+a*16+:16];
                end
                row0[write_slot]<=context_data[3328+:7];reserved[write_slot]<=1;
                active_slot<=write_slot;write_slot<=(write_slot==2)?0:write_slot+1'b1;
                busy<=1;step<=0;
            end
            if(busy)begin
                if(step==15)busy<=0;else step<=step+1'b1;
            end
            if(valid_dot[0][0][0])begin
                for(a=0;a<4;a=a+1)for(b=0;b<4;b=b+1)begin
                    result[slot_delay[3]][a][b*2]<=dot_low[a][b][0]+dot_low[a][b][1];
                    result[slot_delay[3]][a][b*2+1]<=dot_high[a][b][0]+dot_high[a][b][1];
                end
                completed[slot_delay[3]]<=1;
            end
            if(pair_valid&&pair_ready)begin
                if(emit_pos==15)begin
                    emit_pos<=0;reserved[read_slot]<=0;completed[read_slot]<=0;
                    read_slot<=(read_slot==2)?0:read_slot+1'b1;
                end else emit_pos<=emit_pos+1'b1;
            end
        end
    end
endmodule
