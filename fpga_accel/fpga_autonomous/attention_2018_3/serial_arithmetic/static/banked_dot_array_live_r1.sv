`timescale 1ns/1ps
// Private retiming of the unchanged packed INT8 arithmetic. Sample payload
// RAM outputs replace the wide operand copies; same packed arithmetic.
// Accept the next context at old step6 and load it one edge later at step7,
// preserving eight-cycle steady-state service and the three reservations.
module banked_dot_array_live_r1 #(
 parameter integer TM=10,TN=96,KL=4,RB=7,
 parameter integer STEPS=32/KL,PAIRS=TM*TN/STEPS/2,
 parameter integer CB=(TN>2)?$clog2(TN/2):1,
 parameter integer CW=(TM+TN)*256+TM*32+TN*16+RB,
 parameter integer PW=106+RB+CB
)(input wire clk,input wire rst,input wire operand_reset,
 input wire static_mode,input wire[3:0]static_row_block,input wire[1:0]static_group,
 input wire static_x_write_valid,input wire[3:0]static_x_write_bank,input wire[3:0]static_x_write_block,
 input wire[1:0]static_x_write_group,input wire[287:0]static_x_write_data,
 input wire static_w_write_valid,input wire[6:0]static_w_write_bank,input wire static_w_write_slot,
 input wire[1:0]static_w_write_group,input wire[271:0]static_w_write_data,
 output wire static_w_write_ready,output wire array_idle,
 input wire pv_resident,input wire[3:0]pv_group,
 input wire qk_read_valid,output wire qk_read_ready,input wire[1:0]qk_read_tile,
 input wire qk_read_group,input wire[3:0]qk_read_rows,input wire[6:0]qk_read_columns,
 input wire preload_clear,input wire preload_x_valid,input wire[3:0]preload_x_bank,
 input wire preload_x_group,input wire[287:0]preload_x_data,
 input wire preload_w_valid,input wire[6:0]preload_w_bank,input wire[4:0]preload_w_address,
 input wire[271:0]preload_w_data,output wire preload_ready,output wire zero_initialized,
 output wire[PAIRS*PW-1:0]pair_data,output wire pair_valid,input wire pair_ready,
 input wire pv_begin_valid,output wire pv_begin_ready,input wire[TM*288-1:0]pv_rows,input wire[3:0]pv_read_rows,
 input wire pv_column_valid,output wire pv_column_ready,input wire[5:0]pv_column_index,
 input wire[271:0]pv_column_data,input wire pv_column_last,output reg pv_fault=0);
 localparam integer SW=$clog2(STEPS),DXBASE=(TM+TN)*256,DWBASE=DXBASE+TM*32,ROWBASE=DWBASE+TN*16;
 // RAM outputs are the only held operand payload; no wide context copy.
 wire[2879:0]ram_rows;wire[26111:0]ram_columns;wire ram_read_valid;
 reg[1:0]pending_qk_tile=0;reg pending_qk_group=0;
 reg[3:0]pending_static_block=0;reg[1:0]pending_static_group=0;
 reg pending_v_resident=0;reg[3:0]pending_v_group=0;
 reg[3:0]pending_qk_rows=0,pending_pv_rows=0;reg[6:0]pending_qk_columns=0;
 reg scales_pending=0;
 wire[255:0]xhold[0:TM-1],whold[0:TN-1];
 reg pv_loading=0,pv_pending=0;reg[5:0]pv_expected=0;reg[1:0]pv_slot=0;
 reg busy=0,start_pending=0;reg[SW-1:0]step=0,emit_pos=0;
 reg[1:0]write_slot=0,read_slot=0,active_slot=0,pending_slot=0,slot_delay[0:3];
 reg reserved[0:2],completed[0:2];
 reg[31:0]dx[0:2][0:TM-1];reg[15:0]dw[0:2][0:TN-1];reg[RB-1:0]row0[0:2];
 wire[41:0]result_read[0:TM-1][0:TN/2-1];
 wire valid_dot[0:TM-1][0:TN/2-1][0:KL-1];
 wire signed[20:0]low_dot[0:TM-1][0:TN/2-1][0:KL-1],high_dot[0:TM-1][0:TN/2-1][0:KL-1];
 wire preload_offer=preload_clear||preload_x_valid||preload_w_valid||static_x_write_valid;
 // A static writer publishes its other slot through the upstream loader.
 // Catch physical same-address conflicts even if that loader is wrong.
 wire static_pending_collision=start_pending&&static_w_write_slot==pending_qk_tile[0]&&
      static_w_write_group==pending_static_group;
 assign static_w_write_ready=static_mode&&!rst&&!operand_reset&&!preload_offer&&zero_initialized&&
      !static_pending_collision&&static_w_write_bank<96;
 assign array_idle=preload_ready;
 assign preload_ready=!rst&&!busy&&!start_pending&&!pv_loading&&!pv_pending&&!(reserved[0]||reserved[1]||reserved[2]);
 assign qk_read_ready=!rst&&zero_initialized&&!preload_offer&&!pv_loading&&!pv_pending&&
   ((!busy&&!start_pending)||(busy&&step==STEPS-2))&&!reserved[write_slot];
 wire accept_context=qk_read_valid&&qk_read_ready;
 assign pv_begin_ready=!static_mode&&!rst&&zero_initialized&&!preload_offer&&!pv_loading&&!pv_pending&&!busy&&!start_pending&&!reserved[write_slot]&&!qk_read_valid;
 assign pv_column_ready=!rst&&pv_loading;
 wire pv_begin_take=pv_begin_valid&&pv_begin_ready;
 wire pv_column_take=pv_column_valid&&pv_column_ready;
 wire pv_bad=pv_column_take&&(pv_column_index!=pv_expected||pv_column_last!=(pv_expected==63));
 wire pv_complete=(pv_begin_take&&pv_resident&&pv_group<=10)||
                   (pv_column_take&&!pv_bad&&pv_expected==63);
 // Allocate a reservation only after all 64 columns are accepted. An
 // aborted partial load cannot leave a hole in the original result ring.
 always @(posedge clk)begin
  pv_fault<=0;
  if(rst)begin pv_loading<=0;pv_pending<=0;pv_expected<=0;pv_slot<=0;end
  else begin
   pv_pending<=pv_complete;
   if(pv_begin_take)begin
    pv_loading<=!pv_resident;pv_expected<=0;pv_slot<=write_slot;
    if(pv_resident&&pv_group>10)pv_fault<=1;
   end
   if(pv_column_take)begin
    if(pv_bad)begin pv_loading<=0;pv_fault<=1;end
    else if(pv_complete)pv_loading<=0;
    else pv_expected<=pv_expected+1'b1;
   end
  end
 end
 assign pair_valid=completed[read_slot];
 always @(posedge clk)begin
  if(rst)begin pending_qk_tile<=0;pending_qk_group<=0;pending_qk_rows<=0;pending_qk_columns<=0;pending_pv_rows<=0;scales_pending<=0;end
  else begin
   scales_pending<=start_pending||pv_pending;
   if(accept_context)begin pending_qk_tile<=qk_read_tile;pending_qk_group<=qk_read_group;pending_qk_rows<=qk_read_rows;pending_qk_columns<=qk_read_columns;end
   if(accept_context)begin
    pending_static_block<=static_row_block;pending_static_group<=static_group;
   end
   if(pv_begin_take)begin
    pending_pv_rows<=pv_read_rows;pending_v_resident<=pv_resident;pending_v_group<=pv_group;
   end
  end
 end
 (* keep="true" *) wire[271:0]shared_w_write_data_mux=
  pv_loading?pv_column_data:preload_w_data;
 banked_operand_store_r1 operands(
  .clk(clk),.rst(operand_reset),.clear_zero_slots(preload_clear&&preload_ready),
  .static_x_write_valid(static_mode&&static_x_write_valid&&preload_ready),
  .static_x_write_bank(static_x_write_bank),.static_x_write_block(static_x_write_block),
  .static_x_write_group(static_x_write_group),.static_x_write_data(static_x_write_data),
  .static_read(static_mode),.static_read_block(pending_static_block),.static_read_group(pending_static_group),
  .read_v_resident(pending_v_resident),.read_v_group(pending_v_group),
  .x_write_valid(preload_x_valid&&preload_ready),.x_write_bank(preload_x_bank),.x_write_group(preload_x_group),.x_write_data(preload_x_data),
  .x_write_header(pv_begin_take),.x_header_rows(pv_rows),
  .w_write_valid((preload_w_valid&&preload_ready)||(pv_column_take&&!pv_bad)||
                 (static_w_write_valid&&static_w_write_ready)),
  .w_write_bank(static_mode?static_w_write_bank:(pv_loading?{1'b0,pv_column_index}:preload_w_bank)),
  .w_write_address(static_mode?(5'd20+{2'd0,static_w_write_slot,static_w_write_group}):
    (pv_loading?5'd19:preload_w_address)),
  .w_write_data(static_mode?static_w_write_data:shared_w_write_data_mux),
  .read_enable(start_pending||pv_pending),.read_is_PV(pv_pending),
  .read_tile(pending_qk_tile),.read_group(pending_qk_group),
  .read_rows(pv_pending?pending_pv_rows:pending_qk_rows),.read_columns(pv_pending?7'd64:pending_qk_columns),
  .read_valid(ram_read_valid),.read_row_data(ram_rows),.read_column_data(ram_columns),.zero_initialized(zero_initialized));
 // Four regional controls per row and K lane, twelve packed MACs each.
 // The original 1920 DSP primitives, dot correction and eight-step schedule stay exact.
 localparam integer CONTROL_REGIONS=TN/24;
 wire[KL-1:0]control_va[0:TM-1][0:CONTROL_REGIONS-1],control_vm[0:TM-1][0:CONTROL_REGIONS-1];
 wire[KL-1:0]control_fm[0:TM-1][0:CONTROL_REGIONS-1],control_capture[0:TM-1][0:CONTROL_REGIONS-1],control_valid[0:TM-1][0:CONTROL_REGIONS-1];
 genvar mi,np,kl,lane,phase,bank,cr,ck;
 generate for(bank=0;bank<TM;bank=bank+1)begin:XLOAD
   assign xhold[bank]=ram_rows[bank*256+:256];
   always @(posedge clk)if(!rst&&scales_pending)dx[active_slot][bank]<=ram_rows[2560+bank*32+:32];
 end
 for(bank=0;bank<TN;bank=bank+1)begin:WLOAD
   assign whold[bank]=ram_columns[bank*272+:256];
   always @(posedge clk)if(!rst&&scales_pending)dw[active_slot][bank]<=ram_columns[bank*272+256+:16];
 end
 for(mi=0;mi<TM;mi=mi+1)begin:M
   for(cr=0;cr<CONTROL_REGIONS;cr=cr+1)begin:REGION
     for(ck=0;ck<KL;ck=ck+1)begin:KCTRL
       (* DONT_TOUCH="yes" *)packed_mac8_control_r1 control(
         .clk(clk),.rst(rst),.in_valid(busy),.first(step==0),.last(step==STEPS-1),
         .va(control_va[mi][cr][ck]),.vm(control_vm[mi][cr][ck]),.fm(control_fm[mi][cr][ck]),
         .capture(control_capture[mi][cr][ck]),.out_valid(control_valid[mi][cr][ck]));
     end
   end
   for(np=0;np<TN/2;np=np+1)begin:N
     for(kl=0;kl<KL;kl=kl+1)begin:K
       packed_mac8_shared_datapath_r1 mac(
         .clk(clk),.rst(rst),.in_valid(busy),.va(control_va[mi][np/12][kl]),.vm(control_vm[mi][np/12][kl]),
         .fm(control_fm[mi][np/12][kl]),.capture(control_capture[mi][np/12][kl]),
         .x(xhold[mi][step*(KL*8)+kl*8+:8]),.w0(whold[np*2][step*(KL*8)+kl*8+:8]),.w1(whold[np*2+1][step*(KL*8)+kl*8+:8]),
         .dot0(low_dot[mi][np][kl]),.dot1(high_dot[mi][np][kl]));
       assign valid_dot[mi][np][kl]=control_valid[mi][np/12][kl];
     end
     (* ram_style="distributed" *)reg[41:0]result_bank[0:2];
     integer q;reg signed[20:0]sum_low,sum_high;
     always @(posedge clk)begin
       if(!rst&&valid_dot[0][0][0])begin
         sum_low=0;sum_high=0;
         for(q=0;q<KL;q=q+1)begin sum_low=sum_low+low_dot[mi][np][q];sum_high=sum_high+high_dot[mi][np][q];end
         result_bank[slot_delay[3]]<={sum_high,sum_low};
       end
     end
     assign result_read[mi][np]=result_bank[read_slot];
   end
 end
 for(lane=0;lane<PAIRS;lane=lane+1)begin:O
   wire[PW-1:0]phases[0:STEPS-1];
   for(phase=0;phase<STEPS;phase=phase+1)begin:P
     localparam integer I=(phase*PAIRS+lane)/(TN/2),J=(phase*PAIRS+lane)%(TN/2);
     wire[RB-1:0]row_tag=row0[read_slot]+I;wire[CB-1:0]column_tag=J;
     assign phases[phase]={column_tag,row_tag,dw[read_slot][J*2+1],dw[read_slot][J*2],dx[read_slot][I],result_read[I][J]};
   end
   assign pair_data[lane*PW+:PW]=phases[emit_pos];
 end endgenerate
 integer a;
 always @(posedge clk)begin
   if(rst)begin
     busy<=0;start_pending<=0;step<=0;emit_pos<=0;write_slot<=0;read_slot<=0;active_slot<=0;pending_slot<=0;
     for(a=0;a<3;a=a+1)begin reserved[a]<=0;completed[a]<=0;end
     for(a=0;a<4;a=a+1)slot_delay[a]<=0;
   end else begin
     slot_delay[0]<=active_slot;for(a=1;a<4;a=a+1)slot_delay[a]<=slot_delay[a-1];
     start_pending<=accept_context;
     if(busy)begin if(step==STEPS-1)busy<=0;else step<=step+1'b1;end
     if(start_pending)begin row0[pending_slot]<=0;active_slot<=pending_slot;busy<=1;step<=0;end
     if(pv_pending)begin active_slot<=pv_slot;busy<=1;step<=0;end
     if(pv_begin_take)row0[write_slot]<=0;
     if(pv_complete)begin reserved[write_slot]<=1;write_slot<=(write_slot==2)?0:write_slot+1'b1;end
     if(accept_context)begin reserved[write_slot]<=1;pending_slot<=write_slot;write_slot<=(write_slot==2)?0:write_slot+1'b1;end
     if(valid_dot[0][0][0])completed[slot_delay[3]]<=1;
     if(pair_valid&&pair_ready)begin
       if(emit_pos==STEPS-1)begin emit_pos<=0;reserved[read_slot]<=0;completed[read_slot]<=0;read_slot<=(read_slot==2)?0:read_slot+1'b1;end
       else emit_pos<=emit_pos+1'b1;
     end
   end
 end
 `ifndef SYNTHESIS
 always @(posedge clk)if(!rst)begin
   if(start_pending&&busy&&step!=STEPS-1)$fatal(1,"delayed context overwrote an active K block");
   if(start_pending&&!reserved[pending_slot])$fatal(1,"delayed load without reservation");
 end
 always @(posedge clk)if(!rst)begin
   if(scales_pending&&!ram_read_valid)$fatal(1,"banked scale capture without RAM completion");
   if(preload_ready&&((preload_clear&&(preload_x_valid||preload_w_valid))||(preload_x_valid&&preload_w_valid)))$fatal(1,"two preload claimants");
   if(accept_context&&(qk_read_rows<1||qk_read_rows>10||(qk_read_columns!=32&&qk_read_columns!=64&&qk_read_columns!=96)))$fatal(1,"invalid private QK command");
   if(pv_begin_take&&(pv_read_rows<1||pv_read_rows>10))$fatal(1,"invalid private PV rows");
   if((start_pending||pv_pending)&&!zero_initialized)$fatal(1,"uninitialized operand zero slots");
 end
 always @(posedge clk)if(!rst)begin
   if(pv_pending&&busy)$fatal(1,"PV launch overwrote active G32");
   if(pv_pending&&!reserved[pv_slot])$fatal(1,"PV launch without complete reservation");
   if(pv_begin_take&&accept_context)$fatal(1,"two input claimants");
   if(pv_complete&&accept_context)$fatal(1,"PV and wide reservation collision");
 end
 reg previous_mode=0;
 always @(posedge clk)begin
   previous_mode<=static_mode;
   if(!rst&&previous_mode!=static_mode&&!array_idle)$fatal(1,"source switched before draining");
   if(!rst&&static_mode&&(preload_w_valid||preload_x_valid))$fatal(1,"attention preload during static lease");
 end
 initial if(TM!=10||TN!=96||KL!=4||RB!=7)$fatal(1,"qualified banked QK PV geometry");
 initial if(TM<=0||TN<2||TN%2||!(KL==4||KL==8)||TM*TN%(STEPS*2))$fatal(1,"unsupported geometry");
 `endif
endmodule
