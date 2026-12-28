`timescale 1ns/1ps
// Single-clock operand store. Each incoming W word is committed in W_BEATS
// writes, with at most one in-flight word per physical bank. The fixed zero
// address is never writable. Test port for resident V groups, separate from public lifetime control.
module banked_operand_store_r1 #(
 parameter integer W_BEATS=1,
 parameter integer W_PAYLOAD=256/W_BEATS,W_SCALE=16/W_BEATS,W_WIDTH=W_PAYLOAD+W_SCALE,
 parameter integer W_BEAT_BITS=(W_BEATS==1)?1:$clog2(W_BEATS)
)(
 input wire clk,input wire rst,input wire clear_zero_slots,
 input wire x_write_valid,input wire[3:0]x_write_bank,input wire x_write_group,
 input wire[287:0]x_write_data,
 input wire x_write_header,input wire[2879:0]x_header_rows,
 input wire w_write_valid,input wire[6:0]w_write_bank,input wire[4:0]w_write_address,
 input wire[271:0]w_write_data,output wire w_write_ready,output wire w_write_idle,
 input wire read_rows_enable,input wire read_rows_is_PV,input wire read_rows_group,
 input wire[3:0]read_rows,
 input wire read_columns_enable,input wire read_columns_half,input wire[W_BEAT_BITS-1:0]read_columns_beat,
 input wire read_columns_is_PV,input wire[11:0]read_v_group_by_region,
 input wire[2:0]read_v_upper_by_region,input wire[2:0]read_v_mask_by_region,
 input wire[1:0]read_tile,input wire read_group,input wire[6:0]read_columns,
 output reg read_valid=0,output wire[2879:0]read_row_data,
 output wire[48*W_WIDTH-1:0]read_column_data,output reg zero_initialized=0);
 wire enabled=!rst&&zero_initialized&&!clear_zero_slots;
 wire read_rows_take=read_rows_enable&&enabled;
 wire read_columns_take=read_columns_enable&&enabled;
 always @(posedge clk)begin
  if(rst)begin zero_initialized<=0;read_valid<=0;end
  else begin
   if(clear_zero_slots)zero_initialized<=1;
   read_valid<=read_columns_take;
  end
 end

 wire write_half=w_write_bank>=48;
 wire[5:0]unrotated_bank=write_half?6'(w_write_bank-7'd48):6'(w_write_bank);
 wire V_address=w_write_address>=8;
 wire rotation_one=w_write_address==9||w_write_address==12||w_write_address==15||w_write_address==18;
 wire rotation_two=w_write_address==10||w_write_address==13||w_write_address==16;
 wire[2:0]region_sum={1'b0,unrotated_bank[5:4]}+{1'b0,rotation_two,rotation_one};
 wire[1:0]rotated_region=region_sum>=3?2'(region_sum-3'd3):region_sum[1:0];
 wire[5:0]physical_bank=V_address?{rotated_region,unrotated_bank[3:0]}:unrotated_bank;
 wire[W_BEATS-1:0]write_live,write_match,write_draining;
 wire[5:0]write_bank[0:W_BEATS-1];
 wire[5:0]write_address[0:W_BEATS-1];
 wire[271:0]write_word[0:W_BEATS-1];
 // Reorder only across different physical W banks. Only the oldest
 // eligible word is dispatched, and a younger word to the same bank sees
 // the same busy mask. Read completion waits for the queue and pipe.
 localparam integer QUEUE_WIDTH=6+6+272;
 reg[1:0]queue_count=0;
 reg[QUEUE_WIDTH-1:0]oldest,younger;
 wire[QUEUE_WIDTH-1:0]incoming={physical_bank,write_half,w_write_address,w_write_data};
 wire[W_BEATS-2:0]queued_oldest_busy,queued_younger_busy;
 genvar queued_stage;
 generate for(queued_stage=1;queued_stage<W_BEATS;queued_stage=queued_stage+1)begin:QUEUE_CREDIT
  assign queued_oldest_busy[queued_stage-1]=write_draining[queued_stage]&&
     oldest[QUEUE_WIDTH-1-:6]==write_bank[queued_stage];
  assign queued_younger_busy[queued_stage-1]=write_draining[queued_stage]&&
     younger[QUEUE_WIDTH-1-:6]==write_bank[queued_stage];
 end endgenerate
 wire pop_oldest=queue_count!=0&&!(|queued_oldest_busy);
 wire pop_younger=queue_count==2&&!pop_oldest&&!(|queued_younger_busy);
 wire pop=pop_oldest||pop_younger;
 // When the queue cannot dispatch, an incoming free-bank word can
 // bypass both occupied entries without increasing occupancy.
 assign w_write_ready=queue_count!=2||pop||!(|write_match);
 wire accepting=w_write_valid&&w_write_ready&&!rst&&!clear_zero_slots;
 wire bypass=accepting&&!pop&&!(|write_match);
 wire append=accepting&&!bypass;
 wire[QUEUE_WIDTH-1:0]dispatch=pop_oldest?oldest:(pop_younger?younger:incoming);
 assign write_live[0]=!rst&&!clear_zero_slots&&(pop||bypass);
 assign {write_bank[0],write_address[0],write_word[0]}=dispatch;
 assign write_match[0]=0;
 assign write_draining[0]=0;
 assign w_write_idle=queue_count==0&&!(|write_draining);
 always @(posedge clk)begin
  if(rst||clear_zero_slots)queue_count<=0;
  else begin
   if(pop_oldest&&queue_count==2)oldest<=younger;
   if(append)begin
    if(queue_count==0||(queue_count==1&&pop))oldest<=incoming;
    else younger<=incoming;
   end
   if(append&&!pop)queue_count<=queue_count+1'b1;
   if(pop&&!append)queue_count<=queue_count-1'b1;
  end
 end
 `ifndef SYNTHESIS
 wire older_same_bank=oldest[QUEUE_WIDTH-1-:6]==younger[QUEUE_WIDTH-1-:6];
 always @(posedge clk)if(!rst&&!clear_zero_slots)begin
  if(queue_count>2)$fatal(1,"write queue occupancy overflow");
  if(pop_younger&&older_same_bank)$fatal(1,"write order changed within a physical bank");
 end
 `endif
 genvar stage;
 generate for(stage=1;stage<W_BEATS;stage=stage+1)begin:WRITE_PIPELINE
  reg valid=0;
  reg[5:0]bank_id;
  reg[5:0]address;
  reg[271:0]word;
  always @(posedge clk)begin
   valid<=!rst&&!clear_zero_slots&&write_live[stage-1];
   if(write_live[stage-1])begin
    bank_id<=write_bank[stage-1];address<=write_address[stage-1];word<=write_word[stage-1];
   end
  end
  assign write_live[stage]=valid&&!rst&&!clear_zero_slots;
  assign write_bank[stage]=bank_id;
  assign write_address[stage]=address;
  assign write_word[stage]=word;
  assign write_match[stage]=valid&&physical_bank==bank_id;
  assign write_draining[stage]=valid;
 end endgenerate

 genvar bank;
 generate for(bank=0;bank<10;bank=bank+1)begin:X
  (* ram_style="block" *)reg[287:0]memory[0:15];
  initial memory[9]=288'd0;
  reg[287:0]payload;
  wire[3:0]address=bank<read_rows?(read_rows_is_PV?4'd8:{3'b0,read_rows_group}):4'd9;
  wire write_one=x_write_valid&&x_write_bank==4'(bank);
  wire write_enable=!rst&&!clear_zero_slots&&(x_write_header||write_one);
  wire[3:0]write_address=x_write_header?4'd8:{3'b0,x_write_group};
  wire[287:0]write_data=x_write_header?{x_header_rows[2560+bank*32+:32],x_header_rows[bank*256+:256]}:x_write_data;
  always @(posedge clk)begin
   if(write_enable)memory[write_address]<=write_data;
   if(read_rows_take)payload<=memory[address];
  end
  assign read_row_data[bank*256+:256]=payload[255:0];
  assign read_row_data[2560+bank*32+:32]=payload[287:256];
 `ifndef SYNTHESIS
  always @(posedge clk)if(read_rows_take)begin
   if(x_write_header&&address==8)$fatal(1,"banked row read/write collision");
   if(write_one&&address=={3'b0,x_write_group})$fatal(1,"banked Q read/write collision");
  end
 `endif
 end
 for(bank=0;bank<48;bank=bank+1)begin:W
  // RAM read width equals the two MAC steps which consume its payload when
  // W_BEATS=4. The corresponding four scale bits share each 68-bit beat.
  (* ram_style="block" *)reg[W_WIDTH-1:0]memory[0:64*W_BEATS-1];
  integer zero_beat;
  initial for(zero_beat=0;zero_beat<W_BEATS;zero_beat=zero_beat+1)memory[31*W_BEATS+zero_beat]='0;
  reg[W_WIDTH-1:0]payload;
  wire column_present=read_columns_half?
     (bank<16?read_columns[6]:(read_columns[6]&&read_columns[5])):
     (bank<32?1'b1:read_columns[6]);
  localparam integer REGION=bank/16;
  wire[3:0]V_group=read_v_group_by_region[REGION*4+:4];
  wire[4:0]V_address=5'd8+{1'b0,V_group};
  wire[5:0]V_base=read_v_mask_by_region[REGION]?{read_v_upper_by_region[REGION],V_address}:6'd31;
  wire[5:0]K_base=column_present?{read_columns_half,2'b00,read_tile,read_group}:6'd31;
  wire[5:0]read_base=read_columns_is_PV?V_base:K_base;
  localparam integer ADDRESS_WIDTH=6+$clog2(W_BEATS);
  wire[ADDRESS_WIDTH-1:0]address=ADDRESS_WIDTH'(int'(read_base)*W_BEATS+int'(read_columns_beat));
  wire[W_BEATS-1:0]bank_writes;
  wire[ADDRESS_WIDTH-1:0]candidate_address[0:W_BEATS-1];
  wire[W_WIDTH-1:0]candidate_data[0:W_BEATS-1];
  for(stage=0;stage<W_BEATS;stage=stage+1)begin:ROUTE_BEAT
   assign bank_writes[stage]=write_live[stage]&&write_bank[stage]==6'(bank);
   assign candidate_address[stage]=ADDRESS_WIDTH'(int'(write_address[stage])*W_BEATS+stage);
   assign candidate_data[stage]={write_word[stage][256+stage*W_SCALE+:W_SCALE],
                                write_word[stage][stage*W_PAYLOAD+:W_PAYLOAD]};
  end
  reg[ADDRESS_WIDTH-1:0]selected_address;
  reg[W_WIDTH-1:0]selected_data;
  integer index;
  always @* begin
   selected_address='0;selected_data='0;
   for(index=0;index<W_BEATS;index=index+1)begin
    if(bank_writes[index])begin
     selected_address=selected_address|candidate_address[index];
     selected_data=selected_data|candidate_data[index];
    end
   end
  end
  always @(posedge clk)begin
   if(|bank_writes)memory[selected_address]<=selected_data;
   if(read_columns_take)payload<=memory[address];
  end
  assign read_column_data[bank*W_WIDTH+:W_WIDTH]=payload;
 `ifndef SYNTHESIS
  always @(posedge clk)if(!rst)begin
   if(!$onehot0(bank_writes))$fatal(1,"multiple writes to one physical W bank");
   if(read_columns_take&&(|bank_writes)&&address==selected_address)$fatal(1,"physical W read/write collision");
  end
 `endif
 end endgenerate
 `ifndef SYNTHESIS
 initial if(W_BEATS!=4)$fatal(1,"unqualified operand beat count");
 always @(posedge clk)if(!rst)begin
  if(clear_zero_slots&&(x_write_valid||x_write_header||w_write_valid||read_rows_enable||read_columns_enable))
   $fatal(1,"banked zero initialization collided with work");
  if(x_write_header&&x_write_valid)$fatal(1,"two row write claimants");
  if(x_write_valid&&x_write_bank>=10)$fatal(1,"invalid private Q bank");
  if(w_write_valid&&(!w_write_ready||w_write_bank>=96||w_write_address>18||(w_write_address>=8&&w_write_bank>=64)))$fatal(1,"invalid private K/V bank, address or write credit");
  if(read_rows_enable&&(!zero_initialized||read_rows<1||read_rows>10))$fatal(1,"invalid private X read command");
  if(read_columns_enable&&(!zero_initialized||!w_write_idle||
     (!read_columns_is_PV&&read_columns!=32&&read_columns!=64&&read_columns!=96)||
     (read_columns_is_PV&&read_v_mask_by_region==0)))
   $fatal(1,"invalid private W read command or write drain");
  for(integer region=0;region<3;region=region+1)
   if(read_columns_enable&&read_columns_is_PV&&read_v_mask_by_region[region]&&read_v_group_by_region[region*4+:4]>10)
    $fatal(1,"invalid absolute V group in stripe region");
 end
 `endif
endmodule
