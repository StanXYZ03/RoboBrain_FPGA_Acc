`timescale 1ns/1ps
// One N96 tile at a time. All original alpha/beta values are retained;
// Two rows issue alpha/beta concurrently. Each row preserves the
// backward group recurrence and both original FP32 rounding points.
module coefficient_scale_repeat_r1(
 input wire clk,input wire rst,
 input wire input_valid,output wire input_ready,input wire[15:0]input_owner_tag,
 input wire[187:0]input_meta,input wire[2:0]input_group,
 input wire[511:0]input_values,input wire[31:0]input_mask,input wire[15:0]input_private_tag,
 output wire output_valid,input wire output_ready,output wire[15:0]output_owner_tag,
 output wire[187:0]output_meta,output wire[159:0]output_gamma,
 output wire[959:0]output_scales,output wire[479:0]output_weights,
 output wire[9:0]output_row_mask,output wire[29:0]output_group_mask,
 output wire busy,output reg fatal_error=0,output reg[7:0]fatal_code=0,
 output reg[187:0]fatal_owner_meta=0,output reg[187:0]fatal_received_meta=0,
 output wire owned_transport_ready
);
 localparam[2:0]COLLECT=0,ISSUE=1,DRAIN_GROUP=2,DRAIN_SCALES=3,HOLD_OUTPUT=4;
 reg[2:0]state=COLLECT;reg[187:0]meta=0;reg[15:0]owner_tag=0;
 reg[3:0]rows=0,issue_row=0;reg[1:0]groups=0,next_group=0,issue_group=0;
 reg[29:0]scale_seen=0;reg[5:0]scale_count=0;
 reg[15:0]alphas[0:29],betas[0:29],tails[0:9],gammas[0:9],weights[0:29];
 reg[31:0]scales[0:29];
 wire first=next_group==0;
 wire[3:0]packet_rows=first?input_meta[18:15]:rows;
 wire[1:0]packet_groups=first?input_meta[14:13]:groups;
 wire[31:0]expected_mask;
 genvar ml;
 generate for(ml=0;ml<32;ml=ml+1)begin:EXPECTED_COEFFICIENT_MASK
  assign expected_mask[ml]=(ml/2)<packet_rows;
 end endgenerate
 wire shape_good=input_meta[187:180]==2&&input_meta[179]&&
  input_meta[18:15]>=1&&input_meta[18:15]<=10&&
  (input_meta[14:8]==32||input_meta[14:8]==64||input_meta[14:8]==96);
 wire packet_good=shape_good&&input_group=={1'b0,next_group}&&input_mask==expected_mask&&
  (first||(input_meta==meta&&input_owner_tag==owner_tag));
 reg first_alpha_bad;
 integer r,i;
 always @*begin
  first_alpha_bad=0;
  for(integer ar=0;ar<10;ar=ar+1)
   if(first&&input_meta[66:51]==0&&ar<packet_rows&&input_values[(ar*2)*16+:16]!=0)first_alpha_bad=1;
 end
 assign input_ready=!rst&&!fatal_error&&state==COLLECT;
 assign owned_transport_ready=!fatal_error&&state==COLLECT;
 wire accept=input_valid&&input_ready;
 assign output_valid=!rst&&!fatal_error&&state==HOLD_OUTPUT;
 assign output_owner_tag=owner_tag;assign output_meta=meta;
 assign busy=state!=COLLECT||next_group!=0;
 genvar x;
 generate for(x=0;x<10;x=x+1)begin:OUT_ROW
  assign output_gamma[x*16+:16]=x<rows?gammas[x]:16'd0;
  assign output_row_mask[x]=x<rows;
 end
 for(x=0;x<30;x=x+1)begin:OUT_GROUP
  assign output_scales[x*32+:32]=(x/3)<rows&&(x%3)<groups?scales[x]:32'd0;
  assign output_weights[x*16+:16]=(x/3)<rows&&(x%3)<groups?weights[x]:16'd0;
  assign output_group_mask[x]=(x/3)<rows&&(x%3)<groups;
 end endgenerate
 wire[1:0]scale_valid,scale_ready,beta_valid,alpha_valid;
 wire[15:0]alpha_value[0:1],alpha_tag[0:1],beta_value[0:1],beta_tag[0:1],scale_tag[0:1];
 wire[31:0]scale_value[0:1];
 wire[5:0]scale_index[0:1];
 wire[5:0]scale_arrivals={5'd0,scale_valid[0]}+{5'd0,scale_valid[1]};
 genvar lane;
 generate for(lane=0;lane<2;lane=lane+1)begin:ROW_LANE
  wire[3:0]row_index=issue_row+4'(lane);
  wire issue=state==ISSUE&&!fatal_error&&row_index<rows;
  wire[5:0]operand_index=row_index*3+issue_group;
  wire[15:0]ticket={9'd0,issue_group,row_index,1'b0};
  u16_fold_product_pipe_r1 tail_step(clk,rst||fatal_error,issue,,alphas[operand_index],tails[row_index],ticket,
    alpha_valid[lane],1'b1,alpha_value[lane],alpha_tag[lane]);
  u16_fold_product_pipe_r1 weight_step(clk,rst||fatal_error,issue,,betas[operand_index],tails[row_index],ticket,
    beta_valid[lane],1'b1,beta_value[lane],beta_tag[lane]);
  p_scale_u16_repeat_r1 convert_weight(clk,rst||fatal_error,beta_valid[lane],scale_ready[lane],
    beta_value[lane],beta_tag[lane],scale_valid[lane],1'b1,scale_value[lane],scale_tag[lane]);
  assign scale_index[lane]=scale_tag[lane][4:1]*3+scale_tag[lane][6:5];
 end endgenerate
 integer leg;
 always @(posedge clk)begin
  if(rst)begin
   state<=COLLECT;next_group<=0;rows<=0;groups<=0;scale_seen<=0;scale_count<=0;
   fatal_error<=0;fatal_code<=0;meta<=0;owner_tag<=0;
   fatal_owner_meta<=0;fatal_received_meta<=0;issue_row<=0;issue_group<=0;
  end else if(!fatal_error)begin
   if(accept)begin
    if(!packet_good||first_alpha_bad)begin
     fatal_error<=1;fatal_code<=!packet_good?8'h61:8'h62;
     fatal_owner_meta<=first?input_meta:meta;fatal_received_meta<=input_meta;
    end else begin
     if(first)begin meta<=input_meta;owner_tag<=input_owner_tag;rows<=packet_rows;groups<=packet_groups;end
     for(r=0;r<10;r=r+1)begin
      alphas[r*3+input_group]<=input_values[(r*2)*16+:16];
      betas[r*3+input_group]<=input_values[(r*2+1)*16+:16];
     end
     if(input_group+1==packet_groups)begin
      state<=ISSUE;issue_group<=packet_groups-1'b1;issue_row<=0;
      next_group<=0;scale_seen<=0;scale_count<=0;
      for(r=0;r<10;r=r+1)tails[r]<=16'hffff;
     end else next_group<=next_group+1'b1;
    end
   end
   if(state==ISSUE)begin
    if({1'b0,issue_row}+5'd2>={1'b0,rows})state<=DRAIN_GROUP;
    else issue_row<=issue_row+4'd2;
   end
   for(leg=0;leg<2;leg=leg+1)begin
    if(beta_valid[leg])begin
     weights[beta_tag[leg][4:1]*3+beta_tag[leg][6:5]]<=beta_value[leg];
     if(!scale_ready[leg])begin fatal_error<=1;fatal_code<=8'h63;fatal_owner_meta<=meta;end
    end
    if(alpha_valid[leg])begin
     tails[alpha_tag[leg][4:1]]<=alpha_value[leg];
     if(alpha_tag[leg][6:5]==0)gammas[alpha_tag[leg][4:1]]<=alpha_value[leg];
     if(alpha_tag[leg][4:1]+1==rows)begin
      if(alpha_tag[leg][6:5]!=0)begin state<=ISSUE;issue_group<=alpha_tag[leg][6:5]-1'b1;issue_row<=0;end
      else state<=DRAIN_SCALES;
     end
    end
    if(scale_valid[leg])begin
     if(scale_seen[scale_index[leg]])begin fatal_error<=1;fatal_code<=8'h64;fatal_owner_meta<=meta;end
     scales[scale_index[leg]]<=scale_value[leg];scale_seen[scale_index[leg]]<=1;
    end
   end
   if(|scale_valid)scale_count<=scale_count+scale_arrivals;
   if(state==DRAIN_SCALES&&scale_count==rows*groups)state<=HOLD_OUTPUT;
   if(output_valid&&output_ready)begin state<=COLLECT;next_group<=0;scale_seen<=0;scale_count<=0;end
  end
 end
`ifndef SYNTHESIS
 reg held=0;reg[1843:0]held_data;
 wire[1843:0]all_output={output_owner_tag,output_meta,output_gamma,output_scales,output_weights,output_row_mask,output_group_mask};
 always @(posedge clk)begin
  if(rst)held<=0;
  else begin
   if(held&&!fatal_error&&all_output!==held_data)$fatal(1,"held scale tile changed");
   held<=output_valid&&!output_ready;
   if(output_valid&&!output_ready)held_data<=all_output;
  end
 end
`endif
endmodule
