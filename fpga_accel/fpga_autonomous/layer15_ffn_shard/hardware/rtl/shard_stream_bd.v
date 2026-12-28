`timescale 1ns/1ps

module shard_stream_bd #(
    parameter integer BATCH=0
) (
    (* X_INTERFACE_INFO = "xilinx.com:signal:clock:1.0 clk CLK",
       X_INTERFACE_PARAMETER = "ASSOCIATED_BUSIF S_AXIS:M_AXIS, ASSOCIATED_RESET resetn" *)
    input wire clk,
    (* X_INTERFACE_INFO = "xilinx.com:signal:reset:1.0 resetn RST", X_INTERFACE_PARAMETER = "POLARITY ACTIVE_LOW" *)
    input wire resetn,
    (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 S_AXIS TDATA" *)
    input wire [31:0] s_data,
    (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 S_AXIS TKEEP" *)
    input wire [3:0] s_keep,
    (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 S_AXIS TVALID" *)
    input wire s_valid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 S_AXIS TREADY" *)
    output wire s_ready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 S_AXIS TLAST" *)
    input wire s_last,
    (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 M_AXIS TDATA" *)
    output wire [31:0] m_data,
    (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 M_AXIS TKEEP" *)
    output wire [3:0] m_keep,
    (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 M_AXIS TVALID" *)
    output wire m_valid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 M_AXIS TREADY" *)
    input wire m_ready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 M_AXIS TLAST" *)
    output wire m_last
);
    assign m_keep = 4'b1111;
    wire request_valid,request_ready,request_last,reply_valid,reply_ready,reply_last,weights_ready;
    wire [31:0] request_data,reply_data;

    generate
        if (BATCH) begin: batch_dma
            shard_dma_batch_axis bridge(.clk(clk),.rst(!resetn),.weights_ready(weights_ready),
                .s_data(s_data),.s_valid(s_valid),.s_ready(s_ready),.s_last(s_last),
                .m_data(m_data),.m_valid(m_valid),.m_ready(m_ready),.m_last(m_last),
                .request_data(request_data),.request_valid(request_valid),.request_ready(request_ready),.request_last(request_last),
                .reply_data(reply_data),.reply_valid(reply_valid),.reply_ready(reply_ready),.reply_last(reply_last));
        end else begin: direct_dma
            assign {request_data,request_valid,request_last}={s_data,s_valid,s_last};
            assign s_ready=request_ready;
            assign {m_data,m_valid,m_last}={reply_data,reply_valid,reply_last};
            assign reply_ready=m_ready;
        end
    endgenerate

`ifndef SYNTHESIS
    always @(posedge clk) if(resetn && s_valid && s_ready && s_keep!=4'b1111)
        $fatal(1,"DMA frame must be aligned to complete stream words");
`endif

    shard_axis_adapter shard (
        .clk(clk), .rst(!resetn),
        .s_data(request_data), .s_valid(request_valid), .s_ready(request_ready), .s_last(request_last),
        .m_data(reply_data), .m_valid(reply_valid), .m_ready(reply_ready), .m_last(reply_last),
        .weights_ready(weights_ready)
    );
endmodule
