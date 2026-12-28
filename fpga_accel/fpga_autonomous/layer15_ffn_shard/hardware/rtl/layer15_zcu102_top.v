`timescale 1ns/1ps

module layer15_zcu102_top;
    wire clk, resetn;
    wire [31:0] tx_data, rx_data;
    wire [3:0] tx_keep, rx_keep;
    wire tx_valid, tx_ready, tx_last, rx_valid, rx_ready, rx_last;

    layer15_zcu102_wrapper board (
        .compute_clk(clk), .compute_resetn(resetn),
        .M_AXIS_COMPUTE_tdata(tx_data), .M_AXIS_COMPUTE_tkeep(tx_keep),
        .M_AXIS_COMPUTE_tvalid(tx_valid), .M_AXIS_COMPUTE_tready(tx_ready), .M_AXIS_COMPUTE_tlast(tx_last),
        .S_AXIS_COMPUTE_tdata(rx_data), .S_AXIS_COMPUTE_tkeep(rx_keep),
        .S_AXIS_COMPUTE_tvalid(rx_valid), .S_AXIS_COMPUTE_tready(rx_ready), .S_AXIS_COMPUTE_tlast(rx_last)
    );

    shard_stream_bd #(.BATCH(1)) compute (
        .clk(clk), .resetn(resetn),
        .s_data(tx_data), .s_keep(tx_keep), .s_valid(tx_valid), .s_ready(tx_ready), .s_last(tx_last),
        .m_data(rx_data), .m_keep(rx_keep), .m_valid(rx_valid), .m_ready(rx_ready), .m_last(rx_last)
    );
endmodule
