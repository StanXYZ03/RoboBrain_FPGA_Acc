# The generated PS/DMA design exposes a stream pair to a Verilog top-level.
set_param general.maxThreads 1
set_param synth.maxThreads 1
create_project layer15_zcu102 p -part xczu9eg-ffvb1156-2-e
set board [get_board_parts -quiet xilinx.com:zcu102:part0:3.2]
if {[llength $board] != 1} {error "expected the local 2018.3 ZCU102 3.2 board definition"}
set_property board_part $board [current_project]
set_property target_language Verilog [current_project]
create_bd_design layer15_zcu102

set ps [create_bd_cell -type ip -vlnv xilinx.com:ip:zynq_ultra_ps_e:3.2 ps]
apply_bd_automation -rule xilinx.com:bd_rule:zynq_ultra_ps_e -config {apply_board_preset "1"} $ps
set_property -dict [list CONFIG.PSU__USE__M_AXI_GP0 {1} CONFIG.PSU__USE__M_AXI_GP1 {0} \
    CONFIG.PSU__USE__S_AXI_GP2 {1} CONFIG.PSU__FPGA_PL0_ENABLE {1} \
    CONFIG.PSU__CRL_APB__PL0_REF_CTRL__FREQMHZ {100}] $ps

set dma [create_bd_cell -type ip -vlnv xilinx.com:ip:axi_dma:7.1 dma]
set_property -dict [list CONFIG.c_include_sg {0} CONFIG.c_sg_length_width {23} CONFIG.c_addr_width {40} \
    CONFIG.c_m_axis_mm2s_tdata_width {32} \
    CONFIG.c_m_axi_mm2s_data_width {128} CONFIG.c_m_axi_s2mm_data_width {128}] $dma
set reset [create_bd_cell -type ip -vlnv xilinx.com:ip:proc_sys_reset:5.0 reset]
set_property CONFIG.C_AUX_RESET_HIGH {0} $reset
set pl_clock [create_bd_cell -type ip -vlnv xilinx.com:ip:clk_wiz:6.0 pl_clock]
set ps_clock_mhz [get_property CONFIG.PSU__CRL_APB__PL0_REF_CTRL__ACT_FREQMHZ $ps]
set_property -dict [list CONFIG.PRIM_SOURCE {No_buffer} CONFIG.PRIM_IN_FREQ $ps_clock_mhz \
    CONFIG.CLKOUT1_REQUESTED_OUT_FREQ {200.000} CONFIG.RESET_TYPE {ACTIVE_LOW} CONFIG.USE_LOCKED {true}] $pl_clock
set unused_reset [create_bd_cell -type ip -vlnv xilinx.com:ip:xlconstant:1.1 unused_reset]
set_property CONFIG.CONST_VAL {0} $unused_reset
set ctrl [create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect:1.0 ctrl]
set_property -dict [list CONFIG.NUM_SI {1} CONFIG.NUM_MI {1}] $ctrl
set mem [create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect:1.0 mem]
set_property -dict [list CONFIG.NUM_SI {2} CONFIG.NUM_MI {1}] $mem
set to_compute [create_bd_intf_port -mode Master -vlnv xilinx.com:interface:axis_rtl:1.0 M_AXIS_COMPUTE]
set from_compute [create_bd_intf_port -mode Slave -vlnv xilinx.com:interface:axis_rtl:1.0 S_AXIS_COMPUTE]
set_property -dict [list CONFIG.TDATA_NUM_BYTES {4} CONFIG.HAS_TKEEP {1} CONFIG.HAS_TLAST {1} CONFIG.HAS_TREADY {1}] $from_compute
set compute_clk [create_bd_port -dir O -type clk compute_clk]
set compute_resetn [create_bd_port -dir O -type rst compute_resetn]
set_property -dict [list CONFIG.ASSOCIATED_BUSIF {M_AXIS_COMPUTE:S_AXIS_COMPUTE} \
    CONFIG.ASSOCIATED_RESET {compute_resetn}] $compute_clk
set_property CONFIG.POLARITY {ACTIVE_LOW} $compute_resetn

foreach {source destination} {
    ps/M_AXI_HPM0_FPD ctrl/S00_AXI
    ctrl/M00_AXI dma/S_AXI_LITE
    dma/M_AXI_MM2S mem/S00_AXI
    dma/M_AXI_S2MM mem/S01_AXI
    mem/M00_AXI ps/S_AXI_HP0_FPD
} {
    connect_bd_intf_net [get_bd_intf_pins $source] [get_bd_intf_pins $destination]
}
connect_bd_intf_net [get_bd_intf_pins dma/M_AXIS_MM2S] $to_compute
connect_bd_intf_net $from_compute [get_bd_intf_pins dma/S_AXIS_S2MM]
connect_bd_net [get_bd_pins ps/pl_clk0] [get_bd_pins pl_clock/clk_in1]
connect_bd_net [get_bd_pins pl_clock/clk_out1] $compute_clk
connect_bd_net [get_bd_pins pl_clock/clk_out1] [get_bd_pins {ps/maxihpm0_fpd_aclk ps/saxihp0_fpd_aclk \
    ctrl/aclk mem/aclk reset/slowest_sync_clk dma/s_axi_lite_aclk dma/m_axi_mm2s_aclk dma/m_axi_s2mm_aclk}]
connect_bd_net [get_bd_pins ps/pl_resetn0] [get_bd_pins {reset/ext_reset_in reset/aux_reset_in pl_clock/resetn}]
connect_bd_net [get_bd_pins pl_clock/locked] [get_bd_pins reset/dcm_locked]
connect_bd_net [get_bd_pins unused_reset/dout] [get_bd_pins reset/mb_debug_sys_rst]
connect_bd_net [get_bd_pins reset/peripheral_aresetn] $compute_resetn
connect_bd_net [get_bd_pins reset/peripheral_aresetn] [get_bd_pins {ctrl/aresetn mem/aresetn dma/axi_resetn}]
assign_bd_address
validate_bd_design
save_bd_design
set f [open bd_contract.txt w]
foreach segment [get_bd_addr_segs -of_objects [get_bd_addr_spaces ps/Data]] {
    puts $f "$segment offset=[get_property OFFSET $segment] range=[get_property RANGE $segment]"
}
puts $f "ps_clock_actual_mhz $ps_clock_mhz"
puts $f "compute_clock_hz [get_property CONFIG.FREQ_HZ $compute_clk]"
puts $f "dma_length_width [get_property CONFIG.c_sg_length_width $dma]"
puts $f "dma_s2mm_stream_bits [get_property CONFIG.c_s_axis_s2mm_tdata_width $dma]"
puts $f "reset_external_active_high [get_property CONFIG.C_EXT_RESET_HIGH $reset]"
puts $f "reset_auxiliary_active_high [get_property CONFIG.C_AUX_RESET_HIGH $reset]"
close $f
write_bd_tcl -force validated_bd.tcl
set bd [get_files layer15_zcu102.bd]
generate_target all $bd
set wrapper [make_wrapper -files $bd -top]
exit
