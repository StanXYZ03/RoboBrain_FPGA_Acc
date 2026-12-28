# Validation only: no synthesis, bitstream, hardware-manager or board commands.
proc build_system {run_dir} {
    create_project stream6_system [file join $run_dir project] -part xczu9eg-ffvb1156-2-e
    set_property board_part xilinx.com:zcu102:part0:3.4 [current_project]
    set_property target_language Verilog [current_project]
    set_property ip_repo_paths [file join $run_dir ip_repo] [current_project]
    update_ip_catalog
    create_bd_design stream6_system
    set ps [create_bd_cell -type ip -vlnv xilinx.com:ip:zynq_ultra_ps_e:* ps]
    apply_bd_automation -rule xilinx.com:bd_rule:zynq_ultra_ps_e -config {apply_board_preset "1"} $ps
    set_property -dict [list CONFIG.PSU__USE__M_AXI_GP0 {1} \
        CONFIG.PSU__USE__M_AXI_GP1 {0} CONFIG.PSU__USE__M_AXI_GP2 {0} \
        CONFIG.PSU__CRL_APB__PL0_REF_CTRL__FREQMHZ {100}] $ps
    for {set i 0} {$i < 6} {incr i} {
        set_property CONFIG.PSU__USE__S_AXI_GP${i} 1 $ps
        set_property CONFIG.PSU__SAXIGP${i}__DATA_WIDTH 128 $ps
    }
    set accel [create_bd_cell -type ip -vlnv robobrain.local:hls:q8q8_gemv_stream6:1.0 stream6]
    set clk [create_bd_cell -type ip -vlnv xilinx.com:ip:clk_wiz:* clock200]
    set_property -dict [list CONFIG.PRIM_IN_FREQ {99.990005} \
        CONFIG.CLKOUT1_REQUESTED_OUT_FREQ {200.000} CONFIG.PRIM_SOURCE {No_buffer} \
        CONFIG.USE_RESET {true} CONFIG.RESET_TYPE {ACTIVE_LOW}] $clk
    set rst [create_bd_cell -type ip -vlnv xilinx.com:ip:proc_sys_reset:* reset200]
    set_property CONFIG.C_AUX_RESET_HIGH 1 $rst
    set zero [create_bd_cell -type ip -vlnv xilinx.com:ip:xlconstant:* zero]
    set_property CONFIG.CONST_VAL 0 $zero
    connect_bd_net [get_bd_pins $zero/dout] [get_bd_pins $rst/aux_reset_in] [get_bd_pins $rst/mb_debug_sys_rst]
    connect_bd_net [get_bd_pins $ps/pl_clk0] [get_bd_pins $clk/clk_in1]
    connect_bd_net [get_bd_pins $ps/pl_resetn0] [get_bd_pins $clk/resetn] [get_bd_pins $rst/ext_reset_in]
    connect_bd_net [get_bd_pins $clk/locked] [get_bd_pins $rst/dcm_locked]
    set clock_pins [list [get_bd_pins $ps/maxihpm0_fpd_aclk] [get_bd_pins $accel/ap_clk] [get_bd_pins $rst/slowest_sync_clk]]
    set reset_pins [list [get_bd_pins $accel/ap_rst_n]]
    set ctrl [create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect:* control]
    set_property -dict [list CONFIG.NUM_SI {1} CONFIG.NUM_MI {1}] $ctrl
    connect_bd_intf_net [get_bd_intf_pins $ps/M_AXI_HPM0_FPD] [get_bd_intf_pins $ctrl/S00_AXI]
    connect_bd_intf_net [get_bd_intf_pins $ctrl/M00_AXI] [get_bd_intf_pins $accel/s_axi_control]
    lappend clock_pins [get_bd_pins $ctrl/aclk]
    lappend reset_pins [get_bd_pins $ctrl/aresetn]
    set ps_ports {HPC0 HPC1 HP0 HP1 HP2 HP3}
    for {set i 0} {$i < 6} {incr i} {
        set pname [lindex $ps_ports $i]
        set sc [create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect:* mem$i]
        set inputs [expr {$i == 5 ? 2 : 1}]
        set_property -dict [list CONFIG.NUM_SI $inputs CONFIG.NUM_MI {1}] $sc
        connect_bd_intf_net [get_bd_intf_pins $accel/m_axi_gmem_w$i] [get_bd_intf_pins $sc/S00_AXI]
        if {$i == 5} {
            connect_bd_intf_net [get_bd_intf_pins $accel/m_axi_gmem_io] [get_bd_intf_pins $sc/S01_AXI]
        }
        connect_bd_intf_net [get_bd_intf_pins $sc/M00_AXI] [get_bd_intf_pins $ps/S_AXI_${pname}_FPD]
        lappend clock_pins [get_bd_pins $ps/saxi[string tolower $pname]_fpd_aclk] [get_bd_pins $sc/aclk]
        lappend reset_pins [get_bd_pins $sc/aresetn]
        foreach level {LOW HIGH} {
            set seg [get_bd_addr_segs $ps/SAXIGP$i/${pname}_DDR_${level}]
            assign_bd_address -target_address_space [get_bd_addr_spaces $accel/Data_m_axi_gmem_w$i] $seg
            if {$i == 5} {
                assign_bd_address -target_address_space [get_bd_addr_spaces $accel/Data_m_axi_gmem_io] $seg
            }
        }
    }
    connect_bd_net [get_bd_pins $clk/clk_out1] {*}$clock_pins
    connect_bd_net [get_bd_pins $rst/peripheral_aresetn] {*}$reset_pins
    assign_bd_address -offset 0xA0000000 -range 0x10000 [get_bd_addr_segs $accel/s_axi_control/Reg]
    validate_bd_design
    set reset_high [get_property CONFIG.C_EXT_RESET_HIGH $rst]
    if {$reset_high != 0} {error "PS reset must infer low-active external reset, got $reset_high"}
    set out [open [file join $run_dir properties.csv] w]
    puts $out "property,value"
    puts $out "inferred_external_reset_high,$reset_high"
    puts $out "accelerator_clock_hz,[get_property CONFIG.FREQ_HZ [get_bd_pins $accel/ap_clk]]"
    puts $out "reset_pin_polarity,[get_property CONFIG.POLARITY [get_bd_pins $rst/ext_reset_in]]"
    close $out
    save_bd_design
    write_bd_tcl [file join $run_dir validated_bd.tcl]
    set out [open [file join $run_dir interfaces.csv] w]
    puts $out "interface,data_bits,address_bits"
    foreach iface [concat [get_bd_intf_pins $accel/m_axi_*] [get_bd_intf_pins $ps/S_AXI_*_FPD]] {
        puts $out "[get_property NAME $iface],[get_property CONFIG.DATA_WIDTH $iface],[get_property CONFIG.ADDR_WIDTH $iface]"
    }
    close $out
    set out [open [file join $run_dir addresses.csv] w]
    puts $out "space,segment,offset,range"
    foreach space [get_bd_addr_spaces $accel/Data_m_axi_*] {
        foreach seg [get_bd_addr_segs -of_objects $space] {
            puts $out "[get_property NAME $space],[get_property NAME $seg],[get_property OFFSET $seg],[get_property RANGE $seg]"
        }
    }
    close $out
    set out [open [file join $run_dir pins.csv] w]
    puts $out "pin,net"
    foreach pin [concat $clock_pins $reset_pins [list [get_bd_pins $rst/ext_reset_in]]] {
        puts $out "[get_property NAME $pin],[get_property NAME [get_bd_nets -of_objects $pin]]"
    }
    close $out
    generate_target all [get_files stream6_system.bd]
    puts "STREAM6_BD_VALIDATE=PASS"
    close_project
}

if {$argc != 1} {error "usage: build_system.tcl RUN_DIR"}
if {[catch {build_system [file normalize [lindex $argv 0]]} message options]} {
    puts stderr "STREAM6_BD_VALIDATE=FAIL: $message"
    puts stderr [dict get $options -errorinfo]
    exit 1
}
exit 0
