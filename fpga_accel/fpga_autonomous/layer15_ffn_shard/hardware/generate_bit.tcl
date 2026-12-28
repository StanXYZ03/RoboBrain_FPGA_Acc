set_param general.maxThreads 1
open_checkpoint board_routed.dcp
set mmcm [get_cells -hierarchical -quiet -filter {REF_NAME =~ MMCME*_ADV && NAME =~ *pl_clock*}]
set compute_clock [get_clocks -of_objects [get_pins compute/clk]]
if {[llength $mmcm] != 1 || [llength $compute_clock] != 1 ||
    abs([get_property CLKOUT0_DIVIDE_F $mmcm]-6.750)>0.001 ||
    abs([get_property PERIOD $compute_clock]-5.625000)>0.015} {
    error "the routed bitstream source did not preserve the qualified hardware clock"
}
write_bitstream -force layer15_zcu102.bit
exit
