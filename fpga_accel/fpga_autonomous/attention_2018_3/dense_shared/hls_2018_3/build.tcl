if {[catch {
open_project p
set_top fp_pair_unit
add_files fp_pair_unit.cpp -cflags "-std=c++11 -ffp-contract=off"
add_files -tb tb_fp_pair.cpp -cflags "-std=c++11 -ffp-contract=off"
open_solution s
set_part xczu9eg-ffvb1156-2-e
create_clock -period 5.0 -name default
set_clock_uncertainty 1.35
csim_design
csynth_design
} message]} {
 puts stderr "$message"
 exit 1
}
exit
