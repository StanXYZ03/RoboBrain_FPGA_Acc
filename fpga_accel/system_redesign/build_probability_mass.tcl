# Regenerate the mass update lane required by native_u25_mass_state_r2.
# Run from an empty build directory using Vitis HLS 2023.2.
set src [file dirname [file normalize [info script]]]
set top fixed_probability_mass_lane
if {[file exists ${top}_project]} {error "Use a new build directory"}
open_project ${top}_project
set_top $top
add_files [file join $src probability_state_cost.cpp]
add_files -tb [file join $src probability_state_cost_tb.cpp] -cflags "-DBOUNDED_COSIM -ffp-contract=off"
open_solution solution -flow_target vivado
set_part {xczu9eg-ffvb1156-2-e}
create_clock -period 5
config_compile -pipeline_loops 0
csynth_design
exit
