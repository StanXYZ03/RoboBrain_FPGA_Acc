#include "nonlinear_pwl.h"
#include <hls_stream.h>
extern "C" void nonlinear4(hls::stream<ap_uint<256>>&input,hls::stream<ap_uint<256>>&output) {
#pragma HLS INTERFACE ap_ctrl_none port=return
#pragma HLS INTERFACE ap_fifo port=input
#pragma HLS INTERFACE ap_fifo port=output
#pragma HLS PIPELINE II=1 style=flp
    ap_uint<256>p=input.read(),r=0;bool op=p[128];
    PwlResult a=nonlinear_pwl<0>(p.range(31,0),op),b=nonlinear_pwl<1>(p.range(63,32),op);
    PwlResult c=nonlinear_pwl<2>(p.range(95,64),op),d=nonlinear_pwl<3>(p.range(127,96),op);
    r.range(31,0)=a.bits;r.range(63,32)=b.bits;r.range(95,64)=c.bits;r.range(127,96)=d.bits;
    r[128]=a.valid;r[129]=b.valid;r[130]=c.valid;r[131]=d.valid;r[132]=op;
    r.range(159,144)=p.range(159,144);output.write(r);
}
