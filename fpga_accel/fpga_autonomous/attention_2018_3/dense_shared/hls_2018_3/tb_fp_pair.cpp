#include "fp_pair_unit.h"
#include "reference.h"
#include <iostream>
int main() {
    hls::stream<ap_uint<256>>in;hls::stream<ap_uint<128>>out;unsigned accepted=0;
    for(unsigned index=0;index<4096;index++) {
        unsigned x=(random_u32()&0x7fffff)|((100+index%50)<<23);
        if(index%31==0)x=0;if(index%67==0)x=1;if(index%79==0)x=0x7f800000;if(index%101==0)x=0xbf800000;
        if(index==0)x=0x0f800000;if(index>=1&&index<=3)x=0;
        ap_uint<256>p=0;p.range(31,0)=x;p.range(185,170)=index;unsigned gold[2];bool flags[2];
        for(unsigned lane=0;lane<2;lane++) {
            unsigned h=random_u32()&65535;int dot=int(random_u32()%1048577)-524288;
            unsigned acc=(random_u32()&0x807fffff)|((90+random_u32()%70)<<23);
            if(index%37==0)h=1;if(index%41==0)dot=0;if(index%83==0)acc=1;
            if(index==0){h=0x3c00;dot=1;acc=lane?0x8f800001:0x8f7fffff;}
            if(index==1){h=1;dot=524288;acc=0x00800000;}
            if(index==2){h=0x8000;dot=1;acc=0x80000000;}
            if(index==3){h=0x3c00;dot=-1;acc=0x80000000;}
            if(index==4)acc=0x7e800000;
            p.range(32+lane*16+15,32+lane*16)=h;p.range(64+lane*21+20,64+lane*21)=ap_int<21>(dot);
            p.range(106+lane*32+31,106+lane*32)=acc;
            float xf=from_bits(x),hf=half_reference(h);volatile float scale=xf*hf;unsigned sb=to_bits(scale);unsigned se=(sb>>23)&255,ae=(acc>>23)&255;
            bool input_ok=!(x>>31)&&((x&0x7fffffff)==0||std::isnormal(xf))&&std::isfinite(xf)&&std::isfinite(hf);
            bool normal_result=((xf==0||hf==0)||std::isnormal(scale));
            bool domain=input_ok&&normal_result&&((sb&0x7fffffff)==0||(se>=31&&se<=224))&&
                ((acc&0x7fffffff)==0||(ae>=1&&ae<=252));
            volatile float delta=float(dot)*scale;volatile float updated=from_bits(acc)+delta;
            gold[lane]=domain?to_bits(updated):0;flags[lane]=domain;accepted+=domain;
        }
        in.write(p);fp_pair_unit(in,out);ap_uint<128>r=out.read();
        if(r.range(81,66).to_uint()!=index||r.range(127,82)!=0){std::cerr<<"tag or extent\n";return 1;}
        for(unsigned lane=0;lane<2;lane++)if(r.range(lane*32+31,lane*32).to_uint()!=gold[lane]||bool(r[64+lane])!=flags[lane]) {
            std::cerr<<"FP pair mismatch index="<<index<<" lane="<<lane<<" got="<<std::hex<<r.range(lane*32+31,lane*32)<<" gold="<<gold[lane]<<std::dec<<"\n";return 1;
        }
    }
    std::cout<<"PASS fp_pair records=4096 lanes=8192 supported_exact="<<accepted<<" cancellation_min_normal_subnormal_weight=1 tags=1\n";return 0;
}
