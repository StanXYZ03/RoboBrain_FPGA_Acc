"""CPU-only layout/command example. Never opens a device or sends a request.

Offsets below are an abstract arena plan, NOT physical/DMA addresses. A future
PS driver must allocate caller-owned DMA buffers and translate each offset.
The100-bit private descriptor is hardware-owned and is not supplied by this API.
"""
import argparse,json
def plan(m,k,h,n,request_id=1,gelu=True,bias=True):
    for label,v,lo,hi in [('M',m,1,352),('K',k,128,9728),('H',h,128,9728),('N',n,1,9728),('id',request_id,0,16383)]:
        if type(v)is not int or not lo<=v<=hi:raise ValueError(label)
    if type(gelu)is not bool or type(bias)is not bool:raise ValueError('activation flags')
    mb=(m+9)//10;gin=k//32;gout=h//32;un=(h+95)//96;dn=(n+95)//96
    if k%128 or h%128 or mb*(gin+gout)>5760:raise ValueError('K/H alignment or resident A+B capacity')
    lengths=[m*(k//128)*144,h*4 if bias else 0]+[un*gin*816]*4+[dn*gout*816]*4+[dn*mb*3840]
    names=['X','up_bias']+[f'up_W{i}'for i in range(4)]+[f'down_W{i}'for i in range(4)]+['final_Y']
    cursor=4096;buffers=[];addresses=[]
    for name,length in zip(names,lengths):
        base=(cursor+4095)&~4095 if length else 0
        if length:cursor=base+length
        addresses.append(base);buffers.append(dict(name=name,arena_offset=base,bytes=length,physical_address=None))
    if cursor>=(1<<64):raise ValueError('arena overflow')
    packed_bases=sum(a<<(64*i)for i,a in enumerate(addresses[:10]))
    command=m|(k<<9)|(h<<23)|(n<<37)|(int(gelu)<<51)|(int(bias)<<52)|(request_id<<53)|(addresses[10]<<67)|(packed_bases<<131)
    return dict(status='CPU_MEMORY_PLAN_ONLY_NO_HARDWARE_REQUEST',shape=dict(M=m,K=k,H=h,N=n),request_id=request_id,
      activation='PWL_tanh_GELU'if gelu else'PWL_SiLU',bias_enabled=bias,capacity_q_words_per_bank=mb*(gin+gout),
      buffers=buffers,total_abstract_arena_bytes=cursor,relative_command_word771_hex=f'{command:0193x}',
      command_word_uses_placeholder_offsets=True,must_translate_to_real_DMA_addresses=True,AXI_Lite_register_mapping=None,
      formats=dict(X='native D4: K128 chunk then real row,144B/record',weights='Q8_N96_K32_4PORT128_V3',
        Y='N96 tile then padded M then96 FP32 columns; remove padding after successful completion'),
      scope='Layout and field packing example only; not a driver, network service, complete FFN/model or physical-memory allocation')
def main():
    p=argparse.ArgumentParser();p.add_argument('--m',type=int,required=True);p.add_argument('--k',type=int,required=True)
    p.add_argument('--h',type=int,required=True);p.add_argument('--n',type=int,required=True);p.add_argument('--id',type=int,default=1)
    p.add_argument('--silu',action='store_true');p.add_argument('--no-bias',action='store_true');a=p.parse_args()
    print(json.dumps(plan(a.m,a.k,a.h,a.n,a.id,not a.silu,not a.no_bias),indent=2))
if __name__=='__main__':main()
