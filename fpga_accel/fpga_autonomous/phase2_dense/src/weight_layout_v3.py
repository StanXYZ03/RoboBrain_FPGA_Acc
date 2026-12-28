"""Proposed four-PS-port N96/K32 Q8 storage, bit-exact original payloads.

One group:3072 q bytes then192 original FP16-scale bytes =3264 bytes.
Each64-byte beat is striped across four128-bit ports. No quantization.
This format is NEW; it does not replace the existing N8 or NX contracts.
"""
TN=96
GROUP_BYTES=3264
WORDS_PER_GROUP_PER_PORT=51
X_BANK_WORDS=4864

def _nk(n,k):
    if any(not isinstance(v,int)or isinstance(v,bool)for v in(n,k)):
        raise ValueError('integer dimensions required')
    if not(1<=n<=9728 and 128<=k<=9728 and k%128==0):
        raise ValueError('N/K bounds or K128 alignment')

def geometry(m,n,k):
    _nk(n,k)
    if not isinstance(m,int)or isinstance(m,bool)or not 1<=m<=352:
        raise ValueError('M bounds')
    mb,kg,nt=(m+9)//10,k//32,(n+TN-1)//TN
    if mb*kg>X_BANK_WORDS:raise ValueError('activation cache word budget')
    return dict(mblocks=mb,groups=kg,ntiles=nt,x_bank_words=mb*kg,
        activation_bytes=m*(k//128)*144,weight_bytes_each_port=nt*kg*816,
        output_padded_bytes=nt*mb*10*TN*4,output_vectors=nt*mb*8)

def pack_ports(raw,n,k):
    _nk(n,k)
    if len(raw)!=n*(k//32)*34:raise ValueError('raw Q8 extent')
    ports=[bytearray()for _ in range(4)];kg=k//32
    for n0 in range(0,n,TN):
        nv=min(TN,n-n0)
        for g in range(kg):
            group=bytearray(GROUP_BYTES)
            for lane in range(nv):
                p=((n0+lane)*kg+g)*34
                group[lane*32:lane*32+32]=raw[p+2:p+34]
                group[3072+lane*2:3074+lane*2]=raw[p:p+2]
            for beat in range(51):
                for port in range(4):
                    p=beat*64+port*16;ports[port].extend(group[p:p+16])
    return tuple(bytes(p)for p in ports)

def unpack_ports(ports,n,k):
    _nk(n,k);kg=k//32;expected=((n+95)//96)*kg*816
    if len(ports)!=4 or any(len(p)!=expected for p in ports):raise ValueError('four-port extents')
    raw=bytearray(n*kg*34);offset=0
    for n0 in range(0,n,TN):
        nv=min(TN,n-n0)
        for g in range(kg):
            group=bytearray(GROUP_BYTES)
            for beat in range(51):
                for port in range(4):
                    p=beat*64+port*16;q=offset+beat*16
                    group[p:p+16]=ports[port][q:q+16]
            offset+=816
            if any(group[nv*32:3072])or any(group[3072+nv*2:]):raise ValueError('nonzero N padding')
            for lane in range(nv):
                p=((n0+lane)*kg+g)*34
                raw[p:p+2]=group[3072+lane*2:3074+lane*2]
                raw[p+2:p+34]=group[lane*32:lane*32+32]
    return bytes(raw)

def pack_output(raw,m,n):
    if not isinstance(m,int)or not isinstance(n,int)or m<1 or n<1 or len(raw)!=m*n*4:
        raise ValueError('row-major FP32 byte extent')
    padded_m=((m+9)//10)*10;out=bytearray(((n+95)//96)*padded_m*96*4)
    for tile,n0 in enumerate(range(0,n,96)):
        nv=min(96,n-n0)
        for row in range(m):
            p=(tile*padded_m*96+row*96)*4;q=(row*n+n0)*4
            out[p:p+nv*4]=raw[q:q+nv*4]
    return bytes(out)

def unpack_output(packet,m,n):
    if not isinstance(m,int)or not isinstance(n,int)or m<1 or n<1:raise ValueError('output geometry')
    padded_m=((m+9)//10)*10
    if len(packet)!=((n+95)//96)*padded_m*96*4:raise ValueError('tile-major FP32 byte extent')
    out=bytearray(m*n*4)
    for tile,n0 in enumerate(range(0,n,96)):
        nv=min(96,n-n0)
        for row in range(m):
            p=(tile*padded_m*96+row*96)*4;q=(row*n+n0)*4
            out[q:q+nv*4]=packet[p:p+nv*4]
    return bytes(out)
