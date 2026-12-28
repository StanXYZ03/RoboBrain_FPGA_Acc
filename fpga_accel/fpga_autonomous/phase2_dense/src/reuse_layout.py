"""Lossless Q8_0 -> N8/K32 group layout, v2; no model/scale quantization.

Each group is eight 32-byte q rows, eight original little-endian FP16
scales and sixteen zero pad bytes. Tail output lanes are zero padded.
At N96 the same design needs no scale padding, but that format is NOT v2.
"""
TN=8
GROUP_BYTES=288

def pack(raw,n,k):
    if n<1 or k<1 or k%128 or len(raw)!=n*(k//32)*34:
        raise ValueError('geometry/raw extent')
    out=bytearray()
    for n0 in range(0,n,TN):
        for g in range(k//32):
            qs=bytearray(TN*32);scales=bytearray(TN*2)
            for lane in range(min(TN,n-n0)):
                p=((n0+lane)*(k//32)+g)*34
                qs[lane*32:(lane+1)*32]=raw[p+2:p+34]
                scales[lane*2:lane*2+2]=raw[p:p+2]
            out.extend(qs);out.extend(scales);out.extend(bytes(16))
    return bytes(out)

def unpack(packet,n,k):
    if n<1 or k<1 or k%128 or len(packet)!=((n+7)//8)*(k//32)*GROUP_BYTES:
        raise ValueError('geometry/packet extent')
    raw=bytearray(n*(k//32)*34);offset=0
    for n0 in range(0,n,TN):
        for g in range(k//32):
            group=packet[offset:offset+GROUP_BYTES];offset+=GROUP_BYTES
            nv=min(TN,n-n0)
            if any(group[272:]) or any(group[nv*32:256]) or any(group[256+nv*2:272]):
                raise ValueError('nonzero padding')
            for lane in range(nv):
                p=((n0+lane)*(k//32)+g)*34
                raw[p:p+2]=group[256+lane*2:258+lane*2]
                raw[p+2:p+34]=group[lane*32:lane*32+32]
    return bytes(raw)
