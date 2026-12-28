"""Lossless N8/K128 packet layout. Scales remain their original FP16 bits."""
import numpy as np
NT,BLOCKS=8,4
def packet_words(n_valid):return n_valid*BLOCKS+(n_valid*BLOCKS+15)//16
def pack(raw,n,k):
    if n<=0 or k<=0 or k%128 or len(raw)!=n*k//32*34:raise ValueError('Q8 geometry')
    a=np.frombuffer(raw,dtype=np.uint8).reshape(n,k//32,34);output=bytearray()
    for n0 in range(0,n,NT):
        nv=min(NT,n-n0)
        for kb in range(0,k//32,BLOCKS):
            tile=a[n0:n0+nv,kb:kb+BLOCKS]
            output+=np.ascontiguousarray(tile[:,:,2:]).tobytes()
            scales=np.ascontiguousarray(tile[:,:,:2]).tobytes();output+=scales
            output+=bytes((-len(scales))%32)
    return bytes(output)
def unpack(payload,n,k):
    if n<=0 or k<=0 or k%128:raise ValueError('Q8 geometry')
    out=np.zeros((n,k//32,34),np.uint8);cursor=0
    for n0 in range(0,n,NT):
        nv=min(NT,n-n0)
        for kb in range(0,k//32,BLOCKS):
            qbytes=nv*BLOCKS*32;sbytes=nv*BLOCKS*2;padding=(-sbytes)%32
            if cursor+qbytes+sbytes+padding>len(payload):raise ValueError('short packet')
            out[n0:n0+nv,kb:kb+BLOCKS,2:]=np.frombuffer(payload,dtype=np.uint8,count=qbytes,offset=cursor).reshape(nv,BLOCKS,32);cursor+=qbytes
            out[n0:n0+nv,kb:kb+BLOCKS,:2]=np.frombuffer(payload,dtype=np.uint8,count=sbytes,offset=cursor).reshape(nv,BLOCKS,2);cursor+=sbytes
            if any(payload[cursor:cursor+padding]):raise ValueError('noncanonical padding')
            cursor+=padding
    if cursor!=len(payload):raise ValueError('extra packet data')
    return out.tobytes()
def unpack_d4(payload,m,k):
    if m<=0 or k<=0 or k%128 or len(payload)!=m*(k//128)*144:raise ValueError('D4 geometry')
    a=np.frombuffer(payload,dtype=np.uint8).reshape(k//128,m,144)
    scales=np.ascontiguousarray(a[:,:,:16]).view('<f4').reshape(k//128,m,4).transpose(1,0,2).reshape(m,k//32)
    q=np.ascontiguousarray(a[:,:,16:]).view(np.int8).reshape(k//128,m,128).transpose(1,0,2).reshape(m,k)
    if not np.isfinite(scales).all()or np.any(scales<0):raise ValueError('D4 scales')
    return q,scales
def grouped_reference(weights,d4,m,n,k):
    raw=np.frombuffer(weights,dtype=np.uint8).reshape(n,k//32,34)
    wq=np.ascontiguousarray(raw[:,:,2:]).view(np.int8).astype(np.int32)
    ws=np.ascontiguousarray(raw[:,:,:2]).view('<f2').reshape(n,k//32).astype(np.float32)
    xq,xs=unpack_d4(d4,m,k);xq=xq.reshape(m,k//32,32).astype(np.int32)
    y=np.zeros((m,n),np.float32);domain_ok=True
    for kb in range(k//32):
        dots=xq[:,kb,:]@wq[:,kb,:].T
        scales=(xs[:,kb,None]*ws[None,:,kb]).astype(np.float32)
        bits=scales.view(np.uint32);exp=(bits>>23)&255
        domain_ok &= bool(np.all((scales==0)|((exp>=31)&(exp<=224))))
        y=(y+dots.astype(np.float32)*scales).astype(np.float32)
    return y,domain_ok
