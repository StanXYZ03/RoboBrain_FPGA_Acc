"""Typeset the original diagrams and measured plots, without slide assets."""
from pathlib import Path
from collections import defaultdict
import cairo
import csv
from math import atan2, cos, sin, pi
from statistics import mean, median
import json, sys

out=Path(__file__).resolve().parents[1]
assets=out/'figures'
assets.mkdir(exist_ok=True)
base=out.parents[1]/'fpga_accel/system_redesign/artifacts'
def timings(profile):
    with (base/'final_eval_score_r1/timing_energy.csv').open(newline='', encoding='utf-8') as f:
        return [r for r in csv.DictReader(f) if r['profile']==profile and r['warmup']=='0']

def samples(name):
    d=defaultdict(list)
    for r in timings(name):
        assert r['eog']=='1' and r['output_tokens']=='1'
        d[r['case_id']].append(float(r['end_to_end_ms']))
    assert len(d)==64 and {len(x) for x in d.values()}=={3}
    return {k:mean(v) for k,v in d.items()}

raw=samples('native_q8')
opt=samples('quality_first')
assert raw.keys()==opt.keys()
diff=[t-opt[i] for i,t in raw.items()]
assert min(diff)>0
print('64 image pairs: min/median/max/mean (ms)',min(diff),median(diff),max(diff),mean(diff))
K='191d20'; B='245577'; G='606a70'; P='c0c7cb'; W='ffffff'; F='e3ebef'
def ink(col):
    c.set_source_rgb(*[int(col[i:i+2],16)/255 for i in (0,2,4)])
def ln(*points,col=K,lw=1.12,dash=(),arrow=False):
    c.new_path();c.move_to(*points[0])
    for z in points[1:]: c.line_to(*z)
    c.set_dash(dash);ink(col);c.set_line_width(lw);c.stroke();c.set_dash([])
    if arrow:
        (a,b),(x,y)=points[-2:]
        t=atan2(b-y,a-x)
        c.move_to(x,y)
        for u in (t+.36,t-.36):c.line_to(x+8*cos(u),y+8*sin(u))
        c.close_path();c.fill()
def arr(*p,**kw):ln(*p,arrow=True,**kw)
def txt(x,y,t,n=16,align=0,col=K,ital=False,bold=False,rot=0):
    t=str(t);c.save();c.translate(x,y);c.rotate(rot)
    face='Noto Serif CJK SC' if any(ord(z)>0x2e7f for z in t) else 'Liberation Serif'
    if any(z in t for z in '⊙⊕∑Δ₀₁ᵀ×σμ→'):face='DejaVu Serif' if face=='Liberation Serif' else face
    c.select_font_face(face,int(ital),int(bold));c.set_font_size(n)
    ext=c.text_extents(t)
    dx=-(align+1)*ext.width*.5-ext.x_bearing
    ink(col);c.move_to(dx,-ext.height/2-ext.y_bearing);c.show_text(t);c.restore()
def rect(x,y,w,h,fill=W,edge=K,lw=1.05):
    c.rectangle(x,y,w,h);ink(fill);c.fill_preserve()
    if edge:
        ink(edge);c.set_line_width(lw);c.stroke()
    else:c.new_path()
def label(x,y,w,h,t,n=16,fill=W):
    rect(x,y,w,h,fill);txt(x+w/2,y+h/2,t,n)
def dot(x,y,r=3,col=K,open=False,box=False):
    if box: c.rectangle(x-r,y-r,2*r,2*r)
    else: c.new_path();c.arc(x,y,r,0,2*pi)
    ink(W if open else col);c.fill_preserve();ink(col);c.set_line_width(1.3);c.stroke()
def panel(x,y,s):txt(x,y,s,17,bold=True)
def axes(x,y,w,h,xrange,yrange,xt,yt,xlab,ylab):
    a,b=xrange;f,g=yrange
    X=lambda v:x+w*(v-a)/(b-a)
    Y=lambda v:y+h*(g-v)/(g-f)
    for v in yt:
        ln((x-4,Y(v)),(x,Y(v)),lw=1.1)
        txt(x-9,Y(v),v,15,1)
    for v in xt:
        ln((X(v),y+h),(X(v),y+h+4))
        txt(X(v),y+h+17,v,15)
    ln((x,y),(x,y+h),(x+w,y+h),lw=1.27)
    txt(x+w/2,y+h+43,xlab,16)
    txt(x-64,y+h/2,ylab,16,rot=-pi/2)
    return X,Y
def draw(name,w,h,fn):
    global c
    for fmt in ['svg','png']:
        p=assets/(name+'.'+fmt)
        if fmt=='svg':s=cairo.SVGSurface(str(p),w,h)
        else:s=cairo.ImageSurface(cairo.FORMAT_RGB24,w*4,h*4)
        c=cairo.Context(s)
        if fmt=='png':c.scale(4,4)
        op=cairo.FontOptions();op.set_hint_metrics(cairo.HINT_METRICS_OFF);op.set_hint_style(cairo.HINT_STYLE_NONE);c.set_font_options(op)
        ink(W);c.paint();fn()
        if fmt=='png':
            s.write_to_png(str(p))
            if len(sys.argv)>1:
                proof=cairo.ImageSurface(cairo.FORMAT_RGB24,w,h);c=cairo.Context(proof)
                c.set_font_options(op);ink(W);c.paint();fn();proof.write_to_png(str(Path(sys.argv[1])/p.name))
        s.finish()

def paired():
    X,Y=axes(80,44,322,211,(0,65),(850,1700),[1,16,32,48,64],[900,1100,1300,1500,1700],'图片序号','平均时延 / ms')
    dot(103,17,3.2,K,True);txt(115,17,'原生 Q8',15,-1)
    dot(240,17,3.0,B,False,True);txt(252,17,'不裁剪优化',15,-1)
    for i,(k,v) in enumerate(raw.items(),1):
        ln((X(i),Y(v)),(X(i),Y(opt[k])),col=P,lw=.65)
    for i,(k,v) in enumerate(raw.items(),1):
        dot(X(i),Y(v),2.2,K,True);dot(X(i),Y(opt[k]),1.82,B,False,True)
    X,Y=axes(500,44,322,211,(0,65),(450,640),[1,16,32,48,64],[460,500,540,580,620],'图片序号','配对时延差 / ms')
    ln((X(0),Y(median(diff))),(X(65),Y(median(diff))),col=G,lw=1.1,dash=(5,3))
    ln((511,17),(541,17),col=G,dash=(5,3));txt(552,17,'中位数 576.0 ms',15,-1)
    for j,t in enumerate(diff,1):dot(X(j),Y(t),2.14,B)
    panel(241,332,'(a)  同图单板时延');panel(661,332,'(b)  原生时延减去优化时延')
draw('fig03_latency',844,355,paired)

def bandwidth():
    X,Y=axes(87,18,646,286,(10,42),(30,450),[10,15,20,25,30,35,40],[50,100,150,200,250,300,350,400,450],'持续读带宽 / (GB/s)','单步权重读取时间 / ms')
    ln((X(14.928),Y(30)),(X(14.928),Y(450)),col=G,dash=(2,3))
    txt(X(14.928)+8,Y(420),'14.928 GB/s',15,-1,G)
    for i,(m,style,col,name) in enumerate([(4.273664,(),K,'原始 Q8'),(3.181,(7,3),B,'前馈矩阵 2:4'),(2.640,(8,3,2,3),G,'全部主要矩阵 2:4')]):
        ln(*[(X(j/10),Y(m*10000/j)) for j in range(100,421)],lw=1.8,dash=style,col=col)
        dot(X(14.928),Y(m*1000/14.928),3,col,False)
        h=40+i*26
        ln((492,h),(530,h),col=col,dash=style,lw=1.9);txt(541,h,name,15,-1)
        cross=m*1000/120.554
        dot(X(cross),Y(120.554),3.6,col,True)
        ln((X(cross),Y(120.554)+4),(X(cross),Y(62)),col=col,dash=(2,3),lw=.85);txt(X(cross),Y(48),f'{cross:.2f}',14,col=col)
    ln((X(10),Y(120.554)),(X(42),Y(120.554)),col=K,dash=(3,4),lw=1)
    txt(94,Y(120.554)+18,'NX 120.55 ms',14,-1)
draw('fig05_bandwidth',757,365,bandwidth)

def attention():
    # Control wires and hidden internal staging are intentionally omitted.
    label(24,80,106,42,'Q, Kᵀ',17)
    label(24,174,106,42,'P, V',17)
    arr((130,101),(184,101),(184,127),(221,127))
    arr((130,195),(184,195),(184,166),(221,166))
    c.move_to(221,104);c.line_to(250,122);c.line_to(250,175);c.line_to(221,193);c.close_path()
    ink(K);c.set_line_width(1.1);c.stroke()
    txt(236,148,'MUX',12,rot=-pi/2)
    arr((250,148),(304,148))
    txt(360,76,'共享乘加阵列',16)
    for u in range(4):
        for v in range(4):
            x,y=305+u*28,94+v*28
            rect(x,y,24,24,F if (u+v)%2==0 else W,B,1)
            txt(x+12,y+12,'×+',11,col=B)
    arr((414,148),(465,148),(465,72),(516,72))
    txt(475,48,'① 分数',15)
    label(516,51,138,42,'Softmax',17)
    arr((654,72),(722,72),(722,20),(79,20),(79,40))
    label(19,40,120,29,'概率缓存 P',14,F)
    arr((19,54),(8,54),(8,194),(24,194))
    txt(645,38,'P',15,ital=True)
    arr((414,148),(465,148),(465,195),(515,195))
    dot(465,148,2.6)
    txt(464,233,'② 加权求和',15)
    label(515,174,139,42,'输出缓存',16)
    arr((654,195),(720,195))
    txt(687,175,'PV',16,ital=True)
    txt(178,79,'①',15);txt(162,174,'②',15)
    txt(364,228,'QKᵀ / PV',16)

draw('fig08_attention',748,257,attention)
def matrix(x,y,w,h,n,stripe=False):
    rect(x,y,w,h)
    if stripe:
        rect(x,y+h*.72,w,h*.28,F,None)
        ln((x,y+h*.72),(x+w,y+h*.72),col=B)
        for t in range(1,4):
            xx=x+t*w/4;ln((xx,y+h*.72),(xx-7,y+h),col=B,lw=.72)
    else:
        rect(x+w*.72,y,w*.28,h,F,None)
        ln((x+w*.72,y),(x+w*.72,y+h),col=B)
        for t in range(1,4):
            yy=y+t*h/4;ln((x+w*.72,yy+4),(x+w,yy-4),col=B,lw=.72)
    ln((x,y),(x+w,y),(x+w,y+h),(x,y+h),(x,y))
    txt(x+w/2,y+h+15,n,14)
def shard():
    txt(13,19,'(a)',16,-1,bold=True)
    txt(100,45,'门控矩阵',16);txt(302,45,'内容矩阵',16);txt(491,24,'输出矩阵',16)
    matrix(36,64,128,74,'2,560 × 9,728')
    matrix(238,64,128,74,'2,560 × 9,728')
    matrix(453,41,76,116,'9,728 × 2,560',True)
    rect(585,62,26,19);txt(622,72,'NX：9,472 通道',15,-1)
    rect(585,107,26,19,F,B)
    for d in [0,9,18]:ln((587+d,123),(592+d,110),col=B,lw=.8)
    txt(622,116,'FPGA：256 通道',15,-1)
    ln((12,197),(807,197),col=P,lw=.8)
    txt(13,221,'(b)',16,-1,bold=True)
    txt(260,226,'Jetson Xavier NX',16,ital=True)
    txt(270,464,'ZCU102',16,ital=True,col=B)
    txt(39,336,'X',19,ital=True)
    txt(43,313,'n × 2,560',14)
    arr((55,336),(92,336),(92,272),(175,272))
    dot(92,336,2.5)
    arr((92,336),(92,409),(176,409),col=B)
    txt(132,384,'2,896 B/行',14,col=B)
    for y,color,t in [(272,K,'9,472'),(409,B,'256')]:
        rect(175,y-24,181,48,W,color)
        txt(265,y,'门控、内容投影',16,col=color)
        arr((357,y),(422,y),col=color)
        txt(389,y-17,t,14,col=color)
        rect(422,y-24,95,48,W,color);txt(469,y,'SiLU, ⊙',15,col=color)
        arr((517,y),(558,y),col=color)
        rect(558,y-24,92,48,W,color);txt(604,y,'输出投影',16,col=color)
    arr((650,272),(710,272),(710,320))
    arr((650,409),(710,409),(710,352),col=B)
    txt(763,396,'10,264 B/行',14,col=B)
    dot(710,336,15,K,True)
    ln((701,336),(719,336));ln((710,327),(710,345))
    arr((725,336),(775,336));txt(790,336,'Y',19,ital=True)
    txt(764,309,'n × 2,560',14)
    ln((53,370),(83,370),col=G,dash=(3,3))
    ln((102,370),(701,370),col=G,dash=(3,3));ln((719,370),(808,370),col=G,dash=(3,3))
    txt(402,341,'以太网  /  PS 内存  /  DMA',15,col=G)
draw('fig10_partition',820,489,shard)

def limits():
    X,Y=axes(79,45,309,219,(-.2,3.2),(4.6,6.3),[],[4.8,5.2,5.6,6.0,6.3],'每批行数','外部支路时延 / ms')
    for i,m in enumerate([1,2,4,8]):
        ln((X(i),264),(X(i),268));txt(X(i),281,m,16)
    for j,(a,k,col,name) in enumerate([([5.078,4.802,4.850,5.247],(),K,'40 行'),([6.068,5.712,5.720,6.097],(6,3),B,'48 行')]):
        xx=119+135*j
        ln((xx,18),(xx+36,18),col=col,lw=1.5,dash=k);dot(xx+18,18,3.6,col,not j,j)
        txt(xx+46,18,name,16,-1)
        ln(*[(X(i),Y(t)) for i,t in enumerate(a)],col=col,lw=1.65,dash=k)
        for i,t in enumerate(a):
            dot(X(i),Y(t),3.5,col,not j,j)
            txt(X(i),Y(t)-16,f'{t:.3f}',13,col=col)
    X,Y=axes(504,45,308,219,(5,6.6),(5.8,6.7),[5.0,5.4,5.8,6.2,6.6],[5.8,6.0,6.2,6.4,6.6],'外部支路时延 F / ms','两路并行用时 / ms')
    txt(654,18,'48 行，NX 支路 6.03 ms',15)
    ln((X(6.03),Y(5.8)),(X(6.03),Y(6.54)),col=G,dash=(3,3),lw=.95)
    ln((X(5),Y(6.03)),(X(6.03),Y(6.03)),(X(6.6),Y(6.6)),lw=1.85)
    for i,(p,n) in enumerate([(5.20,'200 MHz'),(5.712,'177.8 MHz')]):
        dot(X(p),Y(6.03),3.6,B,not i)
        txt(X(p)+3,Y(6.03)-20,n,14,col=B)
        txt(X(p),Y(6.03)+19,f'{p:.3f}',14,col=B)
    txt(X(6.03),Y(6.61),'F = 6.03',14)
    panel(232,343,'(a)  分批收发的时延估算');panel(660,343,'(b)  两路结果的合并时刻')
draw('fig12_parallel',841,364,limits)

def bracket(a,b,y,t,down=False,n=15,col=K):
    dy=1 if down else -1
    ln((a,y),(a,y+6*dy),(b,y+6*dy),(b,y),lw=1,col=col)
    txt((a+b)/2,y+21*dy,t,n,col=col)

def hatch(x,y,w,h,fill=F,edge=B,step=9):
    rect(x,y,w,h,fill,edge)
    c.save();c.rectangle(x,y,w,h);c.clip()
    for k in range(0,int(w+h)+1,step):
        ln((x+k,y),(x+k-h,y+h),col=edge,lw=.6)
    c.restore()

# Supplemental figures
def transport():
    for x,w,s in [(18,178,'Jetson Xavier NX'),(316,207,'ZCU102 处理器端（PS）'),(601,219,'可编程逻辑（PL）')]:
        rect(x,34,w,152,W,G,.9)
        txt(x+w/2,15,s,15)
    for x,w,t,d in [(33,148,'打包输入','校验与合并'),(331,76,'网口','网口'),(431,76,'DDR','DDR'),(616,74,'输入','输出')]:
        label(x,57,w,36,t,15)
        label(x,128,w,36,d,15,F)
    for a,b in [(181,331),(407,431),(507,616)]:
        arr((a,75),(b,75));arr((b,146),(a,146),col=B)
    txt(256,50,'2,896 B/行',14)
    txt(256,109,'以太网',15)
    txt(256,169,'10,264 B/行',14,col=B)
    txt(562,109,'DMA',15)
    arr((690,75),(754,75),(754,92))
    label(712,92,87,37,'分片核',15,F)
    arr((754,129),(754,146),(690,146),col=B)
    txt(780,46,'片上权重',14);arr((781,59),(781,92),lw=.95)
    panel(420,213,'(a)  单行输入与分片输出的数据通路')
    for i,tag in enumerate(('接收输入','分片计算','回传结果')):
        top=282+38*i
        txt(115,top+16,tag,15,1)
        for j in range(3):
            left=134+(i+j)*132
            if i==2:hatch(left,top,132,32,'f9fbfc',G,13);rect(left+37,top+3,58,26,'f9fbfc',None)
            else:rect(left,top,132,32,F if i==1 else W)
            txt(left+66,top+16,'批次 '+str(j+1),14)
    for k in range(6):
        xx=134+132*k
        ln((xx,266),(xx,398),col=G,lw=.75,dash=(2,4))
    bracket(398,530,271,'三段并行',False,14,B)
    arr((135,400),(803,400));txt(771,415,'时间',14)
    panel(418,441,'(b)  6 行输入分为 3 批时的流水关系')
draw('fig11_transport',840,466,transport)

def margin():
    # With the external branch hidden, S - H bounds the total saving.
    x0=80;y0=41;h=216;w=286
    X,Y=axes(x0,y0,w,h,(120,245),(120,245),[120,150,180,210,240],[120,150,180,210,240],'额外交接开销 H / μs','NX 节省时间 S / μs')
    ln((X(120),Y(120)),(X(245),Y(245)),col=K,lw=1.35)
    txt(147,66,'S > H',17,col=B,ital=True)
    txt(297,235,'S < H',16,ital=True)
    txt(300,17,'临界线  S = H',15)
    arr((300,30),(X(232),Y(232)),lw=.9)
    for i,(n,cost,saved) in enumerate([(40,188.1,150.8),(48,217.7,163.0)]):
        x=X(cost);y=Y(saved)
        ln((x,y),(x,Y(cost)),col=B,lw=1.15,dash=(4,2))
        ln((x-5,Y(cost)),(x+5,Y(cost)),col=B)
        dot(x,y,3.65,B,not i,False)
        txt(x-9,y if not i else y+10,str(n)+' 行',14,1)
        txt(x+8,(y+Y(cost))/2,f'{cost-saved:.1f}',14,-1,B)
    panel(223,340,'(a)  计算节省与交接开销的关系')
    # Each range covers five input medians. No simulated distribution is inferred.
    X=lambda v:540+(v+180)*1.1
    for t in [-150,-100,-50,0,50]:
        xx=X(t);ln((xx,41),(xx,257),col=K if t==0 else P,lw=1.04 if not t else .7,dash=() if not t else (2,4))
        txt(xx,275,str(t),14)
    ln((540,257),(809,257),lw=1.1)
    txt(670,300,'单层净节省 / μs',16)
    for i,lab in enumerate(['原接收','少复制一次']):
        x=481+145*i;col=K if not i else B
        ln((x,16),(x+24,16),lw=2.4,col=col)
        dot(x+12,16,3.5,col,not i,i)
        txt(x+32,16,lab,14,-1)
    pairs=[('条件 I',(16.6,25.7),(35.8,41.7)),('条件 II',(-88.1,-64.6),(-55.4,-37.3)),('条件 III',(-174.5,-152.1),(-141.7,-124.8))]
    for j,(lab,first,second) in enumerate(pairs):
        mid=77+j*69;txt(510,mid,lab,15,1)
        for i,(a,b) in enumerate((first,second)):
            y=mid+10*(2*i-1);col=K if i==0 else B
            ln((X(a),y),(X(b),y),col=col,lw=2.1)
            for q in (a,b):dot(X(q),y,2.25,col,i==0,i==1)
    panel(639,340,'(b)  五份输入的净节省范围')
draw('fig13_margin',836,365,margin)

def sparse_format():
    # Schematic intervals, not measured cycles.
    xx=171;w=117
    for i in range(5):
        x=xx+i*w
        txt(x+w/2,18,['装填','交叠','交叠','交叠','排空'][i],15)
        ln((x,33),(x,137),col=P,lw=.8,dash=(3,3))
    for j in range(2):
        y=39+j*49
        txt(90,y+18,'缓冲区 '+('A' if j==0 else 'B'),16)
        for k in range(5):
            x=xx+k*w
            if k%2==j and k<4:
                rect(x,y,w,36,F,B);txt(x+w/2,y+18,'读入块 '+str(k+1),15,col=B)
            elif k>0 and k%2!=j:
                rect(x,y,w,36);txt(x+w/2,y+18,'计算块 '+str(k),15)
    arr((xx,140),(xx+5*w+9,140),lw=1)
    txt(787,140,'时间',14)
    panel(407,171,'(a)  两个存储区交替供数')
    x=160;u=16.8
    for title,y,n in [('稠密 Q8',226,34),('2:4 稀疏 Q8',291,21)]:
        txt(134,y+17,title,16,1);rect(x,y,2*u,34,F,B);txt(x+u,y+17,'s',17,ital=True)
        a=x+2*u
        if n==21:
            hatch(a,y,3*u,34,step=7)
            txt(a+1.5*u,y+52,'位置码 3 B',14)
            a+=3*u
        rect(a,y,u*(n-(a-x)/u),34)
        txt(.5*(a+x+u*n),y+17,'32 个 INT8 权重' if n==34 else '16 个 INT8 权重',15)
        txt(x+u*n+18,y+17,str(n)+' B',16,-1,bold=True)
    txt(x+u,207,'缩放系数 2 B',14)
    ln((x+u,216),(x+u,226),lw=.9)
    panel(409,380,'(b)  每 32 个原始权重的存储格式')
draw('fig06_sparse',830,404,sparse_format)

def vision_grid():
    # Illustrate the 8x11 example using the integer midpoint rule in edge_release.cpp.
    groups=[((2*i+1)*8//8)*11+(2*j+1)*11//16 for i in range(4) for j in range(8)]
    assert len(groups)==32 and len(set(groups))==32
    for i in range(8):
        for j in range(11):
            a,b=52+22*j,57+22*i
            keep=i*11+j in groups
            rect(a,b,22,22,F if keep else W,G,.75)
            if keep:
                for u in (0,1):
                    for v in (0,1):rect(a+3+9*u,b+3+9*v,7,7,B,None)
    bracket(52,294,49,'11 列',False,15)
    ln((45,57),(39,57),(39,233),(45,233));txt(19,145,'8 行',15,rot=-pi/2)
    txt(173,259,'第 6 层输出：88 组',16)
    # A conceptual feature-packing diagram, not a physical memory map.
    arr((301,145),(389,145))
    txt(345,125,'提取',14)
    for j in range(32):
        y=57+5.5*j
        for v in range(4):
            rect(392+25*v,y,25,5.5,F if j%2==0 else W,G,.5)
    bracket(392,492,49,'4 个图块',False,15)
    ln((499,57),(506,57),(506,233),(499,233))
    txt(525,145,'32 组',15,rot=-pi/2)
    txt(441,259,'原位置随特征传递',15)
    arr((542,145),(614,145))
    txt(578,124,'重排',14)
    rect(615,57,179,176)
    for i in range(1,16):
        ln((615,57+11*i),(794,57+11*i),col=P,lw=.65)
    for j in range(1,8):
        ln((615+j*179/8,57),(615+j*179/8,233),col=P,lw=.65)
    rect(644,115,120,56,W,None)
    txt(704,131,'128 × 1,024',17)
    txt(704,157,'FP32',16)
    txt(704,259,'512 KiB',17)
    bracket(615,794,49,'交接特征',False,15)
    arr((704,276),(704,324),(561,324))
    label(331,303,230,42,'第 7 至 24 层视觉编码',15)
    arr((331,324),(236,324));label(46,303,190,42,'合并、投影与预填充',15)
    txt(648,344,'NX 续算',14)
draw('fig07_vision',825,368,vision_grid)

def row_change():
    x=166;u=10.55;h=31
    for j,(title,visual,block) in enumerate([('完整计算 48 行',8,48),('移出 5 行',3,48),('移出 8 行',0,40)]):
        y=65+56*j
        txt(143,y+h/2,title,15,1)
        for i in range(block):
            xx=x+u*i
            if i<40:rect(xx,y,u,h,W,K,.82)
            elif i<40+visual:rect(xx,y,u,h,B,W,.8)
            else:hatch(xx,y,u,h,'f6f6f6',G,7)
        txt(698,y+h/2,str(block)+' 行规格',15,-1)
    edge=x+40*u
    bracket(x,edge,55,'40 行文字',False)
    bracket(edge,x+48*u,55,'8 行视觉',False,14)
    ln((edge,56),(edge,221),dash=(3,3),lw=1.3)
    ln((x+48*u,159),(x+48*u,206),dash=(3,3),col=G)
    for a,v in [(167,'文字'),(306,'完整计算的视觉行'),(535,'规格内空余位置')]:
        if v.startswith('规'):hatch(a,239,22,15,step=6)
        else:rect(a,239,22,15,B if a==306 else W)
        txt(a+32,246,v,15,-1)
draw('fig09_rows',811,273,row_change)



def overview():
    # Paths through the 24 vision blocks and the three DeepStack taps.
    txt(44,68,'图片',16)
    arr((67,68),(100,68))
    for i,x in enumerate([100,209,318,427]):
        label(x,47,88,42,['1–6','7–12','13–18','19–24'][i],17,F if i==0 else W)
        if i<3:
            arr((x+88,68),(x+109,68))
            dot(x+96,68,2.3)
            arr((x+96,68),(x+96,133))
    bracket(100,515,37,'视觉编码器（24 层）',False,16)
    arr((515,68),(552,68))
    label(552,47,129,42,'合并与投影',16)
    arr((617,89),(617,134))
    txt(693,110,'视觉词元',14)
    label(143,133,324,44,'三路中间特征投影（DeepStack）',16)
    arr((467,155),(552,155))
    rect(552,134,129,111,F,B)
    txt(616,155,'预填充',16)
    txt(616,185,'36 层语言模型',15)
    label(562,205,109,30,'第 15 层 FFN',13)
    txt(456,222,'问题文字',16)
    arr((500,222),(552,222))
    arr((681,184),(750,184))
    txt(715,164,'首词元',14)
    label(750,160,94,48,'解码',17,F)
    arr((798,160),(798,121),(865,121),(865,185),(844,185))
    txt(815,101,'继续生成',14)
    arr((797,208),(797,259))
    txt(798,276,'回答结束',15)
    arr((57,150),(115,150),(143,90),col=B,dash=(4,3))
    txt(61,176,'视觉前六层',15,col=B)
    arr((540,278),(615,278),(615,236),col=B,dash=(4,3))
    txt(459,278,'前馈网络分片',15,col=B)
    arr((733,42),(770,42),(770,159),col=B,dash=(4,3))
    txt(771,20,'完整解码',15,col=B)
draw('fig01_overview',887,304,overview)

def packing():
    # Token ordinals are distinct from the model's multidimensional position IDs.
    x0=125;scale=5.85
    xx=[x0+i*scale for i in (0,4,92,111)]
    for v,t in zip(xx,['0','4','92','111']):
        txt(v,62,t,14)
        ln((v,75),(v,239),col=P,lw=.9,dash=(3,3))
    txt(16,61,'序列边界',15,-1)
    txt(21,110,'原生',17,-1);txt(21,200,'合批',17,-1)
    for y in (89,179):
        hatch(x0,y,4*scale,42,step=6)
        rect(xx[1],y,88*scale,42,F)
        rect(xx[2],y,19*scale,42)
        for k in range(5,92):
            ln((x0+k*scale,y+34),(x0+k*scale,y+42),col=G,lw=.65)
        for k in range(93,111):
            ln((x0+k*scale,y+34),(x0+k*scale,y+42),col=G,lw=.65)
        txt((xx[1]+xx[2])/2,y+18,'视觉特征  88',16)
        txt((xx[2]+xx[3])/2,y+18,'文字  19',15)
    txt(208,17,'固定开头  4',15)
    arr((159,17),(137,17),(137,87))
    for j in range(3):
        a,b=xx[j:j+2]
        ln((a+1,136),(a+1,142),(b-1,142),(b-1,136))
        if j==0:
            ln((137,142),(116,154),(98,154));txt(59,154,'第 1 次',14)
        else:txt((a+b)/2,156,'第 2 次' if j==1 else '第 3 次',14)
    bracket(xx[1],xx[3],228,'一次预填充：88 + 19 = 107 行',True,16,B)
    ln((137,222),(137,246),(110,246));txt(58,246,'复用缓存',15,col=B)
    arr((337,21),(426,21),col=G,lw=.9);txt(534,21,'同一请求的词元顺序',15)
draw('fig02_packing',812,276,packing)

results=json.loads((base/'final_eval_score_r1/RESULT.json').read_text())['profiles']
assert [p['profile'] for p in results]==['native_q8','quality_first','early_k32','latency_quality_tradeoff','latency_first']
def components(prof):
    rows=timings(prof['profile'])
    assert len(rows)==192
    def avg(key):return mean(float(r[key]) for r in rows)
    total=avg('end_to_end_ms')
    assert abs(total-prof['complete_ms']['mean'])<1e-5
    vals=[avg(k) for k in ('vision_ms','prefill_ms','decode_ms')]
    return [*vals,total-sum(vals)]

def performance():
    # Four latency components and five empirical (mean latency, accuracy) points.
    q=components(results[1]);k32=components(results[2])
    X,Y=axes(82,45,304,210,(0,4),(0,715),[],[0,200,400,600],'','阶段均值 / ms')
    for j,group in enumerate([q,k32]):
        xx=103+146*j
        rect(xx,11,17,12,F if j else W,B if j else K)
        if j:hatch(xx,11,17,12,step=5)
        txt(xx+26,17,['不裁剪优化','K32 完整 FFN'][j],14,-1)
        for i,v in enumerate(group):
            x=X(i+.5)+28*(j-.5)
            if j:hatch(x-10,Y(v),20,Y(0)-Y(v),step=6)
            else:rect(x-10,Y(v),20,Y(0)-Y(v))
            txt(x,Y(v)-13,f'{v:.0f}',13,col=B if j else K)
    for i,name in enumerate(['视觉编码','预填充','解码','其余']):
        txt(X(i+.5),277,name,15)
    X,Y=axes(496,45,320,210,(590,1660),(55,81),[650,950,1250,1550],[55,60,65,70,75,80],'完整短答均值 / ms','正确率 / %')
    for i,p in enumerate(results):
        x=X(p['complete_ms']['mean']);y=Y(p['accuracy_percent'])
        dot(x,y,3.5,K if i<2 else B,not i, i in (3,4))
        xt,yt=[(710,105),(635,55),(682,135),(682,190),(682,232)][i]
        ln((x if i in (0,1,3) else x+5, y+5 if i in (0,3) else y-5 if i==1 else y),(xt-57 if i>=2 else xt,yt if i>=2 else yt+(-11 if i==0 else 11)),col=G,lw=.9)
        txt(xt,yt,['原生 Q8','不裁剪优化','K32 完整 FFN','24 层部分近似','32 层部分近似'][i],14)
    panel(236,330,'(a)  视觉组数对各阶段耗时的影响')
    panel(656,330,'(b)  五种配置的时延与正确率')
draw('fig04_stages',836,353,performance)
