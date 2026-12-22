import pymupdf, numpy as np, pickle, re
from extract import axes, cal, nm
D="/tmp/v2.4iPx/figures/"
R={}
# ---- F5 CDFs: 12 axes, 6 dataset colours
COL={'black':(0,0,0),'tab:blue':(.12,.47,.71),'tab:cyan':(.09,.75,.81),'tab:green':(.17,.63,.17),'tab:red':(.84,.15,.16),'tab:orange':(1,.5,.05)}
SETS=['T3','Unity colon','Unity small int.','Unity stomach','SimCol II','SimCol III']
def which(c):
    for (k,v),s in zip(COL.items(),SETS):
        if c and max(abs(a-b) for a,b in zip(v,c))<.02: return s
p=pymupdf.open(D+"F5_cue_distributions.pdf")[0]; A=axes(p); print("F5 axes",len(A))
CUES=["depth gradient","local relief","incidence cosine","normal variation","stimulus x","stimulus y","stimulus z","shading residual","residual detail","local contrast","saturated","dark"]
for i,a in enumerate(A):
    fx,fy=cal(p,a); out={}
    for d in p.get_drawings():
        s=which(d['color'])
        if d['type']!='s' or s is None or len(d['items'])<10: continue
        r=d['rect']
        if r.x1<a.x0-2 or r.x0>a.x1+2 or r.y1<a.y0-2 or r.y0>a.y1+2: continue
        pts=[]
        for it in d['items']:
            if it[0]=='l':
                if not pts: pts.append((it[1].x,it[1].y))
                pts.append((it[2].x,it[2].y))
        if s not in out: out[s]=np.c_[np.polyval(fx[0],np.array(pts)[:,0]),np.polyval(fy[0],np.array(pts)[:,1])]
    R[("F5",CUES[i])]=out; print(CUES[i],fx[1:],fy[1:],sorted(out),[round(v[:,1].min(),3) for v in out.values()][:2])
# ---- F11 training curves
p=pymupdf.open(D+"F11_training_curves.pdf")[0]; A=axes(p); print("F11 axes",len(A))
TC={(.12,.47,.71):'Image-only head',(1,.5,.05):'Flip-TTA head',(.17,.63,.17):'Appearance-TTA head',(.84,.15,.16):'Local-cue rf1',(.58,.4,.74):'Local-cue rf5',(.55,.34,.29):'Local-cue rf13',(.89,.47,.76):'Context-cue head'}
def tn(c):
    for k,v in TC.items():
        if c and max(abs(a-b) for a,b in zip(k,c))<.02: return v
for i,a in enumerate(A):
    fx,fy=cal(p,a); out={}
    for d in p.get_drawings():
        s=tn(d['color'])
        if d['type']!='s' or s is None or len(d['items'])<15: continue
        r=d['rect']
        if r.x0<a.x0-1 or r.x1>a.x1+1: continue
        pts=[]
        for it in d['items']:
            if it[0]=='l':
                if not pts: pts.append((it[1].x,it[1].y))
                pts.append((it[2].x,it[2].y))
        if s not in out: out[s]=np.c_[np.polyval(fx[0],np.array(pts)[:,0]),np.polyval(fy[0],np.array(pts)[:,1])]
    R[("F11",i)]=out; print(fx[1:],fy[1:],{k:(len(v),round(v[-1,1],4)) for k,v in out.items()})
pickle.dump(R,open("curves2.pkl","wb"))
# ---- rasters from F0 and F6 worst / median
for f,tag in (("F0_input_cues","f0"),("F6_qualitative_worst","worst"),("F6_qualitative_median","med")):
    doc=pymupdf.open(D+f+".pdf"); pg=doc[0]; info=pg.get_image_info(xrefs=True)
    info=sorted(info,key=lambda x:(round(x['bbox'][1]/10),x['bbox'][0])); arr=[]
    for x in info:
        pix=pymupdf.Pixmap(doc,x['xref']); 
        if pix.alpha: pix=pymupdf.Pixmap(pix,0)
        a=np.frombuffer(pix.samples,np.uint8).reshape(pix.h,pix.w,pix.n)[:,:,:3].copy()
        # alpha/smask for masked pixels
        sm=None
        if x.get('smask') if isinstance(x,dict) else None: pass
        arr.append(a)
    np.save(f"r_{tag}.npy",np.array(arr,dtype=object),allow_pickle=True); print(tag,len(arr),arr[0].shape)
