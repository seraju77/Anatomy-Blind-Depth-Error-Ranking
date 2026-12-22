import pymupdf, re, numpy as np, pandas as pd, pickle
D="/tmp/v2.4iPx/figures/"
NAME={(.45,.45,.45):"Flip spread",(.17,.63,.17):"App. spread",(0,0,0):"Image-only",(.12,.47,.71):"App.-TTA head",(1,.5,.05):"Local-cue",(.84,.15,.16):"Context-cue",(.7,.7,.7):"Oracle"}
def nm(c):
    if c is None: return None
    for k,v in NAME.items():
        if max(abs(a-b) for a,b in zip(k,c))<.012: return v
def axes(p):
    """white background rectangles of axes, in reading order"""
    r=[d['rect'] for d in p.get_drawings() if d['type']=='f' and d['fill']==(1,1,1) and d['rect'].width>90 and d['rect'].height>90 and d['rect'].width<p.rect.width*.6]
    out=[]
    for x in r:
        if not any(abs(x.x0-y.x0)<1 and abs(x.y0-y.y0)<1 for y in out): out.append(x)
    return sorted(out,key=lambda x:(round(x.y0/20),x.x0))
def cal(p,a,ylog=False):
    dr=p.get_drawings(); W=[(w[4].replace('−','-'),(w[0]+w[2])/2,(w[1]+w[3])/2) for w in p.get_text("words")]
    yt=set(); xt=set()
    for d in dr:
        r=d['rect']
        if d['type']=='f' or len(d['items'])>2: 
            pass
        if r.width<4.5 and r.height<.6 and r.width>2 and abs(r.x0-a.x0)<1: yt.add(round((r.y0+r.y1)/2,3))
        if r.height<4.5 and r.width<.6 and r.height>2 and abs(r.y1-a.y1)<1: xt.add(round((r.x0+r.x1)/2,3))
    def fit(ts,cand):
        P=[]
        for t in ts:
            c=[(abs(q-t),v) for v,q in cand]
            if c and min(c)[0]<3: P.append((t,min(c)[1]))
        P=np.array(P); s=np.polyfit(P[:,0],P[:,1],1); return s,len(P),np.abs(np.polyval(s,P[:,0])-P[:,1]).max()
    num=re.compile(r"^-?\d+(\.\d+)?$")
    ys=[(float(w),y) for w,x,y in W if num.match(w) and a.x0-32<x<a.x0 and a.y0-6<y<a.y1+6]
    xs=[(float(w),x) for w,x,y in W if num.match(w) and a.y1<y<a.y1+16 and a.x0-10<x<a.x1+10]
    fy=fit(yt,ys); fx=fit(xt,xs) if xs else None
    return fx,fy
def lines(p,a,minpts):
    out={}
    for d in p.get_drawings():
        n=nm(d['color'])
        if d['type']!='s' or n is None or len(d['items'])<minpts: continue
        r=d['rect']
        if r.x0<a.x0-1 or r.x1>a.x1+1 or r.y0<a.y0-1 or r.y1>a.y1+1: continue
        pts=[]
        for it in d['items']:
            if it[0]!='l': pts=None; break
            if not pts: pts.append((it[1].x,it[1].y))
            pts.append((it[2].x,it[2].y))
        if pts and (n not in out): out[n]=np.array(pts)
    return out
if __name__=="__main__":
    R={}
    SETS5=["T3","Unity colon","Unity small int.","Unity stomach","SimCol II+III"]
    p=pymupdf.open(D+"F1_roc_pr_sparsification.pdf")[0]; A=axes(p); print("F1 axes",len(A))
    for i,a in enumerate(A):
        fx,fy=cal(p,a); L=lines(p,a,12)
        R[("F1",["roc","pr","sp"][i//5],SETS5[i%5])]={k:np.c_[np.polyval(fx[0],v[:,0]),np.polyval(fy[0],v[:,1])] for k,v in L.items()}
        if i%5==0: print(fx[1:],fy[1:],{k:len(v) for k,v in L.items()})
    p=pymupdf.open(D+"F3_reliability.pdf")[0]; A=axes(p); print("F3",len(A))
    for i,a in enumerate(A):
        fx,fy=cal(p,a); L=lines(p,a,15); R[("F3",SETS5[i])]={k:np.c_[np.polyval(fx[0],v[:,0]),np.polyval(fy[0],v[:,1])] for k,v in L.items()}
        print(fx[1:],fy[1:],{k:len(v) for k,v in L.items()})
    p=pymupdf.open(D+"F10_3D_error_vs_removed.pdf")[0]; A=axes(p); print("F10",len(A))
    for i,a in enumerate(A):
        fx,fy=cal(p,a); L=lines(p,a,4); R[("F10",["II","III"][i])]={k:np.c_[np.polyval(fx[0],v[:,0]),np.polyval(fy[0],v[:,1])] for k,v in L.items()}
        print(fx[1:],fy[1:],{k:len(v) for k,v in L.items()})
    p=pymupdf.open(D+"F2_same_source_vs_new_source.pdf")[0]; A=axes(p); print("F2",len(A))
    for i,a in enumerate(A):
        fx,fy=cal(p,a); L=lines(p,a,5); K=["AUSE","Spearman","AUROC"][i]
        R[("F2",K)]={k:np.polyval(fy[0],v[:,1]) for k,v in L.items()}
        band={}
        for d in p.get_drawings():
            if d['type'] in('f','fs') and d['fill'] and d.get('fill_opacity',1) and d.get('fill_opacity',1)<.2 and d['rect'].x0>=a.x0-1 and d['rect'].x1<=a.x1+1:
                n=nm(d['fill']); pts=[]
                for it in d['items']:
                    if it[0]=='l': pts+= [(it[1].x,it[1].y),(it[2].x,it[2].y)]
                pts=np.array(pts); xs=L['Image-only'][:,0]
                band[n]=np.array([[np.polyval(fy[0],pts[np.abs(pts[:,0]-x)<.2][:,1].max()),np.polyval(fy[0],pts[np.abs(pts[:,0]-x)<.2][:,1].min())] for x in xs])
        R[("F2ci",K)]=band; print(fy[1:],{k:len(v) for k,v in L.items()},list(band))
    pickle.dump(R,open("curves.pkl","wb"))
    # validation
    T1=pd.read_csv("/tmp/v2.4iPx/tables/T1_all_metrics.csv"); T10=pd.read_csv("/tmp/v2.4iPx/tables/T10_3D_error_cm.csv").set_index("method")
    M={"Flip spread":"Flip TTA (raw)","App. spread":"Appearance TTA (raw)","Image-only":"Image-only head","App.-TTA head":"Appearance TTA head","Local-cue":"Local cues rf5","Context-cue":"Cue head (context)","Oracle":"Oracle"}
    w=0
    for s in SETS5:
        S=R[("F1","sp",s)]
        for k in M:
            if k=="Oracle": continue
            t=T1[(T1.data==s)&(T1.method==M[k])].AUSE.item(); w=max(w,abs((S[k][:,1]-S["Oracle"][:,1]).mean()-t))
    print("max |AUSE from curves - table|",w)
    w=0
    six=["T3","Unity colon","Unity small int.","Unity stomach","SimCol II","SimCol III"]
    for K in ["AUSE","Spearman","AUROC"]:
        for k,v in R[("F2",K)].items():
            t=[T1[(T1.data==s)&(T1.method==M[k])][K].item() for s in six]; w=max(w,np.abs(v-t).max())
    print("max |F2 - table|",w)
    w=0
    for k in M:
        v=(15*R[("F10","II")][k][:,1]+3*R[("F10","III")][k][:,1])/18; t=[T10.loc[M[k],f"keep{q}_cm"] for q in (100,90,80,70,50)]; w=max(w,np.abs(v-t).max())
    print("max |F10 pooled(15:3) - table|",w)
    for s in ["II","III"]: print(s,{k:v[:,1].round(3).tolist() for k,v in R[("F10",s)].items()})
