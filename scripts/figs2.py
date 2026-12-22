import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, numpy as np, pandas as pd, pickle
from matplotlib.patches import FancyBboxPatch, Rectangle
from PIL import Image
exec(open('figs.py').read().replace("if __name__=='__main__':","if False:"))          # styles, helpers, R (curves), C class
R2=pickle.load(open('curves2.pkl','rb'))
T='/tmp/v2.4iPx/tables/'
SET6=['T3','Unity colon','Unity small int.','Unity stomach','SimCol II','SimCol III']
SC={'T3':'0.25','Unity colon':'#1f5fa8','Unity small int.':'#5aa0d8','Unity stomach':'#9cc8ec','SimCol II':'#b2182b','SimCol III':'#ef8a62','SimCol II+III':'#d6604d'}
plt.rcParams.update({'font.size':7.6,'axes.titlesize':8,'axes.labelsize':7.6,'xtick.labelsize':7,'ytick.labelsize':7,'legend.fontsize':7.2})
VIR=matplotlib.colormaps['viridis'](np.arange(256))[:,:3]*255; MAG=matplotlib.colormaps['magma'](np.arange(256))[:,:3]*255
def inv(a,L):
    d=((a[:,:,None,:].astype(float)-L[None,None])**2).sum(-1); return d.argmin(-1).astype(float), d.min(-1)
def pctmap(v,m):
    o=np.full(v.shape,np.nan); o[m]=pd.Series(v[m]).rank(pct=True).values*100; return o
# ---------------- framework figure (pipeline, heads, objective)
def fig2():
    g=C(7.2,4.15)
    g.panel(.04,2.3,7.12,1.81,'(a) Data roles and inference')
    for i,(a,b) in enumerate([('T1','training'),('T2','checkpoint selection'),('T3, EndoSLAM Unity','development and test'),('SimCol3D II, III','final test')]):
        yy=3.53-.37*i; g.box(.14,yy,1.35,.32,'',fc=LIGHT if i<2 else 'white'); g.t(.815,yy+.21,a,7.4,fontweight='bold'); g.t(.815,yy+.09,b,6.8,GREY)
    y=3.05; g.img('input',1.75,y,.66); g.t(2.08,y+.75,'frame $x$'); g.box(2.66,y+.1,.92,.46,'Depth Anything\nV2 Small (frozen)',fc=LIGHT); g.img('depth',3.83,y,.66); g.t(4.16,y+.75,'inverse depth $d$')
    g.box(4.72,y+.1,.66,.46,'12 cue maps\n(Fig. 3)',ec=BLUE); g.box(5.6,y+.1,.52,.46,'head\n$g_\\theta$',ec=BLUE); g.img('t3_ctx',6.38,y,.66,ec=BLUE); g.t(6.71,y+.75,'score $o$',c=BLUE)
    m=y+.33
    for a,b,c in((1.52,1.73,INK),(2.43,2.64,INK),(3.6,3.81,INK),(4.51,4.70,BLUE),(5.40,5.58,BLUE),(6.14,6.36,BLUE)): g.ar(a,m,b,m,c)
    g.box(2.66,2.4,.92,.4,'reference\ninverse depth $y$',fc=LIGHT); g.box(3.83,2.4,1.3,.4,'affine alignment,\nlog error (Eqs. 1–2)'); g.ar(3.6,2.6,3.81,2.6); g.ar(4.16,y-.02,4.16,2.82)
    g.img('t3_true',5.4,2.37,.46,ec=RED); g.ar(5.15,2.6,5.38,2.6,RED); g.t(6.45,2.6,'true error $e$: used for\ntraining and evaluation only',7,RED)
    g.panel(.04,.04,4.58,2.2,'(b) Error heads',BLUE)
    g.t(.14,1.83,'Local-cue head (selected in development): 28,417 parameters, field 5×5',7.2,ha='left'); y=1.33
    L=['12 cues','conv 3×3','conv 3×3','conv 1×1','out 1×1','score']
    for i,l in enumerate(L): g.box(.14+.75*i,y,.62,.32,l,ec=INK if i in(0,5) else BLUE,fc=LIGHT if i in(0,5) else 'white',fs=7.2)
    for i in range(5): g.ar(.78+.75*i,y+.16,.87+.75*i,y+.16)
    g.t(.14,1.05,'Context-cue head (comparator): 40,737 parameters, field 17×17 + image mean',7.2,ha='left'); y=.55
    L=['12 cues','3×3\n$\\delta=1$','3×3\n$\\delta=2$','3×3\n$\\delta=4$','concat,\n3×3','out 1×1','score']
    for i,l in enumerate(L): g.box(.14+.64*i,y,.53,.36,l,ec=INK if i in(0,6) else BLUE,fc=LIGHT if i in(0,6) else 'white',fs=7.2)
    for i in range(6): g.ar(.68+.64*i,y+.18,.77+.64*i,y+.18)
    a,b=.14+.64*3+.26,.14+.64*4+.26; g.a.plot([a,a,b],[y,y-.13,y-.13],color=BLUE,lw=.8); g.ar(b,y-.13,b,y,BLUE); g.t((a+b)/2,y-.24,'image-wide mean, broadcast to every pixel',7,BLUE)
    g.panel(4.7,.04,2.46,2.2,'(c) Training objective',BLUE)
    g.box(4.82,1.35,2.22,.5,'value term\n$\\mathrm{SmoothL1}(o,\\,\\log(e+0.01))$',ec=BLUE,c=INK,fs=7.6); g.t(5.93,1.2,'+',10); g.box(4.82,.55,2.22,.5,'order term, 4096 random pixel pairs\n$\\lambda\\,\\mathrm{softplus}(-(o_i-o_j)\\,\\mathrm{sgn}(e_i-e_j))$',ec=BLUE,c=INK,fs=7.2)
    g.t(5.93,.29,'three seeds; checkpoint with lowest\nvalidation AUSE on T2',7,GREY); save(g.f,'fig2')
# ---------------- cue construction (real outputs)
def fig3():
    F=pickle.load(open('r_f0.pkl','rb')); names=['Input','Predicted inverse depth','Depth gradient','Local relief','Incidence cosine','Normal variation','Stimulus $s_x$','Stimulus $s_y$','Stimulus $s_z$','Shading residual','Residual detail','Local contrast','Saturated','Dark','True error']
    f=plt.figure(figsize=(7.2,2.75)); t=.83; gx=.055; x0=.08
    pos=[(0,0),(1,0),(2.25,0),(3.25,0),(4.25,0),(5.25,0),(7.05,0),(0,1),(1,1),(2,1),(3.25,1),(4.25,1),(5.25,1),(6.25,1),(7.25,1)]
    order=[0,1,2,3,4,5,14,6,7,8,9,10,11,12,13]
    for k,(cx,r) in zip(order,pos):
        X=x0+cx*(t+gx)*0.96; Y=2.75-.42-(r+1)*t-r*.5
        a=f.add_axes([X/7.2,Y/2.75,t/7.2,t/2.75]); img,_=F[k]
        if k==14:
            v,_=inv(img,VIR); m=np.zeros_like(v,bool); b=int(round(img.shape[0]*4/112)); m[b:-b,b:-b]=True; a.imshow(pctmap(v,m),cmap='magma',vmin=0,vmax=100); [s.set_color(RED) for s in a.spines.values()]; [s.set_linewidth(1.1) for s in a.spines.values()]
        else: a.imshow(img)
        a.set_xticks([]); a.set_yticks([]); a.set_title(names[k],fontsize=7.2,pad=1.5,color=RED if k==14 else INK)
    def grp(x1,x2,y,t_,c=BLUE):
        X1=(x0+x1*(t+gx)*.96)/7.2; X2=(x0+x2*(t+gx)*.96+t)/7.2; f.add_artist(plt.Line2D([X1,X2],[y,y],color=c,lw=.9,transform=f.transFigure)); f.text((X1+X2)/2,y+.008,t_,ha='center',va='bottom',fontsize=7.8,color=c,weight='bold')
    grp(0,1,.92,'Inputs',INK); grp(2.25,5.25,.92,'Geometric cues (Eqs. 3–4)'); grp(7.05,7.05,.92,'Reference',RED)
    grp(0,2,.445,'Lighting-stimulus cues (Eqs. 5–7)'); grp(3.25,7.25,.445,'Photometric cues (Eqs. 8–9)')
    save(f,'fig3')
# ---------------- ROC, PR and sparsification
P=[k for k in ST if k!='Oracle']
def fig4():
    f,ax=plt.subplots(3,5,figsize=(7.2,5.15)); f.subplots_adjust(.07,.13,.99,.955,.2,.42)
    for j,s in enumerate(S5):
        for k in P:
            v=R[("F1","roc",s)][k]; v=np.r_[[[0,0]],v,[[1,1]]]; ax[0,j].plot(v[:,0],v[:,1],ls=ST[k][0],color=ST[k][1],lw=1.05)
            v=R[("F1","pr",s)][k]; ax[1,j].plot(v[:,0],v[:,1],ls=ST[k][0],color=ST[k][1],lw=1.05)
        for k in ST: v=R[("F1","sp",s)][k]; ax[2,j].plot(v[:,0]*100,v[:,1],ls=ST[k][0],color=ST[k][1],lw=1.05)
        ax[0,j].plot([0,1],[0,1],color='.8',lw=.5); ax[1,j].axhline(.2,color='.8',lw=.5)
        ax[0,j].set_title(s,pad=3); ax[0,j].set(xlim=(0,1),ylim=(0,1),xticks=[0,.5,1],yticks=[0,.5,1]); ax[1,j].set(xlim=(0,1),ylim=(.15,1),xticks=[0,.5,1]); ax[2,j].set(xlim=(0,95),ylim=(0,1.03),xticks=[0,40,80],yticks=[0,.5,1])
        ax[0,j].set_xlabel('false positive rate',labelpad=1); ax[1,j].set_xlabel('recall',labelpad=1); ax[2,j].set_xlabel('pixels removed (%)',labelpad=1)
        if j: [ax[r,j].set_yticklabels([]) for r in range(3)]
    for r,l in enumerate(['true positive rate','precision','remaining error']): ax[r,0].set_ylabel(l)
    for r,l in enumerate('abc'): f.text(.004,[.965,.655,.345][r],f'({l})',fontsize=9,weight='bold')
    legend(f,ax,list(ST),0,4); save(f,'fig4')
# ---------------- cross-dataset summary with unit consistency
MK={'Flip spread':'v','App. spread':'^','Image-only':'s','App.-TTA head':'D','Local-cue':'o','Context-cue':'o'}
def fig5():
    f=plt.figure(figsize=(7.2,6.25)); six=['T3','U. colon','U. small int.','U. stomach','SimCol II','SimCol III']
    for i,m in enumerate(['AUSE','Spearman','AUROC']):
        a=f.add_axes([.065+.325*i,.775,.265,.195])
        for q,k in enumerate(P):
            v=R[("F2",m)][k]; b=R[("F2ci",m)][k]; x=np.arange(6)+(q-2.5)*.12
            a.errorbar(x,v,yerr=[np.maximum(v-b[:,0],0),np.maximum(b[:,1]-v,0)],fmt=MK[k],ms=2.8,mfc='white' if k=='Local-cue' else ST[k][1],color=ST[k][1],lw=.8)
        a.axvline(.5,color='.7',lw=.7,ls=':'); a.set_xticks(range(6),six,rotation=32,ha='right',fontsize=6.9); a.tick_params(axis='x',length=0)
        a.set_title({'AUSE':'AUSE (lower is better)','Spearman':'Spearman correlation','AUROC':'AUROC, worst 20%'}[m],pad=3)
    for j,s in enumerate(S5):
        a=f.add_axes([.065+.19*j,.44,.165,.18])
        for k in P: v=R[("F3",s)][k]; a.plot(v[:,0],v[:,1],ls=ST[k][0],color=ST[k][1],lw=1.05)
        a.axhline(1,color='.75',lw=.6); a.set(xlim=(0,100),ylim=(.3,3.0),xticks=[0,50,100]); a.set_title(s,pad=3); a.set_xlabel('score percentile',labelpad=1)
        if j: a.set_yticklabels([])
        else: a.set_ylabel('error / mean error')
    t=pd.read_csv(T+'T4_all_vs_image_only.csv'); a=f.add_axes([.065,.13,.925,.19]); sets=SET6+['SimCol II+III']
    H=[('Local cues rf5','Local-cue','tab:orange'),('Cue head (context)','Context-cue','tab:red'),('Flip TTA head','Flip-TTA head','0.55'),('Appearance TTA head','App.-TTA head','tab:blue')]
    for q,(k,l,c) in enumerate(H):
        v=[1-t[(t.data==s)&(t.method==k)].frac_positive.item() for s in sets]; x=np.arange(7)+(q-1.5)*.2
        a.bar(x,np.array(v)*100,.19,color=c,label=l,edgecolor='none')
    n=[15,20,20,20,15,3,18]; a.set_xticks(range(7),[f'{s}\n($n$={k})' for s,k in zip(sets,n)],fontsize=7); a.axhline(50,color='.5',lw=.6,ls='--'); a.set_ylim(0,105); a.set_ylabel('units favouring head (%)'); a.tick_params(axis='x',length=0)
    a.set_title('Share of sequences or blocks in which the head had lower AUSE than the image-only head',pad=3)
    for l,y in zip('abc',(.975,.645,.34)): f.text(.004,y,f'({l})',fontsize=9,weight='bold')
    h=[plt.Line2D([],[],ls=ST[k][0],color=ST[k][1],lw=1.1,marker=MK[k],ms=3,mfc='white' if k=='Local-cue' else ST[k][1]) for k in P]
    f.legend(h,[LB[k] for k in P],loc='upper center',ncol=6,fontsize=7,handlelength=2.2,columnspacing=.9,handletextpad=.4,bbox_to_anchor=(.5,.69))
    a.legend(ncol=4,loc='upper center',bbox_to_anchor=(.5,-.36),fontsize=7.2); save(f,'fig5')
# ---------------- cue relationship versus distribution
def fig6():
    C7=pd.read_csv(T+'T7_cue_error_correlation.csv').set_index('data'); S8=pd.read_csv(T+'T8_cue_shift.csv'); cues=list(C7.columns)
    smd=S8.pivot(index='cue',columns='data',values='standardised_mean_difference').loc[cues,SET6[1:]]; ks=S8.pivot(index='cue',columns='data',values='KS_distance').loc[cues,SET6[1:]]
    f=plt.figure(figsize=(7.2,6.4)); W=[.215,.18,.18]; X=[.15,.475,.765]
    lab=['T3','colon','small\nint.','sto-\nmach','Sim.\nII','Sim.\nIII']
    for i,(M,cm,lim,ttl,cols) in enumerate(((C7.T.values,'RdBu_r',.25,'Rank correlation with true error',lab),(smd.values,'PuOr_r',.5,'Standardised mean difference',lab[1:]),(ks.values,'Greys',.35,'Kolmogorov–Smirnov distance',lab[1:]))):
        a=f.add_axes([X[i],.45,W[i],.5]); im=a.imshow(M,cmap=cm,vmin=-lim if i<2 else 0,vmax=lim,aspect='auto')
        for r in range(12):
            for c in range(M.shape[1]): v=M[r,c]; a.text(c,r,('%.2f'%v).replace('-','−') if abs(v)>=.005 else '0',ha='center',va='center',fontsize=6.4,color='white' if abs(v)>.68*lim else 'black')
        a.set_xticks(range(M.shape[1]),cols,fontsize=6.8); a.tick_params(length=0); a.set_yticks(range(12),cues if i==0 else [],fontsize=7.2)
        for yy in (3.5,6.5): a.axhline(yy,color='k',lw=.7)
        a.set_title(ttl,fontsize=7.4,pad=3); cb=f.add_axes([X[i]+.01,.375,W[i]-.02,.011]); b=f.colorbar(im,cax=cb,orientation='horizontal'); b.ax.tick_params(labelsize=6.5,length=1.5)
        f.text(X[i]-.13 if i==0 else X[i]-.045,.958,'(%s)'%'abc'[i],fontsize=9,weight='bold')
    sel=['depth gradient','incidence cosine','normal variation','stimulus z','shading residual','local contrast']
    for j,c in enumerate(sel):
        a=f.add_axes([.065+.157*j,.085,.13,.2]); D_=R2[("F5",c)]
        for s in SET6:
            v=D_[s]; a.plot(v[:,0],v[:,1],color=SC[s],lw=1.05,ls='-' if s in ('T3',) else '-')
        a.set_title(c,pad=2.5); a.set_ylim(0,1); a.tick_params(labelsize=6.6)
        if j: a.set_yticklabels([])
        else: a.set_ylabel('cumulative fraction')
        lo,hi=np.percentile(np.concatenate([D_[s][:,0] for s in SET6]),[1,99]); a.set_xlim(lo,hi)
    f.text(.004,.30,'(d)',fontsize=9,weight='bold'); f.text(.53,.035,'cue value',ha='center',fontsize=7.6)
    h=[plt.Line2D([],[],color=SC[s],lw=1.4) for s in SET6]; f.legend(h,SET6,loc='lower center',ncol=6,fontsize=7.2,bbox_to_anchor=(.5,-.008),columnspacing=1.2); save(f,'fig6')
# ---------------- ablation
def holm(p):
    p=np.asarray(p,float); i=np.argsort(p,kind='stable'); a=np.maximum.accumulate((len(p)-np.arange(len(p)))*p[i]); z=np.empty_like(p); z[i]=np.minimum(a,1); return z
def fig7():
    t=pd.read_csv(T+'T6_ablation_paired.csv'); t['ph']=t.groupby('data').p.transform(lambda x: holm(x.values))
    comp=[('geometry','No geometry cues'),('stimulus','No stimulus cues'),('photometric','No photometric cues'),('augmentation','No augmentation'),('image added','Image channels added')]
    sets=SET6[:4]+['SimCol II','SimCol III','SimCol II+III']; f,ax=plt.subplots(1,5,figsize=(7.2,2.25),sharey=True); f.subplots_adjust(.075,.16,.995,.9,.08)
    for a,(c,l) in zip(ax,comp):
        for i,s in enumerate(sets):
            r=t[(t.data==s)&(t.component==c)].iloc[0]; a.bar(i,r['diff'],.75,color=SC[s],edgecolor='none'); a.errorbar(i,r['diff'],yerr=[[r['diff']-r.ci_low],[r.ci_high-r['diff']]],color='k',lw=.7,capsize=1.5)
            if r.ph<.05: a.text(i,(r.ci_high if r['diff']>=0 else r.ci_low)+(.004 if r['diff']>=0 else -.009),'*',ha='center',fontsize=9)
        a.axhline(0,color='k',lw=.6); a.set_title(l,pad=3); a.set_xticks([]); a.set_ylim(-.06,.118)
    ax[0].set_ylabel('Δ AUSE (variant − full head)')
    h=[Rectangle((0,0),1,1,color=SC[s]) for s in sets]; f.legend(h,sets,ncol=7,loc='lower center',fontsize=7.1,bbox_to_anchor=(.53,.0),columnspacing=1,handlelength=1.2); save(f,'fig7')
# ---------------- qualitative: median and unfavourable
def fig8():
    med=pickle.load(open('r_med.pkl','rb')); wor=pickle.load(open('r_worst.pkl','rb')); cols=[0,1,3,4,5]; tt=['Input','True error','Image-only','Local-cue','Context-cue']
    tile=.63; gx=.035; W=7.2; H=6*tile+5*.045+.75; f=plt.figure(figsize=(W,H)); x0=.36
    for b,(G,name) in enumerate(((med,'(a) Median frame'),(wor,'(b) Unfavourable frame (90th percentile)'))):
        bx=x0+b*(5*(tile+gx)+.16)
        f.text((bx+2.5*(tile+gx))/W,(H-.08)/H,name,ha='center',va='top',fontsize=8.2,weight='bold')
        for r in range(6):
            for c,k in enumerate(cols):
                img,m=G[r*6+k]; a=f.add_axes([(bx+c*(tile+gx))/W,(H-.42-(r+1)*tile-r*.045)/H,tile/W,tile/H])
                if k==0: a.imshow(img)
                else:
                    v,d=inv(img,MAG); a.imshow(pctmap(v,m),cmap='magma',vmin=0,vmax=100)
                a.set_xticks([]); a.set_yticks([])
                if r==0: a.set_title(tt[c],fontsize=7.4,pad=2)
                if c==0 and b==0: a.set_ylabel(SET6[r].replace('Unity ','Unity\n'),fontsize=7.6,labelpad=2)
    cb=f.add_axes([.35,.16/H,.3,.07/H]); b=f.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0,100),cmap='magma'),cax=cb,orientation='horizontal'); b.ax.tick_params(labelsize=6.8,length=2)
    f.text(.665,.195/H,'percentile within the frame (100 = largest)\nwhite: no valid reference depth',fontsize=7,va='center'); save(f,'fig8')
# ---------------- 3D figure
def bands(fn,ys):
    im=np.asarray(Image.open(fn).convert('RGB')); s=im.shape[0]/ys[-1]; out=[]
    for a,b in zip(ys[:-1],ys[1:]):
        z=im[int(a*s):int(b*s)]; nz=np.where((z<245).any(2)); out.append(z[nz[0].min():nz[0].max()+1]) 
    return out
def fig9():
    f=plt.figure(figsize=(7.2,8.6))
    for i,k in enumerate(['II','III']):
        a=f.add_axes([.07+.255*i,.79,.22,.18])
        for m in ST: v=R[("F10",k)][m]; a.plot(v[:,0],v[:,1],ls=ST[m][0],color=ST[m][1],lw=1.05,marker='o',ms=1.8)
        a.set_title('SimCol '+k,pad=3); a.set(ylim=(.15,.75),xticks=[0,10,20,30,50]); a.set_xlabel('points removed (%)',labelpad=1)
        if i: a.set_yticklabels([])
        else: a.set_ylabel('aligned 3D point error (cm)')
    h=[plt.Line2D([],[],ls=ST[k][0],color=ST[k][1],lw=1.2) for k in ST]; f.legend(h,[LB[k] for k in ST],loc='center left',bbox_to_anchor=(.6,.88),fontsize=7.2,handlelength=2.6,ncol=1,labelspacing=.3)
    B7=bands('c_F7.png',[0,200,386,556]); y=.735; f.text(.004,.975,'(a)',fontsize=9,weight='bold'); f.text(.004,y+.005,'(b)',fontsize=9,weight='bold')
    hdr=['True error (cm)','Image-only score','Local-cue score','Context-cue score']; rl=['SimCol II\n(median)','SimCol III\n(median)','SimCol II\n(90th pct.)']
    for j,h_ in enumerate(hdr): f.text(.105+j*.235,y,h_,ha='center',fontsize=7.6,weight='bold')
    hh=[.125,.125,.125]
    for r,b in enumerate(B7):
        top=y-.01-sum(hh[:r])-.008*r; a=f.add_axes([.04,top-hh[r],.95,hh[r]]); a.imshow(b,aspect='auto'); a.axis('off'); f.text(.004,top-hh[r]/2,rl[r],fontsize=7.2,va='center',rotation=90,ha='left')
    B8=bands('c_F8.png',[0,190,361]); y2=top-hh[2]-.035; f.text(.004,y2+.005,'(c)',fontsize=9,weight='bold')
    hdr=['All points','Oracle','Image-only head','Local-cue head','Context-cue head']; cm=[['0.444','0.293','0.421','0.389','0.386'],['1.183','0.464','0.511','0.687','0.552']]
    for j,h_ in enumerate(hdr): f.text(.12+j*.19,y2,h_,ha='center',fontsize=7.6,weight='bold')
    for r,b in enumerate(B8):
        top=y2-.02-r*.15; a=f.add_axes([.04,top-.128,.95,.128]); a.imshow(b,aspect='auto'); a.axis('off'); f.text(.004,top-.065,['SimCol II','SimCol III'][r],fontsize=7.2,va='center',rotation=90)
        for j in range(5): f.text(.12+j*.19,top+.002,cm[r][j]+' cm',ha='center',fontsize=7,color=GREY)
    save(f,'fig9')
# ---------------- training curves
def fig10():
    f,ax=plt.subplots(1,2,figsize=(3.45,2.1)); f.subplots_adjust(.13,.4,.985,.97,.38)
    cc={'Image-only head':'black','Flip-TTA head':'0.55','Appearance-TTA head':'tab:blue','Local-cue rf1':'#fdae6b','Local-cue rf5':'tab:orange','Local-cue rf13':'#a63603','Context-cue head':'tab:red'}
    ls={'Local-cue rf1':(0,(1,1)),'Local-cue rf5':(0,(4,1.4)),'Local-cue rf13':(0,(6,1.5,1,1.5))}
    for i in range(2):
        for k,v in R2[("F11",i)].items(): ax[i].plot(v[:,0],v[:,1],color=cc[k],ls=ls.get(k,'-'),lw=1.05)
        ax[i].set_xlabel('epoch',labelpad=1); ax[i].set_xticks([1,10,20])
    ax[0].set_ylabel('training loss'); ax[1].set_ylabel('validation AUSE (T2)')
    lab={'Local-cue rf1':'local-cue 1×1','Local-cue rf5':'local-cue 5×5','Local-cue rf13':'local-cue 13×13'}
    h=[plt.Line2D([],[],color=cc[k],ls=ls.get(k,'-'),lw=1.2) for k in cc]; f.legend(h,[lab.get(k,k[0].lower()+k[1:]) for k in cc],loc='lower center',ncol=2,fontsize=6.9,handlelength=2.4,columnspacing=.8,labelspacing=.2); save(f,'fig10')
if __name__=='__main__':
    import sys
    for n in (sys.argv[1:] or ['fig2','fig3','fig4','fig5','fig6','fig7','fig8','fig9','fig10']): globals()[n]()
