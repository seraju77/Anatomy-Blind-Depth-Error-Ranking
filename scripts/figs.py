import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, numpy as np, pandas as pd, pickle, pymupdf, io
from matplotlib.patches import FancyBboxPatch, Rectangle
from PIL import Image
plt.rcParams.update({'font.family':'STIXGeneral','mathtext.fontset':'stix','font.size':8,'savefig.dpi':400,'pdf.fonttype':42,
 'axes.linewidth':.6,'xtick.direction':'in','ytick.direction':'in','xtick.major.width':.5,'ytick.major.width':.5,'legend.frameon':False})
TH='/home/claude/paper/th/'; INK='#222222'; GREY='#6b6b6b'; BLUE='#2f5d8c'; RED='#a93226'; LIGHT='#f3f3f3'
R=pickle.load(open('curves.pkl','rb'))
def save(f,n): f.savefig(n+'.pdf'); f.savefig(n+'.png',dpi=600); plt.close(f); autocrop(n+'.png')
def autocrop(fn,m=24):
    from PIL import Image as _I
    im=_I.open(fn).convert('RGB'); a=np.asarray(im); nz=np.where((a<248).any(2)); y0,y1,x0,x1=nz[0].min(),nz[0].max(),nz[1].min(),nz[1].max()
    out=_I.new('RGB',(x1-x0+1+2*m,y1-y0+1+2*m),'white'); out.paste(im.crop((x0,y0,x1+1,y1+1)),(m,m)); out.save(fn,dpi=(600,600))
class C:
    """drawing in inches"""
    def __init__(s,w,h):
        s.f=plt.figure(figsize=(w,h)); s.a=s.f.add_axes([0,0,1,1]); s.a.set_xlim(0,w); s.a.set_ylim(0,h); s.a.axis('off')
    def img(s,n,x,y,w,ec=INK,lw=.5,lab=None,fs=6.6):
        s.a.imshow(np.asarray(Image.open(TH+n+'.png')),extent=(x,x+w,y,y+w),aspect='auto',zorder=3); s.a.add_patch(Rectangle((x,y),w,w,fill=False,ec=ec,lw=lw,zorder=4))
        if lab: s.t(x+w/2,y-.05,lab,fs,va='top')
    def box(s,x,y,w,h,t,ec=INK,fc='white',fs=7.5,c=None,ls='-'):
        s.a.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size=.05',fc=fc,ec=ec,lw=.7,ls=ls,zorder=2)); s.t(x+w/2,y+h/2,t,fs,c or ec)
    def panel(s,x,y,w,h,t,ec=GREY):
        s.a.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size=.05',fc='none',ec=ec,lw=.8,ls=(0,(4,3)),zorder=1)); s.t(x+.07,y+h-.06,t,8.2,ec,ha='left',va='top',fontweight='bold')
    def t(s,x,y,t,fs=7,c=INK,ha='center',va='center',**k): s.a.text(x,y,t,fontsize=fs,color=c,ha=ha,va=va,zorder=6,linespacing=1.1,**k)
    def ar(s,x0,y0,x1,y1,c=INK,ls='-'): s.a.annotate('',xy=(x1,y1),xytext=(x0,y0),arrowprops=dict(arrowstyle='-|>',color=c,lw=.8,ls=ls,shrinkA=0,shrinkB=0,mutation_scale=7),zorder=5)
def fig1():
    g=C(3.45,2.75)
    g.panel(.04,1.42,3.37,1.29,'Unobserved error'); y=1.62
    g.img('input',.14,y,.72); g.t(.5,y-.09,'frame'); g.box(1.12,y+.12,.62,.48,'frozen\ndepth model',fc=LIGHT); g.img('depth',2.0,y,.72); g.t(2.36,y-.09,'inverse depth')
    g.ar(.88,y+.36,1.10,y+.36); g.ar(1.76,y+.36,1.98,y+.36); g.t(3.07,y+.42,'error at\neach pixel:\nunknown',8,RED); g.ar(2.74,y+.36,2.84,y+.36,RED)
    g.panel(.04,.04,3.37,1.29,'Separate reliability predictor',BLUE); y=.26
    g.img('depth',.14,y+.17,.48); g.img('input',.28,y+.02,.48); g.t(.45,y-.09,'depth and frame'); g.box(1.0,y+.12,.55,.48,'12 local\ncues',ec=BLUE); g.box(1.76,y+.12,.55,.48,'small\nhead',ec=BLUE)
    g.ar(.8,y+.36,.98,y+.36,BLUE); g.ar(1.57,y+.36,1.74,y+.36,BLUE); g.ar(2.33,y+.36,2.5,y+.36,BLUE); g.img('t3_ctx',2.55,y,.72,ec=BLUE); g.t(2.91,y-.09,'predicted error score',c=BLUE)
    save(g.f,'fig1')
def fig2():
    g=C(7.2,6.05)
    # a
    g.panel(.04,4.2,7.12,1.81,'(a) Data roles and inference'); 
    for i,(a,b) in enumerate([('T1','training'),('T2','checkpoint selection'),('T3, EndoSLAM Unity','development and test'),('SimCol3D II, III','final test')]):
        yy=5.44-.37*i; g.box(.14,yy,1.35,.32,'',fc=LIGHT if i<2 else 'white'); g.t(.815,yy+.21,a,7.6,fontweight='bold'); g.t(.815,yy+.09,b,6.8,GREY)
    y=4.95; g.img('input',1.75,y,.66); g.t(2.08,y+.75,'frame $x$'); g.box(2.66,y+.1,.92,.46,'Depth Anything\nV2 Small (frozen)',fc=LIGHT); g.img('depth',3.83,y,.66); g.t(4.16,y+.75,'inverse depth $d$')
    g.box(4.75,y+.1,.6,.46,'12 cue\nmaps $\\mathbf{c}$',ec=BLUE); g.box(5.6,y+.1,.52,.46,'head\n$g_\\theta$',ec=BLUE); g.img('t3_ctx',6.38,y,.66,ec=BLUE); g.t(6.71,y+.75,'score $o$',c=BLUE)
    m=y+.33
    for a,b,c in((1.52,1.73,INK),(2.43,2.64,INK),(3.6,3.81,INK),(4.51,4.73,BLUE),(5.37,5.58,BLUE),(6.14,6.36,BLUE)): g.ar(a,m,b,m,c)
    g.box(2.66,4.3,.92,.4,'reference\ninverse depth $y$',fc=LIGHT); g.box(3.83,4.3,1.3,.4,'affine alignment,\nlog error (Eqs. 1–2)'); g.ar(3.6,4.5,3.81,4.5); g.ar(4.16,y-.02,4.16,4.72)
    g.img('t3_true',5.4,4.27,.46,ec=RED); g.ar(5.15,4.5,5.38,4.5,RED); g.t(6.45,4.5,'true error $e$: used for\ntraining and evaluation only',7,RED)
    # b c d
    Y=2.33;H=1.8
    g.panel(.04,Y,2.55,H,'(b) Geometric cues',BLUE); g.box(.14,Y+1.05,.66,.42,'depth $z$\n(Eq. 3)',fc=LIGHT); g.box(.98,Y+1.05,.66,.42,'points $\\mathbf{X}$'); g.box(1.82,Y+1.05,.66,.42,'normals $\\mathbf{n}$'); g.ar(.82,Y+1.26,.96,Y+1.26); g.ar(1.66,Y+1.26,1.8,Y+1.26)
    for i,(n,l) in enumerate([('depth_gradient','depth\ngradient'),('local_relief','local\nrelief'),('incidence','incidence\ncosine'),('normal_var','normal\nvariation')]): g.img(n,.14+.595*i,Y+.36,.53,ec=BLUE,lab=l)
    g.panel(2.67,Y,1.95,H,'(c) Lighting stimulus',BLUE); g.box(2.77,Y+1.05,.86,.42,'virtual light\nat $\\pm\\alpha m_z\\mathbf{e}_k$',fc=LIGHT); g.box(3.79,Y+1.05,.75,.42,'shading\nratio $r_k^{\\pm}$'); g.ar(3.65,Y+1.26,3.77,Y+1.26)
    for i,(n,l) in enumerate([('stim_x','$s_x$'),('stim_y','$s_y$'),('stim_z','$s_z$')]): g.img(n,2.77+.61*i,Y+.36,.55,ec=BLUE,lab=l,fs=8)
    g.panel(4.7,Y,2.46,H,'(d) Photometric cues',BLUE); g.box(4.8,Y+1.05,1.0,.42,'luminance and\nshading at $\\mathbf{l}=\\mathbf{0}$',fc=LIGHT); g.box(5.98,Y+1.05,1.08,.42,'log residual, local\nstatistics, thresholds'); g.ar(5.82,Y+1.26,5.96,Y+1.26)
    for i,(n,l) in enumerate([('shading_res','shading\nresidual'),('resid_detail','residual\ndetail'),('local_contrast','local\ncontrast'),('saturated','satu-\nrated'),('dark','dark')]): g.img(n,4.78+.47*i,Y+.36,.42,ec=BLUE,lab=l,fs=6.4)
    # e
    g.panel(.04,.04,4.58,2.21,'(e) Error heads',BLUE)
    g.t(.14,1.83,'Local-cue head (selected in development): 28,417 parameters',7.4,ha='left'); y=1.33
    L=['12 cues','conv 3×3','conv 3×3','conv 1×1','out 1×1','score']
    for i,l in enumerate(L): g.box(.14+.75*i,y,.62,.32,l,ec=INK if i in(0,5) else BLUE,fc=LIGHT if i in(0,5) else 'white',fs=7.2); 
    for i in range(5): g.ar(.78+.75*i,y+.16,.87+.75*i,y+.16)
    g.t(.14,1.05,'Context-cue head (comparator): 40,737 parameters',7.4,ha='left'); y=.55
    L=['12 cues','3×3\n$\\delta=1$','3×3\n$\\delta=2$','3×3\n$\\delta=4$','concat,\n3×3','out 1×1','score']
    for i,l in enumerate(L): g.box(.14+.64*i,y,.53,.36,l,ec=INK if i in(0,6) else BLUE,fc=LIGHT if i in(0,6) else 'white',fs=7.2)
    for i in range(6): g.ar(.68+.64*i,y+.18,.77+.64*i,y+.18)
    a,b=.14+.64*3+.26,.14+.64*4+.26; g.a.plot([a,a,b],[y,y-.13,y-.13],color=BLUE,lw=.8); g.ar(b,y-.13,b,y,BLUE); g.t((a+b)/2,y-.24,'image-wide mean, broadcast to every pixel',7,BLUE)
    # f
    g.panel(4.7,.04,2.46,2.21,'(f) Training objective',BLUE)
    g.box(4.82,1.35,2.22,.5,'value term\n$\\mathrm{SmoothL1}(o,\\,\\log(e+0.01))$',ec=BLUE,c=INK,fs=7.8); g.t(5.93,1.2,'+',10); g.box(4.82,.55,2.22,.5,'order term, 4096 random pixel pairs\n$\\lambda\\,\\mathrm{softplus}(-(o_i-o_j)\\,\\mathrm{sgn}(e_i-e_j))$',ec=BLUE,c=INK,fs=7.4)
    g.t(5.93,.29,'three seeds; checkpoint with lowest\nvalidation AUSE on T2',7,GREY)
    save(g.f,'fig2')
ST={"Flip spread":((0,(1,1.4)),'0.5'),"App. spread":((0,(3,1.2,1,1.2)),'tab:green'),"Image-only":('-','black'),"App.-TTA head":((0,(5,1.2,1,1.2)),'tab:blue'),"Local-cue":((0,(4,1.4)),'tab:orange'),"Context-cue":('-','tab:red'),"Oracle":('-','0.72')}
LB={"Flip spread":'flip-TTA spread',"App. spread":'appearance-TTA spread',"Image-only":'image-only head',"App.-TTA head":'appearance-TTA head',"Local-cue":'local-cue head',"Context-cue":'context-cue head',"Oracle":'oracle'}
S5=["T3","Unity colon","Unity small int.","Unity stomach","SimCol II+III"]
def legend(f,ax,names,y,nc=None):
    h=[plt.Line2D([],[],ls=ST[k][0],color=ST[k][1],lw=1.3) for k in names]; f.legend(h,[LB[k] for k in names],loc='lower center',bbox_to_anchor=(.5,y),ncol=nc or len(names),fontsize=8,handlelength=2.6,columnspacing=1.3)
def fig3():
    f,ax=plt.subplots(2,5,figsize=(7.2,3.75)); f.subplots_adjust(.062,.215,.985,.945,.24,.36)
    for j,s in enumerate(S5):
        for k in ST:
            if k!='Oracle': v=R[("F1","roc",s)][k]; v=np.r_[[[0,0]],v,[[1,1]]]; ax[0,j].plot(v[:,0],v[:,1],ls=ST[k][0],color=ST[k][1],lw=1.1)
            v=R[("F1","sp",s)][k]; ax[1,j].plot(v[:,0]*100,v[:,1],ls=ST[k][0],color=ST[k][1],lw=1.1)
        ax[0,j].set_title(s,fontsize=9,pad=3); ax[0,j].set(xlim=(0,1),ylim=(0,1),xticks=[0,.5,1],yticks=[0,.5,1]); ax[1,j].set(xlim=(0,95),ylim=(0,1.03),xticks=[0,40,80],yticks=[0,.5,1]); ax[0,j].set_xlabel('false positive rate',labelpad=1.5); ax[1,j].set_xlabel('pixels removed (%)',labelpad=1.5)
        if j: ax[0,j].set_yticklabels([]); ax[1,j].set_yticklabels([])
    ax[0,0].set_ylabel('true positive rate'); ax[1,0].set_ylabel('remaining error'); legend(f,ax,list(ST),0,4); save(f,'fig3')
def fig4():
    f=plt.figure(figsize=(7.2,4.1)); six=['T3','U. colon','U. small int.','U. stomach','SimCol II','SimCol III']; K=[k for k in ST if k!='Oracle']
    for i,m in enumerate(['AUSE','Spearman','AUROC']):
        a=f.add_axes([.065+.325*i,.66,.265,.29])
        for q,k in enumerate(K):
            v=R[("F2",m)][k]; b=R[("F2ci",m)][k]; x=np.arange(6)+(q-2.5)*.12
            a.errorbar(x,v,yerr=[np.maximum(v-b[:,0],0),np.maximum(b[:,1]-v,0)],fmt={'Flip spread':'v','App. spread':'^','Image-only':'s','App.-TTA head':'D','Local-cue':'o','Context-cue':'o'}[k],ms=3,mfc='white' if k=='Local-cue' else ST[k][1],color=ST[k][1],lw=.8)
        a.axvline(.5,color='.7',lw=.7,ls=':'); a.set_xticks(range(6),six,rotation=32,ha='right',fontsize=7.5); a.set_title({'AUSE':'AUSE (lower is better)','Spearman':'Spearman correlation','AUROC':'AUROC, worst 20%'}[m],fontsize=9,pad=3); a.tick_params(axis='x',length=0)
    for j,s in enumerate(S5):
        a=f.add_axes([.065+.19*j,.175,.165,.265])
        for k in K: v=R[("F3",s)][k]; a.plot(v[:,0],v[:,1],ls=ST[k][0],color=ST[k][1],lw=1.1)
        a.axhline(1,color='.75',lw=.6); a.set(xlim=(0,100),ylim=(.3,3.0),xticks=[0,50,100]); a.set_title(s,fontsize=8.6,pad=3)
        if j: a.set_yticklabels([])
        else: a.set_ylabel('error / mean error')
    f.text(.53,.098,'percentile of predicted score',ha='center',fontsize=8); f.text(.004,.965,'(a)',fontsize=10,weight='bold'); f.text(.004,.455,'(b)',fontsize=10,weight='bold')
    h=[plt.Line2D([],[],ls=ST[k][0],color=ST[k][1],lw=1.2,marker={'Flip spread':'v','App. spread':'^','Image-only':'s','App.-TTA head':'D','Local-cue':'o','Context-cue':'o'}[k],ms=3.2,mfc='white' if k=='Local-cue' else ST[k][1]) for k in K]; f.legend(h,[LB[k] for k in K],loc='lower center',ncol=6,fontsize=7.4,handlelength=2.0,columnspacing=.8,handletextpad=.4,bbox_to_anchor=(.5,-.012)); save(f,'fig4')
def fig5():
    t=pd.read_csv('/tmp/v2.4iPx/tables/T7_cue_error_correlation.csv').set_index('data'); M=t.T.values; f,a=plt.subplots(figsize=(3.45,3.95)); f.subplots_adjust(.27,.215,.985,.985)
    im=a.imshow(M,cmap='RdBu_r',vmin=-.25,vmax=.25,aspect='auto')
    for i in range(M.shape[0]):
        for j in range(6): a.text(j,i,('%.2f'%M[i,j]).replace('-','−') if abs(M[i,j])>=.005 else '0',ha='center',va='center',fontsize=8,color='white' if abs(M[i,j])>.17 else 'black')
    a.set_yticks(range(12),t.columns,fontsize=8.4); a.set_xticks(range(6),['T3','colon','small\nint.','sto-\nmach','Sim II','Sim III'],fontsize=8); a.tick_params(length=0)
    for y in(3.5,6.5): a.axhline(y,color='k',lw=.8)
    c=f.add_axes([.27,.1,.715,.017]); b=f.colorbar(im,cax=c,orientation='horizontal'); b.ax.tick_params(labelsize=7.5,length=2); f.text(.63,.012,'rank correlation with true error',ha='center',fontsize=8); save(f,'fig5')
# percentile maps for the qualitative figure
LUT=(matplotlib.colormaps['magma'](np.arange(256))[:,:3]*255)
def pct(n):
    im=np.asarray(Image.open(TH+n+'.png').convert('RGB')).astype(float); d=((im[:,:,None]-LUT[None,None])**2).sum(-1); v=d.argmin(-1).astype(float); bad=d.min(-1)>900
    ok=~bad; r=pd.Series(v[ok]).rank(pct=True).values*100; o=np.full(v.shape,np.nan); o[ok]=r; return o
def qual(rows,name,w):
    n=len(rows); cols=[('input','Input'),('true','True error'),('imgonly','Image-only'),('rf5','Local-cue'),('ctx','Context-cue')]; t=(w-.3)/5-.06; H=n*(t+.06)+.62; f=plt.figure(figsize=(w,H))
    for r,(k,l) in enumerate(rows):
        for c,(s,tt) in enumerate(cols):
            a=f.add_axes([(.28+c*(t+.06))/w,(H-.2-(r+1)*t-r*.06)/H,t/w,t/H]); 
            if s=='input': a.imshow(np.asarray(Image.open(TH+f'{k}_input.png')))
            else: im=a.imshow(pct(f'{k}_{s}'),cmap='magma',vmin=0,vmax=100)
            a.set_xticks([]); a.set_yticks([]); 
            if r==0: a.set_title(tt,fontsize=9,pad=2)
            if c==0: a.set_ylabel(l,fontsize=9,labelpad=2)
    c=f.add_axes([.3,.27/H,.4,.07/H]); b=f.colorbar(im,cax=c,orientation='horizontal'); b.ax.tick_params(labelsize=7.5,length=2); f.text(.5,.02/H,'percentile within the frame (100 = largest)',ha='center',fontsize=8); save(f,name)
def fig7():
    f,ax=plt.subplots(1,2,figsize=(3.45,2.6)); f.subplots_adjust(.125,.44,.985,.925,.2)
    for a,k in zip(ax,['II','III']):
        for m in ST: v=R[("F10",k)][m]; a.plot(v[:,0],v[:,1],ls=ST[m][0],color=ST[m][1],lw=1.1,marker='o',ms=2)
        a.set_title('SimCol '+k,fontsize=9,pad=3); a.set(ylim=(.15,.75),xticks=[0,20,50]); a.set_xlabel('points removed (%)',labelpad=1.5)
    ax[1].set_yticklabels([]); ax[0].set_ylabel('3D point error (cm)'); h=[plt.Line2D([],[],ls=ST[k][0],color=ST[k][1],lw=1.2) for k in ST]; f.legend(h,[LB[k] for k in ST],loc='lower center',ncol=2,fontsize=7.6,handlelength=2.6,columnspacing=1,labelspacing=.25); save(f,'fig7')
def pr():
    f,ax=plt.subplots(1,5,figsize=(7.2,2.0)); f.subplots_adjust(.062,.37,.995,.9,.24)
    for j,s in enumerate(S5):
        for k in ST:
            if k!='Oracle': v=R[("F1","pr",s)][k]; ax[j].plot(v[:,0],v[:,1],ls=ST[k][0],color=ST[k][1],lw=1.1)
        ax[j].set(xlim=(0,1),ylim=(.15,1),xticks=[0,.5,1]); ax[j].set_title(s,fontsize=9,pad=3); ax[j].set_xlabel('recall',labelpad=1.5)
        if j: ax[j].set_yticklabels([])
    ax[0].set_ylabel('precision'); legend(f,ax,[k for k in ST if k!='Oracle'],0,3); save(f,'figS_pr')
if __name__=='__main__':
    fig1();fig2();fig3();fig4();fig5();fig7();pr()
    qual([('t3','T3'),('stomach','Unity stomach'),('sim2','SimCol II'),('sim3','SimCol III')],'fig6',5.6)
    qual([('t3','T3'),('colon','Unity colon'),('small','Unity small int.'),('stomach','Unity stomach'),('sim2','SimCol II'),('sim3','SimCol III')],'figS_qual6',5.6)
