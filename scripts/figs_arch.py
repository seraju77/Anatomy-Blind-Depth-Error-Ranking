import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, numpy as np
from matplotlib.patches import FancyBboxPatch, Rectangle, Polygon, PathPatch, Circle
from matplotlib.path import Path
from PIL import Image
plt.rcParams.update({'font.family':'Liberation Sans','mathtext.fontset':'custom','mathtext.rm':'Liberation Sans',
 'mathtext.it':'Liberation Sans:italic','mathtext.bf':'Liberation Sans:bold','mathtext.sf':'Liberation Sans','pdf.fonttype':42})
TH='/home/claude/paper/th/'; OUT='arch/'
INK='#1f1f1f'; GREY='#7a7a7a'
FZ=('#dbe8f6','#3a6ea5')   # frozen
TR=('#fde2cc','#d9772b')   # trained
GE=('#e2f0de','#4a8f4f')   # geometric
ST=('#fff1c7','#b8921a')   # stimulus
PH=('#ece2f6','#7a52a6')   # photometric
LO=('#f8d9d5','#b0392c')   # error / loss
from figs import autocrop
plt.rcParams.update({'font.family':'Liberation Sans','mathtext.fontset':'custom','mathtext.rm':'Liberation Sans','mathtext.it':'Liberation Sans:italic','mathtext.bf':'Liberation Sans:bold','mathtext.sf':'Liberation Sans'})

class D:
    def __init__(s,w,h):
        s.f=plt.figure(figsize=(w,h)); s.a=s.f.add_axes([0,0,1,1]); s.a.set_xlim(0,w); s.a.set_ylim(0,h); s.a.axis('off'); s.w,s.h=w,h
    def t(s,x,y,t,fs=8,c=INK,ha='center',va='center',**k): s.a.text(x,y,t,fontsize=fs,color=c,ha=ha,va=va,zorder=8,linespacing=1.15,**k)
    def img(s,n,x,y,w,h=None,ec=INK,lw=.6,z=4):
        h=h or w; s.a.imshow(np.asarray(Image.open(TH+n+'.png').convert('RGB')),extent=(x,x+w,y,y+h),aspect='auto',zorder=z,interpolation='lanczos')
        s.a.add_patch(Rectangle((x,y),w,h,fill=False,ec=ec,lw=lw,zorder=z+.1))
    def stack(s,names,x,y,w,dx=.07,dy=.07,ec=INK):
        for i,n in enumerate(reversed(names)):
            k=len(names)-1-i; s.img(n,x+k*dx,y+k*dy,w,ec=ec,lw=.6,z=3+i*.2)
    def box(s,x,y,w,h,t='',col=FZ,fs=8,r=.06,lw=.9,ls='-',c=INK,**k):
        s.a.add_patch(FancyBboxPatch((x,y),w,h,boxstyle=f'round,pad=0,rounding_size={r}',fc=col[0],ec=col[1],lw=lw,ls=ls,zorder=2))
        if t: s.t(x+w/2,y+h/2,t,fs,c,**k)
    def vbox(s,x,y,w,h,t,col=TR,fs=7.5):
        s.box(x,y,w,h,col=col); s.t(x+w/2,y+h/2,t,fs,rotation=90)
    def panel(s,x,y,w,h,title,ec=GREY,fs=9,ls=(0,(4,2.5)),lw=.9):
        s.a.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size=.09',fc='none',ec=ec,lw=lw,ls=ls,zorder=1))
        if title: s.t(x+.1,y+h-.1,title,fs,INK,ha='left',va='top',fontweight='bold')
    def ar(s,x0,y0,x1,y1,c=INK,ls='-',lw=1.0,ms=8,cs=None):
        s.a.annotate('',xy=(x1,y1),xytext=(x0,y0),arrowprops=dict(arrowstyle='-|>',color=c,lw=lw,ls=ls,shrinkA=0,shrinkB=0,mutation_scale=ms,connectionstyle=cs or 'arc3'),zorder=6)
    def line(s,xs,ys,c=INK,ls='-',lw=1.0): s.a.plot(xs,ys,color=c,ls=ls,lw=lw,zorder=6,solid_capstyle='butt')
    def snow(s,x,y,r=.075,c=FZ[1]):
        for k in range(3):
            a=np.pi/3*k; dx,dy=r*np.cos(a),r*np.sin(a); s.line([x-dx,x+dx],[y-dy,y+dy],c,lw=1.0)
            for sg in (1,-1):
                px,py=x+sg*.6*dx,y+sg*.6*dy
                for b in (a+np.pi/4*sg*1, a-np.pi/4*sg*1):
                    pass
                for ang in (a+2.4,a-2.4):
                    q=.35*r; s.line([px,px+sg*q*np.cos(ang)*-1],[py,py+sg*q*np.sin(ang)*-1],c,lw=.8)
    def flame(s,x,y,r=.085):
        def P(pts,fc):
            v=[(x+r*a,y+r*b) for a,b in pts]; c=[Path.MOVETO]+[Path.CURVE4]*(len(v)-2)+[Path.CLOSEPOLY]
            s.a.add_patch(PathPatch(Path(v,c),fc=fc,ec='none',zorder=9))
        P([(0,-1),(-.95,-.9),(-.9,.2),(0,1.2),(.25,.5),(.55,.35),(.6,.0),(.95,-.9),(0,-1),(0,-1)][:10]+[(0,-1)],'#e8651f')
        P([(0,-.95),(-.5,-.9),(-.45,-.1),(0,.45),(.15,.05),(.45,-.2),(.4,-.55),(.45,-.9),(0,-.95),(0,-.95)][:10]+[(0,-.95)],'#f7b733')
    def lamp(s,x,y,r=.05,c=ST[1]):
        s.a.add_patch(Circle((x,y),r,fc='#ffe27a',ec=c,lw=.8,zorder=9))
        for k in range(8):
            a=np.pi/4*k; s.line([x+1.35*r*np.cos(a),x+1.9*r*np.cos(a)],[y+1.35*r*np.sin(a),y+1.9*r*np.sin(a)],c,lw=.6)
    def cam(s,x,y,w=.2,c=INK):
        s.a.add_patch(Rectangle((x-w/2,y-w*.32),w*.7,w*.64,fc='#d9d9d9',ec=c,lw=.7,zorder=9))
        s.a.add_patch(Polygon([(x+w*.2,y-w*.12),(x+w*.5,y-w*.3),(x+w*.5,y+w*.3),(x+w*.2,y+w*.12)],closed=True,fc='#d9d9d9',ec=c,lw=.7,zorder=9))
    def save(s,n):
        n=OUT+n; s.f.savefig(n+'.pdf'); s.f.savefig(n+'.png',dpi=600); plt.close(s.f); autocrop(n+'.png')

CUES_G=['depth_gradient','local_relief','incidence','normal_var']
CUES_S=['stim_x','stim_y','stim_z']
CUES_P=['shading_res','resid_detail','local_contrast','saturated','dark']

def fig1():
    g=D(3.5,2.5)
    g.panel(.03,1.33,3.44,1.14,'Deployment: the error is unobserved',fs=8.5)
    y=1.43; w=.62
    g.img('input',.15,y,w); g.t(.46,y+w+.08,'frame $x$',7.8)
    g.box(.97,y+.13,.74,.36,'Depth Anything\nV2 Small',col=FZ,fs=7.2); g.snow(1.66,y+.52,r=.065)
    g.img('depth',1.93,y,w); g.t(2.24,y+w+.08,'inverse depth $d$',7.8)
    g.img('true_error',2.75,y,w,ec=GREY); g.a.add_patch(Rectangle((2.75,y),w,w,fc='white',alpha=.75,zorder=5)); g.t(3.06,y+w/2,'?',20,LO[1],fontweight='bold'); g.t(3.06,y+w+.08,'error $e$',7.8)
    for a,b in ((.77,.97),(1.71,1.93)): g.ar(a,y+w/2,b,y+w/2)
    g.ar(2.55,y+w/2,2.75,y+w/2,GREY,ls=(0,(2,1.5)))
    g.panel(.03,.03,3.44,1.24,'This work: rank the error from anatomy-blind cues',ec=TR[1],fs=8.5)
    y=.14
    g.stack(['depth','input'],.13,y+.02,.5,dx=.08,dy=.08); g.t(.46,y+.72,'$d$, $x$',7.8)
    g.ar(.72,y+.31,.86,y+.31)
    g.stack(['stim_z','shading_res','local_relief','depth_gradient'],.88,y,.46,dx=.07,dy=.07); g.t(1.27,y+.72,'12 cues $\\mathbf{c}$',7.8)
    g.ar(1.57,y+.31,1.73,y+.31)
    g.box(1.73,y+.13,.52,.36,'head $g_\\theta$',col=TR,fs=7.8); g.flame(2.21,y+.52,r=.075)
    g.ar(2.25,y+.31,2.44,y+.31)
    g.img('t3_ctx',2.44,y,.62,ec=TR[1]); g.t(2.75,y+.72,'score $o$',7.8)
    g.t(3.27,y+.31,'rank($o$)\n$\\approx$\nrank($e$)',7.4,LO[1])
    g.ar(3.22,1.43,3.27,y+.52,LO[1],ls=(0,(2,1.5)),lw=.9)
    g.save('fig1')

def fig2():
    W,H=7.2,4.3; g=D(W,H)
    # (a)
    g.panel(.03,2.24,2.55,2.03,'(a) Error target (training only)',fs=8.6)
    y=3.2; w=.58
    g.img('input',.13,y,w); g.t(.42,y+w+.08,'frame $x$',7.6)
    g.box(.86,y+.12,.7,.34,'Depth Anything\nV2 Small',col=FZ,fs=6.9); g.snow(1.51,y+.5,r=.06)
    g.img('depth',1.86,y,w); g.t(2.15,y+w+.08,'inverse depth $d$',7.6)
    g.ar(.71,y+w/2,.86,y+w/2); g.ar(1.56,y+w/2,1.86,y+w/2)
    g.box(.13,2.42,.62,.46,'reference\n$y$',col=('#f2f2f2',GREY),fs=7.2)
    g.box(.88,2.36,1.08,.58,'affine fit (Eq. 1)\n$q=s^{\\ast}d+t^{\\ast}$\n$e=\\min(|\\log q-\\log y|,2)$',col=LO,fs=6.4)
    g.ar(.75,2.65,.88,2.65,LO[1],ls=(0,(2,1.5))); g.ar(2.15,y-.02,1.7,2.94,LO[1],ls=(0,(2,1.5)))
    g.img('t3_true',2.07,2.36,.44,ec=LO[1]); g.t(2.29,2.88,'$e$',7.6,LO[1]); g.ar(1.96,2.6,2.07,2.6,LO[1])
    # (b)
    g.panel(2.65,2.24,4.52,2.03,'(b) Twelve anatomy-blind cues $\\mathbf{c}$, from one depth pass',fs=8.6)
    G=[(2.77,1.4,GE,'Geometric (4)',CUES_G,'from $\\tilde d$ and surface $(\\mathbf{X},\\mathbf{n})$'),
       (4.25,1.36,ST,'Virtual light (3)',CUES_S,'$s_k=\\frac{1}{2}(r_k^{+}-r_k^{-})$'),
       (5.69,1.38,PH,'Photometric (5)',CUES_P,'$\\rho$: image vs predicted shading')]
    for x0,wd,col,title,names,eq in G:
        g.box(x0,2.34,wd,1.65,col=col,r=.06); g.t(x0+wd/2,3.86,title,7.8,col[1],fontweight='bold')
        n=len(names); sw=.62 if n<5 else .58; dx=.07 if n<5 else .06
        x1=x0+(wd-(sw+dx*(n-1)))/2
        if col is ST: x1=x0+.5
        g.stack(names,x1,2.72,sw,dx=dx,dy=dx*.75); g.t(x0+wd/2,2.5,eq,6.9)
    cx,cy=4.42,3.2; g.cam(cx,cy,w=.2); g.lamp(cx+.03,cy+.27,r=.03); g.lamp(cx+.03,cy-.27,r=.03)
    g.t(cx+.03,cy+.4,'$+\\varepsilon\\mathbf{e}_k$',6.6); g.t(cx+.03,cy-.41,'$-\\varepsilon\\mathbf{e}_k$',6.6)
    g.ar(2.44,y+w/2,2.77,y+w/2)
    # (c)
    g.panel(.03,.03,3.74,2.14,'(c) Error heads',ec=TR[1],fs=8.6)
    g.flame(1.5,2.02,r=.07)
    def row(y,lab,blocks,out,olab,ctx=False):
        g.t(.14,y+.83,lab,7.1,ha='left')
        g.stack(['stim_z','shading_res','local_relief','depth_gradient'],.14,y+.04,.4,dx=.05,dy=.04)
        x=.78; xs=[]
        for k,(l,col) in enumerate(blocks):
            g.vbox(x,y,.3,.56,l,col=col,fs=6.3); xs.append(x); x+=.43
        for a in xs: g.ar(a-.13 if a>.78 else .68,y+.28,a,y+.28)
        g.ar(x-.13,y+.28,x,y+.28); g.img(out,x,y+.02,.52,ec=TR[1]); g.t(x+.6,y+.28,olab,7.6)
        return xs
    row(1.04,'Local-cue head: $5\\times5$ field, 28,417 parameters (selected)',[('Conv 3×3\nGELU',TR),('Conv 3×3\nGELU',TR),('Conv 1×1\nGELU',TR),('Out 1×1',LO)],'t3_rf5','$o$')
    xs=row(.08,'Context-cue head: $17\\times17$ field + image mean, 40,737 parameters',[('3×3, $\\delta$=1\nGN, GELU',TR),('3×3, $\\delta$=2\nGN, GELU',TR),('3×3, $\\delta$=4\nGN, GELU',TR),('concat\nfusion $\\phi$',TR),('Out 1×1',LO)],'t3_ctx','$o$')
    g.box(xs[3]-.07,.69,.44,.15,'mean $\\bar{\\mathbf{h}}$',col=('#f2f2f2',GREY),fs=6.2)
    bx=xs[2]+.37; g.line([bx,bx],[.36,.765],TR[1],lw=.8); g.ar(bx,.765,xs[3]-.07,.765,TR[1]); g.ar(xs[3]+.15,.69,xs[3]+.15,.64,GREY)
    # (d)
    X=3.84; g.panel(X,.03,7.17-X,2.14,'(d) Training objective and selection',ec=LO[1],fs=8.6)
    g.img('t3_ctx',X+.18,.95,.72,ec=TR[1]); g.img('t3_true',X+1.5,.95,.72,ec=LO[1]); g.t(X+.54,1.75,'score $o$',7.4); g.t(X+1.86,1.75,'error $e$',7.4)
    rng=np.random.default_rng(3); P=rng.uniform(.1,.62,(5,2))
    for (u,v) in P:
        for X0 in (X+.18,X+1.5): g.a.plot([X0+u],[.95+v],'o',ms=2.8,mfc='white',mec=INK,mew=.6,zorder=9)
    for (u,v) in P[:2]: g.line([X+.18+u,X+1.5+u],[.95+v]*2,GREY,ls=(0,(2,1.5)),lw=.6)
    g.t(X+1.2,.83,'4096 random pixel pairs $(i,j)$',6.8,GREY)
    g.box(X+.15,.25,2.1,.46,'value: SmoothL1$(o,\\log(e+0.01))$\norder: $\\lambda\\log(1+e^{-(o_i-o_j)\\,\\mathrm{sgn}(e_i-e_j)})$',col=LO,fs=6.6)
    g.t(X+1.2,.13,'loss = value + order,  $\\lambda=0.5$  (Eq. 14)',6.6,GREY)
    bx=X+2.4; 
    for k,(t1,t2) in enumerate((('AdamW','20 epochs'),('seeds','0, 1, 2'),('checkpoint','min AUSE, T2'),('field chosen','on T3 + Unity'))):
        yy=1.62-k*.42; g.box(bx,yy,.86,.34,'',col=('#f2f2f2',GREY)); g.t(bx+.43,yy+.23,t1,6.6,fontweight='bold'); g.t(bx+.43,yy+.1,t2,6.3,GREY)
    g.save('fig2')

def fig3():
    W,H=7.2,2.3; g=D(W,H); w=.56; pad=.14
    g.panel(.03,.03,.78,2.24,'Input',fs=8.4); g.img('input',.16,1.32,w); g.t(.42,1.26,'frame $x$',7,va='top'); g.img('depth',.16,.3,w); g.t(.42,.24,'inverse depth $d$',7,va='top')
    def grid(x0,col,title,names,labs,nc,eq):
        wd=nc*(w+pad)+pad
        g.box(x0,.03,wd,2.24,col=col,r=.08); g.t(x0+wd/2,2.13,title,8.2,col[1],fontweight='bold',va='top'); g.t(x0+wd/2,1.9,eq,6.8)
        for k,(n,l) in enumerate(zip(names,labs)):
            r,c=divmod(k,nc); xx=x0+pad+c*(w+pad); yy=1.18-r*.94
            g.img(n,xx,yy,w); g.t(xx+w/2,yy-.05,l,6.6,va='top')
        return x0+wd
    x=grid(.88,GE,'Geometric',CUES_G,['depth gradient','local relief','incidence $\\cos\\gamma$','normal variation'],2,'shape of the surface')
    x0=x+.07; wd=3*(.44+.06)+.14; g.box(x0,.03,wd,2.24,col=ST,r=.08); g.t(x0+wd/2,2.13,'Virtual-light stimulus',8.2,ST[1],fontweight='bold',va='top')
    cx,cy=x0+.42,1.42; g.cam(cx,cy,w=.24); g.lamp(cx+.42,cy+.2,r=.032); g.lamp(cx+.42,cy-.2,r=.032)
    g.line([cx+.13,cx+.36],[cy,cy+.18],ST[1],ls=(0,(2,1.5)),lw=.6); g.line([cx+.13,cx+.36],[cy,cy-.18],ST[1],ls=(0,(2,1.5)),lw=.6)
    g.t(cx+.5,cy+.2,'$+\\varepsilon\\,\\mathbf{e}_k$',6.8,ha='left'); g.t(cx+.5,cy-.2,'$-\\varepsilon\\,\\mathbf{e}_k$',6.8,ha='left')
    g.t(x0+wd/2,1.9,'$s_k=\\frac{1}{2}(r_k^{+}-r_k^{-})$',7.2)
    for k,(n,l) in enumerate(zip(CUES_S,['$|s_x|$','$|s_y|$','$s_z$'])):
        xx=x0+.12+k*.5; g.img(n,xx,.42,.44); g.t(xx+.22,.37,l,6.8,va='top')
    x=x0+wd
    x=grid(x+.07,PH,'Photometric',CUES_P,['residual $\\rho$','residual detail','local contrast','saturated','dark'],3,'$\\rho=\\log\\frac{a}{\\mathrm{med}\\,a}-\\log\\frac{S_0}{\\mathrm{med}\\,S_0}$')
    x0=x+.07; g.panel(x0,.03,W-x0-.03,2.24,'Target',ec=LO[1],fs=8.4); ww=min(w,W-x0-.2)
    g.img('t3_true',x0+(W-x0-.03-ww)/2,1.32,ww,ec=LO[1]); g.t(x0+(W-x0-.03)/2,1.26,'true error $e$\n(not an input)',6.6,LO[1],va='top')
    print('fig3 right edge',x)
    g.save('fig3')

if __name__=='__main__':
    import sys
    for n in sys.argv[1:]: globals()[n]()
