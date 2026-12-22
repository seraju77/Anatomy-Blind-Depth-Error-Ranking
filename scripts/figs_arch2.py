from figs_arch import *
from matplotlib.patches import FancyArrow, Circle
FS=[1.0]
_t0=D.t
def _t(self,x,y,t,fs=8,c=INK,ha='center',va='center',**k): return _t0(self,x,y,t,fs*FS[0],c,ha,va,**k)
D.t=_t

def barrow(g,x0,y,x1,h=.13,c=INK):
    # hollow block arrow
    L=x1-x0; hl=min(.09,L*.45)
    pts=[(x0,y-h*.32),(x1-hl,y-h*.32),(x1-hl,y-h*.6),(x1,y),(x1-hl,y+h*.6),(x1-hl,y+h*.32),(x0,y+h*.32)]
    g.a.add_patch(Polygon(pts,closed=True,fc='white',ec=c,lw=.8,zorder=6))
def op(g,x,y,sym,r=.06,c=INK):
    g.a.add_patch(Circle((x,y),r,fc='white',ec=c,lw=.8,zorder=9)); g.a.text(x,y-.002,sym,fontsize=(5.4 if sym=='C' else 7)*FS[0],color=c,ha='center',va='center',zorder=12)
def chip(g,x,y,w,h,t,col,fs=6.2,**k): g.box(x,y,w,h,t,col=col,fs=fs,r=.03,lw=.7,**k)
def tag(g,x,y,t,c=GREY,fs=5.6): g.t(x,y,t,fs,c,style='italic')
def badge(g,x,y,t,c=INK,fs=6.2,w=None):
    w=w or .09*len(t)*fs/6.2+.08; g.a.add_patch(FancyBboxPatch((x-w/2,y-.075),w,.15,boxstyle='round,pad=0,rounding_size=.07',fc='white',ec=c,lw=.7,zorder=8)); g.t(x,y,t,fs,c)

# ---------------------------------------------------------------- Figure 1
def fig1():
    FS[0]=1.0; W,H=3.5,2.95; g=D(W,H)
    g.panel(.03,1.93,3.44,.99,'Deployment: the error is unobserved',fs=8.2)
    y=2.0; w=.56
    g.img('input',.14,y,w); g.t(.42,y+w+.07,'frame $x$',7.2)
    g.box(.9,y+.1,.72,.36,'Depth Anything\nV2 Small',col=FZ,fs=6.4); g.snow(1.57,y+.5,r=.055)
    g.t(1.26,y+.02,'affine-invariant output',5.6,GREY)
    g.img('depth',1.84,y,w); g.t(2.12,y+w+.07,'inverse depth $d$',7.2)
    g.img('true_error',2.66,y,w,ec=GREY); g.a.add_patch(Rectangle((2.66,y),w,w,fc='white',alpha=.75,zorder=5)); g.t(2.94,y+w/2,'?',18,LO[1],fontweight='bold'); g.t(2.94,y+w+.07,'error $e$',7.2)
    for a,b in ((.7,.9),(1.62,1.84),(2.4,2.66)): g.ar(a,y+w/2,b,y+w/2)
    g.panel(.03,1.2,3.44,.68,'Existing routes to pixel reliability',fs=8.2)
    R=[('retrain for\nuncertainty','model changed',TR),('internal\ngradients','needs internals',FZ),('test-time\naugmentation','2–5 depth passes',('#f2f2f2',GREY))]
    for k,(a,b,col) in enumerate(R):
        x=.13+k*1.12; g.box(x,1.335,1.0,.29,a,col=col,fs=6.3); g.t(x+.5,1.265,b,5.8,LO[1])
    g.panel(.03,.03,3.44,1.12,'This work: rank the error from anatomy-blind cues',ec=TR[1],fs=8.2)
    y=.13
    g.stack(['depth','input'],.12,y+.04,.44,dx=.07,dy=.07); g.t(.4,y-.04,'$d$, $x$',6.8)
    g.ar(.65,y+.3,.76,y+.3)
    for k,(col,lab) in enumerate(((GE,'geometric 4'),(ST,'virtual light 3'),(PH,'photometric 5'))):
        chip(g,.78,y+.5-k*.21,.66,.17,lab,col,fs=5.9)
    g.t(1.11,y-.04,'12 cues $\\mathbf{c}$',6.8)
    g.ar(1.46,y+.3,1.58,y+.3)
    g.box(1.58,y+.14,.5,.32,'head $g_\\theta$',col=TR,fs=7); g.flame(2.05,y+.49,r=.06)
    g.ar(2.08,y+.3,2.2,y+.3)
    g.img('t3_ctx',2.2,y+.03,.55,ec=TR[1]); g.t(2.47,y-.04,'score $o$',6.8)
    g.t(2.95,y+.73,'rank($o$) $\\approx$ rank($e$)',6.3,LO[1])
    for k,t in enumerate(('1 depth pass','model frozen','28–41k params')): badge(g,3.12,y+.45-k*.17,t,fs=5.5,w=.62)
    g.save('fig1')

# ---------------------------------------------------------------- Figure 2
def fig2():
    FS[0]=1.25; W,H=7.2,4.8; g=D(W,H)
    # ======== overview strip
    yo=4.28
    g.img('input',.1,yo,.42); g.t(.31,yo-.06,'$x$',7)
    barrow(g,.56,yo+.21,.78)
    g.box(.8,yo+.05,.86,.32,'Depth Anything\nV2 (frozen)',col=FZ,fs=6.0); g.snow(1.62,yo+.4,r=.05)
    barrow(g,1.7,yo+.21,1.92)
    g.img('depth',1.94,yo,.42); g.t(2.15,yo-.06,'$d$',7)
    barrow(g,2.4,yo+.21,2.62)
    g.a.add_patch(FancyBboxPatch((2.64,yo-.02),2.02,.48,boxstyle='round,pad=0,rounding_size=.06',fc='none',ec=GREY,lw=.8,ls=(0,(3,2)),zorder=1))
    for k,(col,lab) in enumerate(((GE,'Geometric'),(ST,'Virtual\nlight'),(PH,'Photo-\nmetric'))): g.box(2.7+k*.66,yo+.05,.6,.32,lab,col=col,fs=5.9)
    g.t(3.65,yo-.08,'cue construction (a)',6.2,GREY)
    barrow(g,4.7,yo+.21,4.92)
    g.stack(['stim_z','shading_res','local_relief','depth_gradient'],4.94,yo,.36,dx=.04,dy=.03); g.t(5.18,yo-.06,'$\\mathbf{c}$',7)
    barrow(g,5.45,yo+.21,5.67)
    g.box(5.69,yo+.05,.66,.32,'head $g_\\theta$',col=TR,fs=6.3); g.flame(6.31,yo+.4,r=.05)
    barrow(g,6.39,yo+.21,6.61)
    g.img('t3_ctx',6.63,yo,.42,ec=TR[1]); g.t(6.84,yo-.06,'$o$',7)
    g.line([.15,7.05],[4.1,4.1],INK,ls=(0,(5,3)),lw=1.0)
    # ======== (a) cue construction
    g.panel(.03,2.13,7.14,1.9,'(a) Cue construction from one depth pass',fs=8.4)
    # inputs and surface chain
    g.img('depth',.13,3.08,.42); g.t(.34,3.57,'$d$',6.6)
    chip(g,.66,3.32,.8,.3,'$z=B_9[(\\hat h+\\sigma)^{-1}]$',FZ,fs=5.8)
    chip(g,.66,2.94,.8,.3,'pinhole lift $\\mathbf{X}$',FZ,fs=6)
    chip(g,.66,2.56,.8,.3,'normals $\\mathbf{n}$',FZ,fs=6)
    g.ar(.55,3.47,.66,3.47); g.ar(1.06,3.32,1.06,3.24); g.ar(1.06,2.94,1.06,2.86)
    g.img('input',.13,2.2,.38); g.t(.32,2.64,'frame $x$',6.2)
    chip(g,.66,2.2,.8,.28,'luminance $L$',PH,fs=6); g.ar(.51,2.34,.66,2.34)
    # surface -> geometric
    BX=1.56; g.line([1.46,BX],[2.71,2.71]); g.line([BX,BX],[2.71,3.0]); g.ar(BX,3.0,1.66,3.0)
    # --- geometric branch (detailed)
    gx=1.66; gw=1.98; g.box(gx,2.24,gw,1.44,col=GE,r=.05); g.t(gx+gw/2,3.56,'Geometric (4)',7.2,GE[1],fontweight='bold')
    ops=[('$\\nabla,\\,B_5$','gradient','depth_gradient'),('$\\tilde d-B_{31}$','relief','local_relief'),('$\\mathbf{n}\\cdot(-\\hat{\\mathbf{X}})$','incidence','incidence'),('$\\nabla\\mathbf{n},\\,B_5$','normal var.','normal_var')]
    for k,(o_,lab,im) in enumerate(ops):
        xx=gx+.05+k*.48; chip(g,xx,3.12,.44,.24,o_,('white',GE[1]),fs=5.6)
        g.ar(xx+.22,3.12,xx+.22,2.99,GE[1],ms=5,lw=.6); g.img(im,xx+.03,2.53,.44-.06); g.t(xx+.22,2.45,lab,5.5,va='top')
    # --- virtual light (compact, details in Fig. 3a)
    vx=3.72; vw=1.32; g.box(vx,2.98,vw,.7,col=ST,r=.05); g.t(vx+.08,3.56,'Virtual light (3)',7.0,ST[1],fontweight='bold',ha='left')
    g.cam(vx+.2,3.22,w=.18); g.lamp(vx+.47,3.33,r=.022); g.lamp(vx+.47,3.11,r=.022)
    g.stack(['stim_x','stim_y','stim_z'],vx+.95,3.04,.28,dx=.03,dy=.03)
    g.ar(gx+gw,3.3,vx,3.3,GE[1],lw=.8)
    # --- photometric (compact, details in Fig. 3b)
    px=3.72; g.box(px,2.24,vw,.68,col=PH,r=.05); g.t(px+.08,2.8,'Photometric (5)',7.0,PH[1],fontweight='bold',ha='left')
    g.stack(['dark','saturated','local_contrast','resid_detail','shading_res'],px+.62,2.3,.3,dx=.035,dy=.025)
    g.ar(vx+1.1,2.98,vx+1.1,2.92,ST[1],ms=5,lw=.8); g.t(vx+1.1,2.83,'$S_0$',5.8,ST[1])
    g.line([1.46,1.5],[2.34,2.34],PH[1],lw=.8); g.line([1.5,1.5],[2.34,2.165],PH[1],lw=.8); g.line([1.5,4.02],[2.165,2.165],PH[1],lw=.8); g.ar(4.02,2.165,4.02,2.24,PH[1],ms=5,lw=.8)
    # --- assemble
    ax=5.12; g.box(ax,2.24,1.98,1.44,col=('#f7f7f7',GREY),r=.05); g.t(ax+1.0,3.56,'Assemble',7.2,INK,fontweight='bold')
    ox,oy=ax+.18,3.25; op(g,ox,oy,'C',r=.065)
    g.line([gx+gw-.2,gx+gw-.2],[3.68,3.74],GE[1],lw=.8); g.line([gx+gw-.2,ox],[3.74,3.74],GE[1],lw=.8); g.ar(ox,3.74,ox,oy+.065,GE[1],lw=.8)
    g.ar(vx+vw,oy,ox-.065,oy,ST[1],lw=.8)
    g.line([px+vw,ox],[2.58,2.58],PH[1],lw=.8); g.ar(ox,2.58,ox,oy-.065,PH[1],lw=.8)
    chip(g,ax+.36,3.12,.7,.26,'resample\n112$\\times$112',('white',GREY),fs=5.5); g.ar(ox+.065,oy,ax+.36,oy,GREY,lw=.7)
    chip(g,ax+1.18,3.12,.7,.26,'$(\\mathbf{c}-\\boldsymbol{\\mu})/\\boldsymbol{\\varsigma}$',('white',GREY),fs=5.8); g.ar(ax+1.06,oy,ax+1.18,oy,GREY,lw=.7)
    g.stack(['dark','saturated','local_contrast','resid_detail','shading_res','stim_z','stim_y','stim_x','normal_var','incidence','local_relief','depth_gradient'],ax+.4,2.3,.36,dx=.025,dy=.019)
    g.line([ax+1.53,ax+1.53],[3.12,2.62],GREY,lw=.7); g.ar(ax+1.53,2.62,ax+1.06,2.62,GREY,lw=.7)
    g.t(ax+1.55,2.4,'$\\mathbf{c}\\in\\mathbb{R}^{12\\times112\\times112}$',6.0)
    # ======== (b) heads
    g.panel(.03,.03,4.38,2.04,'(b) Error heads',ec=TR[1],fs=8.4); g.flame(1.5,1.93,r=.055)
    def row(y,lab,blocks,out,fs=6,x_lab=3.3,extra=None):
        g.t(x_lab,y+.25,lab,6.4,ha='left')
        g.stack(['stim_z','shading_res','local_relief','depth_gradient'],.12,y+.04,.36,dx=.04,dy=.03)
        g.t(.31,y-.05,'12',5.6,GREY)
        x=.66; xs=[]
        for k,(l,col,sh) in enumerate(blocks):
            if extra and k in extra: x+=extra[k]
            g.vbox(x,y,.27,.5,l,col=col,fs=fs); g.t(x+.135,y-.05,sh,5.3,GREY); xs.append(x); x+=.4
        for i_,a in enumerate(xs):
            if extra and i_ in extra: continue
            g.ar(a-.13 if a>.66 else .57,y+.25,a,y+.25)
        g.ar(x-.13,y+.25,x,y+.25); g.img(out,x,y+.02,.46,ec=TR[1]); g.t(x+.23,y-.05,'$o$',6.4)
        return xs,x
    xs,xe=row(1.1,'$\\mathbf{Local}$-$\\mathbf{cue\\ head}$\nRF $5\\times5$\n28,417 parameters\nselected in development',[('Conv 3×3\nGELU',TR,'48'),('Conv 3×3\nGELU',TR,'48'),('Conv 1×1\nGELU',TR,'48'),('Out 1×1',LO,'1')],'t3_rf5',x_lab=2.85)
    xs,xe=row(.13,'$\\mathbf{Context}$-$\\mathbf{cue\\ head}$\nRF $17\\times17$ + mean\n40,737 parameters\ncomparator',[('3×3, $\\delta$1\nGN, GELU',TR,'32'),('3×3, $\\delta$2\nGN, GELU',TR,'32'),('3×3, $\\delta$4\nGN, GELU',TR,'32'),('fusion $\\phi$',TR,''),('Out 1×1',LO,'1')],'t3_ctx',fs=5.6,x_lab=3.38,extra={3:.16})
    # GAP branch: block-3 features -> GAP -> broadcast -> concat C -> fusion
    yr=.13; mid=yr+.25; cxo=xs[3]-.145
    g.ar(xs[2]+.27,mid,cxo-.045,mid,ms=6); g.ar(cxo+.045,mid,xs[3],mid,ms=6)
    b3=xs[2]+.135; g.line([b3,b3],[yr+.5,yr+.64],TR[1],lw=.7); g.ar(b3,yr+.64,cxo-.2,yr+.64,TR[1],ms=5,lw=.6)
    chip(g,cxo-.2,yr+.57,.4,.14,'GAP $\\bar{\\mathbf{h}}$',('#f2f2f2',GREY),fs=5.3)
    g.ar(cxo,yr+.57,cxo,mid+.047,GREY,ms=5,lw=.6)
    g.t(cxo+.23,yr+.64,'broadcast',5.2,GREY,ha='left')
    op(g,cxo,mid,'C',r=.045)
    for k,(dl,c) in enumerate(((1,.25),(2,.5),(4,1.0))): pass
    # ======== (c) objective
    X=4.48; g.panel(X,.03,7.17-X,2.04,'(c) Training objective and selection',ec=LO[1],fs=8.4)
    g.img('t3_ctx',X+.12,.98,.6,ec=TR[1]); g.img('t3_true',X+1.12,.98,.6,ec=LO[1]); g.t(X+.42,1.64,'score $o$',6.6); g.t(X+1.42,1.64,'error $e$',6.6)
    rng=np.random.default_rng(3); P=rng.uniform(.08,.52,(5,2))
    for (u,v) in P:
        for X0 in (X+.12,X+1.12): g.a.plot([X0+u],[.98+v],'o',ms=2.3,mfc='white',mec=INK,mew=.5,zorder=9)
    for (u,v) in P[:2]: g.line([X+.12+u,X+1.12+u],[.98+v]*2,GREY,ls=(0,(2,1.5)),lw=.5)
    g.t(X+.92,.9,'4096 pairs $(i,j)$',6,GREY)
    chip(g,X+.1,.48,1.66,.3,'value: SmoothL1$(o,\\log(e+0.01))$',LO,fs=6)
    chip(g,X+.1,.13,1.66,.3,'order: $\\lambda\\log(1+e^{-(o_i-o_j)\\mathrm{sgn}(e_i-e_j)})$',LO,fs=5.8)
    op(g,X+.93,.455,'+',r=.045,c=LO[1])
    bx=X+1.86
    for k,(t1,t2) in enumerate((('AdamW','20 ep., cosine'),('batch','16 frames'),('seeds','0, 1, 2'),('checkpoint','min AUSE, T2'))):
        yy=1.4-k*.41; g.box(bx,yy,.76,.34,'',col=('#f2f2f2',GREY)); g.t(bx+.38,yy+.23,t1,6.2,fontweight='bold'); g.t(bx+.38,yy+.1,t2,5.7,GREY)
    g.save('fig2')

if __name__=='__main__':
    import sys
    for n in sys.argv[1:]: globals()[n]()

def fig1w():
    FS[0]=1.0; W,H=7.2,1.36; g=D(W,H); w=.6; y=.15
    g.panel(.03,.03,3.06,1.3,'Deployment: the error is unobserved',fs=8.2)
    g.img('input',.12,y,w); g.t(.42,y+w+.07,'frame $x$',7)
    g.box(.88,y+.12,.66,.36,'Depth Anything\nV2 Small',col=FZ,fs=6.2); g.snow(1.5,y+.52,r=.05)
    g.t(1.21,y+.04,'affine-invariant',5.5,GREY)
    g.img('depth',1.7,y,w); g.t(2.0,y+w+.07,'inverse depth $d$',7)
    g.img('true_error',2.42,y,w,ec=GREY); g.a.add_patch(Rectangle((2.42,y),w,w,fc='white',alpha=.75,zorder=5)); g.t(2.72,y+w/2,'?',17,LO[1],fontweight='bold'); g.t(2.72,y+w+.07,'error $e$',7)
    for a,b in ((.72,.88),(1.54,1.7),(2.3,2.42)): g.ar(a,y+w/2,b,y+w/2)
    g.panel(3.14,.03,1.1,1.3,'Existing routes',fs=8.2)
    R=[('retrain for uncertainty','model changed',TR),('internal gradients','needs internals',FZ),('test-time augmentation','2–5 depth passes',('#f2f2f2',GREY))]
    for k,(a,b,col) in enumerate(R):
        yy=.77-k*.355; g.box(3.2,yy,.98,.3,'',col=col); g.t(3.69,yy+.205,a,5.6); g.t(3.69,yy+.085,b,5.4,LO[1])
    g.panel(4.29,.03,2.88,1.3,'This work: rank the error from anatomy-blind cues',ec=TR[1],fs=8.2)
    y=.14
    g.stack(['depth','input'],4.38,y+.04,.46,dx=.07,dy=.07); g.t(4.67,y-.06,'$d$, $x$',6.6)
    g.ar(4.92,y+.31,5.02,y+.31)
    for k,(col,lab) in enumerate(((GE,'geometric 4'),(ST,'virtual light 3'),(PH,'photometric 5'))): chip(g,5.02,y+.51-k*.21,.66,.17,lab,col,fs=5.8)
    g.t(5.35,y-.06,'12 cues $\\mathbf{c}$',6.6)
    g.ar(5.68,y+.31,5.78,y+.31)
    g.box(5.78,y+.15,.5,.32,'head $g_\\theta$',col=TR,fs=6.8); g.flame(6.25,y+.5,r=.055)
    g.ar(6.28,y+.31,6.4,y+.31)
    g.img('t3_ctx',6.4,y+.02,.58,ec=TR[1]); g.t(6.69,y-.06,'score $o$',6.6)
    g.t(6.69,y+.71,'rank($o$) $\\approx$ rank($e$)',6.0,LO[1])
    for k,t in enumerate(('1 depth pass','model frozen','28–41k params')): badge(g,4.72+k*.66,1.0,t,fs=5.4,w=.6)
    g.save('fig1w')
