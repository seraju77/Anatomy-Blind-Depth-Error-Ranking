from figs_arch2 import *
CB=('#fdebd3','#c8701e')
def cube(g,x,y,w,h,d=.09,ec=CB[1],fc='white',lab=None,fs=6.2,below=True):
    g.a.add_patch(Rectangle((x,y),w,h,fc=fc,ec=ec,lw=.9,zorder=5))
    g.a.add_patch(Polygon([(x,y+h),(x+d,y+h+d*.7),(x+w+d,y+h+d*.7),(x+w,y+h)],closed=True,fc=fc,ec=ec,lw=.9,zorder=5))
    g.a.add_patch(Polygon([(x+w,y),(x+w+d,y+d*.7),(x+w+d,y+h+d*.7),(x+w,y+h)],closed=True,fc=fc,ec=ec,lw=.9,zorder=5))
    if lab: g.t(x+w/2+d/2,(y-.07) if below else (y+h+d+.07),lab,fs)
def blk(g,x,y,w,h,t,col,fs=6.6,rot=90):
    g.box(x,y,w,h,col=col,r=.03,lw=.9); g.a.text(x+w/2,y+h/2,t,fontsize=fs*FS[0],rotation=rot,ha='center',va='center',zorder=8,color=INK)
def hl(g,x0,x1,y,c=INK,ms=6): g.ar(x0,y,x1,y,c,ms=ms,lw=.9)

def fig3():
    FS[0]=1.24; W,H=7.2,2.5; g=D(W,H); TOP=H-.03
    # ===== (a)
    g.panel(.03,.03,4.4,H-.06,'(a) Virtual-light stimulus operator ($\\times3$, $k\\in\\{x,y,z\\}$)',ec=ST[1],fs=8.2)
    cube(g,.12,1.42,.22,.3,lab='$\\mathbf{X}$: $3{\\times}H{\\times}W$',fs=5.4); cube(g,.12,.7,.22,.3,lab='$\\mathbf{n}$: $3{\\times}H{\\times}W$',fs=5.4)
    BX=.52; g.line([.43,BX],[1.57,1.57]); g.line([.43,BX],[.85,.85]); g.line([BX,BX],[.7,1.9])
    rows=[(1.9,'$\\mathbf{l}=\\mathbf{0}$'),(1.3,'$\\mathbf{l}=+\\varepsilon\\mathbf{e}_k$'),(.7,'$\\mathbf{l}=-\\varepsilon\\mathbf{e}_k$')]
    for yy,lab in rows:
        g.lamp(.6,yy+.17,r=.026); g.t(.65,yy+.17,lab,5.4,ha='left')
        hl(g,BX,.98,yy); blk(g,.98,yy-.19,.24,.38,'shade $S$',ST,fs=5.4)
    # S0 bus at x=1.3
    SB=1.3; g.line([1.22,SB],[1.9,1.9]); g.t(1.36,1.97,'$S_0$',6.0,ha='left')
    g.line([SB,SB],[1.9,.92])
    for yy in (1.3,.7):
        g.line([SB,1.42],[yy+.22,yy+.22]); g.ar(1.42,yy+.22,1.42,yy+.055,ms=5,lw=.9)
        hl(g,1.22,1.365,yy); op(g,1.42,yy,'÷',r=.055)
        hl(g,1.475,1.58,yy); blk(g,1.58,yy-.18,.28,.36,'÷\nmed',('white',INK),fs=5.6,rot=0)
        hl(g,1.86,1.96,yy); blk(g,1.96,yy-.18,.34,.36,'clip\n$[\\frac{1}{3},3]$',('white',INK),fs=5.4,rot=0)
        hl(g,2.3,2.4,yy); blk(g,2.4,yy-.18,.26,.36,'log',('white',INK),fs=5.8,rot=0)
    g.t(2.76,1.42,'$r_k^{+}$',6.2); g.t(2.76,.58,'$r_k^{-}$',6.2)
    MY=1.0; OX=2.92
    g.line([2.66,OX],[1.3,1.3]); g.ar(OX,1.3,OX,MY+.06,ms=5,lw=.9); g.line([2.66,OX],[.7,.7]); g.ar(OX,.7,OX,MY-.06,ms=5,lw=.9)
    op(g,OX,MY,'−',r=.06); g.t(OX+.1,MY+.15,'+',5.6,GREY); g.t(OX+.1,MY-.15,'−',5.6,GREY)
    hl(g,OX+.06,3.1,MY); blk(g,3.1,MY-.18,.26,.36,'$\\times\\frac{1}{2}$',ST,fs=5.8,rot=0)
    hl(g,3.36,3.46,MY); blk(g,3.46,MY-.18,.3,.36,'$|\\cdot|$\n$x,y$',ST,fs=5.4,rot=0)
    hl(g,3.76,3.86,MY); g.img('stim_x',3.86,MY-.22,.44,ec=ST[1]); g.t(4.08,MY-.28,'$s_k$',6.6,va='top')
    g.box(1.9,1.6,2.43,.42,'',col=('#fffaf0',ST[1]),r=.04,lw=.7,ls=(0,(2,1.5)))
    g.t(3.115,1.9,'first order:  $s_k\\approx\\varepsilon\\,(g_k-\\mathrm{med}\\,g_k)$',5.9)
    g.t(3.115,1.72,'$\\mathbf{g}=\\nabla_{\\mathbf{l}}\\log S=(\\mathbf{n}/\\cos\\gamma+3\\hat{\\mathbf{v}})\\,/\\,\\Vert\\mathbf{X}\\Vert$',5.8)
    g.t(2.25,.21,'$S(\\mathbf{l})=\\max\\!\\left(\\frac{\\mathbf{n}\\cdot(\\mathbf{l}-\\mathbf{X})}{\\Vert\\mathbf{l}-\\mathbf{X}\\Vert},0.05\\right)\\Vert\\mathbf{l}-\\mathbf{X}\\Vert^{-2}$,    $\\varepsilon=\\alpha\\,\\mathrm{med}\\,z$,  $\\alpha=0.1$',5.8,GREY)
    # ===== (b)
    X0=4.5; g.panel(X0,.03,2.67,H-.06,'(b) Photometric agreement',ec=PH[1],fs=8.2)
    cube(g,X0+.08,1.12,.22,.3,lab='$x$: $3{\\times}H{\\times}W$',fs=5.4)
    hl(g,X0+.39,X0+.47,1.27); blk(g,X0+.47,1.09,.22,.36,'luma $L$',PH,fs=5.8)
    B2=X0+.77; g.line([X0+.69,B2],[1.27,1.27]); g.line([B2,B2],[.2,1.8])
    ys=[1.8,1.32,.92,.55,.2]
    # rho row
    y=ys[0]; hl(g,B2,X0+.86,y); blk(g,X0+.86,y-.15,.25,.3,'$L^{2.2}$',('white',INK),fs=5.8,rot=0)
    hl(g,X0+1.11,X0+1.2,y); blk(g,X0+1.2,y-.17,.3,.34,'log\n$-$med',('white',INK),fs=5.3,rot=0)
    OXb=X0+1.62; hl(g,X0+1.5,OXb-.055,y); op(g,OXb,y,'−',r=.055)
    hl(g,OXb+.055,X0+1.75,y); blk(g,X0+1.75,y-.17,.28,.34,'clip\n$\\pm5$',('white',INK),fs=5.3,rot=0)
    hl(g,X0+2.03,X0+2.12,y); g.img('shading_res',X0+2.12,y-.16,.32,ec=PH[1]); g.t(X0+2.53,y,'$\\rho$',6.6)
    g.t(OXb+.06,y+.25,'$\\log S_0-\\mathrm{med}$',5.3,ST[1],ha='left')
    # detail row
    y=ys[1]; RX=X0+2.28; g.line([RX,RX],[ys[0]-.16,y+.2],PH[1],lw=.8)
    g.line([RX,X0+1.03],[y+.2,y+.2],PH[1],lw=.8); g.ar(X0+1.03,y+.2,X0+1.03,y+.14,PH[1],ms=4,lw=.8)
    blk(g,X0+.88,y-.14,.3,.28,'$B_{31}$',('white',INK),fs=5.8,rot=0)
    OXd=X0+1.62; g.ar(OXd,y+.2,OXd,y+.055,PH[1],ms=4,lw=.8); hl(g,X0+1.18,OXd-.055,y); op(g,OXd,y,'−',r=.055)
    g.t(OXd+.09,y+.13,'+',5.2,GREY); g.t(OXd-.11,y+.08,'−',5.2,GREY)
    hl(g,OXd+.055,X0+2.12,y); g.img('resid_detail',X0+2.12,y-.16,.32,ec=PH[1]); g.t(X0+2.53,y,'detail',5.6,rotation=90)
    # contrast
    y=ys[2]; hl(g,B2,X0+.86,y); blk(g,X0+.86,y-.13,.9,.26,'$\\mathrm{std}_9L\\,/\\,(B_9L+0.05)$',('white',INK),fs=5.3,rot=0)
    hl(g,X0+1.76,X0+2.12,y); g.img('local_contrast',X0+2.12,y-.16,.32,ec=PH[1]); g.t(X0+2.53,y,'contrast',5.4,rotation=90)
    for y,t,im,lab in ((ys[3],'$L>0.95$','saturated','satur.'),(ys[4],'$L<0.08$','dark','dark')):
        hl(g,B2,X0+.86,y); blk(g,X0+.86,y-.11,.5,.22,t,('white',INK),fs=5.4,rot=0)
        hl(g,X0+1.36,X0+2.15,y); g.img(im,X0+2.15,y-.13,.26,ec=PH[1]); g.t(X0+2.53,y,lab,5.2,rotation=90)
    # S0 link (a) -> (b)
    DY=2.08; g.line([SB,SB],[1.9,DY],ST[1],lw=.8,ls=(0,(2,1.5))); g.line([SB,OXb],[DY,DY],ST[1],lw=.8,ls=(0,(2,1.5)))
    g.ar(OXb,DY,OXb,ys[0]+.058,ST[1],ms=5,lw=.8)
    g.save('fig3')
if __name__=='__main__':
    fig3()
