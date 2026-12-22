_src=open('figs2.py').read(); exec(_src[:_src.rfind("if __name__=='__main__':")])
plt.rcParams.update({'font.size':7.2,'axes.titlesize':7.6,'axes.labelsize':7.2,'xtick.labelsize':6.6,'ytick.labelsize':6.6,'legend.fontsize':6.9})
def fig4():
    f,ax=plt.subplots(3,5,figsize=(7.2,4.3)); f.subplots_adjust(.062,.125,.995,.962,.11,.36)
    for j,s in enumerate(S5):
        for k in P:
            v=R[("F1","roc",s)][k]; v=np.r_[[[0,0]],v,[[1,1]]]; ax[0,j].plot(v[:,0],v[:,1],ls=ST[k][0],color=ST[k][1],lw=1)
            v=R[("F1","pr",s)][k]; ax[1,j].plot(v[:,0],v[:,1],ls=ST[k][0],color=ST[k][1],lw=1)
        for k in ST: v=R[("F1","sp",s)][k]; ax[2,j].plot(v[:,0]*100,v[:,1],ls=ST[k][0],color=ST[k][1],lw=1)
        ax[0,j].plot([0,1],[0,1],color='.8',lw=.5); ax[1,j].axhline(.2,color='.8',lw=.5)
        ax[0,j].set_title(s,pad=2); ax[0,j].set(xlim=(0,1),ylim=(0,1),xticks=[0,.5,1],yticks=[0,.5,1]); ax[1,j].set(xlim=(0,1),ylim=(.15,1),xticks=[0,.5,1],yticks=[.2,.6,1]); ax[2,j].set(xlim=(0,95),ylim=(0,1.03),xticks=[0,40,80],yticks=[0,.5,1])
        for r,l in enumerate(['false positive rate','recall','pixels removed (%)']): ax[r,j].set_xlabel(l,labelpad=.5)
        if j: [ax[r,j].set_yticklabels([]) for r in range(3)]
    for r,l in enumerate(['true positive rate','precision','remaining error']): ax[r,0].set_ylabel(l,labelpad=1)
    for r,l in enumerate('abc'): f.text(.002,[.968,.66,.355][r],f'({l})',fontsize=8.5,weight='bold')
    h=[plt.Line2D([],[],ls=ST[k][0],color=ST[k][1],lw=1.2) for k in ST]; f.legend(h,[LB[k] for k in ST],loc='lower center',ncol=7,fontsize=6.8,handlelength=2.3,columnspacing=.9,handletextpad=.4,bbox_to_anchor=(.5,-.01)); save(f,'fig4')
def fig5():
    f=plt.figure(figsize=(7.2,4.75)); six=['T3','U. colon','U. small int.','U. stomach','SimCol II','SimCol III']
    for i,m in enumerate(['AUSE','Spearman','AUROC']):
        a=f.add_axes([.06+.33*i,.725,.275,.24])
        for q,k in enumerate(P):
            v=R[("F2",m)][k]; b=R[("F2ci",m)][k]; x=np.arange(6)+(q-2.5)*.12
            a.errorbar(x,v,yerr=[np.maximum(v-b[:,0],0),np.maximum(b[:,1]-v,0)],fmt=MK[k],ms=2.6,mfc='white' if k=='Local-cue' else ST[k][1],color=ST[k][1],lw=.75)
        a.axvline(.5,color='.7',lw=.7,ls=':'); a.set_xticks(range(6),six,rotation=28,ha='right',fontsize=6.5); a.tick_params(axis='x',length=0,pad=1)
        a.set_title({'AUSE':'AUSE (lower is better)','Spearman':'Spearman correlation','AUROC':'AUROC, worst 20%'}[m],pad=2)
    h=[plt.Line2D([],[],ls=ST[k][0],color=ST[k][1],lw=1,marker=MK[k],ms=3,mfc='white' if k=='Local-cue' else ST[k][1]) for k in P]
    f.legend(h,[LB[k] for k in P],loc='center',ncol=6,fontsize=6.7,handlelength=2.1,columnspacing=.8,handletextpad=.35,bbox_to_anchor=(.5,.605))
    for j,s in enumerate(S5):
        a=f.add_axes([.06+.19*j,.37,.17,.19])
        for k in P: v=R[("F3",s)][k]; a.plot(v[:,0],v[:,1],ls=ST[k][0],color=ST[k][1],lw=1)
        a.axhline(1,color='.75',lw=.6); a.set(xlim=(0,100),ylim=(.3,3.0),xticks=[0,50,100]); a.set_title(s,pad=2); a.set_xlabel('score percentile',labelpad=.5)
        if j: a.set_yticklabels([])
        else: a.set_ylabel('error / mean',labelpad=1)
    t=pd.read_csv(T+'T4_all_vs_image_only.csv'); a=f.add_axes([.06,.075,.935,.2]); sets=SET6+['SimCol II+III']
    H=[('Local cues rf5','local-cue head','tab:orange'),('Cue head (context)','context-cue head','tab:red'),('Flip TTA head','flip-TTA head','0.55'),('Appearance TTA head','appearance-TTA head','tab:blue')]
    for q,(k,l,c) in enumerate(H):
        v=[1-t[(t.data==s)&(t.method==k)].frac_positive.item() for s in sets]; a.bar(np.arange(7)+(q-1.5)*.2,np.array(v)*100,.19,color=c,label=l,edgecolor='none')
    n=[15,20,20,20,15,3,18]; a.set_xticks(range(7),[f'{s} ($n$={k})' for s,k in zip(sets,n)],fontsize=6.6); a.axhline(50,color='.5',lw=.6,ls='--'); a.set_ylim(0,125); a.set_yticks([0,50,100]); a.set_ylabel('units favouring (%)',labelpad=1); a.tick_params(axis='x',length=0,pad=1.5)
    a.legend(ncol=4,loc='upper center',fontsize=6.7,frameon=False,borderaxespad=.1,handlelength=1.2)
    for l,y in zip('abc',(.975,.585,.29)): f.text(.002,y,f'({l})',fontsize=8.5,weight='bold')
    save(f,'fig5')
def fig6():
    C7=pd.read_csv(T+'T7_cue_error_correlation.csv').set_index('data'); S8=pd.read_csv(T+'T8_cue_shift.csv'); cues=list(C7.columns)
    smd=S8.pivot(index='cue',columns='data',values='standardised_mean_difference').loc[cues,SET6[1:]]; ks=S8.pivot(index='cue',columns='data',values='KS_distance').loc[cues,SET6[1:]]
    W,H=7.2,5.55; f=plt.figure(figsize=(W,H)); ax_=lambda x,y,w,h: f.add_axes([x/W,y/H,w/W,h/H])
    lab=['T3','colon','small\nint.','sto-\nmach','Sim.\nII','Sim.\nIII']; X=[1.05,3.42,5.5]; WW=[1.6,1.33,1.33]; y0,hh=2.62,2.6
    for i,(M,cm,lim,ttl,cols) in enumerate(((C7.T.values,'RdBu_r',.25,'Rank correlation with true error',lab),(smd.values,'PuOr_r',.5,'Standardised mean difference',lab[1:]),(ks.values,'Greys',.35,'Kolmogorov–Smirnov distance',lab[1:]))):
        a=ax_(X[i],y0,WW[i],hh); im=a.imshow(M,cmap=cm,vmin=-lim if i<2 else 0,vmax=lim,aspect='auto')
        for r in range(12):
            for c in range(M.shape[1]): v=M[r,c]; a.text(c,r,('%.2f'%v).replace('-','−') if abs(v)>=.005 else '0',ha='center',va='center',fontsize=5.9,color='white' if abs(v)>.68*lim else 'black')
        a.set_xticks(range(M.shape[1]),cols,fontsize=6.2); a.tick_params(length=0,pad=1); a.set_yticks(range(12),cues if i==0 else [],fontsize=6.6)
        for yy in (3.5,6.5): a.axhline(yy,color='k',lw=.7)
        a.set_title(ttl,fontsize=7.1,pad=2); cb=ax_(X[i]+.08,y0-.42,WW[i]-.16,.06); b=f.colorbar(im,cax=cb,orientation='horizontal'); b.ax.tick_params(labelsize=5.9,length=1.5,pad=1)
        f.text((X[i]-(1.0 if i==0 else .2))/W,(y0+hh+.12)/H,'(%s)'%'abc'[i],fontsize=8.5,weight='bold')
    pw,ph,gx=1.03,.66,.115; x0=.4
    for j,c in enumerate(cues):
        r,q=divmod(j,6); a=ax_(x0+q*(pw+gx),1.24-r*.93,pw,ph); D_=R2[("F5",c)]
        for s in SET6: v=D_[s]; a.plot(v[:,0],v[:,1],color=SC[s],lw=.9,drawstyle='default')
        a.set_title(c,pad=1.5,fontsize=6.8); a.tick_params(labelsize=5.8,pad=1,length=2)
        if c in ('saturated','dark'):
            a.set_xlim(-.05,1.05); a.set_xticks([0,1]); a.set_ylim(.88,1.005); a.set_yticks([.9,1]); a.tick_params(axis='y',labelleft=True)
        else:
            lo,hi=np.percentile(np.concatenate([D_[s][:,0] for s in SET6]),[1,99]); a.set_xlim(lo,hi); a.locator_params(axis='x',nbins=3)
            a.set_ylim(0,1); a.set_yticks([0,.5,1])
            if q: a.set_yticklabels([])
        if q==0: a.set_ylabel('cum. fraction',labelpad=1,fontsize=6.4)
    f.text(.002,2.12/H,'(d)',fontsize=8.5,weight='bold')
    h=[plt.Line2D([],[],color=SC[s],lw=1.4) for s in SET6]; f.legend(h,SET6,loc='lower center',ncol=6,fontsize=6.7,bbox_to_anchor=(.5,-.005),columnspacing=1.1,frameon=False); save(f,'fig6')
def fig8():
    med=pickle.load(open('r_med.pkl','rb')); wor=pickle.load(open('r_worst.pkl','rb')); cols=[0,1,3,4,5]; tt=['Input','True error','Image-only','Local-cue','Context-cue']
    tile=.585; gx=.022; gy=.028; W=7.2; H=6*tile+5*gy+.56; f=plt.figure(figsize=(W,H)); x0=.42
    for b,(G,name) in enumerate(((med,'(a) Median frame'),(wor,'(b) Unfavourable frame (90th percentile)'))):
        bx=x0+b*(5*(tile+gx)+.13)
        f.text((bx+2.5*(tile+gx))/W,(H-.03)/H,name,ha='center',va='top',fontsize=7.8,weight='bold')
        for r in range(6):
            for c,k in enumerate(cols):
                img,m=G[r*6+k]; a=f.add_axes([(bx+c*(tile+gx))/W,(H-.33-(r+1)*tile-r*gy)/H,tile/W,tile/H])
                if k==0: a.imshow(img)
                else: v,d=inv(img,MAG); a.imshow(pctmap(v,m),cmap='magma',vmin=0,vmax=100)
                a.set_xticks([]); a.set_yticks([])
                if r==0: a.set_title(tt[c],fontsize=7,pad=1.5)
                if c==0 and b==0: a.set_ylabel(SET6[r].replace('Unity ','Unity\n'),fontsize=7.2,labelpad=1.5)
    cb=f.add_axes([.32,.1/H,.28,.06/H]); b=f.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0,100),cmap='magma'),cax=cb,orientation='horizontal'); b.ax.tick_params(labelsize=6.3,length=1.5,pad=1)
    f.text(.62,.13/H,'percentile within the frame (100 = largest); white: no valid reference depth',fontsize=6.6,va='center'); save(f,'fig8')
def cells(fn,rows_pt,ncol,width_pt):
    im=np.asarray(Image.open(fn).convert('RGB')); s=im.shape[1]/width_pt; out=[]
    for a,b in zip(rows_pt[:-1],rows_pt[1:]):
        row=[]
        for c in range(ncol):
            z=im[int(a*s):int(b*s),int(c*width_pt/ncol*s):int((c+1)*width_pt/ncol*s)]; nz=np.where((z<240).any(2)); row.append(z[nz[0].min():nz[0].max()+1,nz[1].min():nz[1].max()+1])
        out.append(row)
    return out
def fig9():
    f=plt.figure(figsize=(7.2,6.0)); H=6.0
    A=cells('c_F7.png',[0,200,386,556],4,750); B=cells('c_F8.png',[0,190,361],5,863)
    tw=1.27; x0=.3; gx=.04; ytop=H-.25
    hdr=['True error (cm)','Image-only score','Local-cue score','Context-cue score']; rl=['SimCol II, median','SimCol III, median','SimCol II, 90th pct.']
    for j,h_ in enumerate(hdr): f.text((x0+j*(tw+gx)+tw/2)/7.2,(ytop+.06)/H,h_,ha='center',fontsize=7.2,weight='bold')
    y=ytop
    for r,row in enumerate(A):
        th=max(c.shape[0]/c.shape[1] for c in row)*tw; th=min(th,1.12); y-=th
        for j,c in enumerate(row):
            w=min(tw,th*c.shape[1]/c.shape[0]); a=f.add_axes([(x0+j*(tw+gx)+(tw-w)/2)/7.2,y/H,w/7.2,th/H]); a.imshow(c,aspect='auto'); a.axis('off')
        f.text(.17/7.2,(y+th/2)/H,rl[r],fontsize=6.8,rotation=90,va='center',ha='center'); y-=.04
    yb=y; f.text(.002,(ytop+.06)/H,'(a)',fontsize=8.5,weight='bold')
    # (a) curves on the right
    for i,k in enumerate(['II','III']):
        a=f.add_axes([5.86/7.2,(ytop-.92-i*1.18)/H,1.3/7.2,.82/H])
        for m in ST: v=R[("F10",k)][m]; a.plot(v[:,0],v[:,1],ls=ST[m][0],color=ST[m][1],lw=1,marker='o',ms=1.5)
        a.set_title('SimCol '+k,pad=2); a.set(ylim=(.15,.75),xticks=[0,20,50],yticks=[.2,.4,.6]); a.set_ylabel('3D error (cm)',labelpad=.5); a.set_xlabel('points removed (%)' if i else '',labelpad=.5)
    f.text(5.45/7.2,(ytop+.06)/H,'(b)',fontsize=8.5,weight='bold')
    hh=[plt.Line2D([],[],ls=ST[k][0],color=ST[k][1],lw=1.1) for k in ST]; f.legend(hh,[LB[k] for k in ST],loc='upper left',bbox_to_anchor=(5.5/7.2,(ytop-2.38)/H),fontsize=6.3,handlelength=2.2,labelspacing=.2,frameon=False)
    # (c)
    hdr=['All points','Oracle','Image-only head','Local-cue head','Context-cue head']; cm=[['0.444','0.293','0.421','0.389','0.386'],['1.183','0.464','0.511','0.687','0.552']]
    tw2=1.3; gx2=.06; x2=.3; y=yb-.08; f.text(.002,(y)/H,'(c)',fontsize=8.5,weight='bold')
    for r,row in enumerate(B):
        th=min(max(c.shape[0]/c.shape[1] for c in row)*tw2,1.08); y-=th+.12
        for j,c in enumerate(row):
            w=min(tw2,th*c.shape[1]/c.shape[0]); a=f.add_axes([(x2+j*(tw2+gx2)+(tw2-w)/2)/7.2,y/H,w/7.2,th/H]); a.imshow(c,aspect='auto'); a.axis('off')
            f.text((x2+j*(tw2+gx2)+tw2/2)/7.2,(y+th+.03)/H,(hdr[j]+': ' if r==0 else '')+cm[r][j]+' cm',ha='center',fontsize=6.8,weight='bold' if r==0 else 'normal')
        f.text(.17/7.2,(y+th/2)/H,['SimCol II','SimCol III'][r],fontsize=6.8,rotation=90,va='center',ha='center')
    print('bottom margin in',round(y,2)); save(f,'fig9')
if __name__=='__main__':
    import sys
    for n in sys.argv[1:]: globals()[n]()
