import pandas as pd, numpy as np
from scipy import stats
T='/tmp/v2.4iPx/tables/'; F='/tmp/fin/z/tables/'
r=lambda n,b=T: pd.read_csv(b+n)
T1=r('T1_all_metrics.csv'); T4=r('T4_all_vs_image_only.csv'); T5=r('T5_friedman_average_ranks.csv').set_index('data'); T6=r('T6_ablation_paired.csv'); T10=r('T10_3D_error_cm.csv').set_index('method'); F1=r('T1_all_metrics.csv',F)
RAW=['Random','Intensity','Depth gradient','Flip TTA (raw)','Appearance TTA (raw)']; HD=['Image-only head','Image-only local head','Flip TTA head','Appearance TTA head','Local cues rf5','Cue head (context)']; AB=['no geometry cues','no stimulus cues','no photometric cues','cues + image','no augmentation']
L={'Random':'Random','Intensity':'Intensity','Depth gradient':'Depth gradient','Flip TTA (raw)':'Flip-TTA spread','Appearance TTA (raw)':'Appearance-TTA spread','Image-only head':'Image-only head','Image-only local head':'Image-only local head','Flip TTA head':'Flip-TTA head','Appearance TTA head':'Appearance-TTA head','Local cues rf5':'Local-cue head (selected)','Cue head (context)':'Context-cue head (comparator)','no geometry cues':'No geometry cues','no stimulus cues':'No stimulus cues','no photometric cues':'No photometric cues','cues + image':'Cues + image','no augmentation':'No augmentation','Oracle':'Oracle (true error)'}
S7=['T3','Unity colon','Unity small int.','Unity stomach','SimCol II','SimCol III','SimCol II+III']; S5=S7[:4]+S7[6:]
m=lambda x,d=3:('$%.*f$'%(d,x))
sg=lambda x,d=3:('$%+.*f$'%(d,x))
A=T1.pivot(index='method',columns='data',values='AUSE')
W=lambda n,t: open(n,'w').write(t)
# master performance + ranks
o=r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}l ccccccc ccccc@{}}\toprule"+"\n"
o+=r"& \multicolumn{7}{c}{AUSE} & \multicolumn{5}{c}{Average rank among 16}\\ \cmidrule(lr){2-8}\cmidrule(l){9-13}"+"\n"
o+=r"Method & T3 & Colon & Small int. & Stomach & Sim II & Sim III & II+III & T3 & Colon & Small int. & Stomach & II+III\\ \midrule"+"\n"
best=A.drop('Random').loc[RAW[1:]+HD].min()
for t,g in((r'Reference scores (no training)',RAW),(r'Trained heads',HD),(r'Variants of the local-cue head',AB)):
    o+=r"\multicolumn{13}{@{}l}{\textit{%s}}\\"%t+"\n"
    for k in g:
        c=[]
        for s in S7: v=A.loc[k,s]; c.append((r'\textbf{%.3f}' if g is HD and abs(round(v,3)-round(best[s],3))<1e-9 else '%.3f')%v)
        o+=L[k]+' & '+' & '.join(c)+' & '+' & '.join('%.1f'%T5.loc[s,k] for s in S5)+r'\\'+'\n'
    if g is not AB: o+=r'\midrule'+'\n'
from scipy.stats import studentized_range
q=studentized_range.ppf(.95,16,np.inf)/2**.5; CD={s:q*(16*17/(6*T5.loc[s,'sequences']))**.5 for s in S5}
o+=r"\midrule Nemenyi critical difference ($\alpha=0.05$)"+' &'*7+' & '+' & '.join('%.1f'%CD[s] for s in S5)+r"\\ Units (sequences or blocks) & "+' & '.join(str(T5.loc[s,'sequences']) for s in S7)+' & '+' & '.join(str(T5.loc[s,'sequences']) for s in S5)+r"\\ \bottomrule\end{tabular*}"
W('t_main.tex',o)
# secondary
o=r"\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}lccccccc@{}}\toprule Method & T3 & Col. & SI & Sto. & II & III & II+III\\ \midrule"+"\n"
SH={'Image-only head':'Image-only','Image-only local head':'Img.-only local','Flip TTA head':'Flip-TTA','Appearance TTA head':'App.-TTA','Local cues rf5':'Local-cue','Cue head (context)':'Context-cue'}
for c,t,hi in(('Spearman',r'Spearman correlation $\uparrow$',1),('AUROC',r'AUROC, worst 20\% $\uparrow$',1),('Risk80',r'Risk@80 $\downarrow$',0)):
    P=T1.pivot(index='method',columns='data',values=c).loc[HD]; b=P.round(3).max() if hi else P.round(3).min()
    o+=r"\multicolumn{8}{@{}l}{\textit{%s}}\\"%t+"\n"
    for k in HD: o+=SH[k]+' & '+' & '.join((r'\textbf{%.3f}' if round(P.loc[k,s],3)==b[s] else '%.3f')%P.loc[k,s] for s in S7)+r'\\'+'\n'
    if c!='Risk80': o+=r'\midrule'+'\n'
W('t_sec.tex',o+r"\bottomrule\end{tabular*}")
def holm(p):
    p=np.asarray(p,float); i=np.argsort(p,kind='stable'); a=np.maximum.accumulate((len(p)-np.arange(len(p)))*p[i]); z=np.empty_like(p); z[i]=np.minimum(a,1); return z
T6['p_holm']=T6.groupby('data').p.transform(lambda x: holm(x.values))
pf=lambda p:'<0.001' if p<.001 else '=%.3f'%p if p<.9995 else '=1'
def cell(x): st=r'^{\ast}' if x.p_holm<.05 else ''; return (r'$%+.3f%s$'%(x['diff'],st), (r'[$%+.3f$, $%+.3f$]'%(x.ci_low,x.ci_high)).replace('+0','0').replace('-0.000','0.000'), r'$p%s$'%pf(x.p_holm))
def block(D,key,names,sets):
    o=''
    for k,tt in names:
        c=[cell(D[(D.data==s)&(D[key]==k)].iloc[0]) for s in sets]
        o+=tt+' & '+' & '.join(a+' ('+p+')' for a,b,p in c)+r'\\'+'\n & '+' & '.join(b for a,b,p in c)+r'\\[1.5pt]'+'\n'
    return o
def paired(sets,hd):
    n={s:int(T5.loc[s,'sequences']) for s in sets}
    o=r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}l"+'c'*len(sets)+r"@{}}\toprule & "+' & '.join(f"{s} ($n{{=}}{n[s]}$)" for s in sets)+r"\\ \midrule"+"\n"
    o+=r"\multicolumn{%d}{@{}l}{\textit{(a) Trained head minus image-only head (negative: better than image-only)}}\\"%(len(sets)+1)+"\n"
    o+=block(T4,'method',[('Local cues rf5',r'Local-cue$^{\dagger}$'),('Cue head (context)',r'Context-cue$^{\dagger}$'),('Flip TTA head','Flip-TTA'),('Appearance TTA head','Appearance-TTA'),('Image-only local head','Image-only local')],sets)
    o+=r"\midrule\multicolumn{%d}{@{}l}{\textit{(b) Variant minus full local-cue head (positive: the change made ranking worse)}}\\"%(len(sets)+1)+"\n"
    o+=block(T6,'component',[('geometry','No geometry'),('stimulus','No stimulus'),('photometric','No photometric'),('augmentation','No augmentation'),('image added','Image added')],sets)
    return o+r"\bottomrule\end{tabular*}"
W('t_pair.tex',paired(S5,1)); W('s_pair.tex',paired(['SimCol II','SimCol III'],0))
# 3D
o=r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lcccc@{}}\toprule Method & 90\% kept & 80\% kept & 70\% kept & 50\% kept\\ \midrule"+"\n"
K=['keep90','keep80','keep70','keep50']; b=T10.drop('Oracle')[[k+'_cm' for k in K]].min()
for k in T10.index:
    if k=='Oracle' or k=='Image-only head': o+=r'\midrule '
    o+=L[k]+' & '+' & '.join((r'\textbf{%.3f}' if T10.loc[k,q+'_cm']==b[q+'_cm'] and k!='Oracle' else '%.3f')%T10.loc[k,q+'_cm']+' ['+T10.loc[k,q+'_ci'].replace('-',', ')+']' for q in K)+r'\\'+'\n'
W('t_3d.tex',o+r"\bottomrule\end{tabular*}")
# selection / correction
dev={'Local cues rf1':(.3108,.3239,.5427,.6242,.5414),'Local cues rf5':(.2901,.2984,.4854,.4924,.4807),'Local cues rf13':(.2696,.2749,.6649,.7019,.6363),'Image-only head':(.3317,.3459,.3528,.3919,.3771),'Image-only local head':(.3736,.3940,.3653,.3450,.3582),'Flip TTA head':(.3157,.3300,.3409,.4103,.3446),'Appearance TTA head':(.3233,.3363,.3613,.3823,.3817),'Cue head (context)':(.2114,.2114,.4564,.5139,.4692)}
B=F1.pivot(index='method',columns='data',values='AUSE')
nm={'Local cues rf1':r'Local-cue, $1\times1$ field','Local cues rf5':r'Local-cue, $5\times5$ (selected)','Local cues rf13':r'Local-cue, $13\times13$'}
o=r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lccccccccccc@{}}\toprule & & & \multicolumn{4}{c}{Development run and first final run} & \multicolumn{4}{c}{Corrected run}\\ \cmidrule(lr){4-7}\cmidrule(l){8-11}"+"\n"+r"Head & T2 & T3 & Colon & Small int. & Stomach & Mean$^{\ddagger}$ & Colon & Small int. & Stomach & Mean$^{\ddagger}$\\ \midrule"+"\n"
o=o.replace('lccccccccccc','lcccccccccc')
mx=0
for k,v in dev.items():
    if k in B.index: mx=max(mx,max(abs(B.loc[k,s]-x) for s,x in zip(S7[:4],v[1:])))
    c=[A.loc[k,s] for s in S7[1:4]] if k in A.index else None
    o+=nm.get(k,L.get(k,k))+' & '+' & '.join('%.3f'%x for x in v)+' & %.3f & '%np.mean(v[1:])+(' & '.join('%.3f'%x for x in c)+' & %.3f'%np.mean([v[1]]+c) if c else r'\multicolumn{4}{c}{not re-evaluated}')+r'\\'+'\n'
    if k=='Local cues rf13': o+=r'\midrule'+'\n'
W('t_sel.tex',o+r"\bottomrule\end{tabular*}"); print('max |dev - first final run|',mx)
E1=pd.concat([A[S7].T,B[S7].T],axis=1,keys=['c','f']); print('max change T3/SimCol first vs corrected',max(abs(A.loc[k,s]-B.loc[k,s]) for k in A.index for s in ['T3','SimCol II','SimCol III','SimCol II+III']))
print('baseline Unity change',max(abs(A.loc[k,s]-B.loc[k,s]) for k in HD[:4] for s in S7[1:4]))
print({s:round(v,2) for s,v in CD.items()}); print(T6[['data','component','diff','p','p_holm']].round(4).to_string())
