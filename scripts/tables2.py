import pandas as pd, numpy as np
T='/tmp/v2.4iPx/tables/'
T4=pd.read_csv(T+'T4_all_vs_image_only.csv'); T6=pd.read_csv(T+'T6_ablation_paired.csv'); T3=pd.read_csv(T+'T3_preregistered.csv')
def holm(p):
    p=np.asarray(p,float); i=np.argsort(p,kind='stable'); a=np.maximum.accumulate((len(p)-np.arange(len(p)))*p[i]); z=np.empty_like(p); z[i]=np.minimum(a,1); return z
T6['p_holm']=T6.groupby('data').p.transform(lambda x: holm(x.values))
pf=lambda p:'$<$0.001' if p<.001 else '%.3f'%p if p<.9995 else '1'
sg=lambda x:('$%+.3f$'%x).replace('+0.000','0.000').replace('-0.000','0.000')
ci=lambda a,b:'[%s, %s]'%(sg(a),sg(b))
S=['T3','Unity colon','Unity small int.','Unity stomach','SimCol II','SimCol III','SimCol II+III']
o=r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lr cccc cccc@{}}\toprule"+"\n"+r"& & \multicolumn{4}{c}{Local-cue head (selected) minus image-only} & \multicolumn{4}{c}{Context-cue head (comparator) minus image-only}\\ \cmidrule(lr){3-6}\cmidrule(l){7-10}"+"\n"+r"Dataset & $n$ & $\Delta$AUSE [95\% CI] & $r_{\mathrm{rb}}$ & Units (\%) & $p_{\mathrm{Holm}}$ & $\Delta$AUSE [95\% CI] & $r_{\mathrm{rb}}$ & Units (\%) & $p_{\mathrm{Holm}}$\\ \midrule"+"\n"
for s in S:
    c=[]
    for m in ('Local cues rf5','Cue head (context)'):
        r=T4[(T4.data==s)&(T4.method==m)].iloc[0]; ph=r.p_holm
        if s=='SimCol II+III': ph=T3[(T3.method==m)&(T3.data==s)].p_holm.item()
        st=r'$^{\ast}$' if ph<.05 else ''
        c.append(f"{sg(r['diff'])}{st} {ci(r.ci_low,r.ci_high)} & {sg(r.rank_biserial).replace('$+','$+') if False else ('$%+.2f$'%r.rank_biserial)} & {round(100*(1-r.frac_positive))} & {pf(ph)}")
    o+=(r'\midrule ' if s=='SimCol II+III' else '')+f"{s}{r'$^{\dagger}$' if s=='SimCol II+III' else ''} & {int(r.n_seq)} & "+' & '.join(c)+r'\\'+'\n'
open('t_pair2.tex','w').write(o+r"\bottomrule\end{tabular*}")
comp=[('geometry','No geometry'),('stimulus','No stimulus'),('photometric','No photometric'),('augmentation','No augmentation'),('image added','Image added')]
def blk(sets):
    rows=[]
    for s in sets:
        rows.append(r'\multicolumn{5}{@{}l}{\textbf{%s}}'%s)
        for i,(c,l) in enumerate(comp):
            r=T6[(T6.data==s)&(T6.component==c)].iloc[0]; st=r'$^{\ast}$' if r.p_holm<.05 else ''
            rows.append(f"{l} & {sg(r['diff'])}{st} {ci(r.ci_low,r.ci_high)} & {'$%+.2f$'%r.rank_biserial} & {round(100*r.frac_positive)} & {pf(r.p_holm)}")
    return rows
A=blk(S[:4]); B=blk(S[4:]); n=max(len(A),len(B)); B+=[' & & & & ']*(n-len(B))
o=r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lcccc@{\hspace{12pt}}lcccc@{}}\toprule"+"\n"+r"Variant & $\Delta$AUSE [95\% CI] & $r_{\mathrm{rb}}$ & Worse (\%) & $p_{\mathrm{Holm}}$ & Variant & $\Delta$AUSE [95\% CI] & $r_{\mathrm{rb}}$ & Worse (\%) & $p_{\mathrm{Holm}}$\\ \midrule"+"\n"
for a_,b_ in zip(A,B): o+=a_+' & '+b_+r'\\'+'\n'
open('t_abl.tex','w').write(o+r"\bottomrule\end{tabular*}")
print(open('t_pair2.tex').read()[:1500]); print(open('t_abl.tex').read()[:800])
