import pandas as pd, numpy as np
T='/tmp/v2.4iPx/tables/'
SETS=['T3','Unity colon','Unity small int.','Unity stomach','SimCol II','SimCol III','SimCol II+III']
def f(x,d=3): s=('%+.*f'%(d,x)); return '$'+s.replace('+0.000','0.000').replace('-0.000','0.000')+'$'
def pf(p): return '$<$0.001' if p<0.001 else ('1' if p>=0.9995 else '%.3f'%p)
def holm(p):
    p=np.asarray(p,float); o=np.argsort(p); m=len(p); a=np.empty(m); run=0
    for k,i in enumerate(o): run=max(run,min(1,(m-k)*p[i])); a[i]=run
    return a
A=pd.read_csv(T+'T6_ablation_paired.csv')
A['p_holm']=A.groupby('data')['p'].transform(holm)
L=['\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}lr ccc ccc ccc@{}}\\toprule',
' & & \\multicolumn{3}{c}{No geometric cues} & \\multicolumn{3}{c}{No stimulus cues} & \\multicolumn{3}{c}{No photometric cues}\\\\ \\cmidrule(lr){3-5}\\cmidrule(lr){6-8}\\cmidrule(l){9-11}',
'Dataset & $n$'+' & $\\Delta$AUSE [95\\% CI] & $r_{\\mathrm{rb}}$ & $p_{\\mathrm{Holm}}$'*3+'\\\\ \\midrule']
for s in SETS:
    r=[s.replace('SimCol II+III','SimCol II+III'), str(int(A[A.data==s].n_seq.iloc[0]))]
    for c in ['geometry','stimulus','photometric']:
        x=A[(A.data==s)&(A.component==c)].iloc[0]
        st='$^{\\ast}$' if x.p_holm<.05 else ''
        r+=[f(x['diff'])+st+' ['+f(x.ci_low)+', '+f(x.ci_high)+']','$%+.2f$'%x.rank_biserial,pf(x.p_holm)]
    L.append((' & '.join(r)+'\\\\').replace('SimCol II+III &','\\midrule SimCol II+III &') if s=='SimCol II+III' else ' & '.join(r)+'\\\\')
L.append('\\bottomrule\\end{tabular*}')
open('t_abl3.tex','w').write('\n'.join(L))
print(A[['data','component','diff','rank_biserial','p_holm']].to_string())
# other heads vs image-only
B=pd.read_csv(T+'T4_all_vs_image_only.csv')
H=[('Image-only local head','Image-only local head'),('Flip TTA head','Flip-TTA head'),('Appearance TTA head','Appearance-TTA head')]
L=['\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}l'+'c'*7+'@{}}\\toprule',
'Head minus image-only & T3 & Colon & Small int. & Stomach & SimCol II & SimCol III & II+III\\\\ \\midrule']
for k,lab in H:
    c=[]
    for s in SETS:
        x=B[(B.data==s)&(B.method==k)].iloc[0]; st='^{\\ast}' if x.p_holm<.05 else ''
        c.append('$%+.3f%s$ ($%+.2f$)'%(x['diff'],st,x.rank_biserial))
    L.append(lab+' & '+' & '.join(c)+'\\\\')
L.append('\\bottomrule\\end{tabular*}')
open('t_other.tex','w').write('\n'.join(L)); print('\n'.join(L))
