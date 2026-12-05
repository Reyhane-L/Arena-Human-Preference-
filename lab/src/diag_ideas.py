"""Diagnostics for the idea phase (2026-12-02). Train+val OOF only; no training, no test split."""
import sys, json, numpy as np, pandas as pd
sys.path.insert(0,'.')
from features import Data, LABELS
from harness import make_folds, tune_class_weights, apply_weights, macro_f1
D=Data('data/slim.parquet'); X,y,g,isval=D.trainval()
m=D.is_train|D.is_val; df=D.df[m].reset_index(drop=True)
P=np.load('results/oof_stage1_tv_ensemble.npz')['P']
out={}
Y=np.eye(4)[y]
def resid(b,name):
    t=pd.DataFrame({'b':b,'n':1,**{f'y_{l}':Y[:,i] for i,l in enumerate(LABELS)},**{f'p_{l}':P[:,i] for i,l in enumerate(LABELS)}}).groupby('b',observed=True).sum()
    r=pd.DataFrame({'n':t.n})
    for l in ['tie','both_bad']:
        r[f'{l}_obs']=(t[f'y_{l}']/t.n).round(3); r[f'{l}_pred']=(t[f'p_{l}']/t.n).round(3)
    print(f'\n## {name}\n',r.to_string()); out[name]=r.reset_index().astype(str).to_dict('records')
# 1 repeated prompts: group size (within train+val)
gs=pd.Series(g).map(pd.Series(g).value_counts())
resid(pd.cut(gs,[0,1,2,4,10,1e9],labels=['1','2','3-4','5-10','>10']),'prompt repeat count')
# 2 identical / near-identical responses
dcols=[c for c in D.ANTI_COLS]
nz=(X[dcols].abs()>1e-9).sum(1)
resid(pd.cut(nz,[-1,0,3,8,15,25,100]),'number of nonzero A-B differences')
# 3 within-group label agreement: for rows whose prompt has >=2 battles, P(tie | another battle of same prompt is tie)
dd=pd.DataFrame({'g':g,'y':y})
cnt=dd.groupby('g').y.agg(list)
rows=[]
for lab in [2,3]:
    k=dd.g.map(cnt.map(lambda L: L.count(lab)))-(dd.y==lab)
    n=dd.g.map(cnt.map(len))-1
    sel=n>=1
    other=(k[sel]/n[sel])
    for lo,hi in [(0,0),(1e-9,0.5),(0.5000001,1)]:
        s2=sel&(k/n.clip(lower=1)).between(lo,hi)
        rows.append({'class':LABELS[lab],'share of OTHER battles same prompt with this label':f'{lo}-{hi}','n':int(s2.sum()),'rate':round(float((dd.y[s2]==lab).mean()),3),'model_pred':round(float(P[s2.values,lab].mean()),3)})
print('\n## same-prompt label agreement\n',pd.DataFrame(rows).to_string()); out['same_prompt']=rows
# 4 residuals by context: language, categories, script
resid(df.prompt_primary_language.where(df.prompt_primary_language.isin(D.TOP_LANGUAGES[:6]),'other'),'prompt language')
resid(pd.cut(df.cat_if_score,[-1,0,1,2,3,10]),'cat_if_score')
resid(np.minimum(df.a_has_refusal,1)+np.minimum(df.b_has_refusal,1),'number of refusing responses')
resid(pd.qcut(np.minimum(df.a_token_count,df.b_token_count),5,duplicates='drop'),'min response tokens quintile')
# 5 confusion tie <-> both_bad and calibration in top deciles
w=np.array([1,0.9955,2.009,2.4553]); pred=apply_weights(P,w)
print('\n## confusion (rows true, cols pred)\n',pd.crosstab(pd.Series(y).map(dict(enumerate(LABELS))),pd.Series(pred).map(dict(enumerate(LABELS)))))
# 6 'no winner' pooled ranking vs individual
from harness import _auc,_ap
nw=(y>=2).astype(int); pnw=P[:,2]+P[:,3]
print('\nno-winner AUC',round(_auc(nw,pnw),4),'AP',round(_ap(nw,pnw),4),'prev',round(nw.mean(),3))
sub=y>=2; print('tie-vs-both_bad given no-winner AUC',round(_auc((y[sub]==2).astype(int),(P[sub,2]/(P[sub,2]+P[sub,3]))),4))
dec=y<=1; print('A-vs-B given decisive AUC',round(_auc((y[dec]==0).astype(int),P[dec,0]/(P[dec,0]+P[dec,1])),4))
json.dump(out,open('results/diag_ideas.json','w'),indent=1,default=str)
