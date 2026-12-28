"""Independent direct IPCW rankers: raw, unsupervised frequency, flat and hierarchical codes."""
import numpy as np
from sklearn.model_selection import StratifiedKFold
from v51 import model as ranker
from v52 import features
from v55 import encoding
from scipy.sparse import csr_matrix, hstack

NAMES=('raw_rank','frequency_rank','marginal_rank','pairwise_code_rank','joint_pairwise_rank')
PRIMARY=NAMES[-1]
PENALTIES=(.3,.03,.003)
INNER_FOLDS=3
BUDGET={'raw':.7,'frequency':.1,'supervised':.2}
SUPERVISED_SCALE=2.


def normalized_block(s,q,budget):
    """Median-fill, source-only standardization, fixed block scale."""
    s=np.asarray(s,float);q=np.asarray(q,float)
    med=np.nanmedian(s,axis=0)
    good=np.isfinite(med)
    s=s[:,good];q=q[:,good];med=med[good]
    s=np.where(np.isfinite(s),s,med);q=np.where(np.isfinite(q),q,med)
    mu=s.mean(0);sd=s.std(0);keep=sd>=1e-6
    if not keep.any():return np.empty((len(s),0)),np.empty((len(q),0))
    a=np.clip((s[:,keep]-mu[keep])/sd[keep],-5,5)
    b=np.clip((q[:,keep]-mu[keep])/sd[keep],-5,5)
    scale=np.sqrt(budget/a.shape[1])
    return a*scale,b*scale


def fixed_supervised(s,q):
    # Fixed schema and scale: do not use outcome-derived crossfit values to
    # fit a scaler or choose columns, since those values include peer labels.
    a=np.asarray(s,float);b=np.asarray(q,float)
    if not a.shape[1] or a.shape[1]!=b.shape[1]:raise ValueError('Invalid supervised schema')
    scale=np.sqrt(BUDGET['supervised']/a.shape[1])
    return (np.clip(SUPERVISED_SCALE*a,-5,5)*scale,
            np.clip(SUPERVISED_SCALE*b,-5,5)*scale)


def code_design(fields,a,b):
    """Source vocabulary only; normalized patient mass; rare-level shrinkage."""
    rows=[];cols=[];vals=[];qr=[];qc=[];qv=[];offset=0
    scale=np.sqrt(BUDGET['supervised']/max(1,len(fields)))
    for records in fields.values():
        profiles=[encoding.normalized(records.get(i)) for i in a]
        counts={}
        for p in profiles:
            for token in p:counts[token]=counts.get(token,0)+1
        vocab={token:offset+k for k,token in enumerate(counts)}
        offset+=len(vocab)
        for ids,rr,cc,vv in [(a,rows,cols,vals),(b,qr,qc,qv)]:
            for k,i in enumerate(ids):
                for token,mass in encoding.normalized(records.get(i)).items():
                    if token in vocab:
                        rr.append(k);cc.append(vocab[token])
                        vv.append(scale*mass*np.sqrt(counts[token]/(counts[token]+20.)))
    return (csr_matrix((vals,(rows,cols)),shape=(len(a),offset)),
            csr_matrix((qv,(qr,qc)),shape=(len(b),offset)))


def design(c,fields,a,b,seed):
    enc=features.Encoder().fit(c,a)
    s,q=enc.transform(c,a)['full'],enc.transform(c,b)['full']
    raw=normalized_block(s,q,BUDGET['raw'])
    cf,z,report=encoding.crossfit(c,fields,a,b,seed)
    freq=normalized_block(cf['frequency'],z['frequency'],BUDGET['frequency'])
    marginal=fixed_supervised(cf['hierarchical'],z['hierarchical'])
    codes=code_design(fields,a,b)
    if not raw[0].shape[1] or not codes[0].shape[1]:raise ValueError('No feature support')
    result={}
    for name,blocks in [(NAMES[0],[raw]),(NAMES[1],[raw,freq]),
                        (NAMES[2],[raw,freq,marginal]),(NAMES[3],[codes]),
                        (NAMES[4],[raw,freq,codes])]:
        x,y=[hstack([csr_matrix(v) for v in items],format='csr') for items in zip(*blocks)]
        if not np.isfinite(x.data).all() or not np.isfinite(y.data).all():raise ValueError('Nonfinite rank features')
        result[name]=(x,y)
    support=dict(raw=raw[0].shape[1],frequency=freq[0].shape[1],
                 flat=int((marginal[0].std(0)>1e-8).sum()),
                 hierarchical=int((marginal[0].std(0)>1e-8).sum()),
                 supervised_schema=marginal[0].shape[1],code_schema=codes[0].shape[1])
    return result,report,support


def tune(c,fields,a,seed):
    t,e=encoding.labels(c,a);records=[];reports=[]
    for k,(aa,bb) in enumerate(StratifiedKFold(INNER_FOLDS,shuffle=True,random_state=seed).split(t,e),1):
        si,qi=a[aa],a[bb]
        if len(si.intersection(qi)) or set(si).union(qi)!=set(a):raise ValueError('Invalid nested split')
        views,details,support=design(c,fields,si,qi,seed+k)
        reports.extend(dict(inner_fold=k,**r,**support) for r in details)
        pairs=ranker.ranking_context(t[aa],e[aa])
        for name,(x,q) in views.items():
            for l2 in PENALTIES:
                beta,info=ranker.fit(x,pairs,l2)
                records.append(dict(model=name,inner_fold=k,l2=l2,fit_n=len(si),target_n=len(qi),
                                    cindex=ranker.cindex(t[bb],e[bb],q@beta),**info))
    selected={}
    for name in NAMES:
        selected[name]=max(PENALTIES,key=lambda l2:np.mean([r['cindex'] for r in records if r['model']==name and r['l2']==l2]))
        for r in records:
            if r['model']==name:r['selected']=bool(r['l2']==selected[name])
    return selected,records,reports


def fit_outer(c,fields,a,b,seed):
    if (not a.is_unique or not b.is_unique or len(a.intersection(b))
            or set(a).union(b)!=set(c.patients.index)):raise ValueError('Invalid outer split')
    selected,search,reports=tune(c,fields,a,seed)
    views,details,support=design(c,fields,a,b,seed+100)
    reports.extend(dict(inner_fold=0,**r,**support) for r in details)
    t,e=encoding.labels(c,a);pairs=ranker.ranking_context(t,e)
    preds={};info=[]
    for name,(x,q) in views.items():
        beta,meta=ranker.fit(x,pairs,selected[name])
        preds[name]=q@beta
        info.append(dict(model=name,l2=selected[name],**meta))
    return preds,search,reports,info
