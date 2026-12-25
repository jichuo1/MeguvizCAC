"""Compare document coverage policies on long comments and an additional untouched package holdout."""

import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools import paradiseloop_recheck as study

NEW_LAYERS=("v13_hl_external_pro_gold","v13_quarantine_carbon_gold")


def load_full(dbpath):
    c=study.build_cohort(dbpath)
    n_old=sum(c.manifest["partitions"][k]["rows"] for k in ("train","select","test"))
    n=n_old+len(c.sets["finale"])
    assert c.sets["finale"].tolist()==list(range(n_old,n))
    lookup={(g,x):i for i,(g,x) in enumerate(zip(c.groups[:n],c.texts[:n]))}
    texts=[None]*n
    y=c.labels[:n].tolist()
    groups=c.groups[:n].tolist()
    sets={k:v for k,v in c.sets.items() if k in ("train","select","test","finale","strict")}
    observed=set()
    old_groups=set()
    fallback_raw_truncated=0
    used=set(c.groups[np.concatenate((sets["train"],sets["select"]))])
    audit={}
    with study.open_db(dbpath) as db:
        rows=[]
        for layer in study.OLD:
            part=list(study.read_layer(db,layer))
            rows.extend(part[1024:])
            for row in part[:1024]:
                old_groups.add(study.row_group(row))
                observed.add(study.template(study.normalize(row["text"])[:study.MAX_CHARS]))
        rows.sort(key=lambda r:r["text_sha"])
        for layer in study.FINALE:
            rows.extend(study.read_layer(db,layer))
        for row in rows:
            g=study.row_group(row)
            old_groups.add(g)
            full=study.normalize(row["text"])
            visible=full[:study.MAX_CHARS]
            observed.add(study.template(visible))
            i=lookup.get((g,visible))
            if i is not None and texts[i] is None:
                texts[i]=full
                fallback_raw_truncated+=int(len(row["text"])>8192)
        if any(x is None for x in texts):
            raise ValueError("could not reconcile original cohort with full comments")
        assert all(x[:study.MAX_CHARS]==v for x,v in zip(texts,c.texts[:n]))
        lengths=[len(x) for x in texts]
        for k in ("train","select","test"):
            assert sum(lengths[i]>128 for i in sets[k])==c.manifest["partitions"][k]["truncated"]
        strict=[]
        for layer in NEW_LAYERS:
            ix=[]
            count=Counter()
            for row in study.read_layer(db,layer):
                count["input"]+=1
                g=study.row_group(row)
                if g in used:
                    count["fitting_or_selection_group"]+=1
                    continue
                if not row["video_id"] or study.hnum("paradise-transfer-reserve|"+row["video_id"])%2==0:
                    count["reserved_group_or_missing_video"]+=1
                    continue
                full=study.normalize(row["text"])
                key=study.template(full[:study.MAX_CHARS])
                if not key or key in observed:
                    count["visible_template_seen"]+=1
                    continue
                labels=study.binary_scores(row)
                if max(labels)<0:
                    count["unknown_both"]+=1
                    continue
                idx=len(texts)
                ix.append(idx)
                if g not in old_groups:
                    strict.append(idx)
                texts.append(full)
                y.append(labels)
                groups.append(g)
                observed.add(key)
                fallback_raw_truncated+=int(len(row["text"])>8192)
            sets[layer]=np.array(ix,dtype=int)
            audit[layer]=dict(count,kept=len(ix))
    sets["transfer"]=np.concatenate([sets[k] for k in NEW_LAYERS])
    sets["transfer_strict"]=np.array(strict,dtype=int)
    groups=np.asarray(groups)
    assert not set(groups[sets["transfer"]])&used and not set(groups[strict])&old_groups
    overlap={k:len(set(groups[sets["transfer"]]) & set(groups[sets[k]])) for k in ("train","select","test","finale")}
    return texts,np.asarray(y),groups,sets,dict(layers=audit,raw_over_8192=fallback_raw_truncated,
                                               transfer_group_overlap=overlap)


def score_views(texts, rows, model, vector, full_counts):
    n=len(rows)
    views={k:np.zeros((n,2)) for k in ("full","prefix","suffix","ends","peak","top2_mean")}
    for begin in range(0,n,256):
        take=rows[begin:begin+256]
        strings=[texts[i] for i in take]
        full=model.score(full_counts[take])
        for z in views.values(): z[begin:begin+len(take)]=full
        long=np.flatnonzero([len(s)>128 for s in strings])
        if not len(long):
            continue
        t=[strings[k] for k in long]
        idx=begin+long
        def count(v): return vector.transform(v)
        views["prefix"][idx]=model.score(count([s[:128] for s in t]))
        views["suffix"][idx]=model.score(count([s[-128:] for s in t]))
        views["ends"][idx]=model.score(count([s[:64] for s in t])+count([s[-64:] for s in t]))
        chunks,spans,limits=[],[],[0]
        for s in t:
            starts=sorted(set(range(0,len(s)-63,64))|{len(s)-64})
            chunks.extend(s[a:a+64] for a in starts)
            spans.extend((a,a+64) for a in starts)
            limits.append(len(chunks))
        scores=model.score(count(chunks))
        for j in range(2):
            for i,k in enumerate(idx):
                lo,hi=limits[i:i+2]
                order=lo+np.argsort(-scores[lo:hi,j],kind="stable")
                a,b=spans[order[0]]
                other=next(ix for ix in order[1:] if spans[ix][1]<=a or spans[ix][0]>=b)
                views["peak"][k,j]=scores[order[0],j]
                views["top2_mean"][k,j]=(scores[order[0],j]+scores[other,j])/2
    return views


def residual_features(views, lengths, axis):
    full=views["full"][:,axis]
    ops=("prefix","suffix","peak","top2_mean")
    cols=[np.clip(views[k][:,axis]-full,-6,6)/3 for k in ops]
    cols.append(np.clip(np.log1p(np.asarray(lengths)/128),0,4))
    cols.append(np.ones(len(lengths)))
    return np.column_stack(cols)*(np.asarray(lengths)>128)[:,None]


def fit_readout(x,offset,y):
    # The full-document prediction is a fixed offset. All six additional weights shrink toward zero.
    def objective(weights):
        z=offset+x@weights
        loss=np.mean(np.logaddexp(0,z)-y*z)+.015*np.dot(weights,weights)
        grad=x.T@(expit(z)-y)/len(y)+.03*weights
        return loss,grad
    opt=minimize(objective,np.zeros(x.shape[1]),jac=True,method="L-BFGS-B")
    if not opt.success:
        raise RuntimeError(opt.message)
    return opt.x


def fit_predict(texts,y,groups,sets):
    train=sets["train"]
    rest=np.setdiff1d(np.arange(len(texts)),train)
    lengths=np.array(list(map(len,texts)))
    vector=study.hasher()
    head=vector.transform([s[:128] for s in texts])
    counts=vector.transform(texts)
    prefix_fit=study.Lexical(head,y,train)
    full_fit=study.Lexical(counts,y,train)
    full_views=score_views(texts,rest,full_fit,vector,counts)
    head_views=score_views(texts,rest,prefix_fit,vector,counts)
    predictions={}
    for training,views in (("prefix_fit",head_views),("full_fit",full_views)):
        for k in ("prefix","suffix","ends","full"):
            arr=np.zeros((len(texts),2))
            arr[rest]=views[k]
            predictions[training+"_"+k]=arr
    folds=np.array([study.hnum("paradise-oof|"+g)%4 for g in groups[train]])
    oof={k:np.zeros((len(train),2)) for k in full_views}
    for f in range(4):
        fit=train[folds!=f]
        held=train[folds==f]
        assert not set(groups[fit])&set(groups[held])
        fold_views=score_views(texts,held,study.Lexical(counts,y,fit),vector,counts)
        for k in oof:
            oof[k][folds==f]=fold_views[k]
    corrected=predictions["full_fit_full"].copy()
    weights={}
    for j,axis in enumerate(study.AXES):
        keep=(y[train,j]>=0)&(lengths[train]>128)
        x=residual_features(oof,lengths[train],j)
        coef=fit_readout(x[keep],oof["full"][keep,j],y[train,j][keep])
        corrected[rest,j]+=residual_features(full_views,lengths[rest],j)@coef
        weights[axis]={"training_long_known":int(keep.sum()),"training_long_positive":int((y[train,j][keep]==1).sum()),
                       "coefficients":coef.tolist()}
    predictions["full_fit_multiview"]=corrected
    return predictions,weights,vector,prefix_fit


def paired_ci(y,groups,a,b,draws=600):
    if len(np.unique(y))<2:
        return None
    _,gid=np.unique(groups,return_inverse=True)
    n=gid.max()+1
    def order(z):
        ix=np.argsort(-z,kind="stable")
        ends=np.flatnonzero(np.r_[z[ix][1:]!=z[ix][:-1],True])
        return gid[ix],y[ix],ends
    oa,ob=order(a),order(b)
    def ap(o,w):
        g,yy,e=o
        wg=w[g]
        tp=np.cumsum(yy*wg)[e]
        total=np.cumsum(wg)[e]
        return np.dot(np.diff(np.r_[0,tp]),tp/np.maximum(total,1))/tp[-1]
    rng=np.random.default_rng(14108)
    vals=[]
    for _ in range(draws):
        w=np.bincount(rng.integers(n,size=n),minlength=n)
        if np.dot(w[gid],y)>0:
            vals.append(ap(oa,w)-ap(ob,w))
    return {"draws":len(vals),"interval":np.quantile(vals,[.025,.975]).tolist()} if vals else None


def sliced(texts,y,groups,sets,pred):
    results={}
    length=np.array(list(map(len,texts)))
    for pool in ("test","finale","transfer","transfer_strict",*NEW_LAYERS):
        idx=sets[pool]
        results[pool]={}
        for name,mask in (("all",np.ones(len(idx),bool)),("over_128",length[idx]>128),("over_256",length[idx]>256)):
            take=idx[mask]
            sub={"rows":len(take),"groups":len(set(groups[take])),"axes":{}}
            for j,axis in enumerate(study.AXES):
                ids=take[y[take,j]>=0]
                yy=y[ids,j]
                obj={"known":len(ids),"positive":int(yy.sum())}
                if len(np.unique(yy))==2:
                    obj["ap"]={k:float(average_precision_score(yy,z[ids,j])) for k,z in pred.items()}
                    if name in ("all","over_128") and pool in ("test","finale","transfer","transfer_strict"):
                        baseline="prefix_fit_prefix"
                        obj["delta_to_prefix_fit_prefix"]={k:paired_ci(yy,groups[ids],pred[k][ids,j],pred[baseline][ids,j])
                                                         for k in ("prefix_fit_suffix","prefix_fit_ends","full_fit_full","full_fit_multiview")}
                sub["axes"][axis]=obj
            results[pool][name]=sub
    return results


def rotation_control(vector,parent):
    p=ROOT/"v11-omniguard-datafactory/v11_wave2_longform_gold_1200.jsonl.gz"
    with gzip.open(p,"rt",encoding="utf8") as f:
        docs=[json.loads(line) for line in f]
    results={}
    for mode in ("original","half_rotation","hash_rotation"):
        heads,tails,hits=[],[],[0,0]
        sums=np.zeros(2)
        positives=0
        for row in docs:
            raw=row["text"]
            n=len(raw)
            k={"original":0,"half_rotation":n//2,"hash_rotation":study.hnum("paradise-rotate|"+raw)%n}[mode]
            rotated=raw[k:]+raw[:k]
            heads.append(study.normalize(rotated[:128]))
            tails.append(study.normalize(rotated[-128:]))
            if row["promo_spans"]:
                positives+=1
                gold=np.zeros(n,dtype=bool)
                for a,b in row["promo_spans"]: gold[a:b]=True
                gold=np.roll(gold,-k)
                for j,win in enumerate((gold[:128],gold[-128:])):
                    hits[j]+=int(win.any())
                    sums[j]+=win.sum()/gold.sum()
        y=np.array([study.pilot.binary_label(r["promo_score"],*study.pilot.CUTOFFS[1]) for r in docs])
        known=y>=0
        result={}
        for j,(name,t) in enumerate((("head128",heads),("tail128",tails))):
            z=parent.score(vector.transform(t))[:,1]
            result[name]={"span_hit_documents":hits[j],"span_docs":positives,"mean_char_coverage":sums[j]/positives,
                          "descriptive_promo_ap":float(average_precision_score(y[known],z[known]))}
        results[mode]=result
    return results


def main():
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--database",type=Path,default=study.DB_PATH)
    arg.add_argument("--out",type=Path,default=ROOT/"docs/evidence/paradiseloop-v1.4.0-coverage.json")
    args=arg.parse_args()
    texts,y,groups,sets,audit=load_full(args.database)
    print("transfer",len(sets["transfer"]),len(sets["transfer_strict"]),flush=True)
    with threadpool_limits(limits=1):
        preds,weights,v,parent=fit_predict(texts,y,groups,sets)
        results=sliced(texts,y,groups,sets,preds)
        rotation=rotation_control(v,parent)
    sig=hashlib.sha256()
    for x,g,label in zip(texts,groups,y):
        sig.update(json.dumps([x,str(g),label.tolist()],ensure_ascii=False).encode()+b"\n")
    report={"protocol":1,"input_digest":sig.hexdigest(),"script_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "training":len(sets["train"]),"audit":audit,"views":results,"weights":weights,"rotation":rotation}
    study.write_json(args.out,report)
    print("wrote",args.out,flush=True)


if __name__=="__main__":
    main()
