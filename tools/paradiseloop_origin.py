"""Isolate the effect of generation provenance as a training target with held-out model families."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys
import unicodedata

import numpy as np
from scipy.sparse import vstack
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools import paradiseloop_recheck as base

TRAIN=("deepseek","glm","ling")
HELD=("kimi","qwen","step")


def family(name):
    key=name.lower()
    return next((f for f in (*TRAIN,*HELD) if f in key),None)


def sample_generators(db,c):
    previous={g.split("|",1)[1] for g in c.groups[c.sets["source"]]}
    used={base.template(s) for s in c.texts}
    candidates=defaultdict(list)
    train_query="""SELECT s.text_sha,s.text,s.generator_model,s.batch_ref,s.topic,h.ai_score
       FROM label_history h JOIN samples s USING(sample_id) WHERE h.label_layer='v08_gemini_80k'
       AND h.ai_score IS NOT NULL AND s.origin_type='confirmed_synth_ai' AND s.split='train' AND s.is_eval_frozen=0"""
    test_query="""SELECT text_sha,text,generator_model,batch_ref,topic,NULL FROM samples
       WHERE generator_model IN ('moonshotai/Kimi-K3.1-Pro','qwen4-max','step-5-preview')
       AND origin_type='confirmed_synth_ai' AND split='train' AND is_eval_frozen=0"""
    for part,sql,allowed in (("train",train_query,TRAIN),("test",test_query,HELD)):
        for sha,raw,g,batch,topic,style in db.execute(sql):
            if not g or not batch or family(g) not in allowed or batch in previous or base.reserve_source_batch(g,batch):
                continue
            train_batch=base.hnum("paradise-origin-fold|"+batch)%10<7
            if (part=="train")!=train_batch:
                continue
            candidates[family(g)].append((base.hnum("paradise-origin-sample|"+sha),sha,raw,batch,topic,style))
    byfam={}
    for f in (*TRAIN,*HELD):
        items=[]
        per_batch=Counter()
        for _,sha,raw,batch,topic,style in sorted(candidates[f]):
            if per_batch[batch]>=25:
                continue
            v=base.normalize(raw)[:128]
            key=base.template(v)
            if not key or key in used:
                continue
            used.add(key)
            per_batch[batch]+=1
            items.append((sha,v,batch,topic,style))
            if len(items)>=(700 if f in TRAIN else 300):
                break
        if not items:
            raise ValueError(f"no eligible generated examples for {f}")
        byfam[f]=items
    a={row[2] for f in TRAIN for row in byfam[f]}
    b={row[2] for f in HELD for row in byfam[f]}
    assert a.isdisjoint(b) and not (a|b)&previous
    return byfam,used


def background(c,positive):
    train=c.sets["train"]
    idx=train[c.labels[train,0]==0]
    bins=lambda s: int(np.searchsorted([16,32,64],len(s),side="left"))
    want=Counter(bins(s) for s in positive)
    got=Counter()
    chosen=[]
    for i in sorted(idx,key=lambda i:base.hnum("paradise-origin-negative|"+c.texts[i])):
        k=bins(c.texts[i])
        if got[k]<want[k]:
            got[k]+=1
            chosen.append(i)
    return chosen,dict(want),dict(got)


def historic(db,c,used):
    # Restriction to former development videos protects the group-disjoint human review queue.
    allowed=set(c.groups[c.sets["test"]])-set(c.groups[np.concatenate((c.sets["train"],c.sets["select"]))])
    rows=[(base.hnum("paradise-origin-history|"+r[0]),*r) for r in db.execute(
        """SELECT text_sha,text,video_id FROM samples WHERE origin_type='real_bili'
           AND posted_ts>0 AND posted_ts<1609459200 AND split='train' AND is_eval_frozen=0""")
        if r[2] and "v:"+r[2] in allowed]
    items=[]
    pervideo=Counter()
    for _,sha,raw,g in sorted(rows):
        if pervideo[g]>=30:
            continue
        text=base.normalize(raw)[:128]
        key=base.template(text)
        if not key or key in used:
            continue
        used.add(key)
        items.append((text,g))
        pervideo[g]+=1
        if len(items)==1200:
            break
    if not items:
        raise ValueError("no historical proxy negatives")
    return items


def fit_soft(x,prob):
    # Duplicated targets implement the exact soft-label binary log loss at identical total sample weight.
    labels=np.r_[np.ones(x.shape[0]),np.zeros(x.shape[0])]
    weights=np.r_[prob,1-prob]
    model=LogisticRegression(C=4,max_iter=500,solver="liblinear",random_state=1400)
    model.fit(vstack((x,x),format="csr"),labels,sample_weight=weights)
    return model


def typography(text):
    def shape(ch):
        if "\u3400"<=ch<="\u9fff" or "\U00020000"<=ch<="\U0003134f":
            return "中"
        if ch.isalpha():
            return "a"
        if ch.isdigit():
            return "0"
        if ch.isspace():
            return " "
        return ch if unicodedata.category(ch).startswith("P") else "符"
    return "".join(shape(ch) for ch in text)


def matched_positive_pool(c,source,negative,vector):
    """Exchange only the positive-text pool, matching lengths and sharing negative texts and IDF."""
    real=[c.texts[i] for i in c.sets["train"] if c.labels[i,0]==1]
    def bins(texts):
        result=defaultdict(list)
        for s in sorted(texts,key=lambda t:base.hnum("paradise-matched-pool|"+t)):
            result[int(np.searchsorted([16,32,64],len(s)))].append(s)
        return result
    pools=[bins(pool) for pool in (real,source,negative)]
    aligned=[[],[],[]]
    sizes={}
    for k in range(4):
        n=min(len(p[k]) for p in pools)
        sizes[k]=n
        for dest,pool in zip(aligned,pools):
            dest.extend(pool[k][:n])
    old,new,neg=aligned
    count=len(neg)
    transform=TfidfTransformer(sublinear_tf=True).fit(vector.transform(old+new+neg))
    labels=np.r_[np.ones(count),np.zeros(count)]
    models={name:fit_soft(transform.transform(vector.transform(positive+neg)),labels)
            for name,positive in (("matched_real_pos",old),("matched_generated_pos",new))}
    shape_counts=vector.transform([typography(t) for t in new+neg])
    shape_idf=TfidfTransformer(sublinear_tf=True)
    shape_model=fit_soft(shape_idf.fit_transform(shape_counts),labels)
    return transform,models,sizes,shape_idf,shape_model


def paired_recall(a,b,groups):
    _, ids=np.unique(groups,return_inverse=True)
    n=int(ids.max()+1)
    sizes=np.bincount(ids,minlength=n)
    gain=np.bincount(ids,weights=a.astype(float)-b.astype(float),minlength=n)
    rng=np.random.default_rng(14112)
    values=[]
    for _ in range(1000):
        w=np.bincount(rng.integers(n,size=n),minlength=n)
        values.append(np.dot(w,gain)/np.dot(w,sizes))
    return {"delta":float(gain.sum()/sizes.sum()),"batch_percentile95":np.quantile(values,[.025,.975]).tolist(),"groups":n}


def run(database):
    c=base.build_cohort(database)
    with base.open_db(database) as db:
        byfam,used=sample_generators(db,c)
        hist=historic(db,c,used)
    pos=[x for f in TRAIN for x in byfam[f]]
    topics={x[3] for x in pos if x[3]}
    selection=c.sets["select"]
    val=selection[c.labels[selection,0]==0]
    negids,wanted,got=background(c,[x[1] for x in pos])
    fit_texts=[x[1] for x in pos]+[c.texts[i] for i in negids]
    t=np.array([x[4]/100 for x in pos])
    negatives=np.zeros(len(negids))
    raw_targets={"varying_style":np.r_[t,negatives],"constant_style":np.r_[np.full(len(pos),float(t.mean())),negatives],
                 "recorded_origin":np.r_[np.ones(len(pos)),negatives]}
    v=base.hasher()
    idf=TfidfTransformer(sublinear_tf=True)
    x=idf.fit_transform(v.transform(fit_texts))
    models={k:fit_soft(x,labels) for k,labels in raw_targets.items()}
    matched_idf,matched_models,matched_sizes,shape_idf,shape_model=matched_positive_pool(
        c,[x[1] for x in pos],[c.texts[i] for i in negids],v)
    old=base.Lexical(v.transform(c.texts),c.labels,c.sets["train"])
    def predict(texts):
        hashed=v.transform(texts)
        feat=idf.transform(hashed)
        matched_feat=matched_idf.transform(hashed)
        return dict(previous_weak=old.score(hashed)[:,0],
                    matched_typography=shape_model.decision_function(shape_idf.transform(v.transform([typography(t) for t in texts]))),
                    **{name:model.decision_function(feat) for name,model in models.items()},
                    **{name:model.decision_function(matched_feat) for name,model in matched_models.items()})
    val_scores=predict([c.texts[i] for i in val])
    cuts={k:float(np.quantile(z,.99,method="higher")) for k,z in val_scores.items()}
    calibration={k:{"threshold":cuts[k],"alerts":int((z>=cuts[k]).sum()),"n":len(val)} for k,z in val_scores.items()}
    sets={f:([x[1] for x in byfam[f]],[x[2] for x in byfam[f]]) for f in HELD}
    sets["held_families"]=([s for f in HELD for s in sets[f][0]],[g for f in HELD for g in sets[f][1]])
    for key,check in (("seen",lambda t:t in topics),("unseen",lambda t:bool(t) and t not in topics),
                      ("missing",lambda t:not t)):
        items=[x for f in HELD for x in byfam[f] if check(x[3])]
        if items:
            sets["held_topic_"+key]=([x[1] for x in items],[x[2] for x in items])
        for f in HELD:
            subset=[x for x in byfam[f] if check(x[3])]
            if subset:
                sets[f+"_topic_"+key]=([x[1] for x in subset],[x[2] for x in subset])
    sets["historic_proxy"]=([x[0] for x in hist],[x[1] for x in hist])
    for k in ("test","finale"):
        idx=c.sets[k]
        idx=idx[c.labels[idx,0]==0]
        sets[k+"_teacher_negative"]=([c.texts[i] for i in idx],c.groups[idx])
    result={}
    for name,(texts,groups) in sets.items():
        scores=predict(texts)
        triggered={k:z>=cuts[k] for k,z in scores.items()}
        result[name]={"n":len(texts),"groups":len(set(groups)),
                      "alerts":{k:int(hit.sum()) for k,hit in triggered.items()},
                      "recorded_minus_varying":paired_recall(triggered["recorded_origin"],triggered["varying_style"],groups),
                      "recorded_minus_constant":paired_recall(triggered["recorded_origin"],triggered["constant_style"],groups),
                      "matched_generated_minus_real":paired_recall(triggered["matched_generated_pos"],triggered["matched_real_pos"],groups)}
    dig=hashlib.sha256()
    for f,items in byfam.items():
        for sha,_,batch,topic,style in items:
            dig.update(json.dumps([f,sha,batch,topic,style],ensure_ascii=False).encode()+b"\n")
    for i in negids: dig.update(c.texts[i].encode()+b"\n")
    for text,group in hist: dig.update(json.dumps([text,group],ensure_ascii=False).encode()+b"\n")
    return {"protocol":1,"script_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "input_sha256":dig.hexdigest(),"training_positive_style_mean":float(t.mean()),
            "fit_counts":{f:{"n":len(byfam[f]),"batches":len({x[2] for x in byfam[f]})} for f in byfam},
            "positive_length_bins":wanted,"training_proxy_negative_length_bins":got,
            "matched_positive_pool_bins":matched_sizes,
            "held_topic_observed_in_training":{f:sum(bool(x[3]) and x[3] in topics for x in byfam[f]) for f in HELD},
            "calibration":calibration,"evaluation":result}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--database",type=Path,default=base.DB_PATH)
    p.add_argument("--out",type=Path,default=ROOT/"docs/evidence/paradiseloop-v1.4.0-origin.json")
    args=p.parse_args()
    with threadpool_limits(limits=1):
        result=run(args.database)
    base.write_json(args.out,result)
    print(result["fit_counts"],result["evaluation"]["held_families"],flush=True)


if __name__=="__main__":
    main()
