"""Build two independently ordered local annotation forms and validate returned reviews."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools import paradiseloop_recheck as study

PROJECT = ROOT/"scratch/paradiseloop-review-600"
STRATA = ("mixed","long","promo","quote","denial","generated")
PATTERNS = {
    "quote":re.compile(r"[“”「」『』]|原话|有人说|他们说|他说|她说|引用|转述"),
    "denial":re.compile(r"不是|并非|没去|没有|千万别|不要|别信|警惕|举报|拒绝|骗子|反讽"),
    "promo":re.compile(r"加群|进群|优惠券|下单|私聊|私信我|戳主页|扫码|购买链接|联系我"),
    "mixed":re.compile(r"(?:AI|GPT|人工智能|大模型|DeepSeek).{0,6}(?:说|回答|回复|生成|写|改写)|(?:让|问|用|引用).{0,4}(?:AI|GPT|人工智能|大模型|DeepSeek)",re.I)}
FIELDS={"promo_intent":("present","absent","insufficient"),
        "actor":("author","quoted_party","multiple","unclear","none"),
        "stance":("endorse","oppose","report","unclear","none"),
        "machine_use_reported_in_text":("yes","no","unclear")}
ROLES={"promotion","counterevidence","quotation","reported_machine_use"}
GUIDE="""# ParadiseLoop 独立复核表

每人只领取分配给自己的表，独立阅读全部评论。每条仅显示经项目清洗的评论。保持 case_id、text 和所有记录不变，在 annotation 内填写。不要在两位复核者之间交换编号、顺序或答案。

- promo_intent 评发言者本人的推广意图。取 present、absent 或 insufficient。
- actor 记录发出相关行动的人。取 author、quoted_party、multiple、unclear 或 none。
- stance 记录发言者对行动的态度。取 endorse、oppose、report、unclear 或 none。
- machine_use_reported_in_text 只问文本中是否明确提及本条文字的机器撰写、续写或改写。取 yes、no 或 unclear。no 表示没有这种文本声明。写作风格不能单独证明作者身份。
- spans 可为空。最简单的填法是抄下实际影响判断的原文，例如 {"role":"counterevidence","quote":"我已经举报"}。同一句在文中多次出现时，增加 occurrence 指出是第几处，从 1 开始。也可给出 start、end，以显示文本的 Unicode 码点从 0 开始，左闭右开。role 取 promotion、counterevidence、quotation 或 reported_machine_use，可选多段。
- evidence_note 可选，简要说明上下文不足或归属冲突。每行填完将 complete 设为 true。

完整填写后只交回自己的表。协调人单独核对一致率与分歧，不以模型分或另一人的答案覆盖独立记录。
"""


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def sampling_pools(db):
    blocked=set()
    forbidden_texts=set()
    for layer in study.OLD+study.FINALE:
        for row in study.read_layer(db,layer):
            if row["video_id"]:
                blocked.add(row["video_id"])
            forbidden_texts.add(study.template(study.normalize(row["text"])[:study.MAX_CHARS]))
    paths=[ROOT/"v11-omniguard-datafactory/v11_wave1_promo_counterfactual_pairs_1600.jsonl",
           ROOT/"v11-omniguard-datafactory/v11_wave2_longform_gold_1200.jsonl.gz"]
    import gzip
    for p in paths:
        with (gzip.open(p,"rt",encoding="utf8") if p.suffix==".gz" else p.open(encoding="utf8")) as f:
            for line in f:
                x=json.loads(line)
                for k in ("text","promo_text","organic_text"):
                    if k in x:
                        forbidden_texts.add(study.template(study.normalize(x[k])[:study.MAX_CHARS]))
    # The additional transfer experiment uses the following two teacher layers for evaluation.
    # Reserve their exact texts and their actually evaluated groups before constructing the review set.
    transfer_groups=set()
    for layer in ("v13_hl_external_pro_gold","v13_quarantine_carbon_gold"):
        for row in study.read_layer(db,layer):
            gid=row["video_id"]
            # Keep a preassigned half of previously unseen video groups for the human queue.
            if gid and study.hnum("paradise-transfer-reserve|"+gid)%2==0:
                continue
            if gid:
                transfer_groups.add(gid)
            forbidden_texts.add(study.template(study.normalize(row["text"])[:study.MAX_CHARS]))
    blocked.update(transfer_groups)
    videos=sorted(r[0] for r in db.execute("SELECT DISTINCT video_id FROM samples WHERE video_id IS NOT NULL")
                  if r[0] and r[0] not in blocked)
    pools=defaultdict(list)
    for gid in videos:
        for r in db.execute("""SELECT text_sha,text,eff_promo_score,is_hybrid_mixed,has_quoted_ai
                  FROM samples WHERE video_id=? AND origin_type='real_bili' AND split='train' AND is_eval_frozen=0""",(gid,)):
            raw=r["text"]
            if not 9<=len(raw)<=8000:
                continue
            item=(r["text_sha"],raw,"v:"+gid,"unverified_bili")
            def add(name,basis,priority=0):
                pools[name].append((priority,study.hnum(name+"|"+item[0]),basis,item))
            if r["is_hybrid_mixed"] or r["has_quoted_ai"]:
                add("mixed","teacher_mixed_or_quoted")
            elif PATTERNS["mixed"].search(raw):
                add("mixed","explicit_machine_mention",1)
            if len(raw)>128:
                add("long","over_256" if len(raw)>256 else "129_to_256",int(len(raw)<=256))
            if r["eff_promo_score"] is not None and r["eff_promo_score"]>=65:
                add("promo","teacher_promotion")
            elif PATTERNS["promo"].search(raw):
                add("promo","action_cue",1)
            for name in ("quote","denial"):
                if PATTERNS[name].search(raw):
                    add(name,"surface_cue")
            add("control","unconditioned_eligible_pool")
    seen_source=set()
    for layer in study.SOURCE:
        for r in study.read_layer(db,layer):
            g,b=r["generator_model"],r["batch_ref"]
            if r["origin_type"]!="confirmed_synth_ai" or not g or not b:
                continue
            normalized=study.template(study.normalize(r["text"])[:study.MAX_CHARS])
            if not study.reserve_source_batch(g,b):
                forbidden_texts.add(normalized)
                continue
            if r["text_sha"] in seen_source or r["promo_score"] is None or r["promo_score"]>25:
                continue
            seen_source.add(r["text_sha"])
            item=(r["text_sha"],r["text"],f"s:{g}|{b}","recorded_generation")
            pools["generated"].append((0,study.hnum("generated|"+r["text_sha"]),"generation_record_weak_nonpromo",item))
    return pools,forbidden_texts,blocked


def choose(pools,banned):
    selected,seen,group_use,basis=[],set(banned),Counter(),Counter()
    counts=Counter()
    for stratum in (*STRATA,"control"):
        goal=100 if stratum!="control" else 600-len(selected)
        for _,__,reason,(sha,raw,group,source) in sorted(pools[stratum]):
            if counts[stratum]>=goal:
                break
            if group_use[group]>=4:
                continue
            display=study.pilot.canonicalize_zero_pii_v11(raw)[0].strip()
            key=study.template(study.normalize(raw)[:study.MAX_CHARS])
            if not display or not key or key in seen or (stratum=="long" and len(display)<=128):
                continue
            if stratum=="mixed" and reason=="explicit_machine_mention" and not PATTERNS["mixed"].search(display):
                continue
            if stratum=="long":
                reason="over_256" if len(display)>256 else "129_to_256"
            seen.add(key)
            group_use[group]+=1
            basis[stratum+"/"+reason]+=1
            counts[stratum]+=1
            selected.append((sha,display,group,source,stratum,reason))
    if len(selected)!=600:
        raise ValueError(f"only {len(selected)} distinct cases available")
    return selected,counts,basis,group_use


def save_forms(selected,counts,basis,groups,output):
    cases={}
    for sha,s,group,source,stratum,reason in selected:
        cases[sha]={"display_sha":digest(s),"group_sha":digest(group),"source_evidence":source,
                    "sampling_stratum":stratum,"sampling_hint":reason,
                    "case_ids":{who:digest(f"paradise-review-r1|{who}|{sha}")[:18] for who in ("A","B")}}
    output.mkdir(parents=True,exist_ok=True)
    forms=output/"paradiseloop-review-600.zip"
    key=output/"coordinator-key.json"
    expected=digest(json.dumps(cases,sort_keys=True))
    if key.exists() and json.loads(key.read_text(encoding="utf8"))["manifest_sha256"]!=expected:
        raise ValueError("existing review batch uses different cases; choose a new output directory")
    with tempfile.TemporaryDirectory(dir=output) as temp:
        tmp=Path(temp)/"forms.zip"
        with zipfile.ZipFile(tmp,"w",compression=zipfile.ZIP_DEFLATED) as package:
            package.writestr("review-guide.md",GUIDE)
            for who in ("A","B"):
                ordered=sorted(selected,key=lambda x:study.hnum(f"review-order|{who}|{x[0]}"))
                lines=[]
                for sha,s,*_ in ordered:
                    entry={"case_id":cases[sha]["case_ids"][who],"text":s,
                           "annotation":dict.fromkeys(FIELDS),"complete":False}
                    entry["annotation"].update(spans=[],evidence_note="")
                    lines.append(json.dumps(entry,ensure_ascii=False))
                package.writestr("review-"+who+".jsonl","\n".join(lines)+"\n")
        if forms.exists():
            with zipfile.ZipFile(forms) as existing, zipfile.ZipFile(tmp) as fresh:
                for who in ("A","B"):
                    name="review-"+who+".jsonl"
                    if existing.read(name)!=fresh.read(name):
                        raise ValueError("existing review forms have been edited; choose a new output directory")
        tmp.replace(forms)
    study.write_json(key,{"manifest_sha256":expected,"cases":cases})
    audit={"cases":len(selected),"manifest_sha256":expected,"sampling":dict(counts),"hint_counts":dict(basis),
           "groups":len(groups),"max_cases_per_group":max(groups.values()),"completed_human_reviews":0,
           "display_max_chars":max(len(x[1]) for x in selected)}
    study.write_json(output/"queue-audit.json",audit)
    return audit


def span_bounds(text,span):
    quote=span["quote"]
    if not isinstance(quote,str) or not quote:
        raise ValueError("missing evidence quote")
    if "start" in span or "end" in span:
        a,b=span.get("start"),span.get("end")
        if type(a) is not int or type(b) is not int or not 0<=a<b<=len(text) or text[a:b]!=quote:
            raise ValueError("invalid code-point range or mismatched quote")
        return a,b
    starts=[m.start() for m in re.finditer("(?="+re.escape(quote)+")",text)]
    which=span.get("occurrence",1 if len(starts)==1 else None)
    if type(which) is not int or not 1<=which<=len(starts):
        raise ValueError("quote absent or ambiguous; specify its occurrence")
    start=starts[which-1]
    return start,start+len(quote)


def parse_return(rows,key,who):
    by_id={v["case_ids"][who]:(sha,v) for sha,v in key["cases"].items()}
    found,complete={},{}
    for row in rows:
        cid=row["case_id"]
        if cid not in by_id or cid in found:
            raise ValueError("unexpected or duplicate case ID")
        sha,meta=by_id[cid]
        text=row["text"]
        if digest(text)!=meta["display_sha"]:
            raise ValueError(f"changed review text for {cid}")
        found[cid]=True
        if row.get("complete") is not True:
            continue
        ann=row["annotation"]
        if any(ann.get(k) not in opts for k,opts in FIELDS.items()):
            raise ValueError(f"invalid classification for {cid}")
        ranges=defaultdict(set)
        for span in ann["spans"]:
            role=span["role"]
            if role not in ROLES:
                raise ValueError(f"invalid evidence role for {cid}")
            a,b=span_bounds(text,span)
            ranges[role].update(range(a,b))
        complete[sha]=(ann,ranges)
    if len(found)!=len(by_id):
        raise ValueError(f"missing {len(by_id)-len(found)} cases for {who}")
    return complete


def agreement(a,b):
    both=sorted(a.keys() & b.keys())
    out={"complete_A":len(a),"complete_B":len(b),"paired_completed":len(both),"fields":{},"span_micro_f1":{}}
    for k in FIELDS:
        left=Counter(a[i][0][k] for i in both)
        right=Counter(b[i][0][k] for i in both)
        same=sum(a[i][0][k]==b[i][0][k] for i in both)
        observed=same/len(both) if both else None
        chance=sum(left[x]*right[x] for x in FIELDS[k])/len(both)**2 if both else 0
        out["fields"][k]={"agreed":same,"fraction":observed,
                          "kappa":(observed-chance)/(1-chance) if both and chance<1 else None}
    for role in sorted(ROLES):
        common=sum(len(a[i][1][role]&b[i][1][role]) for i in both)
        count=sum(len(a[i][1][role])+len(b[i][1][role]) for i in both)
        out["span_micro_f1"][role]=2*common/count if count else None
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=PROJECT)
    p.add_argument("--database",type=Path,default=study.DB_PATH)
    p.add_argument("--returns",type=Path,nargs=2,metavar=("A","B"))
    args=p.parse_args()
    if args.returns:
        key=json.loads((args.out/"coordinator-key.json").read_text(encoding="utf8"))
        completed=[]
        for who,path in zip(("A","B"),args.returns):
            with path.open(encoding="utf8-sig") as f:
                completed.append(parse_return((json.loads(l) for l in f if l.strip()),key,who))
        print(json.dumps(agreement(*completed),ensure_ascii=False,indent=2))
        return
    with study.open_db(args.database) as db:
        pools,banned,blocked=sampling_pools(db)
    selected,counts,basis,group_use=choose(pools,banned)
    assert all(g[2:] not in blocked for g in group_use if g.startswith("v:"))
    print(json.dumps(save_forms(selected,counts,basis,group_use,args.out),ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
