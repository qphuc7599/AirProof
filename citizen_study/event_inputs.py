"""S2 measurement replay. The additional forcing is confined to this evaluator."""
from common import HERE, ROOT, read, save, sha, check
import event_transport as et
import extension_transport as tr
import hidden as h
import joint as j
from scoring import digest, evaluate
import numpy as np
from dataclasses import replace
from concurrent.futures import ProcessPoolExecutor
import sys,time,psutil

dest = et.base / "core"
cache = ROOT / "build/event_core"

def prepare(seed):
    if seed in et.fresh:
        h.cache, h.dst = et.cache, et.folder
    else:
        check(seed in read(HERE/"extension/confirmation/design.json")["fresh"], "unknown seed")
        h.cache, h.dst = ROOT/"build/confirmation_selection", HERE/"extension/confirmation/transport"
    return h.prepare(seed)

def generate(seed):
    cfg,x,r,w,m,rec,arr,noise,affected,meta=prepare(seed)
    alt,stations,_,foot=j.patch(x,r,{},m.transition,[])
    ep=np.array([o.epoch+48 for o in rec])
    z=np.array([o.cell for o in rec])
    ids=np.array([o.user_id for o in rec])
    check(np.unique(ep*1000+ids).size==len(ids), "nonunique user/time")
    selected=np.array([arr[o.nullifier]+48 for o in rec])
    check(np.all((ep<=selected)&(selected<=ep+6)),"clock")
    fields=dict(t=ep,z=z,uid=ids,a=selected,noise=noise,affected=affected,
                nominal=x,hidden=alt,foot=foot,
                prior=j.advance(np.full(1024,12.),m.transition,m.exogenous_forcing[1:672]))
    fields['prior']=np.vstack([np.full((1,1024),12.),fields['prior']])
    return cfg,r,stations,w,m,rec,arr,meta,fields

def path(seed,src,mode):
    return dest/src/mode/f"{seed}.json", cache/src/mode/f"{seed}.npz"

def job(args):
    seed,token=args
    todo=[]
    for src in ("hidden","absent"):
        for mode in h.modes:
            p,q=path(seed,src,mode)
            if p.exists() and q.exists():
                d=read(p)
                check(d["lock"]==token and d["seed"]==seed and d["cache"]==sha(q),"resume")
            else:
                todo.append((src,mode))
    if not todo:
        return
    cfg,refs,stations,w,m,rec,arr,meta,b=generate(seed)
    for src in ("hidden","absent"):
        if not any(v==src for v,_ in todo):
            continue
        public=j.backbone(stations if src=="hidden" else refs,w,cfg,seed)
        x=b['hidden' if src=="hidden" else 'nominal']
        raw=x[b["t"],b["z"]]+b["noise"]
        for mode,shift in h.modes.items():
            if (src,mode) not in todo:
                continue
            start=time.monotonic()
            p,q=path(seed,src,mode)
            vals=np.clip(raw+shift*b['affected'],-50,50)
            items=tuple(replace(o,value=float(v)) for o,v in zip(rec,vals,strict=True))
            pair,diag=j.solve(public[48:],public[47],m.transition,m.exogenous_forcing[48:678],items,arr)
            peak=max(float(np.abs(y-public[48:]).max()) for y in pair)
            check(peak<=8+1e-9 and min(y.min() for y in pair)>=0,"AP contract")
            q.parent.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(q,live=pair[0][:624],reconstructed=pair[1][:624],public=public[48:672])
            save(p,dict(seed=seed,source=src,mode=mode,lock=token,cache=sha(q),
                        trace=meta["trace"],selected_hash=meta["selected_hash"],
                        diagnostics=diag,peak=peak,reference=digest(public),readings=digest(vals),
                        world=digest(x),scores=evaluate(x,pair,b['foot']),
                        seconds=time.monotonic()-start))
            print(seed,src,mode,"saved",flush=True)

def seal():
    return tr.seal(dest,dict(seeds=et.fresh,transport=sha(et.folder/"manifest.json"),
                   protocol="Fresh AP only. Identical S2 paired source/no-source and 0,+12,-12 stresses. Cache predictions for combined metrics."),
                   ["event_inputs.py","event_transport.py","hidden.py","monitor.py",
                    "event/transport_design.json","event/seed_check.json"])

if __name__=="__main__":
    token=seal()
    n=int(sys.argv[1])
    if n:
        check(psutil.virtual_memory().available/2**30>3+1.05*n,"memory")
        with ProcessPoolExecutor(max_workers=n) as pool:
            list(pool.map(job,[(s,token) for s in et.fresh]))
