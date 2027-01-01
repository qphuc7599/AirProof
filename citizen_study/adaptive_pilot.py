"""Internal source detector. Only as-of information from selected observations."""
from common import check
import numpy as np
from scipy.ndimage import uniform_filter
from followup_field import AGES, dictionary, propose, credential_score, margin, FOLDS, censored_loss


def fit(phi, area, obs, sat, w):
    """Profile amplitudes. Use a quadratic shortlist before robust scoring."""
    den = (phi*phi) @ w
    num = phi @ (w*obs)
    amp = np.clip(num/(den+.25),0,8)
    rank = num*amp-.5*(den+.25)*amp**2-.06*amp*area
    keep = np.argsort(-rank,kind="stable")[:64]
    p = phi[keep]
    a=amp[keep]
    for _ in range(3):
        err = p*a[:,None]-obs
        weighted=w*np.minimum(1,4/np.maximum(abs(err),1e-8))
        # Censored residuals provide a lower bound. Retain curvature at the boundary.
        target=np.where(sat & (err>0),p*a[:,None],obs)
        a=np.clip((p*weighted*target).sum(1)/((p**2*weighted).sum(1)+.22),0,8)
    g=censored_loss(np.zeros_like(obs),obs,sat)-censored_loss(p*a[:,None],obs,sat)
    score=g@w-.11*a**2-.06*a*area[keep]
    which=int(score.argmax())
    return keep[which],a[which],g[which],score[which]


def evidence_peak(res,z,u,age):
    # Choose one decayed observation per credential, then select the densest
    # neighborhood anchored at an observed positive cell.
    weight=np.clip(res-5.,0,13)*(.88**age)
    which=np.lexsort((-weight,u))
    best=which[np.r_[True,np.diff(u[which])!=0]]
    points=np.bincount(z[best],weights=weight[best],minlength=1024).reshape(32,32)
    small=uniform_filter(points,3,mode="constant")*9
    wide=uniform_filter(points,5,mode="constant")*25
    score=np.maximum(small,.63*wide)+.35*points
    peak=int(np.argmax(score))
    return peak,score.flat[peak]


def infer(bg,t,z,u,arrival,val,lag,stencil):
    n=len(bg)
    check(bg.shape==(n,1024) and np.isfinite(bg).all() and lag in (0,6) and
          t.shape==z.shape==u.shape==arrival.shape==val.shape and np.isfinite(val).all()
          and (abs(val)<=50).all() and np.unique(t*1000+u).size==len(t)
          and ((t>=0)&(t<n)&(arrival>=t)&(arrival<=t+6)&(u>=0)&(u<1000)&(z>=0)&(z<1024)).all(),"inputs")
    order=np.argsort(t,kind="stable")
    t,z,u,arrival,val=[a[order] for a in (t,z,u,arrival,val)]
    res=val-bg[t,z]
    r,c=divmod(z,32)
    cuts=t.searchsorted(np.arange(n+1))
    mesh=np.arange(32)
    shapes,bank=dictionary(True,stencil)
    traces=[]
    for now in range(n):
        look=np.arange(cuts[max(0,now-17)],cuts[now+1])
        look=look[arrival[look]<=now+lag]
        hot=look[(t[look]>=now-7)&(res[look]>5)]
        if len(hot)<2:
            continue
        anchor,strength=evidence_peak(res[hot],z[hot],u[hot],now-t[hot])
        if strength<9:
            continue
        i,j=divmod(anchor,32)
        near=(abs(r[look]-i)<=5)&(abs(c[look]-j)<=5)
        local=look[near]
        outer=look[(~near)&(t[look]>=now-3)]
        high=float(np.mean(res[outer]>7.5)) if len(outer)>=40 else 0.
        low=float(np.mean(res[outer]<-7.5)) if len(outer)>=40 else 0.
        # Broad bias is assessed from off-patch data at the current clock.
        if high>.055:
            continue
        if low>.055:
            local=local[res[local]>-6]
        # Per-user weight cannot exceed one. Include older strong evidence.
        age=now-t[local]
        chosen=np.lexsort((age,u[local]))
        ids=u[local][chosen]
        _,count=np.unique(ids,return_counts=True)
        within=np.arange(len(ids))-np.repeat(np.cumsum(count)-count,count)
        ix=np.sort(local[chosen[within<4]])
        users=u[ix]
        if np.unique(users).size<3:
            continue
        w=1/np.bincount(users)[users]
        obs=res[ix]
        sat=val[ix]>=50
        boxes,phi,areas=propose(anchor,r[ix],c[ix],now-t[ix],True,stencil)
        best,amp,gain,rank=fit(phi,areas,obs,sat,w)
        if rank<18:
            continue
        k,y,x=boxes[best//len(AGES)]
        duration=AGES[best%len(AGES)]
        h,width=shapes[k]
        fitted=phi[best]*amp
        informative=fitted>=1.5
        total=credential_score(gain,w,users,informative)
        if total.sum()<=12:
            continue
        folds=FOLDS[users]
        cross=[]
        for f in (0,1):
            train=folds==f
            _,_,gain_f,_=fit(phi,areas,obs,sat,w*train)
            cross.append(credential_score(gain_f,w,users,~train).sum())
        step=np.clip(amp*bank[k,duration,np.clip(24+mesh[:,None]-y,0,48),np.clip(24+mesh-x,0,48)],0,36)
        step[(abs(mesh[:,None]-y)>18)|(abs(mesh-x)>18)]=0.
        # Examine all recent records, including those excluded by the weight cap.
        expect=amp*bank[k,np.maximum(0,duration-(now-t[local])),24+r[local]-y,24+c[local]-x]
        diff=expect-res[local]
        recent=(t[local]>=now-9)
        significant=(expect>=6)&recent
        bad=significant&(diff>5.5)&(val[local]<50)
        severe=significant&(diff>8)&(val[local]<50)
        positive=significant&(res[local]>4)
        count_bad=len(np.unique(u[local][bad]))
        count_severe=len(np.unique(u[local][severe]))
        count_support=len(np.unique(u[local][positive]))
        high_cells=np.unique(z[local][positive]).size
        fresh=(now-t[local][positive]).min(initial=99)
        inside=(r[ix]>=y)&(r[ix]<y+h)&(c[ix]>=x)&(c[ix]<x+width)
        halo=credential_score(gain,w,users,~inside&informative)
        decision=[int(now),float(strength),float(min(cross)),float(total.sum()),int(count_bad),
                  int(count_severe),int(count_support),int(high_cells),int(fresh),float(halo.sum()),
                  int(h*width),int(duration),float(amp),int(y),int(x),int(k),float(rank)]
        traces.append((decision,step.ravel()))
    return traces


def decide(d,mode):
    now,strength,cross,total,bad,severe,support,cells,fresh,halo,area,duration,amp,y,x,k,rank=d
    early=total>12 and support>=2 and fresh<=3 and rank>=26
    if mode=="early":
        return early
    common=early and total>36 and cross>=4 and cells>=2
    if mode=="plain":
        return common
    # Adaptive screen tightens under disagreements in the predicted core.
    if mode=="strict":
        return common and bad==0 and support>=4
    if mode=="adaptive":
        return common and severe==0 and bad <= support//10 and support>=3
    if mode=="sparse":
        return (common or (early and area<=10 and total>36 and rank>=60 and cells>=2 and halo>=8)) and severe==0 and bad<=support//10
    raise ValueError(mode)
