# -*- coding: utf-8 -*-
# analyze_locked.py — FROZEN confirmatory test for PREREG.md (timing_confirm).
# Written 2026-12-15 BEFORE any fresh-day data existed. Engine verbatim from short_rate_24h.
# Modes: --crosscheck (reproduce searched-day survivor, NON-confirmatory)
#        --status     (descriptive progress on fresh days, never locks)
#        --confirm    (THE one-shot test once gates met; refuses after confirm_done.json)
import numpy as np, pandas as pd, json, sys, math, os, datetime

HERE = r"C:\Users\RAJEEV KUMAR\my-custom-mcp\timing_confirm"
D24  = r"G:\trading_hub\13_BTC_XRP_MARKET_INTELLIGENCE\runtime\research_datasets\rest_24h_trial\20261214_221900UTC"
FRESH_START_MS = 1797286740000  # 2026-12-14T22:19:00Z = end of searched day
SERIES = [("BTC","spot"),("BTC","perpetual"),("XRP","spot"),("XRP","perpetual")]
W,K,TH,STOP,LO = 10,1,0.05,0.006,10          # FROZEN config
MIN_DAYS,MIN_TRADES,CAP_DAYS,MIN_EXPO = 7,100,21,0.05

def load(folder):
    fc = pd.read_csv(folder+r"\minute_flow_consolidated.csv")
    ref = pd.read_csv(folder+r"\binance_xrpusdt_perpetual_1m_reference.csv").sort_values("open_time_ms")
    mins = np.sort(fc["minute_start_ms"].unique()); N=len(mins)
    mi={m:i for i,m in enumerate(mins)}
    buy=np.zeros((N,4)); sell=np.zeros((N,4))
    for si,(a,m) in enumerate(SERIES):
        sub=fc[(fc["asset"]==a)&(fc["market"]==m)]
        for r in sub.itertuples(index=False):
            i=mi[r.minute_start_ms]; buy[i,si]=r.buy_usd; sell[i,si]=r.sell_usd
    assert list(ref["open_time_ms"])==list(mins), "ref grid mismatch"
    return N,buy,sell,ref["open"].values,ref["high"].values,ref["low"].values,ref["close"].values

def rollsum(x,w):
    c=np.cumsum(np.vstack([np.zeros((1,x.shape[1])),x]),axis=0)
    out=np.full_like(x,np.nan); out[w-1:]=c[w:]-c[:-w]; return out

def ratio(buy,sell,w):
    b=rollsum(buy,w); s=rollsum(sell,w); tot=b+s
    with np.errstate(invalid="ignore",divide="ignore"):
        return np.where(tot>0,(b-s)/tot,np.nan)

def lagdiff(R,k):
    r=np.full_like(R,np.nan); r[k:]=R[k:]-R[:-k]; return r

def fresh(mask):
    f=mask.copy(); f[1:]=mask[1:]&~mask[:-1]; f[0]=False; return f

def masks(rate,th):
    fin=np.all(np.isfinite(rate),axis=1)
    dn=np.all(rate<-th,axis=1)&fin; up=np.all(rate>th,axis=1)&fin
    dna=np.any(rate<-th,axis=1)&fin; upa=np.any(rate>th,axis=1)&fin
    return dn,up,dna,upa

def sim(fdn,fup,exs,exl,side,O,H,L,C,lo,hi):
    trades=[]; t=lo
    while t<hi-1:
        s=0
        if fdn[t] and side in ("both","short"): s=-1
        elif fup[t] and side=="both": s=1
        if s==0: t+=1; continue
        e=t+1; ep=O[e]
        sp=ep*(1+STOP) if s==-1 else ep*(1-STOP)
        ex=exs if s==-1 else exl
        xb=hi-1; xp=C[hi-1]; reason="end"; j=e
        while j<hi:
            if s==-1 and H[j]>=sp: xp=max(sp,O[j]); xb=j; reason="stop"; break
            if s==1 and L[j]<=sp: xp=min(sp,O[j]); xb=j; reason="stop"; break
            if j<hi-1 and ex[j]: xp=O[j+1]; xb=j+1; reason="signal"; break
            j+=1
        g=s*(xp-ep)/ep*1e4
        trades.append(dict(sig=t,entry=e,exit=xb,side=s,gross=round(g,3),reason=reason,
                           hold=xb-e,ep=float(ep),xp=float(xp)))
        t=xb+1
    return trades
# ---- Student-t one-sided p (no scipy on this box): regularized incomplete beta ----
def _betacf(a,b,x):
    FPMIN=1e-300; qab=a+b; qap=a+1.0; qam=a-1.0
    c=1.0; d=1.0-qab*x/qap
    if abs(d)<FPMIN: d=FPMIN
    d=1.0/d; h=d
    for m in range(1,300):
        m2=2*m
        aa=m*(b-m)*x/((qam+m2)*(a+m2))
        d=1.0+aa*d; d=FPMIN if abs(d)<FPMIN else d
        c=1.0+aa/c; c=FPMIN if abs(c)<FPMIN else c
        d=1.0/d; h*=d*c
        aa=-(a+m)*(qab+m)*x/((a+m2)*(qap+m2))
        d=1.0+aa*d; d=FPMIN if abs(d)<FPMIN else d
        c=1.0+aa/c; c=FPMIN if abs(c)<FPMIN else c
        d=1.0/d; de=d*c; h*=de
        if abs(de-1.0)<3e-12: break
    return h

def betainc(a,b,x):
    if x<=0.0: return 0.0
    if x>=1.0: return 1.0
    bt=math.exp(math.lgamma(a+b)-math.lgamma(a)-math.lgamma(b)+a*math.log(x)+b*math.log(1.0-x))
    if x < (a+1.0)/(a+b+2.0): return bt*_betacf(a,b,x)/a
    return 1.0-bt*_betacf(b,a,1.0-x)/b

def t_p_upper(t,df):
    if df<=0: return float("nan")
    x=df/(df+t*t); half=0.5*betainc(df/2.0,0.5,x)
    return half if t>0 else 1.0-half

def sign_p_upper(pos,n):
    return sum(math.comb(n,k) for k in range(pos,n+1))/2.0**n if n>0 else float("nan")
# ---- frozen per-day measurement ----
def run_day(folder,w=W,k=K,th=TH,side="short",exit_all=True):
    N,buy,sell,O,H,L,C=load(folder); assert N==1440, f"{folder}: {N} minutes"
    rate=lagdiff(ratio(buy,sell,w),k)
    dn,up,dna,upa=masks(rate,th)
    exs,exl=(up,dn) if exit_all else (upa,dna)
    tr=sim(fresh(dn),fresh(up),exs,exl,side,O,H,L,C,LO,N)
    n=len(tr); gross=sum(t["gross"] for t in tr)
    sh=sum(t["hold"] for t in tr if t["side"]==-1)/N
    lo=sum(t["hold"] for t in tr if t["side"]==1)/N
    net13=gross-2.6*n; net50=gross-10.0*n
    passive_g=(O[0]-C[-1])/O[0]*1e4; passive13=passive_g-2.6
    B=0.0
    for t in tr:
        sgn=t["side"]
        for j in range(t["entry"],t["exit"]): B+=sgn*(C[j+1]/C[j]-1)*1e4
    eff=net13/sh if (lo==0 and sh>=MIN_EXPO) else None
    return dict(n=n,gross=round(gross,2),net13=round(net13,2),net50=round(net50,2),
                short_expo=round(sh,4),long_expo=round(lo,4),
                passive_gross=round(passive_g,2),passive13=round(passive13,2),
                eff_net13=round(eff,2) if eff is not None else None,
                alpha=round(eff-passive13,2) if eff is not None else None,
                matched_B=round(B,2),timing_alpha=round(net13-B,2),
                wins=sum(1 for t in tr if t["gross"]>0),
                medhold=float(np.median([t["hold"] for t in tr])) if n else None,
                trades=tr)

def crosscheck():
    r=run_day(D24)
    ok=(r["n"]==13 and abs(r["gross"]-310.0)<1.0 and abs(r["short_expo"]-0.518)<0.005
        and abs(r["net50"]-180.0)<1.5)
    print("CROSSCHECK (searched day, NON-confirmatory):",
          json.dumps({k:v for k,v in r.items() if k!="trades"}),flush=True)
    print("targets: n=13 gross=310.0 short_expo=0.518 net50=180.0 ->","PASS" if ok else "FAIL",flush=True)
    assert ok, "frozen engine does not reproduce the searched-day survivor"
    return r
# ---- ledger-driven confirmatory logic ----
def fresh_days():
    led=json.load(open(HERE+r"\ledger.json"))
    ds=[d for d in led["days"] if d.get("verdict")=="PASS" and d["start_ms"]>=FRESH_START_MS]
    return sorted(ds,key=lambda d:d["start_ms"])

def measure(days):
    rowsA,rowsB=[],[]
    for d in days:
        a=run_day(d["path"]); a["stamp"]=d["stamp"]; rowsA.append(a)
        b=run_day(d["path"],w=5,k=5,th=0.10,side="both"); b["stamp"]=d["stamp"]; rowsB.append(b)
    return rowsA,rowsB

def summarize(rowsA,rowsB):
    n_days=len(rowsA); n_tr=sum(r["n"] for r in rowsA)
    valid=[r for r in rowsA if r["alpha"] is not None]
    pooled=dict(gross=round(sum(r["gross"] for r in rowsA),2),
                net13=round(sum(r["net13"] for r in rowsA),2),
                net50=round(sum(r["net50"] for r in rowsA),2),
                passive13=round(sum(r["passive13"] for r in rowsA),2))
    stats=None
    if len(valid)>=2:
        a=np.array([r["alpha"] for r in valid]); m=float(a.mean()); sd=float(a.std(ddof=1))
        t=m/(sd/math.sqrt(len(a))) if sd>0 else (float("inf") if m>0 else float("-inf"))
        df=len(a)-1; p=t_p_upper(t,df) if math.isfinite(t) else (0.0 if t>0 else 1.0)
        pos=int((a>0).sum())
        ta=np.array([r["timing_alpha"] for r in rowsA])
        stats=dict(n_valid=len(valid),mean_alpha=round(m,2),sd_alpha=round(sd,2),
                   t=round(float(t),3),df=df,p_one_sided=round(float(p),5),
                   sign_pos=pos,sign_p=round(sign_p_upper(pos,len(a)),5),
                   mean_timing_alpha=round(float(ta.mean()),2))
    return dict(n_days=n_days,n_trades=n_tr,pooled=pooled,stats=stats,
                threadA=[{k:v for k,v in r.items() if k!="trades"} for r in rowsA],
                threadB_exploratory=[{k:v for k,v in r.items() if k!="trades"} for r in rowsB])

def main():
    mode=sys.argv[1] if len(sys.argv)>1 else "--status"
    if mode=="--crosscheck":
        crosscheck(); print("CROSSCHECK DONE"); return
    days=fresh_days(); rowsA,rowsB=measure(days); S=summarize(rowsA,rowsB)
    now_ms=int(datetime.datetime.now(datetime.timezone.utc).timestamp()*1000)
    elapsed=(now_ms-FRESH_START_MS)/86400000.0
    S["elapsed_days"]=round(elapsed,2)
    if mode=="--status":
        S["verdict"]="PENDING (descriptive status, NOT the confirmatory test)"
        json.dump(S,open(HERE+r"\status.json","w"),indent=1)
        print(json.dumps(S,indent=1),flush=True); return
    if mode!="--confirm":
        print("unknown mode",mode); sys.exit(2)
    if os.path.exists(HERE+r"\confirm_done.json"):
        print("REFUSED: the one-shot confirmatory test already ran. See confirm_done.json."); sys.exit(3)
    lock=json.load(open(HERE+r"\lock.json"))
    import hashlib
    for fn in ("PREREG.md","analyze_locked.py"):  # frozen pair only; ledger/logs evolve by design
        cur=hashlib.sha256(open(os.path.join(HERE,fn),"rb").read()).hexdigest()
        assert cur==lock["sha256"][fn], f"TAMPER/DRIFT: {fn} changed since prereg lock"
    g1=(S["n_days"]>=MIN_DAYS and S["n_trades"]>=MIN_TRADES)
    if not g1 and elapsed<CAP_DAYS:
        S["verdict"]="PENDING"; print(json.dumps(S,indent=1),flush=True); return
    if not g1 or S["stats"] is None or S["stats"]["n_valid"]<MIN_DAYS:
        S["verdict"]="UNDERPOWERED (G1 not met by cap; NO deploy; new prereg required)"
    else:
        g2=S["stats"]["p_one_sided"]<0.05 and S["stats"]["mean_alpha"]>0
        g3=S["pooled"]["net50"]>=0
        S["gates"]=dict(G1=g1,G2=g2,G3=g3)
        S["verdict"]="CONFIRMED" if (g1 and g2 and g3) else "FAILED"
    S["tested_at_utc"]=datetime.datetime.now(datetime.timezone.utc).isoformat()
    S["lock_sha256"]=lock["sha256"]
    json.dump(S,open(HERE+r"\confirm_done.json","w"),indent=1)
    print(json.dumps(S,indent=1),flush=True)
    print("ONE-SHOT TEST RECORDED -> confirm_done.json",flush=True)

if __name__=="__main__":
    main()