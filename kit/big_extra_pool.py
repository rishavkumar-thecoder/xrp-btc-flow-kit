# -*- coding: utf-8 -*-
"""Cloud-side BIG_EXTRA_R1 pooling; only pooled summary is uploaded."""
import os,io,json,zipfile,argparse,urllib.request,hashlib
import big_sample_pool as BP
import big_extra_study as BS

def sha(path):
 h=hashlib.sha256()
 with open(path,"rb") as f:
  for chunk in iter(lambda:f.read(1024*1024),b""): h.update(chunk)
 return h.hexdigest()

def pool_extra_metrics(months,daily_by_month,scalars_by_month,agg_by_month,ladder):
 # BP supplies daily risk geometry. Additive P&L uses monthly trade-row aggregates,
 # avoiding accumulation of up to 0.005 bps/day from 1m-OHLC daily rounding.
 p=BP.pool_metrics(months,daily_by_month,scalars_by_month,ladder)
 n=sum(int(agg_by_month[m]["trades"]) for m in months)
 gross=round(sum(float(agg_by_month[m]["gross_total"]) for m in months),2)
 net13=round(sum(float(agg_by_month[m]["net13_total"]) for m in months),2)
 net50=round(sum(float(agg_by_month[m]["net50_total"]) for m in months),2)
 alpha=round(sum(float(agg_by_month[m]["timing_alpha_total"]) for m in months),2)
 if p["best_day"] is None:
  best=[0,0.0,0.0,0.0,0.0,0,0]
 else:
  bm,bd=p["best_day"]; best=daily_by_month[bm][bd]
 maxtr=max((float(scalars_by_month[m]["max_trade_gross"]) for m in months),default=0.0)
 p.update(n=n,gross=gross,net13=net13,net50=net50,alpha=alpha,
          alpha0=round(alpha+BP.FEE13*n,2),max_trade_gross=round(maxtr,3),
          exBD13=round(net13-float(best[2]),2),exBD_g=round(gross-float(best[1]),2),
          exBT13=round(net13-(maxtr-BP.FEE13),2) if n else net13,
          exBT_g=round(gross-maxtr,2),
          top1=round(maxtr/gross,4) if gross>0 else None)
 for c in ladder:
  p["ladder"][str(c)]=dict(
   net=round(gross-c*n,2),
   exBD=round(p["exBD_g"]-c*(n-int(best[0])),2),
   exBT=round(p["exBT_g"]-c*(n-(1 if n else 0)),2))
 return p


def validate_monthly_signatures(det,grid):
 # Monthly artifacts intentionally do not carry config_sha256. Validate only the
 # five registered hashes actually emitted by the immutable monthly runner.
 fields=("engine_sha256","grid_sha256","none_grid_sha256","r4_grid_sha256","r5_grid_sha256")
 if not det: raise RuntimeError("no monthly detail artifacts to validate")
 try:
  signatures={tuple(d[k] for k in fields) for d in det.values()}
 except KeyError as e:
  raise RuntimeError("monthly detail artifact is missing required hash field "+str(e))
 if len(signatures)!=1: raise RuntimeError("engine/grid/source hash drift across month jobs")
 expected=(grid["engine_sha256"],grid["monthly_grid_sha256"],grid["source_shas"]["cross_audit_cells"],
           grid["source_shas"]["r4_grid"],grid["source_shas"]["r5_grid"])
 actual=next(iter(signatures))
 if actual!=expected: raise RuntimeError("monthly artifacts do not match their pre-registered monthly grid/source hashes")
 return actual


def pool_details(run_ids,token,repo,dest):
 class NoAuthRedirect(urllib.request.HTTPRedirectHandler):
  def redirect_request(self,req,fp,code,msg,headers,newurl):
   r=super().redirect_request(req,fp,code,msg,headers,newurl)
   if r is not None: r.headers={k:v for k,v in r.headers.items() if k.lower()!="authorization"}
   return r
 op=urllib.request.build_opener(NoAuthRedirect)
 def api(path):
  url=path if path.startswith("http") else "https://api.github.com/repos/%s%s"%(repo,path)
  req=urllib.request.Request(url,headers={"Authorization":"Bearer "+token,"Accept":"application/vnd.github+json","User-Agent":"big-extra-pool"})
  with op.open(req,timeout=180) as h: return h.read()
 os.makedirs(dest,exist_ok=True); out={}
 for rid in run_ids:
  j=json.loads(api("/actions/runs/%s/artifacts?per_page=100"%rid))
  arts=[x for x in j.get("artifacts",[]) if x["name"].startswith("big_extra_detail_")]
  if len(arts)!=1: raise RuntimeError("run %s expected one detail artifact, got %r"%(rid,[x["name"] for x in arts]))
  data=api(arts[0]["archive_download_url"]); z=zipfile.ZipFile(io.BytesIO(data))
  names=[x for x in z.namelist() if x.endswith(".json")]
  if len(names)!=1: raise RuntimeError("detail ZIP contents invalid "+repr(z.namelist()))
  d=json.loads(z.read(names[0]))
  if d["month"] in out: raise RuntimeError("duplicate month "+d["month"])
  out[d["month"]]=d
  print("FETCHED",d["month"],"run",rid,"zip",len(data),"bytes rows",len(d["rows"]),flush=True)
 return out

def main():
 ap=argparse.ArgumentParser()
 ap.add_argument("--run-ids",required=True); ap.add_argument("--grid",required=True)
 ap.add_argument("--fixtures",default=os.path.join(os.path.dirname(__file__),"big_extra_aug_fixtures.json"))
 ap.add_argument("--out",required=True); ap.add_argument("--details",default="extra_pooled_details")
 a=ap.parse_args()
 token=os.environ["GITHUB_TOKEN"]; repo=os.environ["GITHUB_REPOSITORY"]
 grid=json.load(open(a.grid,encoding="utf-8"))
 kit=os.path.dirname(os.path.abspath(a.grid))
 for rel,key in (("big_extra_study.py","big_extra_study"),("big_extra_pool.py","big_extra_pool"),
                 ("test_big_extra.py","test_big_extra"),("big_sample_study.py","big_sample_study"),
                 ("big_sample_pool.py","big_sample_pool")):
  if sha(os.path.join(kit,rel))!=grid["code_shas"][key]:
   raise RuntimeError("pool code SHA mismatch "+rel)
 for rel,key in (("cross_audit_study.py","cross_audit_study"),("refine_tighten_study.py","tighten_module"),
                 ("aug_exit_hypotheses.py","r4_module"),("aug_exit_management.py","r5_module"),
                 ("panel.py","panel_module"),("run_study.py","run_study_module"),
                 ("big_sample_cells.json","big_sample_cells")):
  if sha(os.path.join(kit,rel))!=grid["source_shas"][key]:
   raise RuntimeError("pool source SHA mismatch "+rel)
 if sha(a.fixtures)!=grid["fixtures_sha256"]:
  raise RuntimeError("pool August fixture SHA mismatch")
 months=grid["months"]; runs=[x.strip() for x in a.run_ids.split(",") if x.strip()]
 if len(runs)!=8: raise RuntimeError("expected exactly eight month runs")
 det=pool_details(runs,token,repo,a.details)
 if sorted(det)!=sorted(months): raise RuntimeError("month coverage mismatch")
 monthly_signature=validate_monthly_signatures(det,grid)
 ref_ids=None
 for m,d in det.items():
  if len(d["rows"])!=306: raise RuntimeError("%s rows %d !=306"%(m,len(d["rows"])))
  if len(d["days"])!=grid["corpus"][m]["days"]: raise RuntimeError("%s day count mismatch"%m)
  ids=set(d["rows"])
  if ref_ids is None: ref_ids=ids
  elif ids!=ref_ids: raise RuntimeError("row-id universe differs in "+m)
  for lane in (d["gates"]["axis_equivalence"],d["gates"]["tighten_equivalence"]):
   for x in lane.values():
    if x["mismatches"]!=0: raise RuntimeError("equivalence mismatch "+m)
  # every row daily values must reconcile with its aggregate
  for rid,r in d["rows"].items():
   daily=r["daily"]
   n=sum(v[0] for v in daily.values())
   g=round(sum(v[1] for v in daily.values()),2)
   n13=round(sum(v[2] for v in daily.values()),2)
   n50=round(sum(v[3] for v in daily.values()),2)
   alpha=round(sum(v[4] for v in daily.values()),2)
   # R4/R5 source aggregates are rounded from trade rows, while each day's metrics
   # are rounded independently: at most 31 * 0.005 + 0.005 = 0.16 bps/month.
   pnl_tol=0.161 if r["role"] in ("r4","r5") else 0.011
   if n!=r["agg"]["trades"] or abs(g-r["agg"]["gross_total"])>pnl_tol or abs(n13-r["agg"]["net13_total"])>pnl_tol or abs(n50-r["agg"]["net50_total"])>pnl_tol or abs(alpha-r["agg"]["timing_alpha_total"])>0.011:
    raise RuntimeError("daily/aggregate mismatch %s %s: daily=%r agg=%r"%(m,rid,(n,g,n13,n50,alpha),r["agg"]))
 if not det["2026-08"]["gates"].get("aug_reproduction"):
  raise RuntimeError("August reproduction was not gated")
 fixtures=json.load(open(a.fixtures,encoding="utf-8"))
 aug=det["2026-08"]
 for rid,row in aug["rows"].items():
  role=row["role"]
  if role in ("audit_axis","baseline_reference"): BS.check_aug_row(rid,row,fixtures,"audit_axis")
  elif role=="tighten": BS.check_aug_row(rid,row,fixtures,"tighten")
  elif role=="r4": BS.check_aug_row(rid,row,fixtures,"r4")
  elif role=="r5": BS.check_aug_row(rid,row,fixtures,"r5")
 print("POOL INPUT GATES PASS: 8 months, 306 rows/month, hashes aligned, simulator equivalence zero mismatches, ALL August fixtures rechecked.",flush=True)
 # Pool every registered extra configuration.
 rids=sorted(ref_ids); rows={}
 fresh=[m for m in months if m in ("2026-01","2026-02","2026-03","2026-04","2026-05","2026-06")]
 ladder=grid["zero_fee_screen"]["ladder_bps"]
 # Thresholds are copied into the sealed BIG_EXTRA_R1 grid from BIG_SAMPLE_R1.
 screen=grid["primary_fee_screen"]
 sens=dict(screen); sens["worst_day_net13_gte"]=grid["sensitivity_screen"]["worst_day_net13_gte"]
 for rid in rids:
  dbm={m:det[m]["rows"][rid]["daily"] for m in months}
  sbm={m:det[m]["rows"][rid]["scalars"] for m in months}
  per_month={}; agg_by_month={}
  for m in months:
   d=det[m]["rows"][rid]; a1=d["agg"]; agg_by_month[m]=a1
   per_month[m]=[a1["trades"],a1["gross_total"],a1["net13_total"],a1["net50_total"],a1["timing_alpha_total"]]
  p=pool_extra_metrics(months,dbm,sbm,agg_by_month,ladder)
  f=pool_extra_metrics(fresh,dbm,sbm,agg_by_month,ladder)
  jack_n=[round(p["net13"]-per_month[m][2],2) for m in months]
  jack_a=[round(p["alpha"]-per_month[m][4],2) for m in months]
  jr=all(x>0 for x in jack_n) and all(x>0 for x in jack_a)
  pa,fa=BP.as_screen_agg(p),BP.as_screen_agg(f)
  sample=det[months[0]]["rows"][rid]
  role=sample["role"]
  eligible=role!="baseline_reference"
  rows[rid]=dict(params=sample["params"],role=role,pooled=p,fresh=f,per_month=per_month,
    jack=dict(net13=jack_n,alpha=jack_a,robust=jr),
    consistency=dict(months_n13_pos=sum(1 for m in months if per_month[m][2]>0),
                     months_alpha_pos=sum(1 for m in months if per_month[m][4]>0)),
    flags=dict(eligible=eligible,pooled_fee=BP.fee_screen(pa,screen),
      sens190=BP.fee_screen(pa,sens),zf2=BP.zf_pass(p),fresh_fee=BP.fee_screen(fa,screen),
      fresh_zf2=BP.zf_pass(f),jack_robust=jr))
 def shortlist(flag):
  return sorted([r for r in rows if rows[r]["flags"][flag] and rows[r]["flags"]["eligible"]],
                key=lambda x:rows[x]["pooled"]["alpha"],reverse=True)
 counts={k:sum(1 for r in rows.values() if r["flags"][k]) for k in
         ("pooled_fee","sens190","zf2","fresh_fee","fresh_zf2","jack_robust")}
 out=dict(status=grid["status"],grid_id=grid["grid_id"],months=months,days_total=sum(len(x["days"]) for x in det.values()),
   days_by_month={m:len(det[m]["days"]) for m in months},grid_sha256=monthly_signature[1],
   pool_grid_sha256=sha(a.grid),monthly_grid_sha256=grid["monthly_grid_sha256"],
   engine_sha256=monthly_signature[0],counts=counts,primary_fee_screen=screen,
   sensitivity_screen=grid["sensitivity_screen"],zero_fee_screen=grid["zero_fee_screen"],
   historical_unexamined_subset=fresh,
   fresh_subset_warning="Jan-Jun was unexamined before this analysis but the configurations were selected after July/August/December; it is not chronological or prospective OOS.",
   exclusions=grid["exclusions"],honesty=grid["honesty"],
   shortlist_pooled_fee=shortlist("pooled_fee"),shortlist_fresh_fee=shortlist("fresh_fee"),
   shortlist_pooled_zf2=shortlist("zf2"),shortlist_fresh_zf2=shortlist("fresh_zf2"),
   rows=rows)
 os.makedirs(os.path.dirname(os.path.abspath(a.out)),exist_ok=True)
 json.dump(out,open(a.out,"w",encoding="utf-8"),indent=1,sort_keys=True)
 print("WROTE",a.out,os.path.getsize(a.out),"bytes counts",counts,flush=True)
 print("POOLED FEE SHORTLIST",out["shortlist_pooled_fee"],flush=True)
 print("JAN-JUN FEE SHORTLIST",out["shortlist_fresh_fee"],flush=True)
 for rid in ("D10_30_K5_TH7__STOP_static_10","D10_30_K5_TH7__STOP_atr60_25x",
             "T10_15_20_K5_TH7__10b","T10_15_20_K5_TH7__BE_A20_L2p6",
             "T10_15_20_K5_TH7__PT_T75_Q25","T10_15_20_K5_TH7__TR_A20_D40"):
  if rid in rows:
   p=rows[rid]["pooled"]; f=rows[rid]["fresh"]
   print(rid,"n",p["n"],"n13",p["net13"],"n50",p["net50"],"alpha",p["alpha"],
         "exBD",p["exBD13"],"exBT",p["exBT13"],"fresh_n13",f["net13"],
         "fresh_alpha",f["alpha"],"jack",rows[rid]["jack"]["robust"],"flags",rows[rid]["flags"],flush=True)

if __name__=="__main__": main()
