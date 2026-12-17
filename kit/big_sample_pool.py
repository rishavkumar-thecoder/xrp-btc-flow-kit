# -*- coding: utf-8 -*-
"""big_sample_pool.py — cloud-side pooling of the 8 BIG_SAMPLE_R1 monthly detail artifacts.

Runs INSIDE GitHub Actions (permissions: actions read). Downloads the 8 detail artifacts
via the GitHub API, re-verifies every gate + reproduction fixture, pools 243 days per row,
and writes ONE pooled summary artifact (the only file that reaches the laptop).

Pool math (pre-declared in BIG_SAMPLE_PREREG.md):
  additive: n, gross, net13, net50, alpha (matched benchmark B is additive), stops, wins13
  daily-series: worst day, ex-best-day (net13 + gross), daily-close drawdown, green days
  trade-scalars: ex-best-trade (net13 + gross), top-1 share (global max trade)
  jackknife: leave-one-month-out x8 (net13, alpha); robust = all 8 folds both > 0
  fresh subset: Jan–Jun only (181d) — the honest out-of-sample view for watchlist overlays
  zero-fee ladder: costs 0/1/2/3 bps/trade on gross (alpha0 = alpha + 2.6*n identity)
Nothing here certifies. Cube pooled results are EXPLORATORY_SPENT.
"""
import os, io, json, zipfile, argparse, urllib.request

FEE13 = 2.6


class NoAuthRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        r = super().redirect_request(req, fp, code, msg, headers, newurl)
        if r is not None:
            r.headers = {k: v for k, v in r.headers.items() if k.lower() != "authorization"}
        return r


_OPENER = urllib.request.build_opener(NoAuthRedirect)


def gh_api(path, token, repo):
    url = path if path.startswith("http") else "https://api.github.com/repos/%s%s" % (repo, path)
    req = urllib.request.Request(url, headers={"Authorization": "Bearer " + token,
                                               "Accept": "application/vnd.github+json",
                                               "User-Agent": "big-sample-pool"})
    with _OPENER.open(req, timeout=180) as r:
        return r.read()


def fetch_details(run_ids, token, repo, dest):
    os.makedirs(dest, exist_ok=True)
    out = {}
    for rid in run_ids:
        j = json.loads(gh_api("/actions/runs/%s/artifacts?per_page=100" % rid, token, repo))
        arts = [x for x in j.get("artifacts", []) if x["name"].startswith("big_detail_")]
        if len(arts) != 1:
            raise RuntimeError("run %s: expected 1 big_detail_* artifact, got %r" % (rid, [x["name"] for x in arts]))
        data = gh_api(arts[0]["archive_download_url"], token, repo)
        z = zipfile.ZipFile(io.BytesIO(data))
        names = [n for n in z.namelist() if n.endswith(".json")]
        if len(names) != 1:
            raise RuntimeError("run %s detail zip contents %r" % (rid, z.namelist()))
        d = json.loads(z.read(names[0]))
        if d["month"] in out:
            raise RuntimeError("duplicate month %s" % d["month"])
        out[d["month"]] = d
        print("FETCHED %s run %s (%d B zip, %d rows)" % (d["month"], rid, len(data), len(d["rows"])), flush=True)
    return out


def dd(seq):
    peak = cur = worst = 0.0
    for x in seq:
        cur += x; peak = max(peak, cur); worst = max(worst, peak - cur)
    return round(worst, 2)


def fee_screen(agg, sc):
    return bool(
        agg["trades"] >= sc["min_trades"]
        and agg["net13_total"] > sc["net13_total_gt"]
        and agg["timing_alpha_total"] > sc["timing_alpha_total_gt"]
        and agg["ex_best_day_net13"] > sc["ex_best_day_net13_gt"]
        and agg["ex_best_trade_net13"] > sc["ex_best_trade_net13_gt"]
        and agg["worst_day_net13"] is not None
        and agg["worst_day_net13"] >= sc["worst_day_net13_gte"]
        and agg["top_trade_share_of_total_gross"] is not None
        and agg["top_trade_share_of_total_gross"] <= sc["top_trade_share_of_total_gross_lte"])


def pool_metrics(months, daily_by_month, scalars_by_month, ladder):
    """Pure pooling over selected months. daily tuple = [n, gross, net13, net50, alpha, stops, wins13]."""
    days, seq = [], []
    for m in months:
        for d in sorted(daily_by_month[m]):
            days.append((m, d)); seq.append(daily_by_month[m][d])
    n = sum(x[0] for x in seq)
    gross = round(sum(x[1] for x in seq), 2)
    net13 = round(sum(x[2] for x in seq), 2)
    net50 = round(sum(x[3] for x in seq), 2)
    alpha = round(sum(x[4] for x in seq), 2)
    stops = sum(x[5] for x in seq)
    w13 = sum(x[6] for x in seq)
    n13s = [x[2] for x in seq]
    bi = max(range(len(seq)), key=lambda i: n13s[i]) if seq else None
    bd_g = seq[bi][1] if bi is not None else 0.0
    bd_n = seq[bi][0] if bi is not None else 0
    maxtr = max([scalars_by_month[m]["max_trade_gross"] for m in months] or [0.0])
    exbd13 = round(net13 - (n13s[bi] if bi is not None else 0.0), 2)
    exbd_g = round(gross - bd_g, 2)
    exbt13 = round(net13 - (maxtr - FEE13), 2) if n else net13
    exbt_g = round(gross - maxtr, 2)
    out = dict(n=n, gross=gross, net13=net13, net50=net50, alpha=alpha,
               alpha0=round(alpha + FEE13 * n, 2), stops=stops,
               worst13=round(min(n13s), 2) if n13s else None,
               exBD13=exbd13, exBD_g=exbd_g, exBT13=exbt13, exBT_g=exbt_g,
               top1=round(maxtr / gross, 4) if gross > 0 else None,
               dd13=dd(n13s), green13=sum(1 for x in n13s if x > 0),
               wr13=round(w13 / n, 4) if n else None,
               best_day=(days[bi] if bi is not None else None),
               max_trade_gross=round(maxtr, 3), days=len(days))
    lad = {}
    for c in ladder:
        lad[str(c)] = dict(net=round(gross - c * n, 2),
                           exBD=round(exbd_g - c * (n - bd_n), 2),
                           exBT=round(exbt_g - c * (n - (1 if n else 0)), 2))
    out["ladder"] = lad
    return out


def as_screen_agg(p):
    return dict(trades=p["n"], net13_total=p["net13"], timing_alpha_total=p["alpha"],
                ex_best_day_net13=p["exBD13"], ex_best_trade_net13=p["exBT13"],
                worst_day_net13=p["worst13"], top_trade_share_of_total_gross=p["top1"])


def zf_pass(p, cost="2"):
    l = p["ladder"].get(cost)
    return bool(l and p["alpha0"] > 0 and l["net"] > 0 and l["exBD"] > 0 and l["exBT"] > 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-ids", required=True)
    ap.add_argument("--cells", required=True)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--fixtures", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--detail-dir", default="pooled_details")
    a = ap.parse_args()
    token = os.environ["GITHUB_TOKEN"]
    repo = os.environ["GITHUB_REPOSITORY"]
    grid = json.load(open(a.cells, encoding="utf-8"))
    corpus = json.load(open(a.corpus, encoding="utf-8"))
    fixtures = json.load(open(a.fixtures, encoding="utf-8"))
    run_ids = [x.strip() for x in a.run_ids.split(",") if x.strip()]
    if len(run_ids) != 8:
        raise RuntimeError("expected 8 run ids, got %d" % len(run_ids))
    det = fetch_details(run_ids, token, repo, a.detail_dir)
    months = sorted(det)
    if months != grid["pool_months"]:
        raise RuntimeError("month coverage %r != %r" % (months, grid["pool_months"]))
    shas = {(d["engine_sha256"], d["grid_sha256"], d["none_grid_sha256"]) for d in det.values()}
    if len(shas) != 1:
        raise RuntimeError("engine/grid sha differs across months: %r" % shas)
    for m, d in det.items():
        if len(d["days"]) != corpus[m]["days"]:
            raise RuntimeError("%s days %d != %d" % (m, len(d["days"]), corpus[m]["days"]))
        if len(d["rows"]) != 535:
            raise RuntimeError("%s rows %d != 535" % (m, len(d["rows"])))
        for eq in d["gates"]["equivalence"].values():
            if eq["mismatches"] != 0:
                raise RuntimeError("%s equivalence mismatches" % m)
        if m in fixtures:
            if not d["gates"]["reproduction"].get("checked"):
                raise RuntimeError("%s reproduction gate not checked" % m)
            fx = fixtures[m]
            for cid, want in fx["none"].items():
                got = d["rows"][cid]["agg"]
                bad = {k: (got[k], want[k]) for k in want if got[k] != want[k]}
                if bad:
                    raise RuntimeError("POOL REPRO RECHECK FAILED %s %s: %r" % (m, cid, bad))
            for rid, want in fx["overlays"].items():
                got = d["rows"][rid]["agg"]
                tol = float(want.get("_repro_float_tol_bps", 1e-9))
                bad = {}
                for k in want:
                    if k.startswith("_") or k not in got:
                        continue
                    gv, wv = got[k], want[k]
                    if isinstance(wv, float) or isinstance(gv, float):
                        if gv is None or abs(float(gv) - float(wv)) > tol:
                            bad[k] = (gv, wv)
                    elif gv != wv:
                        bad[k] = (gv, wv)
                if bad:
                    raise RuntimeError("POOL OVL REPRO RECHECK FAILED %s %s: %r" % (m, rid, bad))
            pd = {dd_: (d["passive_long"][dd_], fx["passive_long"][dd_]) for dd_ in d["days"]
                  if d["passive_long"][dd_] != fx["passive_long"][dd_]}
            if pd:
                raise RuntimeError("POOL PASSIVE RECHECK FAILED %s: %r" % (m, pd))
    print("POOL GATES: 8 months, sha unique, repro recheck EXACT, equivalence 0 mismatches.", flush=True)

    sc = grid["primary_fee_screen"]
    sens = dict(sc); sens["worst_day_net13_gte"] = grid["sensitivity_screen"]["worst_day_net13_gte"]
    ladder = grid["zero_fee_screen"]["ladder_bps"]
    fresh = grid["fresh_subset_months"]
    rids = sorted(det[months[0]]["rows"])
    rows = {}
    for rid in rids:
        dbm, sbm, per_month = {}, {}, {}
        for m in months:
            r = det[m]["rows"][rid]
            dbm[m] = r["daily"]; sbm[m] = r["scalars"]
            dn = sum(x[0] for x in r["daily"].values())
            dg = round(sum(x[1] for x in r["daily"].values()), 2)
            d13 = round(sum(x[2] for x in r["daily"].values()), 2)
            da = round(sum(x[4] for x in r["daily"].values()), 2)
            if (dn, dg, d13, da) != (r["agg"]["trades"], r["agg"]["gross_total"],
                                     r["agg"]["net13_total"], r["agg"]["timing_alpha_total"]):
                raise RuntimeError("DAILY/AGG CONSISTENCY FAIL %s %s" % (m, rid))
            per_month[m] = [dn, dg, d13, da]
        p = pool_metrics(months, dbm, sbm, ladder)
        f = pool_metrics(fresh, dbm, sbm, ladder)
        jack_n = [round(p["net13"] - per_month[m][2], 2) for m in months]
        jack_a = [round(p["alpha"] - per_month[m][3], 2) for m in months]
        jr = all(x > 0 for x in jack_n) and all(x > 0 for x in jack_a)
        pa, fa = as_screen_agg(p), as_screen_agg(f)
        role = det[months[0]]["rows"][rid]["role"]
        elig = role in grid["eligible_roles"]
        rows[rid] = dict(
            params=det[months[0]]["rows"][rid]["params"], role=role,
            pooled=p, fresh=f, per_month=per_month,
            jack=dict(net13=jack_n, alpha=jack_a, robust=jr),
            consistency=dict(months_n13_pos=sum(1 for m in months if per_month[m][2] > 0),
                             months_alpha_pos=sum(1 for m in months if per_month[m][3] > 0)),
            flags=dict(pooled_fee=fee_screen(pa, sc), sens190=fee_screen(pa, sens),
                       zf2=zf_pass(p), fresh_fee=fee_screen(fa, sc), fresh_zf2=zf_pass(f),
                       jack_robust=jr, eligible=elig))
    def shortlist(flag):
        return sorted([r for r in rows if rows[r]["flags"][flag] and rows[r]["flags"]["eligible"]],
                      key=lambda r: rows[r]["pooled"]["alpha"], reverse=True)
    counts = {k: sum(1 for r in rows.values() if r["flags"][k]) for k in
              ("pooled_fee", "sens190", "zf2", "fresh_fee", "fresh_zf2", "jack_robust")}
    out = dict(status=grid["status_label"], grid_id=grid["grid_id"],
               grid_sha256=det[months[0]]["grid_sha256"], engine_sha256=det[months[0]]["engine_sha256"],
               none_grid_sha256=det[months[0]]["none_grid_sha256"],
               run_ids=dict(zip(months, run_ids)), months=months,
               days_total=sum(len(d["days"]) for d in det.values()),
               passive_long={m: det[m]["passive_long"] for m in months},
               passive_sum={m: round(sum(det[m]["passive_long"].values()), 2) for m in months},
               primary_fee_screen=sc, sensitivity_screen=grid["sensitivity_screen"],
               zero_fee_screen=grid["zero_fee_screen"], fresh_subset_months=fresh,
               counts=counts,
               shortlist_pooled_fee=shortlist("pooled_fee"), shortlist_fresh_fee=shortlist("fresh_fee"),
               shortlist_pooled_zf2=shortlist("zf2"), shortlist_fresh_zf2=shortlist("fresh_zf2"),
               honesty=grid["honesty"], rows=rows)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, "w", encoding="utf-8"), indent=1, sort_keys=True)
    print("WROTE %s %d B | counts=%s" % (a.out, os.path.getsize(a.out), json.dumps(counts)), flush=True)
    print("shortlist_pooled_fee=%s" % out["shortlist_pooled_fee"], flush=True)
    print("shortlist_fresh_fee=%s" % out["shortlist_fresh_fee"], flush=True)
    print("shortlist_pooled_zf2=%s" % out["shortlist_pooled_zf2"], flush=True)
    print("shortlist_fresh_zf2=%s" % out["shortlist_fresh_zf2"], flush=True)
    for rid in ("C2__20b", "C3__10b", "C1__20b", "X1__10b", "X1__20b", "X2__20b", "H_A__SHORT"):
        r = rows[rid]; p = r["pooled"]; f = r["fresh"]
        print("%-12s POOLED n=%4d n13=%+9.2f a=%+8.2f a0=%+8.2f worst=%+8.2f exBD=%+9.2f exBT=%+9.2f top1=%s | FRESH n13=%+9.2f a=%+8.2f | jack=%s" % (
            rid, p["n"], p["net13"], p["alpha"], p["alpha0"], p["worst13"], p["exBD13"],
            p["exBT13"], p["top1"], f["net13"], f["alpha"], r["jack"]["robust"]), flush=True)


if __name__ == "__main__":
    main()
