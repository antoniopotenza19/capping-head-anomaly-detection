"""Prototype (read-only, development): one rule for every machine to find the first training block,
allowing some heads to be left out of the reference.

Input: profiles.csv of AD_PLANT_REPRESENTATIVE_PERIODS_20261006_V1 (daily q10/q50/q90 per head of CORE4 on qualified FLAG0 rows).
Block = 4 consecutive calendar weeks (fit 2, validation 1, calibration 1), the same 14/7/7 layout as the runs.

Per head and week (head-week eligible if >= 3 days with >= 200 qualified rows):
  raw  = weekly median of the daily values, 12 coordinates (CORE4 x q10/q50/q90)
  rel  = the same on offsets: daily value minus the median of all heads that day (position inside the group)
  distance between two weeks = mean over coordinates of min(3, |median difference| / mean of the two weekly IQRs of the daily values)
Machine distance for a pair of weeks = MEDIAN over heads of the raw distance (a few moving heads do not make the machine unstable).
Thresholds pooled over all machines (one value for every machine, no machine-specific tuning):
  tau_machine = median of all machine distances; tau_head = 90th percentile of all head relative distances.
Block accepted when: the 3 machine distances <= tau_machine, and at least SHARE of the expected heads are "in":
  eligible in all 4 weeks and the 3 relative distances <= tau_head. Other heads are left out of the reference.
Causal: the first accepted block uses only weeks up to its own calibration week.
Env: QM (machine quantile, default 0.5), LOOK=1 (also compare with up to 4 weeks before the block), NOPOOL=M6 (machines excluded from the pooled thresholds).
Usage: python train_window_rule.py PROFILES_ROOT OUT_DIR"""
import os, sys
import numpy as np, pandas as pd

ROOT, OUT = sys.argv[1:3]; os.makedirs(OUT, exist_ok=True)
CORE = ["Signal1", "Signal2", "Signal3", "Signal4"]
COLS = [f"{f}_{q}" for f in CORE for q in ("q10", "q50", "q90")]
MACH = ["M0", "M1", "M2", "M3", "M4", "M5", "M6"]

def weekly(df, cols):
    g = df.groupby(["week", "head"])[cols]
    return g.median(), g.quantile(0.75) - g.quantile(0.25)

def dist(med, iqr, a, b, heads):
    out = {}
    for h in heads:
        if (a, h) not in med.index or (b, h) not in med.index: continue
        s = (iqr.loc[(a, h)] + iqr.loc[(b, h)]) / 2
        r = ((med.loc[(a, h)] - med.loc[(b, h)]).abs() / s.replace(0, np.nan)).clip(upper=3)
        if r.notna().sum(): out[h] = float(r.mean())
    return out

data, pairs = {}, []
for m in MACH:
    p = pd.read_csv(os.path.join(ROOT, m, "profiles.csv"), usecols=["day", "head", "qualified_rows"] + COLS)
    heads = sorted(p["head"].unique()); p = p[p.qualified_rows >= 200].copy()
    p["date"] = pd.to_datetime(p.day.astype(str), format="%Y%m%d"); p["week"] = p.date - pd.to_timedelta(p.date.dt.weekday, unit="D")
    off = p[COLS] - p.groupby("day")[COLS].transform("median"); o = p[["week", "head"]].join(off)
    ndays = p.groupby(["week", "head"]).size()
    elig = {w: set(g.index.get_level_values(1)[g.values >= 3]) for w, g in ndays.groupby(level=0)}
    mr, ir = weekly(p, COLS); mo, io = weekly(o, COLS)
    weeks = sorted(elig)
    d = {}
    for a, b in zip(weeks[:-1], weeks[1:]):
        if (b - a).days != 7: continue
        common = sorted(elig[a] & elig[b])
        if len(common) < max(4, 0.5 * len(heads)): continue
        raw = dist(mr, ir, a, b, common); rel = dist(mo, io, a, b, common)
        d[b] = (raw, rel)
        pairs.append(dict(machine=m, week=b, machine_distance=float(np.median(list(raw.values()))), heads=len(common)))
        for h, v in rel.items(): pairs.append(dict(machine=m, week=b, head=h, head_rel=v))
    data[m] = dict(heads=heads, elig=elig, d=d, first=p.date.min(), last=p.date.max(), mo=mo, io=io)

P = pd.DataFrame(pairs)
NOPOOL = [x for x in os.environ.get("NOPOOL", "").split(",") if x]  # machines kept out of the pooled thresholds (new machines)
PP = P[~P.machine.isin(NOPOOL)]
QM = float(os.environ.get("QM", "0.5")); LOOK = os.environ.get("LOOK") == "1"; TAU_M = float(PP.machine_distance.dropna().quantile(QM))
taus_h = {q: float(PP.head_rel.dropna().quantile(q)) for q in (0.8, 0.9, 0.95)}
print("QM", QM, "tau_machine", round(TAU_M, 3), "tau_head", {k: round(v, 3) for k, v in taus_h.items()})

rows, blocks = [], []
for qh, tau_h in taus_h.items():
    for share in (0.7, 0.8, 0.9):
        for m in MACH:
            D = data[m]; H = D["heads"]; d = D["d"]
            for w0 in sorted(D["elig"]):
                ws = [w0 + pd.Timedelta(days=7 * i) for i in range(4)]
                if not all(w in d for w in ws[1:]): continue
                mdist = [float(np.median(list(d[w][0].values()))) for w in ws[1:]]
                inn = [h for h in H if all(h in D["elig"].get(w, ()) for w in ws) and all(d[w][1].get(h, 9) <= tau_h for w in ws[1:])]
                if LOOK:
                    keep = []
                    for h in inn:
                        prev = [w0 - pd.Timedelta(days=7 * k) for k in (4, 3, 2, 1) if h in D["elig"].get(w0 - pd.Timedelta(days=7 * k), ())]
                        if prev:
                            lr = dist(D["mo"], D["io"], prev[0], ws[3], [h]).get(h, 0)
                            if lr > tau_h: continue
                        keep.append(h)
                    inn = keep
                ok = max(mdist) <= TAU_M and len(inn) >= max(4, share * len(H))
                if qh == 0.9 and share == 0.8:
                    blocks.append(dict(machine=m, fit_start=w0.date(), ok=ok, machine_max=round(max(mdist), 3), heads_in=len(inn), heads=len(H),
                                       left_out=" ".join(h for h in H if h not in inn)))
                if ok:
                    end = ws[3] + pd.Timedelta(days=6)
                    rows.append(dict(tau_head_q=qh, share=share, machine=m, fit_start=w0.date(), calib_end=end.date(),
                                     weeks_waited=round((end - D["first"]).days / 7, 1), weeks_after=round((D["last"] - end).days / 7, 1),
                                     heads_in=len(inn), heads=len(H), left_out=" ".join(h for h in H if h not in inn)))
                    break
            else:
                rows.append(dict(tau_head_q=qh, share=share, machine=m, fit_start=None, heads=len(H)))
R = pd.DataFrame(rows); R.to_csv(os.path.join(OUT, f"first_block_qm{QM}_look{int(LOOK)}_nopool{'-'.join(NOPOOL) or 'none'}.csv"), index=False)
B = pd.DataFrame(blocks); B.to_csv(os.path.join(OUT, f"blocks_primary_qm{QM}_look{int(LOOK)}_nopool{'-'.join(NOPOOL) or 'none'}.csv"), index=False)
P.to_csv(os.path.join(OUT, "pairs.csv"), index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 60)
print(R[(R.tau_head_q == 0.9) & (R.share == 0.8)].to_string(index=False))
print(R.pivot_table(index="machine", columns=["tau_head_q", "share"], values="weeks_waited").to_string())
