"""Real-interview pilots on Eurobarometer (paper sections 5.4 and 7, Appendices D.2, D.3, D.6, D.8 and D.9; added after the scores were seen).
Needs raw/derived/eb_gesis_pilots.npz, written by build/gesis_eurobarometer.py from the GESIS respondent-level files of the
9 face-to-face surveys they cover (270 of the 374 questions; see README).

Rules, fixed before running: a pilot is n whole interviews drawn at random from a survey's EU27 respondents, with n set so
that each question gets about k answers (as for the World Values Survey and General Social Survey in
table3_intervals_and_pilots.py); one draw takes n interviews from each of the five files (three surveys share ZA9131).
The pilot and the forecast are scored against everyone not in the pilot, unweighted, the percentage being "don't know"
among those who gave "don't know" or an answer option. Sampled pilots (answers drawn independently at the published
percentage, as in the rest of the paper) are shown on the same questions. A weighted version is a check."""
import warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from section5_common import *
from common import RAW

A = np.load(RAW / "derived" / "eb_gesis_pilots.npz", allow_pickle=True)
STUDIES = ["ZA9129", "ZA9130", "ZA9131", "ZA9143", "ZA9144"]
S = {s: dict(qid=list(A[f"{s}_qid"]), ask=A[f"{s}_ask"], dk=A[f"{s}_dk"], w=A[f"{s}_w"]) for s in STUDIES}
order = [q for s in STUDIES for q in S[s]["qid"]]
E = questions().set_index("qid").loc[order].reset_index()
assert (E.set == "eb_face_to_face").all() and len(E) == 270
y_pub = E.real_dk_pct.to_numpy(float); blk = E.block.to_numpy(); NEW = (E.new_question == 1).to_numpy(); SV = E.survey.to_numpy()
F = {m: forecasts(m, st).reindex(E.qid).to_numpy(float) for m, st in (("Opus 5.5", "thinking"), ("Sonnet 5.5", "no thinking"), ("Gemini Flash", "thinking"))}
full = np.concatenate([100 * S[s]["dk"].sum(0) / S[s]["ask"].sum(0) for s in STUDIES])
share = {s: S[s]["ask"].mean() for s in STUDIES}
TOT = {s: dict(a=S[s]["ask"].sum(0), d=S[s]["dk"].sum(0), wa=(S[s]["w"][:, None] * S[s]["ask"]).sum(0), wd=(S[s]["w"][:, None] * S[s]["dk"]).sum(0)) for s in STUDIES}

def draw(k, rng, weighted=False):
    """One pilot: n interviews from each file. Returns pilot %, rest %, answers and "don't know" counts per question (or None)."""
    p, y, kq, cq = [], [], [], []
    for s in STUDIES:
        ask, dk, w = S[s]["ask"], S[s]["dk"], S[s]["w"]; n = int(round(k / share[s])); pk = np.sort(rng.choice(len(ask), n, replace=False))
        a1, d1 = ask[pk], dk[pk]; ka, kd = a1.sum(0), d1.sum(0)
        if (ka < 1).any(): return None
        if weighted:  # the people not in the pilot = everyone minus the pilot
            w1 = w[pk][:, None]; wa, wd = (w1 * a1).sum(0), (w1 * d1).sum(0)
            p.append(100 * wd / wa); y.append(100 * (TOT[s]["wd"] - wd) / (TOT[s]["wa"] - wa))
        else:
            p.append(100 * kd / ka); y.append(100 * (TOT[s]["d"] - kd) / (TOT[s]["a"] - ka))
        kq.append(ka); cq.append(kd)
    return np.concatenate(p), np.concatenate(y), np.concatenate(kq).astype(float), np.concatenate(cq).astype(float)
def sp0(a, b): return 0.0 if np.std(a) == 0 else spearman(a, b)
def bix(rng):
    ub = np.unique(blk); ix = {u: np.where(blk == u)[0] for u in ub}; return np.concatenate([ix[u] for u in rng.choice(ub, len(ub))])

print("=== A. The 270 questions with a GESIS file ===")
print(f"  questions {len(E)} (new {int(NEW.sum())}) in {E.survey.nunique()} surveys {E.survey.value_counts().to_dict()}")
for k in (15, 50, 200): print(f"  interviews per file for about {k} answers per question: " + ", ".join(f"{s} {int(round(k / share[s]))}" for s in STUDIES))
print(f"  file percentage (unweighted, everyone) against the published one: Spearman {spearman(full, y_pub):.3f}, mean {full.mean():.2f}% against {y_pub.mean():.2f}%")
for lab, sel in (("270", np.ones(len(E), bool)), ("new", NEW)):
    print(f"  {lab}: " + " | ".join(f"{m} against published {spearman(x[sel], y_pub[sel]):.3f}, against the file {spearman(x[sel], full[sel]):.3f}" for m, x in F.items()))

print("\n=== B. Order: pilot alone, mean Spearman over 2,000 draws ===")
rng = np.random.default_rng(11)
for k in (15, 50, 200):
    r = {"270": [], "new": []}; kk = []; fr = {m: [] for m in F}
    while len(r["270"]) < 2000:
        o = draw(k, rng)
        if o is None: continue
        p, y, kq, _ = o; r["270"].append(sp0(p, y)); r["new"].append(sp0(p[NEW], y[NEW])); kk.append(kq.mean())
        for m, x in F.items(): fr[m].append(spearman(x, y))
    print(f"  real pilot, about {k} answers per question (mean {np.mean(kk):.1f}): 270 {np.mean(r['270']):.3f} (middle 95% {np.percentile(r['270'], 2.5):.2f} to {np.percentile(r['270'], 97.5):.2f}) | new {np.mean(r['new']):.3f}"
          + " | forecasts against the same people: " + ", ".join(f"{m} {np.mean(v):.3f}" for m, v in fr.items()))
rng = np.random.default_rng(0)
for k in (15, 50, 200):
    a = [sp0(x, y_pub) for x in (rng.binomial(k, y_pub / 100) / k for _ in range(2000))]; b = [sp0(x[NEW], y_pub[NEW]) for x in (rng.binomial(k, y_pub / 100) / k for _ in range(2000))]
    c = [sp0(x, full) for x in (rng.binomial(k, full / 100) / k for _ in range(2000))]
    print(f"  sampled pilot, {k} answers per question: at the published percentage 270 {np.mean(a):.3f}, new {np.mean(b):.3f} | at the file's own percentage 270 {np.mean(c):.3f}")

print("\n=== C. Forecast minus real pilot: each of 2,000 replicates draws a pilot and resamples whole blocks (seed 1) ===")
for k in (50, 200):
    for lab, sel in (("270", np.ones(len(E), bool)), ("new", NEW)):
        rng = np.random.default_rng(1); acc = {m: [] for m in F}; fs = {m: [] for m in F}; ps = []
        while len(ps) < 2000:
            o = draw(k, rng)
            if o is None: continue
            p, y, _, _ = o; ix = bix(rng); ix = ix[sel[ix]]; pv = sp0(p[ix], y[ix]); ps.append(pv)
            for m, x in F.items(): f = spearman(x[ix], y[ix]); fs[m].append(f); acc[m].append(f - pv)
        print(f"  k={k} {lab}: pilot {np.mean(ps):.3f} | " + " | ".join(f"{m} {np.mean(fs[m]):.3f}, minus pilot {np.mean(acc[m]):+.4f} [{np.percentile(acc[m], 2.5):+.4f}, {np.percentile(acc[m], 97.5):+.4f}]" for m in F))

print("\n=== D. Screen: flag as many questions as have 10% or more among the people not in the pilot (2,000 draws, seed 13) ===")
rng = np.random.default_rng(13); acc = {"pilot of 50": [], "random": [], **{m: [] for m in F}}; nb = []
def caught(v, y, rg):
    bad = y >= 10; k = int(bad.sum()); o = np.lexsort((rg.random(len(y)), -np.asarray(v, float))); f = np.zeros(len(y), bool); f[o[:k]] = True; return (f & bad).sum() / k
while len(nb) < 2000:
    o = draw(50, rng)
    if o is None: continue
    p, y, _, _ = o; nb.append(int((y >= 10).sum())); acc["pilot of 50"].append(caught(p, y, rng)); acc["random"].append((y >= 10).mean())
    for m, x in F.items(): acc[m].append(caught(x, y, rng))
print(f"  questions at 10% or more: mean {np.mean(nb):.1f} | " + " | ".join(f"{m} {100 * np.mean(v):.2f}%" for m, v in acc.items()))

print("\n=== E. Level: error in points against the people not in the pilot (2,000 draws, seed 7) ===")
def level(weighted, seed=7):
    rng = np.random.default_rng(seed); acc = {}; n = 0
    while n < 2000:
        o15, o50 = draw(15, rng, weighted), draw(50, rng, weighted)
        if o15 is None or o50 is None: continue
        p, y, kq, cq = o15; n += 1
        acc.setdefault("pilot of 15 alone", []).append(np.abs(p - y).mean()); acc.setdefault("pilot of 50 alone", []).append(np.abs(o50[0] - o50[1]).mean())
        for m, x in F.items():
            xc = x * max(cq.sum(), 1.0) / (kq * x / 100).sum(); xs = x.copy()
            for sv in np.unique(SV): i = SV == sv; xs[i] = x[i] * max(cq[i].sum(), 1.0) / (kq[i] * x[i] / 100).sum()
            acc.setdefault(f"{m} as is", []).append(np.abs(x - y).mean()); acc.setdefault(f"{m} rescaled", []).append(np.abs(xc - y).mean())
            acc.setdefault(f"{m} rescaled per survey", []).append(np.abs(xs - y).mean())
            acc.setdefault(f"{m} rescaled minus pilot of 50 alone", []).append(np.abs(xc - y).mean() - np.abs(o50[0] - o50[1]).mean())
    for kx, v in acc.items(): print(f"  {kx:42s} {np.mean(v):.2f} (middle 95% {np.percentile(v, 2.5):.2f} to {np.percentile(v, 97.5):.2f})")
level(False)
print("  -- sampled pilots on the same 270 questions, against the published percentage (seed 3) --")
rng = np.random.default_rng(3); acc = {}
for _ in range(2000):
    c = rng.binomial(15, y_pub / 100).astype(float); p50 = rng.binomial(50, y_pub / 100) / 50 * 100
    acc.setdefault("pilot of 50 alone", []).append(np.abs(p50 - y_pub).mean())
    for m, x in F.items():
        xc = x * max(c.sum(), 1.0) / (15 * x / 100).sum(); acc.setdefault(f"{m} as is", []).append(np.abs(x - y_pub).mean()); acc.setdefault(f"{m} rescaled", []).append(np.abs(xc - y_pub).mean())
for kx, v in acc.items(): print(f"  {kx:42s} {np.mean(v):.2f} (middle 95% {np.percentile(v, 2.5):.2f} to {np.percentile(v, 97.5):.2f})")

print("\n=== F. Weighted check: pilot and the people not in it weighted with the EU27 weight ===")
rng = np.random.default_rng(11)
for k in (50, 200):
    r = []
    while len(r) < 2000:
        o = draw(k, rng, True)
        if o is None: continue
        r.append(sp0(o[0], o[1]))
    print(f"  real pilot, about {k} answers per question, weighted: order {np.mean(r):.3f}")
level(True)

print("\n=== G. Level by pilot size: one pooled factor from a real pilot of about k answers per question (2,000 draws, seed 7 for each k) ===")
for k in (15, 25, 50, 100, 200):
    rng = np.random.default_rng(7); acc = {}; n = 0
    while n < 2000:
        o = draw(k, rng)
        if o is None: continue
        p, y, kq, cq = o; n += 1; acc.setdefault("pilot alone", []).append(np.abs(p - y).mean())
        for m, x in F.items():
            xc = x * max(cq.sum(), 1.0) / (kq * x / 100).sum(); e0, e1 = np.abs(x - y).mean(), np.abs(xc - y).mean()
            acc.setdefault(m, []).append(e1); acc.setdefault(m + " worse", []).append(e1 > e0); acc.setdefault(m + " as is", []).append(e0)
            acc.setdefault(m + " minus pilot", []).append(e1 - np.abs(p - y).mean())
    print(f"  k={k:3d}: pilot alone {np.mean(acc['pilot alone']):.4f} | " + " | ".join(
        f"{m} {np.mean(acc[m + ' as is']):.3f} -> {np.mean(acc[m]):.3f} (middle 95% {np.percentile(acc[m], 2.5):.2f} to {np.percentile(acc[m], 97.5):.2f}; worse than as is in {100 * np.mean(acc[m + ' worse']):.1f}%)" for m in F))
    print("         rescaled minus the same pilot alone: " + " | ".join(
        f"{m} {np.mean(acc[m + ' minus pilot']):+.2f} (middle 95% {np.percentile(acc[m + ' minus pilot'], 2.5):+.2f} to {np.percentile(acc[m + ' minus pilot'], 97.5):+.2f}; rescaled lower in {100 * np.mean(np.array(acc[m + ' minus pilot']) < 0):.1f}%)" for m in F))
