"""Read the GESIS respondent-level files of 9 of the 14 face-to-face Eurobarometer surveys and write, for the 270 questions
of data/eb_gesis_variables.csv, who was asked and who said "don't know", for the real-interview pilots of the paper
(analysis/real_pilots_eurobarometer.py). Added after the scores were seen.

Input:  raw/gesis_eurobarometer/<study>_v1-0-0.dta for ZA9129, ZA9130, ZA9131, ZA9143 and ZA9144 (GESIS Data Archive,
        version 1.0.0, pre-release; free registration at search.gesis.org; the GESIS terms of use apply: the files may not
        be passed on, so they and everything derived from them at the respondent level stay in raw/, which is never committed).
Output: raw/derived/eb_gesis_pilots.npz: per study, the question ids, and for EU27 respondents the matrices ASK (an answer
        option or "don't know") and DK ("don't know"), and the EU27 weight.
Check:  the weighted EU27 "don't know" percentage of each question, over everyone asked (refusals included, as in the
        annexes), against the published percentage; printed, and stored in data/eb_gesis_variables.csv (file_pct_weighted).

Rules: EU27 respondents are those with a positive EU27 weight (w87 "EU27B" in the Standard surveys, w22 "EU27" in the
Special ones, w92 in ZA9129, which sampled only the EU27). Not asked = missing or a category labelled "Inap."; refusals
(a category labelled "Refusal") are left out of ASK, as for the World Values Survey and General Social Survey. "Don't know"
is a category labelled "Don't know" or "DK"."""
import re, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; RAW = ROOT / "raw" / "gesis_eurobarometer"; OUT = ROOT / "raw" / "derived"
M = pd.read_csv(ROOT / "data" / "eb_gesis_variables.csv")
arrays, check = {}, []
for study, g in M.groupby("study"):
    path = RAW / f"{study}_v1-0-0.dta"
    if not path.exists(): sys.exit(f"{path} not found: download it from GESIS as described in README.")
    with pd.io.stata.StataReader(path) as r: names = set(r.variable_labels())
    W = next(w for w in ("w87", "w22", "w92") if w in names)
    d = pd.read_stata(path, columns=[W] + list(g.variable), convert_categoricals=True)
    d = d[d[W].fillna(0) > 0].reset_index(drop=True); w = d[W].to_numpy(float)
    ASK, DK = [], []
    for _, row in g.iterrows():
        lab = d[row.variable].astype("object").astype(str).where(d[row.variable].notna(), "")
        inap = (lab == "") | lab.str.match(r"inap", case=False); ref = lab.str.contains(r"refus", case=False)
        dk = (lab == "Don't know") if row.variable.startswith("qe7_") and study == "ZA9130" else lab.str.contains(r"don.?t know|^dk\b", case=False)
        ASK.append((~inap & ~ref).to_numpy()); DK.append((dk & ~inap).to_numpy())
        base = ~inap.to_numpy(); check.append((row.qid, 100 * w[DK[-1] & base].sum() / w[base].sum(), row.published_pct))
    arrays[f"{study}_qid"] = g.qid.to_numpy(); arrays[f"{study}_ask"] = np.column_stack(ASK); arrays[f"{study}_dk"] = np.column_stack(DK); arrays[f"{study}_w"] = w
    print(f"{study}: weight {W}, {len(d)} EU27 respondents, {len(g)} questions, share asked {np.column_stack(ASK).mean():.3f}")
OUT.mkdir(parents=True, exist_ok=True); np.savez_compressed(OUT / "eb_gesis_pilots.npz", **arrays)
C = pd.DataFrame(check, columns=["qid", "file_pct_weighted", "published_pct"]); C["diff"] = (C.file_pct_weighted - C.published_pct).abs()
print(f"weighted file percentage against the published one, {len(C)} questions: largest difference {C['diff'].max():.2f} points, mean {C['diff'].mean():.2f}")
same = np.allclose(C.file_pct_weighted.round(2).to_numpy(), M.set_index("qid").loc[C.qid, "file_pct_weighted"].to_numpy())
print(f"matches data/eb_gesis_variables.csv: {same}")
