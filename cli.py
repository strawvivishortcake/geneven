"""End-to-end run over a directory of cached ClinicalTrials.gov study JSON.

    python -m geneven_pipeline.cli --studies .cache --seer corrected.xlsx --out .

Swap sources.ctgov for sources.aact to run against a local AACT copy; the tidy
schema and everything downstream are identical.
"""
import argparse, json, os
import pandas as pd
from . import audit, represent
from .sources import ctgov, seer as seer_src

CONDITION_TO_SEER = {          # only cancers have a SEER reference population
    "colorectal": "Colon and Rectum", "colon": "Colon and Rectum",
    "prostate": "Prostate", "lung": "Lung and Bronchus",
    "non-small cell lung": "Lung and Bronchus",
}


def seer_site_for(condition):
    c = (condition or "").lower()
    for k, v in CONDITION_TO_SEER.items():
        if k in c:
            return v
    return None


def run(studies_dir, seer_path=None, out_dir="."):
    ref = seer_src.load(seer_path) if seer_path else None
    recs, detect_rows, ppr_rows, tidy_all = [], [], [], []

    for fn in sorted(os.listdir(studies_dir)):
        if not fn.endswith(".json"):
            continue
        study = json.load(open(os.path.join(studies_dir, fn)))
        pid = study.get("protocolSection", {}).get("identificationModule", {})
        nct = pid.get("nctId") or fn[:-5]
        cond = "; ".join(study.get("protocolSection", {})
                         .get("conditionsModule", {}).get("conditions", []))
        enrol = (study.get("protocolSection", {}).get("designModule", {})
                 .get("enrollmentInfo", {}).get("count"))
        tidy = ctgov.parse_baseline(study, nct)
        tidy_all.append(tidy)
        _, _, rate = ctgov.serious_ae_rate(study)

        rec, shares, known = audit.trial_record(nct, tidy, rate, enrol, cond)
        recs.append(rec)

        d = audit.subgroup_detectability(nct, tidy, rate, known)
        if not d.empty:
            detect_rows.append(d)

        site = seer_site_for(cond)
        if ref is not None and site and shares:
            refsh, _ = seer_src.reference_shares(ref, site)
            p = represent.ppr(shares, refsh)
            p.insert(0, "nct_id", nct); p.insert(1, "seer_site", site.strip())
            ppr_rows.append(p)

    trials = pd.DataFrame(recs)
    det = pd.concat(detect_rows, ignore_index=True) if detect_rows else pd.DataFrame()
    pprs = pd.concat(ppr_rows, ignore_index=True) if ppr_rows else pd.DataFrame()
    tidy = pd.concat(tidy_all, ignore_index=True) if tidy_all else pd.DataFrame()

    os.makedirs(out_dir, exist_ok=True)
    trials.to_csv(os.path.join(out_dir, "trial_reportability.csv"), index=False)
    det.to_csv(os.path.join(out_dir, "subgroup_detectability.csv"), index=False)
    if not pprs.empty:
        pprs.to_csv(os.path.join(out_dir, "representation_ppr.csv"), index=False)
    tidy.to_csv(os.path.join(out_dir, "baseline_tidy.csv"), index=False)
    return trials, det, pprs, tidy


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--studies", required=True)
    ap.add_argument("--seer", default=None)
    ap.add_argument("--out", default=".")
    a = ap.parse_args()
    t, d, p, _ = run(a.studies, a.seer, a.out)
    print(t.to_string(index=False))
