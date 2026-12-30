"""Assemble one record per trial: what the public record can and cannot say."""
import numpy as np
import pandas as pd
from . import config, detect, represent


def trial_record(nct_id, tidy, baseline_rate, enrollment=None, condition=None):
    rec = {"nct_id": nct_id, "condition": condition, "enrollment": enrollment,
           "baseline_event_rate": baseline_rate}
    race = tidy[(tidy["kind"] == "RACE") & tidy["is_total"]]
    rec["reports_race"] = not race.empty
    rec["reports_ethnicity"] = bool(((tidy["kind"] == "ETHNICITY")
                                     & tidy["is_total"]).any())
    rec["standard_titles"] = bool(tidy["standard"].all()) if not tidy.empty else None
    rec["conflated"] = bool(tidy["conflated"].any()) if not tidy.empty else None
    shares, unk, known = represent.known_shares(tidy, "RACE")
    rec["baseline_total"] = float(race["n"].sum()) if not race.empty else None
    rec["unknown_race_share"] = unk
    rec["known_race_n"] = known
    rec["issues"] = "; ".join(represent.comparability_warning(tidy))
    return rec, shares, known


def subgroup_detectability(nct_id, tidy, baseline_rate, known_n):
    """One row per race subgroup: size, power, MDRR, verdict."""
    race = tidy[(tidy["kind"] == "RACE") & tidy["is_total"]]
    if race.empty or known_n in (None, 0):
        return pd.DataFrame()
    g = race.groupby("canonical")["n"].sum()
    out = []
    for cat, n_sub in g.items():
        if cat in config.NOT_KNOWN:
            continue
        n_rest = known_n - n_sub
        row = {"nct_id": nct_id, "subgroup": cat, "n_subgroup": float(n_sub),
               "n_rest": float(n_rest), "share": float(n_sub / known_n),
               "baseline_event_rate": baseline_rate}
        if baseline_rate and 0 < baseline_rate < 1 and n_sub > 0 and n_rest > 0:
            row["expected_events"] = n_sub * baseline_rate
            row["power_at_rr2"] = detect.power_at_rr(
                n_sub, n_rest, baseline_rate, config.REFERENCE_RR)
            mdrr = detect.min_detectable_rr(n_sub, n_rest, baseline_rate)
            row["mdrr"] = mdrr
            row["mdd_pp"] = detect.min_detectable_difference(
                n_sub, n_rest, baseline_rate, mdrr=mdrr) * 100
            row["n_needed_for_rr2"] = detect.required_n_subgroup(
                n_rest, baseline_rate, config.REFERENCE_RR)
            row["mder_cv40"] = detect.min_detectable_exposure_ratio(n_sub, n_rest, 0.40)
            row["verdict"] = detect.verdict(n_sub, n_rest, baseline_rate, mdrr)
        else:
            row["verdict"] = detect.verdict(n_sub, n_rest, baseline_rate)
        out.append(row)
    return pd.DataFrame(out)
