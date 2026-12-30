"""Self-tests. Each one pins a defect that silently corrupts results.

Run:  python -m geneven_pipeline.validate
"""
import numpy as np
import pandas as pd
from . import config, detect, represent, harmonize
from .sources import ctgov, aact, aact_flatfile

RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append({"test": name, "pass": bool(ok), "detail": detail})
    return ok


# ---------------------------------------------------------------- V1
def v1_arm_double_count():
    """Baseline rows exist per arm AND for the overall group. Summing without
    filtering inflates every count by the number of arms."""
    meas = pd.DataFrame([
        dict(nct_id="T1", measure_title="Race (NIH/OMB)", raw_label=lab,
             ctgov_group_code=g, group_title=t, param_type="Count of Participants", n=v)
        for lab, vals in [("White", {"BG000": 80, "BG001": 78, "BG002": 158}),
                          ("Black or African American",
                           {"BG000": 20, "BG001": 22, "BG002": 42})]
        for (g, t), v in zip([("BG000", "Arm A"), ("BG001", "Arm B"), ("BG002", "Total")],
                             vals.values())])
    cnts = pd.DataFrame([dict(nct_id="T1", ctgov_group_code=g, group_denom=d)
                         for g, d in [("BG000", 100), ("BG001", 100), ("BG002", 200)]])
    tidy = aact.tidy_from_frames(meas, cnts)
    naive = tidy[tidy["canonical"] == "WHITE"]["n"].sum()          # 80+78+158
    corrected = tidy[(tidy["canonical"] == "WHITE") & tidy["is_total"]]["n"].sum()
    return check("V1 arm double-count removed",
                 corrected == 158 and naive == 316,
                 f"naive={naive:.0f} (2x) corrected={corrected:.0f}")


# ---------------------------------------------------------------- V2
def v2_customized_label_resolution():
    """In customized measures the label sits on the parent class and
    category['title'] is null. Reading only category['title'] loses every label."""
    study = {"protocolSection": {"identificationModule": {"nctId": "T2"}},
             "resultsSection": {"baselineCharacteristicsModule": {
                 "groups": [{"id": "BG000", "title": "Arm"},
                            {"id": "BG001", "title": "Total"}],
                 "denoms": [{"units": "Participants",
                             "counts": [{"groupId": "BG000", "value": "50"},
                                        {"groupId": "BG001", "value": "50"}]}],
                 "measures": [{"title": "Race/Ethnicity, Customized",
                               "paramType": "NUMBER",
                               "classes": [
                     {"title": "White or Caucasian", "categories": [
                         {"title": None, "measurements": [
                             {"groupId": "BG000", "value": "45"},
                             {"groupId": "BG001", "value": "45"}]}]},
                     {"title": "Black or African American", "categories": [
                         {"title": None, "measurements": [
                             {"groupId": "BG000", "value": "5"},
                             {"groupId": "BG001", "value": "5"}]}]}]}]}}}
    tidy = ctgov.parse_baseline(study)
    labs = set(tidy["canonical"])
    naive = {(c or {}).get("title")
             for m in study["resultsSection"]["baselineCharacteristicsModule"]["measures"]
             for cl in m["classes"] for c in cl["categories"]}
    return check("V2 customized labels resolved from parent class",
                 labs == {"WHITE", "BLACK"} and naive == {None},
                 f"resolved={sorted(labs)} naive_would_give={naive}")


# ---------------------------------------------------------------- V3
def v3_power_reference():
    """Power must match the closed form at a hand-checked point."""
    from scipy.stats import norm
    n1, n2, p1, rr = 100, 900, 0.10, 2.0
    h = abs(detect.cohens_h(p1, p1 * rr))
    nc = h / np.sqrt(1 / n1 + 1 / n2)
    want = norm.cdf(nc - norm.ppf(0.975)) + norm.cdf(-nc - norm.ppf(0.975))
    got = detect.power_at_rr(n1, n2, p1, rr)
    return check("V3 power matches closed form", abs(got - want) < 1e-12,
                 f"power={got:.4f}")


# ---------------------------------------------------------------- V4
def v4_mdrr_roundtrip():
    """Power evaluated at the MDRR must equal the target power, and MDRR must
    fall as the subgroup grows."""
    m = detect.min_detectable_rr(100, 900, 0.10)
    back = detect.power_at_rr(100, 900, 0.10, m)
    seq = [detect.min_detectable_rr(n, 900, 0.10) for n in (25, 50, 100, 200)]
    return check("V4 MDRR round-trips and is monotone",
                 abs(back - config.POWER) < 1e-6 and all(np.diff(seq) < 0),
                 f"mdrr={m:.3f} power_back={back:.4f} seq={[round(x,2) for x in seq]}")


# ---------------------------------------------------------------- V5
def v5_known_denominator():
    """Unknown/Not Reported must be tracked separately, never in the
    denominator (which deflates every group's share)."""
    tidy = pd.DataFrame([
        dict(nct_id="T5", measure_title="Race (NIH/OMB)", kind="RACE",
             standard=True, conflated=False, group_id="BG000",
             group_title="Total", is_total=True, raw_label=l, canonical=c,
             n=v, group_denom=100.0)
        for l, c, v in [("White", "WHITE", 60), ("Black", "BLACK", 20),
                        ("Unknown or Not Reported", "UNKNOWN", 20)]])
    shares, unk, known = represent.known_shares(tidy)
    return check("V5 unknown excluded from denominator",
                 known == 80 and abs(shares["WHITE"] - 0.75) < 1e-12
                 and abs(unk - 0.20) < 1e-12,
                 f"known_n={known:.0f} white={shares['WHITE']:.3f} unknown_share={unk:.2f}")


# ---------------------------------------------------------------- V6
def v6_conflation_detected():
    """Hispanic/Latino inside a race list means race and origin cannot be
    separated. It must be flagged, not counted as a race."""
    labs = ["White or Caucasian", "Black or African American", "Asian",
            "Hispanic or Latino"]
    kind, standard, conflated = harmonize.classify_measure(
        "Race/Ethnicity, Customized", labs)
    canon = harmonize.map_label("Hispanic or Latino", "RACE")[0]
    return check("V6 race/origin conflation flagged",
                 kind == "RACE" and conflated and canon == "HISPANIC",
                 f"kind={kind} conflated={conflated} hispanic->{canon}")


# ---------------------------------------------------------------- V7
def v7_exposure_roundtrip():
    """Minimum detectable exposure ratio and required n must invert each other."""
    n = detect.required_n_exposure(1000, 0.40, 1.25)
    r = detect.min_detectable_exposure_ratio(n, 1000, 0.40)
    return check("V7 exposure ratio inverts required n",
                 abs(r - 1.25) < 1e-9 and 23 < n < 25,
                 f"n_required={n:.1f} ratio_back={r:.4f}")


# ---------------------------------------------------------------- V8
def v8_aian_not_asian():
    """'American Indian or Alaska Native' must not fall through to ASIAN."""
    a = harmonize.map_label("American Indian or Alaska Native", "RACE")[0]
    b = harmonize.map_label("Indian (American)", "RACE")[0]
    c = harmonize.map_label("Asian", "RACE")[0]
    return check("V8 AIAN labels not mapped to ASIAN",
                 a == "AIAN" and b == "AIAN" and c == "ASIAN",
                 f"AIAN->{a} 'Indian (American)'->{b} Asian->{c}")


# ---------------------------------------------------------------- V9
def v9_not_closable_state():
    """A rare subgroup with a rare event must return 'not closable', not an
    impossible enrolment target or a clean null."""
    n_sub, n_rest, rate = 38, 1804, 0.00163
    v = detect.verdict(n_sub, n_rest, rate)
    need = detect.required_n_subgroup(n_rest, rate, 2.0)
    return check("V9 infeasible subgroup returns a verdict, not a null",
                 v.startswith("undetermined"),
                 f"verdict={v} n_needed={need:.0f}")


# ---------------------------------------------------------------- V10
def v10_strata_not_summed():
    """One measure reported under two classification strata ("Caregiver Race",
    "Children Race") is two populations, not two categories. Summing them
    roughly doubles the trial."""
    race = pd.DataFrame(
        [dict(nct_id="T10", ctgov_group_code="BG000", classification=s,
              category=c, title="Race (NIH/OMB)",
              param_type="COUNT_OF_PARTICIPANTS", value=v)
         for s, vals in [("Caregiver Race", {"White": 150, "Black": 38}),
                         ("Children Race", {"White": 160, "Black": 42})]
         for c, v in vals.items()])
    counts = pd.DataFrame([dict(nct_id="T10", ctgov_group_code="BG000",
                                scope="overall", units="Participants", count=188)])
    groups = pd.DataFrame([dict(nct_id="T10", ctgov_group_code="BG000",
                                group_title="Total")])
    t = aact_flatfile.tidy(race, counts, groups)
    tot = t["n"].sum()
    kept = set(t["stratum"])
    return check("V10 classification strata resolved, not summed",
                 tot == 188 and kept == {"Caregiver Race"},
                 f"total={tot:.0f} (naive 390) kept={kept}")


# ---------------------------------------------------------------- V11
def v11_no_comparator():
    """A subgroup that is the entire known population has nobody to compare
    with. Real AACT trials do this; the arithmetic must not divide by zero."""
    try:
        need = detect.required_n_subgroup(0, 0.1, 2.0)
        v = detect.verdict(400, 0, 0.1)
        ok = (not np.isfinite(need)) and v == "undetermined_no_comparator"
        detail = f"n_needed={need} verdict={v}"
    except ZeroDivisionError as e:
        ok, detail = False, f"ZeroDivisionError: {e}"
    return check("V11 zero comparator group handled", ok, detail)


# ---------------------------------------------------------------- V12
def v12_not_permitted_is_its_own_state():
    """Some jurisdictions forbid collecting race. Those participants are not a
    sponsor reporting failure and must not be folded into Unknown, nor counted
    as a race in the denominator."""
    a = harmonize.map_label("Not Allowed to Ask Per Local Regulations", "RACE")[0]
    b = harmonize.map_label("Prefer not to answer", "RACE")[0]
    c = harmonize.map_label("Middle Eastern or North African", "RACE")[0]
    tidy = pd.DataFrame([
        dict(nct_id="T12", measure_title="Race (NIH/OMB)", kind="RACE",
             standard=True, conflated=False, group_id="BG000",
             group_title="Total", is_total=True, raw_label=l, canonical=k,
             n=n, group_denom=100.0, stratum="", stratum_ambiguous=False)
        for l, k, n in [("White", "WHITE", 70), ("Black", "BLACK", 20),
                        ("Not Permitted", "NOT_PERMITTED", 10)]])
    shares, unk, known = represent.known_shares(tidy)
    return check("V12 legally prohibited collection kept separate",
                 a == "NOT_PERMITTED" and b == "UNKNOWN" and c == "MENA"
                 and known == 90 and abs(shares["WHITE"] - 70/90) < 1e-12,
                 f"not-permitted->{a} prefer-not->{b} MENA->{c} known_n={known:.0f}")


# ---------------------------------------------------------------- V13
def v13_single_group_is_total():
    """A one-group baseline is its own total. Requiring another group to sum
    against silently drops the trial."""
    one = ctgov.identify_total_group({"BG000": 50.0}, {"BG000": "All patients"})
    many = ctgov.identify_total_group(
        {"BG000": 25.0, "BG001": 25.0, "BG002": 50.0},
        {"BG000": "A", "BG001": "B", "BG002": "Total"})
    return check("V13 single-group baseline is its own total",
                 one == "BG000" and many == "BG002",
                 f"one_group->{one} three_groups->{many}")


def run_all(verbose=True):
    RESULTS.clear()
    for f in (v1_arm_double_count, v2_customized_label_resolution,
              v3_power_reference, v4_mdrr_roundtrip, v5_known_denominator,
              v6_conflation_detected, v7_exposure_roundtrip,
              v8_aian_not_asian, v9_not_closable_state,
              v10_strata_not_summed, v11_no_comparator,
              v12_not_permitted_is_its_own_state,
              v13_single_group_is_total):
        f()
    df = pd.DataFrame(RESULTS)
    if verbose:
        for _, r in df.iterrows():
            print(f"  [{'PASS' if r['pass'] else 'FAIL'}] {r['test']:52s} {r['detail']}")
        print(f"  {int(df['pass'].sum())}/{len(df)} passed")
    return df


if __name__ == "__main__":
    run_all()
