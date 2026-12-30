"""Representation against a reference population.

Participation-to-prevalence ratio (PPR) = share of trial participants in a
group / share of the disease population in that group. 0.8-1.2 is the usual
adequacy band. Simpson's diversity index is deliberately absent: it rewards
evenness regardless of the target population, so a trial that perfectly
matches a 90%-White incidence population scores as non-diverse.
"""
import pandas as pd
from . import config


def known_shares(tidy, kind="RACE"):
    """Shares over the KNOWN denominator. Unknown/Not Reported is tracked
    separately, never folded into the denominator (which would deflate every
    group's share)."""
    d = tidy[(tidy["kind"] == kind) & (tidy["is_total"])]
    if d.empty:
        return {}, 0.0, None
    g = d.groupby("canonical")["n"].sum()
    unknown = float(sum(g.get(c, 0.0) for c in config.NOT_KNOWN))
    total = float(g.sum())
    known = total - unknown
    shares = {k: v / known for k, v in g.items()
              if k not in config.NOT_KNOWN and known > 0}
    return shares, (unknown / total if total else None), known


def ppr(trial_shares, reference_shares):
    """PPR per category. ASIAN and NHOPI are summed to match SEER's combined
    Asian-or-Pacific-Islander category."""
    ts = dict(trial_shares)
    if "ASIAN+NHOPI" in reference_shares:
        ts["ASIAN+NHOPI"] = ts.pop("ASIAN", 0.0) + ts.pop("NHOPI", 0.0)
    rows = []
    for cat, ref in reference_shares.items():
        obs = ts.get(cat)
        rows.append(dict(category=cat, trial_share=obs, reference_share=ref,
                         ppr=(obs / ref if (obs is not None and ref) else None)))
    return pd.DataFrame(rows)


def comparability_warning(tidy):
    """SEER cross-classifies race BY Hispanic origin; trial race does not.
    Say when the comparison is not clean."""
    issues = []
    if tidy.empty:
        return ["no race or ethnicity reported at all"]
    if bool(tidy["conflated"].any()):
        issues.append("race and Hispanic origin reported in one mutually "
                      "exclusive list; shares cannot be cross-classified")
    if not bool((tidy["kind"] == "ETHNICITY").any()):
        issues.append("no separate ethnicity measure; trial 'White' cannot be "
                      "aligned to SEER 'Non-Hispanic White'")
    if not bool(tidy["standard"].all()):
        issues.append("at least one measure used a non-standard title and "
                      "free-text category labels")
    return issues
