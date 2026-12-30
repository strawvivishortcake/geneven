"""Detectability: what effect a trial was large enough to have seen.

Every quantity here answers the question BEFORE a test is run, which is the
point: an underpowered subgroup should return "undetermined", not a clean null.

Comparison modelled is subgroup vs ALL OTHER ENROLLEES (very unequal groups),
not treated vs untreated inside the subgroup.
"""
import numpy as np
from scipy.stats import norm
from . import config


def cohens_h(p1, p2):
    """Arcsine effect size for two proportions."""
    return 2.0 * (np.arcsin(np.sqrt(p2)) - np.arcsin(np.sqrt(p1)))


def power_two_proportions(n1, n2, p1, p2, alpha=config.ALPHA):
    """Two-sided normal-approximation power. Matches statsmodels
    zt_ind_solve_power with the arcsine effect size."""
    if min(n1, n2) <= 0:
        return 0.0
    nc = abs(cohens_h(p1, p2)) / np.sqrt(1.0 / n1 + 1.0 / n2)
    z = norm.ppf(1 - alpha / 2)
    return float(norm.cdf(nc - z) + norm.cdf(-nc - z))


def power_at_rr(n_sub, n_rest, baseline_rate, rr, alpha=config.ALPHA):
    p2 = min(baseline_rate * rr, 0.999999)
    return power_two_proportions(n_sub, n_rest, baseline_rate, p2, alpha)


def min_detectable_rr(n_sub, n_rest, baseline_rate,
                      power=config.POWER, alpha=config.ALPHA):
    """Smallest relative risk detectable at `power`. np.inf when no RR up to
    the ceiling (rate 1.0) reaches it -- the "not closable" state."""
    if min(n_sub, n_rest) <= 0 or not (0 < baseline_rate < 1):
        return np.inf
    hi = 1.0 / baseline_rate
    if power_at_rr(n_sub, n_rest, baseline_rate, hi, alpha) < power:
        return np.inf
    lo = 1.0
    for _ in range(80):   # 80 halvings reach float precision
        mid = 0.5 * (lo + hi)
        if power_at_rr(n_sub, n_rest, baseline_rate, mid, alpha) < power:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def min_detectable_difference(n_sub, n_rest, baseline_rate,
                              power=config.POWER, alpha=config.ALPHA, mdrr=None):
    """Smallest absolute difference in proportions (percentage points/100).
    Pass `mdrr` when it is already known, to avoid a second bisection."""
    rr = mdrr if mdrr is not None else min_detectable_rr(
        n_sub, n_rest, baseline_rate, power, alpha)
    if not np.isfinite(rr):
        return np.inf
    return baseline_rate * rr - baseline_rate


def required_n_subgroup(n_rest, baseline_rate, rr,
                        power=config.POWER, alpha=config.ALPHA):
    """Subgroup size needed to detect `rr`. np.inf if unreachable at any size
    because the rest-of-trial group is itself the binding constraint."""
    # n_rest == 0 means the subgroup IS the whole known population: there is
    # nobody to compare it with, so no enrolment closes the gap.
    if n_rest is None or n_rest <= 0:
        return np.inf
    p2 = min(baseline_rate * rr, 0.999999)
    h = abs(cohens_h(baseline_rate, p2))
    if h == 0:
        return np.inf
    need = (h / (norm.ppf(1 - alpha / 2) + norm.ppf(power))) ** 2
    inv = need - 1.0 / n_rest
    return np.inf if inv <= 0 else 1.0 / inv


# ---- exposure (PK) side: log-normal AUC/Cmax ratios ----

def min_detectable_exposure_ratio(n_sub, n_rest, cv,
                                  power=config.POWER, alpha=config.ALPHA):
    """Smallest geometric-mean exposure ratio detectable, given between-subject
    CV. sigma on the log scale is sqrt(ln(1+CV^2))."""
    if min(n_sub, n_rest) <= 0:
        return np.inf
    sigma = np.sqrt(np.log(1.0 + cv ** 2))
    delta = ((norm.ppf(1 - alpha / 2) + norm.ppf(power)) * sigma
             * np.sqrt(1.0 / n_sub + 1.0 / n_rest))
    return float(np.exp(delta))


def required_n_exposure(n_rest, cv, ratio,
                        power=config.POWER, alpha=config.ALPHA):
    if n_rest is None or n_rest <= 0:
        return np.inf
    sigma = np.sqrt(np.log(1.0 + cv ** 2))
    need = (np.log(ratio) / ((norm.ppf(1 - alpha / 2) + norm.ppf(power)) * sigma)) ** 2
    inv = need - 1.0 / n_rest
    return np.inf if inv <= 0 else 1.0 / inv


# ---- the sufficiency gate ----

def verdict(n_sub, n_rest, baseline_rate, mdrr=None):
    """Six states. 'undetermined_not_closable' is the one a naive engine
    omits: it would otherwise emit an impossible enrolment target."""
    if n_sub is None or n_sub < config.MIN_SUBGROUP_N:
        return "undetermined_too_few_subjects"
    if n_rest is None or n_rest <= 0:
        return "undetermined_no_comparator"
    if baseline_rate is None or not (0 < baseline_rate < 1):
        return "undetermined_no_baseline_rate"
    expected = n_sub * baseline_rate * config.REFERENCE_RR
    if expected < config.MIN_EXPECTED_EVENTS:
        n_need = required_n_subgroup(n_rest, baseline_rate, config.REFERENCE_RR)
        return ("undetermined_not_closable" if not np.isfinite(n_need)
                else "undetermined_too_few_events")
    m = min_detectable_rr(n_sub, n_rest, baseline_rate) if mdrr is None else mdrr
    if not np.isfinite(m):
        return "undetermined_not_closable"
    if m <= config.MDRR_SUPPORTED:
        return "supported"
    if m <= config.MDRR_LIMITED:
        return "limited"
    return "undetermined_underpowered"
