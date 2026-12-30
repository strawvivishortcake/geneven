"""Classify a baseline measure and map its labels to canonical categories.

The hard part is not the statistics. It is that sponsors report race under
inconsistent measure titles with free-text category labels, and that in the
non-standard ("Customized") form the label sits one level up in the data
structure, where a naive parser finds an empty string.
"""
import re
from . import config


def normalize(label):
    if label is None:
        return ""
    s = str(label).lower().strip()
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


# Token rules run before any substring matching. Word order defeats substring
# matching: "Indian (American)" does not contain "american indian", so without
# these it falls through to ASIAN.
TOKEN_RULES = [
    ({"indian"}, {"american", "alaska", "alaskan", "native"}, "AIAN"),
    ({"islander"}, {"pacific", "hawaiian"}, "NHOPI"),
    ({"hawaiian"}, set(), "NHOPI"),
]


def _token_rule(tokens):
    for need, context, canon in TOKEN_RULES:
        if need <= tokens and (not context or tokens & context):
            return canon
    return None


def map_label(label, kind):
    """kind in {'RACE','ETHNICITY'}. Returns (canonical, matched_bool)."""
    s = normalize(label)
    if not s:
        return "UNMAPPED", False
    # Try the kind's own table first, then the other: customized race measures
    # routinely contain Hispanic/Latino rows.
    first, second = ((config.RACE_LABEL_MAP, config.ETH_LABEL_MAP) if kind == "RACE"
                     else (config.ETH_LABEL_MAP, config.RACE_LABEL_MAP))
    for table in (first, second):
        if s in table:
            return table[s], True
    rule = _token_rule(set(s.split()))
    if rule:
        return rule, True
    # Substring fallback, longest key first: "american indian" must be tried
    # before "indian", or AIAN labels are silently mapped to ASIAN.
    for table in (first, second):
        for k in sorted(table, key=len, reverse=True):
            if k in s or (len(s) >= 4 and s in k):
                return table[k], True
    return "UNMAPPED", False


def classify_measure(title, labels):
    """Decide what a baseline measure actually reports.

    Returns (kind, standard, conflated).
      kind      : 'RACE' | 'ETHNICITY' | 'OTHER'
      standard  : the measure used the NIH/OMB template title
      conflated : race and Hispanic origin share one mutually exclusive list
    """
    t = normalize(title)
    if "race nih omb" in t:
        return "RACE", True, False
    if "ethnicity nih omb" in t:
        return "ETHNICITY", True, False
    if "race" not in t and "ethnic" not in t:
        return "OTHER", False, False

    # Customized: let the labels decide.
    race_hits = eth_hits = 0
    for lb in labels:
        c, ok = map_label(lb, "RACE")
        if not ok:
            continue
        if c in config.CONFLATING_LABELS:
            eth_hits += 1
        elif c in config.RACE_CANON and c != "UNKNOWN":
            race_hits += 1
    if race_hits and eth_hits:
        return "RACE", False, True
    if eth_hits and not race_hits:
        return "ETHNICITY", False, False
    if race_hits:
        return "RACE", False, False
    return "OTHER", False, False
