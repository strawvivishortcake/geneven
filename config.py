"""Every tunable in one place. Nothing downstream hard-codes a threshold."""

ALPHA = 0.05            # two-sided
POWER = 0.80            # target power for minimum-detectable quantities
MIN_SUBGROUP_N = 20     # below this, report "undetermined" rather than a null
MIN_EXPECTED_EVENTS = 5 # expected events in the subgroup at the reference effect
REFERENCE_RR = 2.0      # effect size the sufficiency gate is evaluated at

# Verdict bands on the minimum detectable relative risk (MDRR).
MDRR_SUPPORTED = 2.0    # MDRR <= this: the trial could have seen a real difference
MDRR_LIMITED   = 6.0    # between: weak; above: undetermined

# Canonical OMB race categories, and origin kept separate from race.
RACE_CANON = ["WHITE", "BLACK", "ASIAN", "NHOPI", "AIAN", "MENA", "MULTIPLE",
              "OTHER", "UNKNOWN", "NOT_PERMITTED"]
ETH_CANON  = ["HISPANIC", "NOT_HISPANIC", "ETH_UNKNOWN"]

# Categories excluded from the *denominator* when computing shares.
# Excluded from the denominator when computing shares. NOT_PERMITTED is kept
# separate from UNKNOWN on purpose: some jurisdictions forbid collecting race,
# so those participants are not a reporting failure by the sponsor.
NOT_KNOWN = {"UNKNOWN", "ETH_UNKNOWN", "NOT_PERMITTED"}

# Trial race label -> canonical. Keys are normalized (lowercase, punctuation
# stripped, whitespace collapsed) by harmonize.normalize().
RACE_LABEL_MAP = {
    "white": "WHITE", "caucasian": "WHITE", "white or caucasian": "WHITE",
    "white caucasian": "WHITE",
    "black": "BLACK", "black or african american": "BLACK",
    "african american": "BLACK", "black african american": "BLACK",
    "asian": "ASIAN", "japanese": "ASIAN", "chinese": "ASIAN", "korean": "ASIAN",
    "south asian": "ASIAN", "east asian": "ASIAN", "indian": "ASIAN",
    "native hawaiian or other pacific islander": "NHOPI",
    "native hawaiian or pacific islander": "NHOPI",
    "pacific islander": "NHOPI", "native hawaiian": "NHOPI",
    "american indian or alaska native": "AIAN", "american indian": "AIAN",
    "alaska native": "AIAN", "native american": "AIAN",
    "more than one race": "MULTIPLE", "multiracial": "MULTIPLE",
    "multiple": "MULTIPLE", "mixed": "MULTIPLE", "multiple races": "MULTIPLE",
    "multi racial": "MULTIPLE", "multi race": "MULTIPLE",
    "more than 1 race": "MULTIPLE", "two or more races": "MULTIPLE",
    "middle eastern or north african": "MENA", "middle eastern": "MENA",
    "north african": "MENA",
    "not permitted": "NOT_PERMITTED",
    "not allowed to ask per local regulations": "NOT_PERMITTED",
    "not collected per local regulations": "NOT_PERMITTED",
    "prohibited by local regulations": "NOT_PERMITTED",
    "prefer not to answer": "UNKNOWN", "no response": "UNKNOWN",
    "not specified": "UNKNOWN", "not provided specified": "UNKNOWN",
    "none of the above": "UNKNOWN", "declined to answer": "UNKNOWN",
    "oriental": "ASIAN",
    "other": "OTHER", "aborigine": "OTHER", "aboriginal": "OTHER",
    "unknown": "UNKNOWN", "not reported": "UNKNOWN",
    "unknown or not reported": "UNKNOWN", "missing": "UNKNOWN",
    "not collected": "UNKNOWN", "unknown not reported": "UNKNOWN",
}

ETH_LABEL_MAP = {
    "hispanic or latino": "HISPANIC", "hispanic": "HISPANIC", "latino": "HISPANIC",
    "hispanic latino": "HISPANIC",
    "not hispanic or latino": "NOT_HISPANIC", "non hispanic": "NOT_HISPANIC",
    "not hispanic": "NOT_HISPANIC", "not hispanic latino": "NOT_HISPANIC",
    "unknown or not reported": "ETH_UNKNOWN", "unknown": "ETH_UNKNOWN",
    "not reported": "ETH_UNKNOWN", "missing": "ETH_UNKNOWN",
}

# Labels that, appearing inside a RACE measure, mean race and Hispanic origin
# were reported in one mutually exclusive list. Those counts cannot be split.
CONFLATING_LABELS = {"HISPANIC", "NOT_HISPANIC"}

# SEER reference columns -> which trial canon they correspond to. SEER
# cross-classifies race BY origin; trial race does not. Mapping is therefore
# only valid when the trial reports ethnicity separately AND Hispanic share is
# small, or when the user accepts the approximation. represent.py enforces this.
SEER_TO_CANON = {
    "Non-Hispanic White": "WHITE",
    "Non-Hispanic Black": "BLACK",
    "Non-Hispanic American Indian/Alaska Native": "AIAN",
    "Non-Hispanic Asian or Pacific Islander": "ASIAN+NHOPI",
    "Hispanic (All Races)": "HISPANIC",
    "Non-Hispanic Unknown Race": "UNKNOWN",
}
