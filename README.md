# geneven_pipeline

A detectability instrument over the public drug-approval record. It asks, for
each race subgroup in each trial: **what effect was this trial large enough to
have seen?** An underpowered subgroup returns "undetermined", never a clean null.

## Run

```bash
pip install pandas numpy scipy openpyxl        # psycopg2-binary for the AACT path
python -m geneven_pipeline.validate            # 13 self-tests, all must pass
python -m geneven_pipeline.cli --studies <dir-of-ctgov-json> \
                               --seer corrected_seer_export.xlsx --out results/
```

## Against your AACT copy

`sources/ctgov.py` and `sources/aact.py` emit the same tidy frame, so nothing
downstream changes:

```python
import psycopg2
from geneven_pipeline.sources import aact
conn = psycopg2.connect(host="aact-db.ctti-clinicaltrials.org", dbname="aact", ...)
print(aact.resolve_label_columns(conn))        # check this first
tidy = aact.extract(conn, ["NCT04737187", ...])
```

`resolve_label_columns` probes your snapshot rather than trusting a hard-coded
column role. **Run it and look at the answer before you trust a batch run.**

## Layout

| file | what it holds |
|---|---|
| `config.py` | every threshold, category list and label map |
| `harmonize.py` | measure classification and label -> OMB category |
| `sources/ctgov.py` | ClinicalTrials.gov API v2 -> tidy baseline counts |
| `sources/aact.py` | AACT PostgreSQL -> the same tidy frame |
| `sources/aact_flatfile.py` | the AACT pipe-delimited export -> the same tidy frame |
| `sources/seer.py` | SEER incidence as the reference population |
| `sources/pharmgkb.py` | corpus selector: drugs with level 1A/1B evidence |
| `sources/faers.py` | what the post-marketing record can stratify by |
| `detect.py` | power, MDRR, minimum detectable difference, exposure ratio |
| `represent.py` | participation-to-prevalence ratio |
| `audit.py` | one record per trial, one row per subgroup |
| `validate.py` | the self-tests |
| `cli.py` | end to end |

## From the AACT flat-file export

No database needed. Point it at the unzipped `.txt` bundle:

```python
from geneven_pipeline.sources import aact_flatfile as AF
raw  = AF.scan("/path/to/aact_export", nct_ids=my_corpus)   # streams, low memory
tidy = AF.tidy(raw["race"], raw["counts"], raw["groups"])
```

Column roles are confirmed against the export, not assumed: `title` is the
measure name, `category` the row label, and `classification` either the label
(Customized form) or a stratum name when `category` is also filled.

## The six verdict states

`supported`, `limited`, `undetermined_too_few_subjects`,
`undetermined_too_few_events`, `undetermined_no_comparator`,
`undetermined_not_closable`. The last is the one a naive engine omits: it would
otherwise emit an enrolment target no trial could ever meet.
