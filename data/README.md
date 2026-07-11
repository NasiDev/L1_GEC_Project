# Data Provenance

Raw and processed data files are **not** committed to this repository (see `.gitignore`)
per the FCE Public Corpus's research-use license, and to keep the repository lightweight.
This document is the single source of truth for obtaining and verifying the exact dataset
used in all reported results (ADR 0002).

## Source

- **Corpus:** FCE Public Corpus
- **Citation:** Yannakoudakis, H., Briscoe, T., & Medlock, B. (2011). *A New Dataset and
  Method for Automatically Grading ESOL Texts.* Proceedings of ACL 2011.
- **License:** Free for research use.
- **Subset used:** Turkish L1 subset only, for the current implementation (see
  `configs/l1_profiles/turkish.yaml`).

## Obtaining the Data

1. Download the FCE Public Corpus from its official distribution point (linked from the
   paper above or the corpus's official release page — verify the current URL at download
   time, as distribution links can move).
2. **Before running the full pipeline**, verify this repo's XML parsing assumptions against
   your actual downloaded file:
   ```bash
   python -m l1_gec.data.fce_loader path/to/one_real_file.xml
   ```
   This prints every tag name found in that file. Compare the output against the
   `_LANGUAGE_TAG` / `_ERROR_TAG` / `_INCORRECT_TAG` / `_CORRECT_TAG` constants at the top
   of `src/l1_gec/data/fce_loader.py`. This step exists because the parser's tag-name
   assumptions were based on the documented CLC error-coding scheme (Nicholls, 2003) and
   public descriptions of this corpus, not a direct inspection of the licensed file itself
   — see the module docstring in `fce_loader.py` for the full rationale.
3. If the tags match, load the Turkish subset directly:
   ```python
   from l1_gec.data.fce_loader import FCECorpusLoader

   loader = FCECorpusLoader(
       source_path="path/to/fce_corpus_directory",
       l1_code="tur",
       l1_name_in_corpus="Turkish",  # confirm this exact string via step 2 above
   )
   records = loader.load()
   ```
   If the tags don't match, update the four `_TAG` constants in `fce_loader.py` to match
   your file — no other module needs to change, since everything downstream depends only
   on the corpus-agnostic `LearnerRecord` schema.

## Verifying You Have the Correct Data

Once you've loaded the real corpus, compute and record its checksum here so future runs
(and anyone reproducing this work) can confirm they have byte-identical data:

```python
loader.validate_checksum("<checksum recorded below>")
```

```
Expected checksum: <TO BE POPULATED once the real corpus is downloaded and loaded —
                    do not treat this placeholder as a verified value>
```

## Why No DVC

See `docs/adr/0002-no-dvc-checksum-versioning.md`.
