# MR-Rank and stableMR: replication materials

Companion materials for **Assessing Scientific Papers and Venues in Academic Networks using Temporal Decay Variants** (manuscript algorithms-4612897).

The study compares exponential and logarithmic time decay, two fixed parameter pairs, and a temporal hybrid using the publication-year percentile of original MR-Rank. The hybrid is not the standalone stableMR algorithm.

## Files
- `MR_Rank_Final_Executed.ipynb`: original executed notebook with saved outputs, including the full network, held-out and supplementary comparisons.
- `StableMR_Reviewer_Audit.ipynb`: additional archived diagnostic notebook.
- `prepare.py`: downloads and preprocesses original source datasets.
- `evaluate.py`: co-ranking, validation, time-split evaluation, and bootstrap.
- `comparators.py`, `learned_sensitivity.py`, `acl_evaluation.py`: supplementary analyses.
- `archived_results/`: original numerical outputs (unchanged).
- `verification/`: fresh run logs and comparison status.
- `verify.py`: dataset-specific reproducibility check against archived CSVs.
- `Business.npz`: processed Business graph (CC BY 4.0, see attribution below).
- `sem.npz`: archived processed SUSdblp-sem graph (CC BY 4.0; 660 papers, 692 edges).

## Reproduce
Use a Python environment with the pinned dependencies:
```sh
python -m venv .venv
# Activate .venv for your operating system.
python -m pip install -r requirements.txt
python verify.py Business
```
The verification script writes regenerated CSVs to `regenerated/` and compares them with archived tables using an absolute tolerance of 1e-12.

For HEP-PH, download the two GZIP files from https://snap.stanford.edu/data/cit-HepPh.html and run:
```sh
python verify.py HepPh --edges cit-HepPh.txt.gz --dates cit-HepPh-dates.txt.gz --save-graph
```
The included seminal graph can be checked immediately using `python verify.py sem`. To reconstruct all three primary graphs from their providers, run `python prepare.py` (requires external download access). The original CLI commands `python evaluate.py`, `python comparators.py` and `python learned_sensitivity.py` write outputs in the repository root; archived CSVs remain in a separate folder.

For the supplementary ACL analysis, obtain the processed citation TSV from the source identified in the executed notebook (https://sites.google.com/view/xiaoruijiang/research/software_and_datasets). Run `python acl_evaluation.py /path/to/acl.tsv`. The output columns are cutoff, validation weight, original AUC, baseline AUC, hybrid AUC, and lower/upper paired 95% bootstrap interval endpoints for hybrid minus baseline. The notebook also contains the standalone and venue-label shuffle analyses, pooled SUSdblp and publication-year sensitivity.

## Interpretation
The study evaluates agreement with observed citation counts and prediction of subsequent citations, not directly measured scientific quality. The hybrid adds to the temporal baseline on Business, but this gain is not universal. The HEP-PH 1995 hybrid result is unavailable because the validation fit failed. The test windows overlap, AUC was adopted during development, and the bootstrap resamples papers with scores fixed. Columns called `auc_diff` and `spearman_diff` in archived interval CSVs are bootstrap means; manuscript point differences are calculated from the observed scores, before rounding.

## Data attribution and access
**Business:** Leibao Zhang, Yanli Fan, Wenyu Zhang, Dejian Yu, Shuai Zhang (2018), *Measuring Scientific Prestige of Papers with Time-Aware Mutual Reinforcement Ranking Model*, version 2, https://doi.org/10.6084/m9.figshare.5830320.v2. The original records are licensed under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). The included numeric derivative maps identifiers, uses tid as citing and sid as cited, and removes one duplicate citation pair. Provider metadata is included in `Business_Figshare_record.json`.

**HEP-PH:** Stanford Network Analysis Project, https://snap.stanford.edu/data/cit-HepPh.html. The recorded-date subset is used for the principal convergence/ranking analysis; the complete graph used in the prospective evaluation supplements recorded dates with years encoded in the arXiv IDs.

**SUSdblp:** Christin Katharina Kreutz, Premtim Sahitaj and Ralf Schenkel (2020), *SUSdblp Dataset for Classification of Seminal, Uninfluential and Survey Publications*, https://doi.org/10.5281/zenodo.3693939. CC BY 4.0. The included derivative contains publication years, venue labels derived from DBLP keys, numeric endpoints and deduplicated internal citation links for the seminal subset. The full source is not included.

**ACL:** processed ACL Anthology Network source above. The ACL experiment uses five historical collection families as venue labels and internal citation links.

Third-party raw data are not redistributed; only the attributed Business and SUSdblp-sem numeric derivatives are included; download them from their providers under their respective terms. No code license is asserted here; the authors should choose one before offering reuse rights.
