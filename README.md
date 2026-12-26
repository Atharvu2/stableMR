# Assessing Scientific Papers and Venues in Academic Networks using Temporal Decay Variants

Ramya D Shetty, Atharv Upadhyaya, Rashmi M, Rashmi Naveen Raj, and Vasudeva

This repository contains the implementation, experimental notebook and numerical results associated with the study. Four MR-Rank configurations are evaluated using exponential and logarithmic temporal weighting and two fixed parameter pairs. The paper-level temporal hybrid is evaluated separately against citation-based and temporal baselines.

## Repository contents

| File | Description |
| --- | --- |
| `stableMR_Experiments.ipynb` | Experimental notebook and recorded outputs |
| `prepare.py` | Dataset acquisition and preprocessing |
| `evaluate.py` | Co-ranking, temporal evaluation and bootstrap analysis |
| `comparators.py` | PageRank and CiteRank comparisons |
| `acl_evaluation.py` | ACL temporal hybrid evaluation |
| `check_results.py` | Numerical comparison against supplied result tables |
| `results/` | Scores, paired intervals, comparator results and validation settings |

## Datasets

- **Business and Accounting:** Zhang et al. (2018), [Figshare, version 2](https://doi.org/10.6084/m9.figshare.5830320.v2). The included numeric graph uses the citing-to-cited direction and removes one duplicate link. Source data and the derivative are attributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- **HEP-PH:** [Stanford Network Analysis Project](https://snap.stanford.edu/data/cit-HepPh.html). The convergence analysis uses the recorded-date subset; the complete prospective graph supplements missing submission dates with years encoded in paper identifiers.
- **SUSdblp:** Kreutz, Sahitaj and Schenkel (2020), [Zenodo](https://doi.org/10.5281/zenodo.3693939), CC BY 4.0. The included seminal-subset graph stores numeric endpoints, years and venue labels.
- **ACL:** [Processed ACL Anthology Network](https://sites.google.com/view/xiaoruijiang/research/software_and_datasets). The analysis uses five historical collection families and their internal citation links.

Raw third-party datasets are obtained from their respective providers.

## Execution

```bash
pip install -r requirements.txt
python check_results.py Business
python check_results.py sem
```

The main notebook acquires the remaining source files and contains the full experimental sequence. To evaluate HEP-PH from the SNAP edge and date files:

```bash
python check_results.py HepPh --edges cit-HepPh.txt.gz --dates cit-HepPh-dates.txt.gz --save-graph
```

The prospective evaluation uses three-year citation windows and 500 paired bootstrap resamples. The hybrid at the 1995 HEP-PH cutoff is unavailable because the validation fit did not converge. Citation agreement and future citation prediction are distinct outcomes; neither directly measures scientific quality. The reported hybrid gains depend on the collection.
