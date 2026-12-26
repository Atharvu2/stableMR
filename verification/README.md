# Re-execution audit (26 December 2026)

Environment: NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0, matching the archived requirements.

Freshly reproduced:
- Business, from the archived 8,859-node/11,013-edge numeric graph: all four convergence and reference rank correlations, the 35-point grid (25 convergent), reversed grid (11 convergent), standalone future-citation AUC, all held-out score and interval CSVs. Maximum absolute CSV differences below 1e-16.
- HEP-PH, from the original uploaded SNAP edges and dates files: recorded-date subset (30,561 nodes, 347,327 links), four convergence and rank correlations, all held-out score and interval CSVs for the complete graph. Maximum absolute CSV differences below 1e-16. The failed 1992 validation fit was reproduced.
- SUSdblp-sem, from a matching archived numeric graph recovered from two saved revision packages: all held-out score and interval CSVs, maximum absolute differences below 1e-16. The original Zenodo download returned HTTP 403 in this environment, so fresh raw-to-graph preprocessing was not verified.
- ACL, from a newly downloaded processed source TSV: all three hybrid AUCs, paired confidence intervals, four standalone variants, venue-label shuffle controls, node and edge count. Values match the archived output.

- PageRank and CiteRank: all 18 comparator results, including confidence intervals, re-executed from the three archived numeric graphs; numerical difference exactly zero.

The raw-to-graph Business preprocessing, pooled SUSdblp supplementary run, and other sensitivity experiments are available in the archival notebook; not all of these were freshly re-executed in this audit. Archived output is not by itself an independent replication. The public source download links are subject to provider access.

Checksums identify the input bytes used in re-execution. The raw SNAP and ACL files are not redistributed in this package.
