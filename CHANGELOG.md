# Changelog

## 0.1.0 - 2026-08-03

- Added reference-targeted canonical k-mer counting for FASTA/FASTQ, including
  gzip-compressed inputs.
- Added strict and quality-agnostic input modes with window-level QC.
- Added overlapping and bidirectional end-anchored reference sampling.
- Preserved 5-prime and 3-prime pass multiplicity as explicit feature weights
  without inflation from repeated coordinates or additional references.
- Added separate raw-count, sampling-weight, analysis-count, relative
  abundance, and counts-per-million outputs.
- Added Hellinger PCA without unit-variance scaling.
- Added repeated LDA, Hungarian topic matching, dominant stable-cluster
  consensus, uncertainty, run-retention status, and convergence diagnostics.
- Added reference-coordinate and edge-bias annotations for component k-mers.
- Added an optional analysis without edge-only k-mers.
- Added YAML configuration, CLI stage commands, figures, examples, and tests.
