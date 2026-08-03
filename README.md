# target-kmer-analysis

`target-kmer-analysis` builds reference-targeted k-mer profiles from FASTA or
FASTQ libraries and analyzes them with Hellinger PCA and repeated consensus
latent Dirichlet allocation (LDA). It was designed for polymorphic repeat
families such as ITS1-2 35S rDNA and the 5S rDNA intergenic spacer, but the
reference FASTA may contain any nucleotide family appropriate to the study.

[![GitHub release](https://img.shields.io/github/v/release/yurij-tynkevich/target-kmer-analysis?display_name=tag)](https://github.com/yurij-tynkevich/target-kmer-analysis/releases/latest)
[![License: MIT](https://img.shields.io/github/license/yurij-tynkevich/target-kmer-analysis)](https://github.com/yurij-tynkevich/target-kmer-analysis/blob/main/LICENSE)
[![DOI](https://zenodo.org/badge/1313027608.svg)](https://doi.org/10.5281/zenodo.21779575)



## Main features

- preserves observed integer counts in `raw_counts.tsv`;
- stores bidirectional sampling multiplicity separately in
  `sampling_weights.tsv` and `analysis_counts.tsv`;
- writes unrounded `relative_abundance.tsv` for PCA;
- filters features on raw support before normalization;
- uses a Hellinger transform without unit-variance scaling;
- aligns topics across repeated LDA fits, excludes alternative local solutions
  from the consensus, and reports convergence diagnostics;
- records the reference origin and coordinates of every target k-mer;
- provides overlapping and bidirectional end-anchored sampling;
- reports per-sample window-level QC;
- optionally repeats the analysis without edge-only k-mers.

## Requirements

- Python 3.10 or later;
- `pip` for package installation;
- sufficient memory and disk space for the sample-by-k-mer matrices generated
  by the analysis.

## Installation

### Development installation from a cloned repository

```bash
git clone https://github.com/yurij-tynkevich/target-kmer-analysis.git
cd target-kmer-analysis

python -m venv .venv
```

Activate the environment:

```bash
# Linux/macOS
source .venv/bin/activate
```

```powershell
# Windows PowerShell
.venv\Scripts\Activate.ps1
```

Install the package:

```bash
python -m pip install --upgrade pip
python -m pip install -e .
```

The command is available under either name:

```bash
target-kmer-analysis --help
target-kmer --help
```

## Quick start

Create a configuration:

```bash
target-kmer-analysis init --output analysis.yaml
```

Edit its paths and settings, then run the complete workflow:

```bash
target-kmer-analysis run --config analysis.yaml
```

Common settings can be overridden without editing the YAML:

```bash
target-kmer-analysis run \
  --config analysis.yaml \
  --k 27 \
  --threads 8 \
  --selected-k 4 \
  --runs 20 \
  --output results_test
```

Precedence is `CLI override > configuration file > program default`.

The stages can also be run independently:

```bash
target-kmer-analysis matrix --config analysis.yaml
target-kmer-analysis pca --config analysis.yaml
target-kmer-analysis lda --config analysis.yaml
```

## Inputs

`input.references` must be FASTA. Reference identifiers must be unique, every
sequence must be at least `k` bases long, and the current implementation
accepts only A/C/G/T.

Libraries can be discovered in `input.reads_dir`, or described explicitly in a
tab-separated `samples.tsv`:

```text
sample_id  path                    species             source
He1        reads/He1.fasta         H. sphondylium      amplicon
E389       reads/E389.fastq.gz     H. sphondylium      SRA
```

Repeated `sample_id` rows are aggregated. This supports paired files without
assuming filename conventions. Metadata must be identical across rows belonging
to the same sample. Relative paths in this table are resolved from the table's
directory.

With `quality.enabled: true`, every library must be FASTQ and a window is
counted only when all its bases meet `min_base_quality`. With
`quality.enabled: false`, FASTA and FASTQ may be mixed; FASTQ qualities are
ignored, while non-ACGT windows are always excluded.

## Sampling modes

`overlapping` is the primary fingerprint mode and uses stride 1.

`bidirectional_end_anchored` combines non-overlapping passes from the 5-prime
and 3-prime ends. It reduces the difference between edge and internal
positional weights. The two passes remain separate sampling layers: if the
same k-mer is selected by both passes within one reference, it receives weight
2; a k-mer selected by only one pass receives weight 1. Repeated coordinates
or additional references do not increase this weight. This mode is best
treated as a sensitivity analysis rather than as independent loci.

## Main outputs

| Location | Content |
| --- | --- |
| `matrix/raw_counts.tsv` | Observed integer sample-by-k-mer counts used for feature filtering |
| `matrix/sampling_weights.tsv` | Per-k-mer sampling weight (1 or 2) |
| `matrix/analysis_counts.tsv` | `raw_counts × sampling_weight`; used by LDA |
| `matrix/relative_abundance.tsv` | Unrounded within-sample proportions calculated from analysis counts and used by PCA |
| `matrix/counts_per_million.tsv` | Reporting-only scaled proportions |
| `matrix/sample_qc.tsv` | Read/window counts, rejected windows, matches, matching fraction, denominator |
| `matrix/reference_kmer_occurrences.tsv` | Reference, coordinates, strand, anchor, and edge annotation |
| `matrix/kmer_filter_report.tsv` | Raw support statistics and retention decision |
| `pca/pca_coordinates.tsv` | PCA coordinates plus optional metadata |
| `pca/pca_loadings.tsv` | Loading of every retained k-mer |
| `lda/lda_run_metrics.tsv` | Per-run score, perplexity, stable-cluster membership, retention status, and exclusion reason |
| `lda/lda_model_summary.tsv` | All-run and retained-run fit statistics, convergence fraction, and stability by K |
| `lda/K*/memberships_mean.tsv` | Consensus sample proportions from the dominant stable run cluster |
| `lda/K*/memberships_sd.tsv` | Between-run uncertainty within the retained cluster |
| `lda/K*/component_profiles_all_kmers.tsv` | Consensus weights for every component and k-mer |
| `lda/K*/top_kmers.tsv` | Ranked k-mers joined to reference/edge annotations |

Plots are written as PNG and SVG by default. `lda.plot_k` may contain several
K values, while `lda.order_by_k` fixes one common sample order across their
barplots.

## Interpreting K

The program reports model fit and run-to-run convergence separately. For each K, runs are grouped by complete-linkage clustering of their label-independent topic-profile similarities. `lda.stability_threshold` is the minimum matched-topic cosine similarity allowed within a stable 
run cluster. Only the largest stable cluster contributes to consensus means and SDs; all runs remain in the diagnostic tables.

If `lda.selected_k` is set, that value is used for reporting. If it is `null`,
the program suggests the smallest K within one standard error of the best
retained-run mean score among models whose retained-run fraction and mean topic
stability both meet `lda.stability_threshold`. The suggestion is a transparent
heuristic, not a biological proof of K.

See [methodological notes](docs/methodological_notes.md) and the complete
[example configuration](examples/config.yaml).

## Tests

The test suite uses only the Python standard-library test runner:

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

## Citation

If you use Target Kmer Analysis, please cite the archived software release:

> Tynkevich, Y. O. (2026). *Target Kmer Analysis* (Version 0.1.0)
> [Computer software]. Zenodo.
> https://doi.org/10.5281/zenodo.21779575

Citation metadata are also available through GitHub's
**Cite this repository** panel and the [`CITATION.cff`](CITATION.cff) file.

## Contributing and support

Bug reports, suggestions, and pull requests are welcome. Please use the
[GitHub issue tracker](https://github.com/yurij-tynkevich/target-kmer-analysis/issues)
to report problems or propose improvements.

When reporting a bug, please include the package version, Python version,
operating system, command or configuration used, and the complete error
message. Contributions should be submitted through a pull request with a
clear description of the proposed changes.

This software is maintained as a research project, so response times and
future feature development may depend on the authors' availability.

## Authors and acknowledgements

Target Kmer Analysis was developed by
[Yurij Tynkevich](https://github.com/yurij-tynkevich).

Software authorship and contributions to the associated scientific study should
be considered separately.

## Licence

The source code is released under the MIT License. See `LICENSE`.
