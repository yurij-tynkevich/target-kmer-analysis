# Methodological notes

## Matrices

The tool counts only k-mers generated from the supplied reference FASTA.
Filtering thresholds are applied to observed integer raw counts. After
filtering, each retained feature is multiplied by its integer sampling weight
to produce the analysis-count matrix:

`analysis count = raw count × sampling weight`.

The analysis-count matrix is then normalized within each sample:

`relative abundance = analysis count / sum of analysis counts`.

The counts-per-million matrix is a reporting convenience. It is not used as the
primary analytical input.

## PCA

PCA is calculated from Hellinger-transformed relative abundances:

`H_ij = sqrt(p_ij)`.

No `StandardScaler` is applied. Weakly variable k-mers therefore retain their
naturally small contribution instead of being forced to unit variance.

## Consensus LDA

LDA receives integer analysis counts. For `overlapping` sampling these equal
the raw counts. For `bidirectional_end_anchored` sampling they include the
documented pass-multiplicity weights. For every K, the tool performs repeated
fits with distinct deterministic seeds.

Every pair of runs is compared after label-independent Hungarian topic
matching. The pairwise run similarity is the minimum cosine similarity among
the matched normalized k-mer profiles. Complete-linkage clustering at
`lda.stability_threshold` forms stable run groups, so every pair of runs within
a group satisfies the configured threshold. The largest group is retained for
the consensus; ties are resolved by mean LDA score and then by run order.

Retained topics are aligned to a medoid run and then to their mean profile.
Exported sample proportions, component profiles, membership standard
deviations, and component stability are calculated only from this dominant
stable group. Alternative local solutions are not averaged into sample
proportions, but remain visible in `lda_run_metrics.tsv` with their stable
cluster, retention flag, exclusion reason, score, perplexity, and similarity
to the final consensus. `lda_model_summary.tsv` reports the retained-run
fraction alongside all-run and retained-run fit statistics.

The score gain and score curvature outputs are diagnostics, not the Evanno
method. When `selected_k` is omitted, the tool first requires both the
retained-run fraction and mean retained-run topic similarity to meet
`lda.stability_threshold`, then suggests the smallest K within one standard
error of the best retained-run mean LDA score. If no K satisfies both stability
criteria, all tested K values remain eligible. This is explicitly a reporting
heuristic; K should also be judged from the full diagnostics, PCA agreement,
and biological interpretability.

## Reference-edge bias

Every reference k-mer occurrence is stored with one-based coordinates and the
distance of the complete k-mer window to the nearest reference end. An
occurrence is marked as edge-associated when that distance is less than `k-1`.
This annotation makes artificial reference-boundary effects visible but does
not apply an unsupported weight correction.

If `sensitivity.run_without_edge_only` is enabled, PCA and LDA are repeated
after removing k-mers whose every reference occurrence is edge-associated.
This is a sensitivity analysis, not a corrected primary analysis.

## Bidirectional end-anchored sampling

`bidirectional_end_anchored` samples complete k-mers in two passes:

- positions `0, k, 2k, ...` from the 5-prime end;
- positions `L-k, L-2k, ...` from the 3-prime end.

The same sequence remains one matrix column, while pass multiplicity is kept as
an explicit sampling weight. Within each reference, a k-mer selected by both
passes receives weight 2; a k-mer selected by only one pass receives weight 1.
The final feature weight is the maximum within-reference pass multiplicity, so
repeated coordinates and additional references do not inflate it. Opposite
anchors occurring only in different references are not combined into weight 2.

Observed read occurrences remain unchanged in `raw_counts.tsv`. The weight is
stored in `sampling_weights.tsv`, and the product is written to
`analysis_counts.tsv` for LDA and within-sample normalization. This corrects
the twofold asymmetry that would otherwise occur when one reference length is
divisible by `k` and another is not. The mode remains a sensitivity analysis
because indels and reference phase can still influence the selected windows.
