from __future__ import annotations

import logging
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .errors import TargetKmerError
from .kmers import ReferenceKmers, canonical_kmer, extract_reference_kmers
from .sequence_io import SampleFile, detect_format, iter_sequences, resolve_sample_files


LOGGER = logging.getLogger(__name__)

_WORKER_INDEX: dict[str, int] = {}
_WORKER_K = 0
_WORKER_CANONICAL = True
_WORKER_QUALITY = False
_WORKER_MIN_QUALITY = 0
_WORKER_PHRED_OFFSET = 33


@dataclass
class FileCountResult:
    sample_id: str
    path: str
    sequence_format: str
    counts: list[int]
    stats: dict[str, int | float | str]


@dataclass
class MatrixResult:
    raw_counts: pd.DataFrame
    sampling_weights: pd.Series
    analysis_counts: pd.DataFrame
    relative_abundance: pd.DataFrame
    counts_per_million: pd.DataFrame
    qc: pd.DataFrame
    metadata: pd.DataFrame
    reference_kmers: ReferenceKmers
    filter_report: pd.DataFrame


def _init_worker(
    kmers: list[str],
    k: int,
    canonical: bool,
    quality_enabled: bool,
    min_quality: int,
    phred_offset: int,
) -> None:
    global _WORKER_INDEX
    global _WORKER_K
    global _WORKER_CANONICAL
    global _WORKER_QUALITY
    global _WORKER_MIN_QUALITY
    global _WORKER_PHRED_OFFSET
    _WORKER_INDEX = {kmer: index for index, kmer in enumerate(kmers)}
    _WORKER_K = k
    _WORKER_CANONICAL = canonical
    _WORKER_QUALITY = quality_enabled
    _WORKER_MIN_QUALITY = min_quality
    _WORKER_PHRED_OFFSET = phred_offset


def _count_file(sample_file: SampleFile) -> FileCountResult:
    k = _WORKER_K
    counts = np.zeros(len(_WORKER_INDEX), dtype=np.int64)
    distinct: set[int] = set()
    stats: dict[str, int | float | str] = {
        "sequence_records": 0,
        "total_bases": 0,
        "total_windows": 0,
        "valid_acgt_windows": 0,
        "invalid_symbol_windows": 0,
        "low_quality_windows": 0,
        "eligible_windows": 0,
        "target_matched_occurrences": 0,
    }
    sequence_format = detect_format(sample_file.path)
    for record in iter_sequences(
        sample_file.path,
        phred_offset=_WORKER_PHRED_OFFSET,
    ):
        stats["sequence_records"] += 1
        sequence = record.sequence
        length = len(sequence)
        stats["total_bases"] += length
        n_windows = max(0, length - k + 1)
        stats["total_windows"] += n_windows
        if n_windows == 0:
            continue

        invalid_prefix = [0] * (length + 1)
        low_prefix = [0] * (length + 1) if _WORKER_QUALITY else None
        for index, base in enumerate(sequence):
            invalid_prefix[index + 1] = invalid_prefix[index] + (
                0 if base in "ACGT" else 1
            )
            if low_prefix is not None:
                assert record.qualities is not None
                low_prefix[index + 1] = low_prefix[index] + (
                    1 if record.qualities[index] < _WORKER_MIN_QUALITY else 0
                )

        for start in range(n_windows):
            end = start + k
            if invalid_prefix[end] - invalid_prefix[start]:
                stats["invalid_symbol_windows"] += 1
                continue
            stats["valid_acgt_windows"] += 1
            if (
                low_prefix is not None
                and low_prefix[end] - low_prefix[start] > 0
            ):
                stats["low_quality_windows"] += 1
                continue
            stats["eligible_windows"] += 1
            observed = sequence[start:end]
            feature = (
                canonical_kmer(observed)[0]
                if _WORKER_CANONICAL
                else observed
            )
            feature_index = _WORKER_INDEX.get(feature)
            if feature_index is not None:
                counts[feature_index] += 1
                stats["target_matched_occurrences"] += 1
                distinct.add(feature_index)
    stats["distinct_target_kmers"] = len(distinct)
    eligible = int(stats["eligible_windows"])
    matched = int(stats["target_matched_occurrences"])
    stats["matching_fraction"] = matched / eligible if eligible else 0.0
    return FileCountResult(
        sample_id=sample_file.sample_id,
        path=str(sample_file.path),
        sequence_format=sequence_format,
        counts=counts.tolist(),
        stats=stats,
    )


def _run_counting(
    sample_files: list[SampleFile],
    kmers: list[str],
    cfg: dict[str, Any],
) -> list[FileCountResult]:
    quality_enabled = bool(cfg["quality"]["enabled"])
    if quality_enabled:
        non_fastq = [
            item.path
            for item in sample_files
            if detect_format(item.path) != "fastq"
        ]
        if non_fastq:
            preview = ", ".join(str(path) for path in non_fastq[:5])
            raise TargetKmerError(
                "quality.enabled=true requires FASTQ for every input file. "
                f"Non-FASTQ input: {preview}"
            )
    init_args = (
        kmers,
        int(cfg["kmer"]["k"]),
        bool(cfg["kmer"]["canonical"]),
        quality_enabled,
        int(cfg["quality"]["min_base_quality"]),
        int(cfg["quality"]["phred_offset"]),
    )
    threads = int(cfg["compute"]["threads"])
    if threads == 1 or len(sample_files) == 1:
        _init_worker(*init_args)
        return [_count_file(item) for item in sample_files]
    with ProcessPoolExecutor(
        max_workers=threads,
        initializer=_init_worker,
        initargs=init_args,
    ) as executor:
        return list(executor.map(_count_file, sample_files))


def _aggregate_results(
    results: list[FileCountResult],
    kmers: list[str],
    metadata: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    counts_by_sample: dict[str, np.ndarray] = {}
    stats_by_sample: dict[str, dict[str, Any]] = {}
    additive_stats = (
        "sequence_records",
        "total_bases",
        "total_windows",
        "valid_acgt_windows",
        "invalid_symbol_windows",
        "low_quality_windows",
        "eligible_windows",
        "target_matched_occurrences",
    )
    files_by_sample: dict[str, list[str]] = defaultdict(list)
    formats_by_sample: dict[str, set[str]] = defaultdict(set)
    for result in results:
        counts = np.asarray(result.counts, dtype=np.int64)
        if result.sample_id not in counts_by_sample:
            counts_by_sample[result.sample_id] = np.zeros_like(counts)
            stats_by_sample[result.sample_id] = {
                key: 0 for key in additive_stats
            }
        counts_by_sample[result.sample_id] += counts
        for key in additive_stats:
            stats_by_sample[result.sample_id][key] += int(result.stats[key])
        files_by_sample[result.sample_id].append(result.path)
        formats_by_sample[result.sample_id].add(result.sequence_format)

    sample_order = list(dict.fromkeys(item.sample_id for item in results))
    raw = pd.DataFrame(
        [counts_by_sample[sample] for sample in sample_order],
        index=sample_order,
        columns=kmers,
        dtype=np.int64,
    )
    raw.index.name = "sample_id"
    qc_rows: list[dict[str, Any]] = []
    for sample in sample_order:
        row = {"sample_id": sample, **stats_by_sample[sample]}
        eligible = int(row["eligible_windows"])
        matched = int(row["target_matched_occurrences"])
        row["distinct_target_kmers"] = int((raw.loc[sample] > 0).sum())
        row["matching_fraction"] = matched / eligible if eligible else 0.0
        row["input_files"] = ";".join(files_by_sample[sample])
        row["input_formats"] = ";".join(sorted(formats_by_sample[sample]))
        if sample in metadata.index:
            row.update(metadata.loc[sample].to_dict())
        qc_rows.append(row)
    qc = pd.DataFrame(qc_rows).set_index("sample_id")
    return raw, qc


def filter_raw_counts(
    raw: pd.DataFrame,
    kmer_cfg: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    totals = raw.sum(axis=0)
    maxima = raw.max(axis=0)
    present = (raw > 0).sum(axis=0)
    thresholds = {
        "passes_total_count": totals >= int(kmer_cfg["min_total_count"]),
        "passes_any_sample_count": maxima
        >= int(kmer_cfg["min_count_in_any_sample"]),
        "passes_sample_prevalence": present
        >= int(kmer_cfg["min_samples_present"]),
    }
    criteria = pd.DataFrame(thresholds)
    retained = (
        criteria.all(axis=1)
        if kmer_cfg["filter_logic"] == "all"
        else criteria.any(axis=1)
    )
    report = pd.DataFrame(
        {
            "total_raw_count": totals.astype(np.int64),
            "maximum_sample_count": maxima.astype(np.int64),
            "samples_present": present.astype(np.int64),
            **thresholds,
            "retained": retained,
        }
    )
    filtered = raw.loc[:, retained].copy()
    if filtered.shape[1] == 0:
        raise TargetKmerError(
            "All target k-mers were removed by raw-count filters. "
            "Lower kmer filtering thresholds."
        )
    return filtered, report


def normalize_counts(
    counts: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    denominators = counts.sum(axis=1)
    relative = counts.div(denominators.replace(0, np.nan), axis=0).fillna(0.0)
    cpm = relative * 1_000_000.0
    return relative, cpm


def apply_sampling_weights(
    raw_counts: pd.DataFrame,
    sampling_weights: pd.Series,
) -> pd.DataFrame:
    weights = sampling_weights.reindex(raw_counts.columns)
    if weights.isna().any():
        missing = weights.index[weights.isna()].astype(str).tolist()
        raise TargetKmerError(
            "Missing sampling weights for retained k-mers: "
            + ", ".join(missing[:5])
        )
    values = weights.to_numpy(dtype=float)
    if np.any(values <= 0) or np.any(np.mod(values, 1) != 0):
        raise TargetKmerError("Sampling weights must be positive integers.")
    analysis = raw_counts.mul(weights.astype(np.int64), axis=1)
    return analysis.astype(np.int64)


def build_matrix(cfg: dict[str, Any]) -> MatrixResult:
    references = extract_reference_kmers(
        cfg["input"]["references"],
        k=int(cfg["kmer"]["k"]),
        sampling=cfg["kmer"]["sampling"],
        canonical=bool(cfg["kmer"]["canonical"]),
    )
    sample_files, metadata = resolve_sample_files(cfg["input"])
    LOGGER.info(
        "Counting %d target k-mers in %d input files (%d samples).",
        len(references.kmers),
        len(sample_files),
        len({item.sample_id for item in sample_files}),
    )
    file_results = _run_counting(sample_files, references.kmers, cfg)
    raw_unfiltered, qc = _aggregate_results(
        file_results,
        references.kmers,
        metadata,
    )
    raw, filter_report = filter_raw_counts(raw_unfiltered, cfg["kmer"])
    sampling_weights = references.summary.loc[
        raw.columns, "sampling_weight"
    ].astype(np.int64)
    sampling_weights.name = "sampling_weight"
    sampling_weights.index.name = "kmer"
    analysis = apply_sampling_weights(raw, sampling_weights)
    relative, cpm = normalize_counts(analysis)
    filter_report["sampling_weight"] = references.summary.loc[
        filter_report.index, "sampling_weight"
    ].astype(np.int64)
    qc["raw_retained_count_sum"] = raw.sum(axis=1).astype(np.int64)
    qc["analysis_count_sum"] = analysis.sum(axis=1).astype(np.int64)
    qc["normalization_denominator"] = qc["analysis_count_sum"]
    qc["distinct_retained_kmers"] = (raw > 0).sum(axis=1).astype(np.int64)
    return MatrixResult(
        raw_counts=raw,
        sampling_weights=sampling_weights,
        analysis_counts=analysis,
        relative_abundance=relative,
        counts_per_million=cpm,
        qc=qc,
        metadata=metadata,
        reference_kmers=references,
        filter_report=filter_report,
    )


def write_matrix_result(result: MatrixResult, output_dir: str | Path) -> None:
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    result.raw_counts.to_csv(directory / "raw_counts.tsv", sep="\t")
    result.sampling_weights.to_frame().to_csv(
        directory / "sampling_weights.tsv",
        sep="\t",
    )
    result.analysis_counts.to_csv(directory / "analysis_counts.tsv", sep="\t")
    result.relative_abundance.to_csv(
        directory / "relative_abundance.tsv",
        sep="\t",
        float_format="%.12g",
    )
    result.counts_per_million.to_csv(
        directory / "counts_per_million.tsv",
        sep="\t",
        float_format="%.12g",
    )
    result.qc.to_csv(directory / "sample_qc.tsv", sep="\t")
    result.filter_report.to_csv(directory / "kmer_filter_report.tsv", sep="\t")
    result.reference_kmers.occurrences.to_csv(
        directory / "reference_kmer_occurrences.tsv",
        sep="\t",
        index=False,
    )
    result.reference_kmers.summary.to_csv(
        directory / "kmer_reference_summary.tsv",
        sep="\t",
    )
    if not result.metadata.empty:
        result.metadata.to_csv(directory / "sample_metadata.tsv", sep="\t")


def load_matrix_result(
    matrix_dir: str | Path,
    reference_summary_path: str | Path | None = None,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
]:
    directory = Path(matrix_dir)
    paths = {
        "raw": directory / "raw_counts.tsv",
        "analysis": directory / "analysis_counts.tsv",
        "relative": directory / "relative_abundance.tsv",
        "qc": directory / "sample_qc.tsv",
        "summary": Path(reference_summary_path)
        if reference_summary_path
        else directory / "kmer_reference_summary.tsv",
    }
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise TargetKmerError(f"Missing matrix result files: {', '.join(missing)}")
    raw = pd.read_csv(paths["raw"], sep="\t", index_col=0)
    analysis = pd.read_csv(paths["analysis"], sep="\t", index_col=0)
    relative = pd.read_csv(paths["relative"], sep="\t", index_col=0)
    qc = pd.read_csv(paths["qc"], sep="\t", index_col=0)
    summary = pd.read_csv(paths["summary"], sep="\t", index_col=0)
    return raw, analysis, relative, qc, summary
