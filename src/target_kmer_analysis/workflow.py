from __future__ import annotations

import json
import logging
import platform
import shutil
from pathlib import Path
from typing import Any

import matplotlib
import numpy
import pandas
import scipy
import sklearn

from . import __version__
from .config import write_config
from .errors import TargetKmerError
from .lda import plot_lda, run_consensus_lda, write_lda_result
from .matrix import (
    MatrixResult,
    build_matrix,
    load_matrix_result,
    normalize_counts,
    write_matrix_result,
)
from .pca import plot_pca, run_pca, write_pca_result


LOGGER = logging.getLogger(__name__)


def _prepare_stage(directory: Path, force: bool) -> None:
    if directory.exists() and any(directory.iterdir()):
        if not force:
            raise TargetKmerError(
                f"Output stage already exists and is non-empty: {directory}. "
                "Use --force to replace this stage."
            )
        shutil.rmtree(directory)
    directory.mkdir(parents=True, exist_ok=True)


def _metadata_from_matrix_dir(matrix_dir: Path) -> pandas.DataFrame:
    path = matrix_dir / "sample_metadata.tsv"
    if path.is_file():
        return pandas.read_csv(path, sep="\t", index_col=0)
    return pandas.DataFrame()


def run_matrix_stage(cfg: dict[str, Any], force: bool = False) -> MatrixResult:
    root = Path(cfg["output"]["directory"])
    root.mkdir(parents=True, exist_ok=True)
    directory = root / "matrix"
    _prepare_stage(directory, force)
    result = build_matrix(cfg)
    write_matrix_result(result, directory)
    return result


def run_pca_stage(
    cfg: dict[str, Any],
    relative_abundance: pandas.DataFrame | None = None,
    metadata: pandas.DataFrame | None = None,
    force: bool = False,
    output_dir: Path | None = None,
) -> Any:
    root = Path(cfg["output"]["directory"])
    matrix_dir = root / "matrix"
    directory = output_dir or (root / "pca")
    _prepare_stage(directory, force)
    if relative_abundance is None:
        _, _, relative_abundance, _, _ = load_matrix_result(matrix_dir)
    if metadata is None:
        metadata = _metadata_from_matrix_dir(matrix_dir)
    result = run_pca(relative_abundance, cfg["pca"], metadata)
    write_pca_result(result, directory)
    plot_pca(
        result,
        cfg["pca"],
        cfg["plots"],
        directory,
        cfg["output"]["prefix"],
    )
    return result


def run_lda_stage(
    cfg: dict[str, Any],
    analysis_counts: pandas.DataFrame | None = None,
    reference_summary: pandas.DataFrame | None = None,
    force: bool = False,
    output_dir: Path | None = None,
) -> Any:
    root = Path(cfg["output"]["directory"])
    matrix_dir = root / "matrix"
    directory = output_dir or (root / "lda")
    _prepare_stage(directory, force)
    if analysis_counts is None or reference_summary is None:
        _, loaded_analysis, _, _, loaded_summary = load_matrix_result(matrix_dir)
        analysis_counts = (
            loaded_analysis if analysis_counts is None else analysis_counts
        )
        reference_summary = (
            loaded_summary if reference_summary is None else reference_summary
        )
    result = run_consensus_lda(
        analysis_counts,
        cfg["lda"],
        int(cfg["compute"]["threads"]),
        reference_summary,
    )
    write_lda_result(result, directory)
    plot_lda(
        result,
        cfg["lda"],
        cfg["plots"],
        directory,
        cfg["output"]["prefix"],
    )
    return result


def _run_sensitivity(
    cfg: dict[str, Any],
    matrix_result: MatrixResult,
    force: bool,
) -> dict[str, Any]:
    root = Path(cfg["output"]["directory"]) / "sensitivity_without_edge_only"
    _prepare_stage(root, force)
    summary = matrix_result.reference_kmers.summary
    retained = [
        kmer
        for kmer in matrix_result.raw_counts.columns
        if not bool(summary.loc[kmer, "all_occurrences_edge_associated"])
    ]
    if not retained:
        message = (
            "Sensitivity analysis skipped: every retained k-mer is associated "
            "only with reference-edge occurrences."
        )
        (root / "status.txt").write_text(message + "\n", encoding="utf-8")
        LOGGER.warning(message)
        return {"status": "skipped", "reason": message}
    raw = matrix_result.raw_counts.loc[:, retained]
    sampling_weights = matrix_result.sampling_weights.loc[retained]
    analysis = matrix_result.analysis_counts.loc[:, retained]
    relative, cpm = normalize_counts(analysis)
    matrix_dir = root / "matrix"
    matrix_dir.mkdir()
    raw.to_csv(matrix_dir / "raw_counts.tsv", sep="\t")
    sampling_weights.to_frame().to_csv(
        matrix_dir / "sampling_weights.tsv",
        sep="\t",
    )
    analysis.to_csv(matrix_dir / "analysis_counts.tsv", sep="\t")
    relative.to_csv(
        matrix_dir / "relative_abundance.tsv",
        sep="\t",
        float_format="%.12g",
    )
    cpm.to_csv(
        matrix_dir / "counts_per_million.tsv",
        sep="\t",
        float_format="%.12g",
    )
    sensitivity_qc = matrix_result.qc.copy()
    sensitivity_qc["raw_retained_count_sum"] = raw.sum(axis=1).astype(int)
    sensitivity_qc["analysis_count_sum"] = analysis.sum(axis=1).astype(int)
    sensitivity_qc["normalization_denominator"] = sensitivity_qc[
        "analysis_count_sum"
    ]
    sensitivity_qc["distinct_retained_kmers"] = (raw > 0).sum(axis=1).astype(int)
    sensitivity_qc.to_csv(matrix_dir / "sample_qc.tsv", sep="\t")
    summary.loc[retained].to_csv(
        matrix_dir / "kmer_reference_summary.tsv",
        sep="\t",
    )
    matrix_result.reference_kmers.occurrences[
        matrix_result.reference_kmers.occurrences["kmer"].isin(retained)
    ].to_csv(
        matrix_dir / "reference_kmer_occurrences.tsv",
        sep="\t",
        index=False,
    )
    if not matrix_result.metadata.empty:
        matrix_result.metadata.to_csv(
            matrix_dir / "sample_metadata.tsv",
            sep="\t",
        )
    if cfg["pca"]["enabled"]:
        run_pca_stage(
            cfg,
            relative_abundance=relative,
            metadata=matrix_result.metadata,
            force=True,
            output_dir=root / "pca",
        )
    lda_result = None
    if cfg["lda"]["enabled"]:
        lda_result = run_lda_stage(
            cfg,
            analysis_counts=analysis,
            reference_summary=summary.loc[retained],
            force=True,
            output_dir=root / "lda",
        )
    return {
        "status": "completed",
        "retained_kmers": len(retained),
        "removed_edge_only_kmers": (
            matrix_result.raw_counts.shape[1] - len(retained)
        ),
        "selected_k": lda_result.selected_k if lda_result else None,
    }


def _software_versions() -> dict[str, str]:
    return {
        "target-kmer-analysis": __version__,
        "python": platform.python_version(),
        "numpy": numpy.__version__,
        "pandas": pandas.__version__,
        "scipy": scipy.__version__,
        "scikit-learn": sklearn.__version__,
        "matplotlib": matplotlib.__version__,
    }


def run_full_workflow(cfg: dict[str, Any], force: bool = False) -> dict[str, Any]:
    root = Path(cfg["output"]["directory"])
    if root.exists() and any(root.iterdir()) and not force:
        raise TargetKmerError(
            f"Output directory is non-empty: {root}. Use --force to replace "
            "workflow stages."
        )
    root.mkdir(parents=True, exist_ok=True)
    write_config(cfg, root / "config.resolved.yaml")

    matrix_result = run_matrix_stage(cfg, force=force)
    pca_result = None
    if cfg["pca"]["enabled"]:
        pca_result = run_pca_stage(
            cfg,
            relative_abundance=matrix_result.relative_abundance,
            metadata=matrix_result.metadata,
            force=force,
        )
    lda_result = None
    if cfg["lda"]["enabled"]:
        lda_result = run_lda_stage(
            cfg,
            analysis_counts=matrix_result.analysis_counts,
            reference_summary=matrix_result.reference_kmers.summary,
            force=force,
        )
    sensitivity = None
    if cfg["sensitivity"]["run_without_edge_only"]:
        sensitivity = _run_sensitivity(cfg, matrix_result, force=force)

    summary: dict[str, Any] = {
        "status": "completed",
        "samples": int(matrix_result.raw_counts.shape[0]),
        "reference_kmers_before_count_filter": int(
            len(matrix_result.reference_kmers.kmers)
        ),
        "retained_kmers": int(matrix_result.raw_counts.shape[1]),
        "zero_match_samples": matrix_result.qc.index[
            matrix_result.qc["target_matched_occurrences"] == 0
        ].astype(str).tolist(),
        "pca_components": (
            int(len(pca_result.explained_variance)) if pca_result else None
        ),
        "lda_suggested_k": (
            int(lda_result.suggested_k) if lda_result else None
        ),
        "lda_selected_k": int(lda_result.selected_k) if lda_result else None,
        "sensitivity": sensitivity,
        "software_versions": _software_versions(),
    }
    with (root / "run_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)
    lines = [
        "Target k-mer analysis completed",
        f"Samples: {summary['samples']}",
        (
            "Reference k-mers before count filtering: "
            f"{summary['reference_kmers_before_count_filter']}"
        ),
        f"Retained k-mers: {summary['retained_kmers']}",
    ]
    if lda_result:
        lines.extend(
            [
                f"Suggested K: {lda_result.suggested_k}",
                f"Selected K: {lda_result.selected_k}",
            ]
        )
    if summary["zero_match_samples"]:
        lines.append(
            "Samples without target matches: "
            + ", ".join(summary["zero_match_samples"])
        )
    (root / "run_summary.txt").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )
    return summary
