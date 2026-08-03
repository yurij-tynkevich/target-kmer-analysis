from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import squareform
from sklearn.decomposition import LatentDirichletAllocation

from .errors import TargetKmerError


LOGGER = logging.getLogger(__name__)
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42


@dataclass
class ConsensusForK:
    k: int
    total_runs: int
    retained_runs: int
    memberships_mean: pd.DataFrame
    memberships_sd: pd.DataFrame
    component_profiles: pd.DataFrame
    component_stability: pd.Series
    top_kmers: pd.DataFrame


@dataclass
class LDAResult:
    by_k: dict[int, ConsensusForK]
    run_metrics: pd.DataFrame
    model_summary: pd.DataFrame
    suggested_k: int
    selected_k: int


def _row_probability(values: np.ndarray) -> np.ndarray:
    sums = values.sum(axis=1, keepdims=True)
    return np.divide(
        values,
        sums,
        out=np.zeros_like(values, dtype=float),
        where=sums != 0,
    )


def _cosine_similarity_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a_norm = np.linalg.norm(a, axis=1, keepdims=True)
    b_norm = np.linalg.norm(b, axis=1, keepdims=True)
    normalized_a = np.divide(a, a_norm, out=np.zeros_like(a), where=a_norm != 0)
    normalized_b = np.divide(b, b_norm, out=np.zeros_like(b), where=b_norm != 0)
    return normalized_a @ normalized_b.T


def _align_to_reference(
    reference_profiles: np.ndarray,
    run_profiles: np.ndarray,
    run_memberships: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    similarities = _cosine_similarity_matrix(run_profiles, reference_profiles)
    run_rows, reference_columns = linear_sum_assignment(-similarities)
    aligned_profiles = np.zeros_like(run_profiles)
    aligned_memberships = np.zeros_like(run_memberships)
    aligned_similarities = np.zeros(reference_profiles.shape[0], dtype=float)
    for run_index, reference_index in zip(run_rows, reference_columns):
        aligned_profiles[reference_index] = run_profiles[run_index]
        aligned_memberships[:, reference_index] = run_memberships[:, run_index]
        aligned_similarities[reference_index] = similarities[
            run_index, reference_index
        ]
    return aligned_profiles, aligned_memberships, aligned_similarities


def _matched_topic_similarities(
    first_profiles: np.ndarray,
    second_profiles: np.ndarray,
) -> np.ndarray:
    similarities = _cosine_similarity_matrix(first_profiles, second_profiles)
    first_rows, second_rows = linear_sum_assignment(-similarities)
    return similarities[first_rows, second_rows]


def _stable_run_clusters(
    fitted: list[dict[str, Any]],
    similarity_threshold: float,
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    run_count = len(fitted)
    pairwise = np.eye(run_count, dtype=float)
    for first in range(run_count):
        for second in range(first + 1, run_count):
            matched = _matched_topic_similarities(
                fitted[first]["profiles"],
                fitted[second]["profiles"],
            )
            pairwise[first, second] = pairwise[second, first] = float(
                matched.min()
            )

    if run_count == 1:
        return pairwise, np.ones(1, dtype=int), [0]

    distances = np.clip(1.0 - pairwise, 0.0, 2.0)
    condensed = squareform(distances, checks=False)
    hierarchy = linkage(condensed, method="complete")
    raw_labels = fcluster(
        hierarchy,
        t=(1.0 - similarity_threshold) + 1e-12,
        criterion="distance",
    )
    clusters = [
        np.flatnonzero(raw_labels == label).tolist()
        for label in np.unique(raw_labels)
    ]
    clusters.sort(
        key=lambda members: (
            -len(members),
            -float(np.mean([fitted[index]["score"] for index in members])),
            min(int(fitted[index]["run"]) for index in members),
        )
    )
    cluster_ids = np.zeros(run_count, dtype=int)
    for cluster_id, members in enumerate(clusters, start=1):
        cluster_ids[members] = cluster_id
    return pairwise, cluster_ids, clusters[0]


def _top_kmer_table(
    profiles: pd.DataFrame,
    top_n: int,
    reference_summary: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for component in profiles.columns:
        values = profiles[component].sort_values(ascending=False)
        for rank, (kmer, weight) in enumerate(values.head(top_n).items(), start=1):
            row: dict[str, Any] = {
                "component": component,
                "rank": rank,
                "kmer": kmer,
                "consensus_weight": float(weight),
            }
            if kmer in reference_summary.index:
                row.update(reference_summary.loc[kmer].to_dict())
            rows.append(row)
    return pd.DataFrame(rows)


def _consensus_for_k(
    analysis_counts: pd.DataFrame,
    k: int,
    lda_cfg: dict[str, Any],
    threads: int,
    reference_summary: pd.DataFrame,
) -> tuple[ConsensusForK, list[dict[str, Any]]]:
    values = analysis_counts.to_numpy(dtype=float)
    runs = int(lda_cfg["runs"])
    fitted: list[dict[str, Any]] = []
    for run_index in range(runs):
        seed = int(lda_cfg["base_seed"]) + (k * 100_000) + run_index
        model = LatentDirichletAllocation(
            n_components=k,
            random_state=seed,
            n_jobs=threads,
            max_iter=int(lda_cfg["max_iter"]),
            learning_method=lda_cfg["learning_method"],
        )
        memberships = model.fit_transform(values)
        profiles = _row_probability(model.components_.astype(float))
        fitted.append(
            {
                "run": run_index + 1,
                "seed": seed,
                "memberships": memberships,
                "profiles": profiles,
                "score": float(model.score(values)),
                "perplexity": float(model.perplexity(values)),
                "n_iter": int(model.n_iter_),
            }
        )

    similarity_threshold = float(lda_cfg["stability_threshold"])
    pairwise, cluster_ids, retained_indices = _stable_run_clusters(
        fitted,
        similarity_threshold,
    )
    retained_pairwise = pairwise[np.ix_(retained_indices, retained_indices)]
    centrality = retained_pairwise.mean(axis=1)
    anchor_position = max(
        range(len(retained_indices)),
        key=lambda position: (
            float(centrality[position]),
            float(fitted[retained_indices[position]]["score"]),
            -int(fitted[retained_indices[position]]["run"]),
        ),
    )
    anchor_index = retained_indices[anchor_position]
    anchor = fitted[anchor_index]["profiles"]
    first_profiles = []
    for index in retained_indices:
        item = fitted[index]
        aligned_profiles, _, _ = _align_to_reference(
            anchor,
            item["profiles"],
            item["memberships"],
        )
        first_profiles.append(aligned_profiles)
    consensus_template = _row_probability(np.mean(first_profiles, axis=0))

    aligned_profiles_all: list[np.ndarray] = []
    aligned_memberships_all: list[np.ndarray] = []
    similarities_all: list[np.ndarray] = []
    metrics: list[dict[str, Any]] = []
    cluster_sizes = {
        cluster_id: int(np.count_nonzero(cluster_ids == cluster_id))
        for cluster_id in np.unique(cluster_ids)
    }
    retained_set = set(retained_indices)
    for index, item in enumerate(fitted):
        profiles, memberships, similarities = _align_to_reference(
            consensus_template,
            item["profiles"],
            item["memberships"],
        )
        if index in retained_set:
            aligned_profiles_all.append(profiles)
            aligned_memberships_all.append(memberships)
            similarities_all.append(similarities)
        other_indices = [other for other in range(runs) if other != index]
        mean_pairwise = (
            float(pairwise[index, other_indices].mean())
            if other_indices
            else 1.0
        )
        cluster_members = np.flatnonzero(cluster_ids == cluster_ids[index])
        cluster_pairs = [other for other in cluster_members if other != index]
        cluster_minimum = (
            float(pairwise[index, cluster_pairs].min())
            if cluster_pairs
            else 1.0
        )
        retained = index in retained_set
        metrics.append(
            {
                "K": k,
                "run": item["run"],
                "seed": item["seed"],
                "score": item["score"],
                "perplexity": item["perplexity"],
                "n_iter": item["n_iter"],
                "stable_cluster": int(cluster_ids[index]),
                "stable_cluster_size": cluster_sizes[int(cluster_ids[index])],
                "retained_for_consensus": retained,
                "consensus_exclusion_reason": (
                    "" if retained else "outside_dominant_stable_cluster"
                ),
                "mean_pairwise_minimum_topic_similarity": mean_pairwise,
                "minimum_similarity_within_stable_cluster": cluster_minimum,
                "mean_topic_similarity_to_consensus": float(
                    similarities.mean()
                ),
                "minimum_topic_similarity_to_consensus": float(
                    similarities.min()
                ),
            }
        )

    memberships_array = np.stack(aligned_memberships_all)
    profiles_array = np.stack(aligned_profiles_all)
    similarities_array = np.stack(similarities_all)
    mean_memberships = memberships_array.mean(axis=0)
    retained_runs = len(retained_indices)
    sd_memberships = memberships_array.std(
        axis=0,
        ddof=1 if retained_runs > 1 else 0,
    )
    consensus_profiles = _row_probability(profiles_array.mean(axis=0))
    component_stability = similarities_array.mean(axis=0)

    global_order = np.argsort(-mean_memberships.sum(axis=0))
    mean_memberships = mean_memberships[:, global_order]
    sd_memberships = sd_memberships[:, global_order]
    consensus_profiles = consensus_profiles[global_order]
    component_stability = component_stability[global_order]
    component_names = [f"Component_{index}" for index in range(1, k + 1)]

    membership_mean_df = pd.DataFrame(
        mean_memberships,
        index=analysis_counts.index,
        columns=component_names,
    )
    membership_mean_df.index.name = "sample_id"
    membership_sd_df = pd.DataFrame(
        sd_memberships,
        index=analysis_counts.index,
        columns=component_names,
    )
    membership_sd_df.index.name = "sample_id"
    profiles_df = pd.DataFrame(
        consensus_profiles.T,
        index=analysis_counts.columns,
        columns=component_names,
    )
    profiles_df.index.name = "kmer"
    stability_series = pd.Series(
        component_stability,
        index=component_names,
        name="mean_cosine_similarity_to_consensus",
    )
    top_table = _top_kmer_table(
        profiles_df,
        int(lda_cfg["top_kmers"]),
        reference_summary,
    )
    consensus = ConsensusForK(
        k=k,
        total_runs=runs,
        retained_runs=retained_runs,
        memberships_mean=membership_mean_df,
        memberships_sd=membership_sd_df,
        component_profiles=profiles_df,
        component_stability=stability_series,
        top_kmers=top_table,
    )
    return consensus, metrics


def _summarize_models(run_metrics: pd.DataFrame) -> pd.DataFrame:
    grouped = run_metrics.groupby("K", sort=True)
    summary = grouped.agg(
        mean_score=("score", "mean"),
        score_sd=("score", "std"),
        mean_perplexity=("perplexity", "mean"),
        perplexity_sd=("perplexity", "std"),
        mean_iterations=("n_iter", "mean"),
        minimum_all_run_stability=(
            "minimum_topic_similarity_to_consensus",
            "min",
        ),
        stable_clusters=("stable_cluster", "nunique"),
        retained_runs=("retained_for_consensus", "sum"),
        runs=("run", "count"),
    )
    retained = run_metrics[run_metrics["retained_for_consensus"]].groupby(
        "K", sort=True
    )
    consensus_summary = retained.agg(
        consensus_mean_score=("score", "mean"),
        consensus_score_sd=("score", "std"),
        consensus_mean_perplexity=("perplexity", "mean"),
        consensus_perplexity_sd=("perplexity", "std"),
        mean_stability=("mean_topic_similarity_to_consensus", "mean"),
        minimum_stability=("minimum_topic_similarity_to_consensus", "min"),
    )
    summary = summary.join(consensus_summary)
    summary["retained_runs"] = summary["retained_runs"].astype(int)
    summary["excluded_runs"] = summary["runs"] - summary["retained_runs"]
    summary["consensus_fraction"] = summary["retained_runs"] / summary["runs"]
    summary[["score_sd", "perplexity_sd"]] = summary[
        ["score_sd", "perplexity_sd"]
    ].fillna(0.0)
    summary[["consensus_score_sd", "consensus_perplexity_sd"]] = summary[
        ["consensus_score_sd", "consensus_perplexity_sd"]
    ].fillna(0.0)
    summary["score_se"] = summary["score_sd"] / np.sqrt(summary["runs"])
    summary["consensus_score_se"] = summary["consensus_score_sd"] / np.sqrt(
        summary["retained_runs"]
    )
    summary["score_gain"] = summary["mean_score"].diff()
    summary["score_curvature"] = summary["score_gain"].diff()
    summary["consensus_score_gain"] = summary["consensus_mean_score"].diff()
    summary["consensus_score_curvature"] = summary[
        "consensus_score_gain"
    ].diff()
    return summary


def _suggest_k(summary: pd.DataFrame, stability_threshold: float) -> int:
    stable = summary[
        (summary["mean_stability"] >= stability_threshold)
        & (summary["consensus_fraction"] >= stability_threshold)
    ]
    candidates = stable if not stable.empty else summary
    best_k = int(candidates["consensus_mean_score"].idxmax())
    best = candidates.loc[best_k]
    within_one_se = candidates[
        candidates["consensus_mean_score"]
        >= best["consensus_mean_score"] - best["consensus_score_se"]
    ]
    return int(within_one_se.index.min())


def run_consensus_lda(
    analysis_counts: pd.DataFrame,
    lda_cfg: dict[str, Any],
    threads: int,
    reference_summary: pd.DataFrame,
) -> LDAResult:
    if analysis_counts.empty:
        raise TargetKmerError("LDA received an empty count matrix.")
    values = analysis_counts.to_numpy()
    if np.any(values < 0):
        raise TargetKmerError("LDA analysis-count input contains negative values.")
    if np.any(np.mod(values, 1) != 0):
        raise TargetKmerError("LDA requires integer analysis counts.")
    if np.all(values.sum(axis=1) == 0):
        raise TargetKmerError("Every sample has zero target-k-mer counts.")

    by_k: dict[int, ConsensusForK] = {}
    metric_rows: list[dict[str, Any]] = []
    for k in range(int(lda_cfg["k_min"]), int(lda_cfg["k_max"]) + 1):
        LOGGER.info("Running consensus LDA for K=%d.", k)
        consensus, metrics = _consensus_for_k(
            analysis_counts,
            k,
            lda_cfg,
            threads,
            reference_summary,
        )
        by_k[k] = consensus
        metric_rows.extend(metrics)
    run_metrics = pd.DataFrame(metric_rows)
    model_summary = _summarize_models(run_metrics)
    suggested_k = _suggest_k(
        model_summary,
        float(lda_cfg["stability_threshold"]),
    )
    selected_k = (
        int(lda_cfg["selected_k"])
        if lda_cfg.get("selected_k") is not None
        else suggested_k
    )
    model_summary["suggested_by_one_se_stability_rule"] = (
        model_summary.index == suggested_k
    )
    model_summary["selected_for_reporting"] = model_summary.index == selected_k
    return LDAResult(
        by_k=by_k,
        run_metrics=run_metrics,
        model_summary=model_summary,
        suggested_k=suggested_k,
        selected_k=selected_k,
    )


def _sample_order(memberships: pd.DataFrame) -> list[str]:
    dominant = memberships.to_numpy().argmax(axis=1)
    strength = memberships.to_numpy().max(axis=1)
    table = pd.DataFrame(
        {
            "sample": memberships.index.astype(str),
            "dominant": dominant,
            "strength": strength,
        },
        index=memberships.index,
    )
    return (
        table.sort_values(
            ["dominant", "strength", "sample"],
            ascending=[True, False, True],
        )
        .index.astype(str)
        .tolist()
    )


def _save_figure(
    figure: plt.Figure,
    base: Path,
    formats: list[str],
    dpi: int,
) -> None:
    for extension in formats:
        figure.savefig(
            base.with_suffix(f".{extension}"),
            dpi=dpi,
            bbox_inches="tight",
        )
    plt.close(figure)


def plot_lda(
    result: LDAResult,
    lda_cfg: dict[str, Any],
    plot_cfg: dict[str, Any],
    output_dir: str | Path,
    prefix: str,
) -> None:
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    formats = [str(value).lower() for value in plot_cfg["formats"]]
    dpi = int(plot_cfg["dpi"])
    summary = result.model_summary

    figure, axes = plt.subplots(2, 1, figsize=(7.5, 8.0), sharex=True)
    axes[0].errorbar(
        summary.index,
        summary["mean_score"],
        yerr=summary["score_sd"],
        marker="o",
        capsize=3,
        color="#315a7d",
    )
    axes[0].set_ylabel("Mean LDA score (all runs)")
    axes[1].errorbar(
        summary.index,
        summary["mean_perplexity"],
        yerr=summary["perplexity_sd"],
        marker="o",
        capsize=3,
        color="#a55d35",
    )
    axes[1].set_ylabel("Mean perplexity (all runs)")
    axes[1].set_xlabel("Number of components (K)")
    for axis in axes:
        axis.set_xticks(summary.index)
        axis.axvline(
            result.selected_k,
            color="#476b35",
            linestyle="--",
            linewidth=1,
            label=f"selected K={result.selected_k}",
        )
        axis.grid(alpha=0.25)
    axes[0].legend(frameon=False)
    figure.tight_layout()
    _save_figure(figure, directory / f"{prefix}_LDA_model_fit", formats, dpi)

    figure, axis = plt.subplots(figsize=(7.5, 5.2))
    axis.plot(
        summary.index,
        summary["mean_stability"],
        marker="o",
        label="Mean topic stability",
        color="#315a7d",
    )
    axis.plot(
        summary.index,
        summary["minimum_stability"],
        marker="s",
        label="Minimum retained-run topic similarity",
        color="#a55d35",
    )
    axis.plot(
        summary.index,
        summary["minimum_all_run_stability"],
        marker="^",
        label="Minimum all-run topic similarity",
        color="#8a5aa5",
    )
    axis.plot(
        summary.index,
        summary["consensus_fraction"],
        marker="d",
        label="Fraction retained for consensus",
        color="#3d7d5c",
    )
    axis.axhline(
        float(lda_cfg["stability_threshold"]),
        color="0.45",
        linestyle=":",
        label="Configured threshold",
    )
    axis.set_ylim(0, 1.02)
    axis.set_xticks(summary.index)
    axis.set_xlabel("Number of components (K)")
    axis.set_ylabel("Stability metric (0–1)")
    axis.grid(alpha=0.25)
    axis.legend(frameon=False)
    figure.tight_layout()
    _save_figure(figure, directory / f"{prefix}_LDA_stability", formats, dpi)

    figure, axis = plt.subplots(figsize=(7.5, 5.2))
    axis.plot(
        summary.index,
        summary["score_gain"],
        marker="o",
        label="Score gain",
    )
    axis.plot(
        summary.index,
        summary["score_curvature"],
        marker="s",
        label="Score curvature",
    )
    axis.axhline(0, color="0.7", linewidth=0.8)
    axis.set_xticks(summary.index)
    axis.set_xlabel("Number of components (K)")
    axis.set_ylabel("Difference in mean LDA score")
    axis.grid(alpha=0.25)
    axis.legend(frameon=False)
    figure.tight_layout()
    _save_figure(
        figure,
        directory / f"{prefix}_LDA_score_differences",
        formats,
        dpi,
    )

    requested = [int(value) for value in lda_cfg.get("plot_k", [])]
    if not requested:
        requested = [result.selected_k]
    if result.selected_k not in requested:
        requested.append(result.selected_k)
    order_by_k = (
        int(lda_cfg["order_by_k"])
        if lda_cfg.get("order_by_k") is not None
        else result.selected_k
    )
    order = _sample_order(result.by_k[order_by_k].memberships_mean)
    (directory / f"sample_order_K{order_by_k}.txt").write_text(
        "\n".join(order) + "\n",
        encoding="utf-8",
    )
    for k in dict.fromkeys(requested):
        memberships = result.by_k[k].memberships_mean.loc[order]
        width = max(9.0, 0.28 * len(memberships))
        figure, axis = plt.subplots(figsize=(width, 6.2))
        memberships.plot(
            kind="bar",
            stacked=True,
            width=0.92,
            colormap="tab20" if k > 8 else "Set2",
            edgecolor="black",
            linewidth=0.15,
            ax=axis,
        )
        axis.set_ylim(0, 1)
        axis.set_xlabel("Sample")
        axis.set_ylabel("Consensus component proportion")
        axis.set_title(
            f"Consensus LDA, K={k} "
            f"({result.by_k[k].retained_runs}/"
            f"{result.by_k[k].total_runs} runs retained)"
        )
        axis.legend(
            bbox_to_anchor=(1.01, 1),
            loc="upper left",
            frameon=False,
        )
        figure.tight_layout()
        _save_figure(
            figure,
            directory / f"{prefix}_LDA_K{k}_consensus",
            formats,
            dpi,
        )


def write_lda_result(result: LDAResult, output_dir: str | Path) -> None:
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    result.run_metrics.to_csv(
        directory / "lda_run_metrics.tsv",
        sep="\t",
        index=False,
        float_format="%.12g",
    )
    result.model_summary.to_csv(
        directory / "lda_model_summary.tsv",
        sep="\t",
        float_format="%.12g",
    )
    (directory / "suggested_k.txt").write_text(
        f"{result.suggested_k}\n",
        encoding="utf-8",
    )
    (directory / "selected_k.txt").write_text(
        f"{result.selected_k}\n",
        encoding="utf-8",
    )
    for k, consensus in result.by_k.items():
        k_directory = directory / f"K{k}"
        k_directory.mkdir(exist_ok=True)
        consensus.memberships_mean.to_csv(
            k_directory / "memberships_mean.tsv",
            sep="\t",
            float_format="%.12g",
        )
        consensus.memberships_sd.to_csv(
            k_directory / "memberships_sd.tsv",
            sep="\t",
            float_format="%.12g",
        )
        consensus.component_profiles.to_csv(
            k_directory / "component_profiles_all_kmers.tsv",
            sep="\t",
            float_format="%.12g",
        )
        consensus.component_stability.to_csv(
            k_directory / "component_stability.tsv",
            sep="\t",
            header=True,
            float_format="%.12g",
        )
        consensus.top_kmers.to_csv(
            k_directory / "top_kmers.tsv",
            sep="\t",
            index=False,
            float_format="%.12g",
        )
        fasta_lines: list[str] = []
        for row in consensus.top_kmers.itertuples(index=False):
            fasta_lines.extend(
                [
                    (
                        f">{row.component}_rank{row.rank}"
                        f"_weight{row.consensus_weight:.6g}"
                    ),
                    str(row.kmer),
                ]
            )
        (k_directory / "top_kmers.fasta").write_text(
            "\n".join(fasta_lines) + "\n",
            encoding="utf-8",
        )
