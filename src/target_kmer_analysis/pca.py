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
import seaborn as sns
from sklearn.decomposition import PCA

from .errors import TargetKmerError


LOGGER = logging.getLogger(__name__)
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42


@dataclass
class PCAResult:
    hellinger: pd.DataFrame
    coordinates: pd.DataFrame
    explained_variance: pd.DataFrame
    loadings: pd.DataFrame


def run_pca(
    relative_abundance: pd.DataFrame,
    pca_cfg: dict[str, Any],
    metadata: pd.DataFrame | None = None,
) -> PCAResult:
    if relative_abundance.shape[0] < 2:
        raise TargetKmerError("PCA requires at least two samples.")
    if relative_abundance.shape[1] < 1:
        raise TargetKmerError("PCA requires at least one retained k-mer.")
    values = relative_abundance.to_numpy(dtype=float)
    if np.any(values < 0):
        raise TargetKmerError("Relative-abundance input contains negative values.")
    row_sums = values.sum(axis=1)
    if np.any(row_sums == 0):
        samples = relative_abundance.index[row_sums == 0].tolist()
        LOGGER.warning(
            "PCA includes zero profiles for: %s",
            ", ".join(map(str, samples)),
        )
    hellinger_values = np.sqrt(values)
    hellinger = pd.DataFrame(
        hellinger_values,
        index=relative_abundance.index,
        columns=relative_abundance.columns,
    )
    max_components = min(
        int(pca_cfg["n_components"]),
        relative_abundance.shape[0] - 1,
        relative_abundance.shape[1],
    )
    if max_components < 1:
        raise TargetKmerError("PCA has no estimable components.")
    model = PCA(n_components=max_components)
    coordinate_values = model.fit_transform(hellinger_values)
    component_names = [f"PC{index}" for index in range(1, max_components + 1)]
    coordinates = pd.DataFrame(
        coordinate_values,
        index=relative_abundance.index,
        columns=component_names,
    )
    coordinates.index.name = "sample_id"
    if metadata is not None and not metadata.empty:
        coordinates = coordinates.join(metadata, how="left")
    explained = pd.DataFrame(
        {
            "component": component_names,
            "explained_variance": model.explained_variance_,
            "explained_variance_ratio": model.explained_variance_ratio_,
            "explained_variance_percent": model.explained_variance_ratio_ * 100,
            "cumulative_percent": np.cumsum(model.explained_variance_ratio_) * 100,
        }
    ).set_index("component")
    loadings = pd.DataFrame(
        model.components_.T,
        index=relative_abundance.columns,
        columns=component_names,
    )
    loadings.index.name = "kmer"
    return PCAResult(hellinger, coordinates, explained, loadings)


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


def _parse_axes(request: str, available: int) -> list[int]:
    try:
        axes = [int(value) for value in str(request).split("_")]
    except ValueError as exc:
        raise TargetKmerError(f"Invalid PCA plot request: {request}") from exc
    if len(axes) not in {2, 3} or min(axes) < 1 or max(axes) > available:
        raise TargetKmerError(
            f"PCA plot '{request}' requires two or three axes within 1..{available}."
        )
    if len(set(axes)) != len(axes):
        raise TargetKmerError(f"PCA plot '{request}' repeats an axis.")
    return axes


def plot_pca(
    result: PCAResult,
    pca_cfg: dict[str, Any],
    plot_cfg: dict[str, Any],
    output_dir: str | Path,
    prefix: str,
) -> None:
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    formats = [str(value).lower() for value in plot_cfg["formats"]]
    dpi = int(plot_cfg["dpi"])

    figure, axis = plt.subplots(figsize=(7.2, 5.2))
    variance = result.explained_variance["explained_variance_percent"]
    axis.plot(
        range(1, len(variance) + 1),
        variance,
        marker="o",
        color="#315a7d",
    )
    axis.set_xlabel("Principal component")
    axis.set_ylabel("Explained variance (%)")
    axis.set_xticks(range(1, len(variance) + 1))
    axis.grid(alpha=0.25)
    figure.tight_layout()
    _save_figure(figure, directory / f"{prefix}_PCA_scree", formats, dpi)

    coordinate_columns = result.explained_variance.index.tolist()
    available = len(coordinate_columns)
    color_by = pca_cfg.get("color_by")
    shape_by = pca_cfg.get("shape_by")
    for field, label in ((color_by, "color_by"), (shape_by, "shape_by")):
        if field and field not in result.coordinates.columns:
            raise TargetKmerError(
                f"pca.{label}='{field}' is absent from sample metadata."
            )

    for request in pca_cfg.get("plots", []):
        axes = _parse_axes(str(request), available)
        if len(axes) == 2:
            x_name, y_name = (f"PC{axis}" for axis in axes)
            figure, axis = plt.subplots(figsize=(8.0, 7.0))
            sns.scatterplot(
                data=result.coordinates,
                x=x_name,
                y=y_name,
                hue=color_by,
                style=shape_by,
                s=float(pca_cfg["point_size"]),
                edgecolor="black",
                linewidth=0.5,
                alpha=0.85,
                ax=axis,
            )
            if pca_cfg.get("label_samples", True):
                for sample, row in result.coordinates.iterrows():
                    axis.text(
                        row[x_name],
                        row[y_name],
                        f" {sample}",
                        fontsize=float(pca_cfg["font_size"]),
                    )
            x_var = result.explained_variance.loc[
                x_name, "explained_variance_percent"
            ]
            y_var = result.explained_variance.loc[
                y_name, "explained_variance_percent"
            ]
            axis.set_xlabel(f"{x_name} ({x_var:.1f}%)")
            axis.set_ylabel(f"{y_name} ({y_var:.1f}%)")
            axis.axhline(0, color="0.8", linewidth=0.6, zorder=0)
            axis.axvline(0, color="0.8", linewidth=0.6, zorder=0)
            figure.tight_layout()
        else:
            names = [f"PC{value}" for value in axes]
            figure = plt.figure(figsize=(9.0, 7.0))
            axis = figure.add_subplot(111, projection="3d")
            color_values = None
            if color_by:
                categories = pd.Categorical(result.coordinates[color_by])
                palette = sns.color_palette("tab10", len(categories.categories))
                color_values = [palette[code] for code in categories.codes]
            axis.scatter(
                result.coordinates[names[0]],
                result.coordinates[names[1]],
                result.coordinates[names[2]],
                s=float(pca_cfg["point_size"]),
                c=color_values or "#315a7d",
                edgecolor="black",
                linewidth=0.4,
                alpha=0.8,
            )
            if pca_cfg.get("label_samples", True):
                for sample, row in result.coordinates.iterrows():
                    axis.text(
                        row[names[0]],
                        row[names[1]],
                        row[names[2]],
                        str(sample),
                        fontsize=float(pca_cfg["font_size"]),
                    )
            for setter, name in zip(
                (axis.set_xlabel, axis.set_ylabel, axis.set_zlabel),
                names,
            ):
                percent = result.explained_variance.loc[
                    name, "explained_variance_percent"
                ]
                setter(f"{name} ({percent:.1f}%)")
            figure.tight_layout()
        _save_figure(
            figure,
            directory / f"{prefix}_PCA_{request}",
            formats,
            dpi,
        )


def write_pca_result(result: PCAResult, output_dir: str | Path) -> None:
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    result.hellinger.to_csv(
        directory / "hellinger_matrix.tsv",
        sep="\t",
        float_format="%.12g",
    )
    result.coordinates.to_csv(
        directory / "pca_coordinates.tsv",
        sep="\t",
        float_format="%.12g",
    )
    result.explained_variance.to_csv(
        directory / "pca_explained_variance.tsv",
        sep="\t",
        float_format="%.12g",
    )
    result.loadings.to_csv(
        directory / "pca_loadings.tsv",
        sep="\t",
        float_format="%.12g",
    )
