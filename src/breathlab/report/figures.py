"""Figures (matplotlib, Agg backend): Okabe-Ito colours, each line also told apart by
its style so the figures stay legible in greyscale; no sample labels.

Every function draws with a :class:`~breathlab.report.style.Look` (dev log M29): the
default is the look of the report; ``report/figdata.py`` keeps what a figure is drawn
from, so a finished run's figures can be drawn again in another style."""

from __future__ import annotations

import textwrap
import warnings
from collections.abc import Callable
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator
from sklearn.metrics import auc, roc_curve

from breathlab.report.style import BLUE, DEFAULT_LOOK, GREY, MARKERS, PALETTE, VERMILION, Look

__all__ = ["BLUE", "DRAW", "GREY", "MARKERS", "PALETTE", "VERMILION"]


def _context(look: Look, small: bool = False):
    return plt.style.context(["default", look.rc(small)])


def roc_figure(
    folds: list[dict],
    oof: pd.DataFrame,
    path: Path,
    title: str,
    curve_label: str = "pooled out-of-fold",
    look: Look = DEFAULT_LOOK,
) -> None:
    """Mean ROC over outer folds (± 1 SD band) and the pooled out-of-fold ROC; without
    folds (a frozen model on new data) only the one curve of ``oof``."""
    grid = np.linspace(0, 1, 101)
    tprs = []
    for fold in folds:
        if len(np.unique(fold["y_true"])) < 2:
            continue
        fpr, tpr, _ = roc_curve(fold["y_true"], fold["y_prob"])
        interp = np.interp(grid, fpr, tpr)
        interp[0] = 0.0
        tprs.append(interp)
    fpr_o, tpr_o, _ = roc_curve(oof["y_true"], oof["oof_prob"])
    first, second = look.color(0), look.color(1)
    with _context(look):
        fig, ax = plt.subplots(figsize=look.figsize(5.5, 5))
        if tprs:
            mean_tpr, sd_tpr = np.mean(tprs, axis=0), np.std(tprs, axis=0)
            mean_tpr[-1] = 1.0
            ax.fill_between(
                grid,
                np.clip(mean_tpr - sd_tpr, 0, 1),
                np.clip(mean_tpr + sd_tpr, 0, 1),
                color=first,
                alpha=0.18,
                linewidth=0,
                label="± 1 SD over folds",
            )
            ax.plot(
                grid,
                mean_tpr,
                color=first,
                label=f"mean curve over folds (area {np.trapezoid(mean_tpr, grid):.3f})",
            )
        ax.plot(
            fpr_o,
            tpr_o,
            color=second,
            linestyle="-.",
            label=f"{curve_label} (AUC {auc(fpr_o, tpr_o):.3f})",
        )
        ax.plot([0, 1], [0, 1], color=GREY, linestyle="--", linewidth=look.lw(1), label="chance")
        ax.set(
            xlim=(0, 1), ylim=(0, 1.01), xlabel="1 - specificity", ylabel="sensitivity", title=title
        )
        ax.set_aspect("equal")
        look.grid_on(ax, False)
        ax.legend(loc="lower right")
        fig.tight_layout()
        look.save(fig, path)
        plt.close(fig)


def calibration_figure(
    curve: pd.DataFrame, path: Path, title: str, look: Look = DEFAULT_LOOK
) -> None:
    with _context(look):
        fig, ax = plt.subplots(figsize=look.figsize(5, 5))
        ax.plot([0, 1], [0, 1], color=GREY, linestyle="--", linewidth=look.lw(1), label="ideal")
        ax.plot(
            curve["mean_predicted"],
            curve["observed_rate"],
            marker="o",
            color=look.color(0),
            label="observed (quantile bins)",
        )
        ax.set(
            xlim=(0, 1),
            ylim=(0, 1),
            xlabel="mean predicted probability",
            ylabel="observed proportion of cases",
            title=title,
        )
        ax.set_aspect("equal")
        look.grid_on(ax, False)
        ax.legend(loc="upper left")
        fig.tight_layout()
        look.save(fig, path)
        plt.close(fig)


def permutation_figure(
    null: np.ndarray, observed: float, p: float, path: Path, title: str, look: Look = DEFAULT_LOOK
) -> None:
    with _context(look):
        fig, ax = plt.subplots(figsize=look.figsize(6, 4.2))
        ax.hist(
            null,
            bins=30,
            range=(0, 1),
            color="0.8",
            edgecolor=GREY,
            linewidth=look.lw(0.6),
            label="permuted labels",
        )
        ax.axvline(0.5, color=GREY, linestyle="--", linewidth=look.lw(1.2), label="chance (0.5)")
        ax.axvline(
            observed,
            color=look.color(1),
            linewidth=look.lw(2.5),
            label=f"observed {observed:.3f}, p = {p:.3g}",
        )
        ax.set(xlim=(-0.02, 1.02), xlabel="mean fold AUC", ylabel="permutations", title=title)
        look.grid_on(ax, False)
        ax.legend(loc="upper left")
        fig.tight_layout()
        look.save(fig, path)
        plt.close(fig)


def pca_figure(
    scores: np.ndarray,
    variance: np.ndarray,
    labels: pd.Series,
    levels: list[str],
    flagged: np.ndarray,
    path: Path,
    title: str,
    legend: str,
    look: Look = DEFAULT_LOOK,
) -> None:
    """PC1 against PC2, one colour and marker per value of ``labels`` (legend in the
    order of ``levels``); flagged points get a ring. No sample labels."""
    labels = pd.Series(labels)
    with _context(look):
        fig, ax = plt.subplots(figsize=look.figsize(6.5, 5))
        for i, level in enumerate(levels):
            mask = (labels == level).to_numpy()
            ax.scatter(
                scores[mask, 0],
                scores[mask, 1],
                s=look.s(40),
                color=look.color(i),
                marker=look.marker(i),
                edgecolor="0.15",
                linewidth=look.lw(0.6),
                alpha=0.85,
                label=f"{level} ({int(mask.sum())})",
            )
        if flagged.any():
            ax.scatter(
                scores[flagged, 0],
                scores[flagged, 1],
                s=look.s(170),
                facecolors="none",
                edgecolors="black",
                linewidth=look.lw(1.2),
                label=f"outlier flag ({int(flagged.sum())})",
            )
        ax.set(
            xlabel=f"PC1 ({100 * variance[0]:.1f} %)",
            ylabel=f"PC2 ({100 * variance[1]:.1f} %)",
            title=title,
        )
        look.grid_on(ax, True)
        ax.legend(title=legend, loc="upper left", bbox_to_anchor=(1.01, 1))
        fig.tight_layout()
        look.save(fig, path, bbox_inches="tight")
        plt.close(fig)


def decision_curve_figure(
    curve: pd.DataFrame, path: Path, title: str, look: Look = DEFAULT_LOOK
) -> None:
    """Net benefit of the model, treat-all and treat-none over threshold probabilities."""
    top = max(float(curve["net_benefit_treat_all"].max()), float(curve["net_benefit_model"].max()))
    with _context(look):
        fig, ax = plt.subplots(figsize=look.figsize(6, 4.5))
        t = curve["threshold"]
        ax.plot(t, curve["net_benefit_model"], color=look.color(0), label="model")
        ax.plot(
            t,
            curve["net_benefit_treat_all"],
            color=look.color(1),
            linestyle="--",
            label="treat all",
        )
        ax.plot(t, curve["net_benefit_treat_none"], color=GREY, linestyle=":", label="treat none")
        # NEW: display only - the y axis ends a little below zero (negative net benefit is
        # cut off, as usual in decision-curve plots) and spans at least 0.05
        ax.set_ylim(-0.1 * max(top, 0.05), 1.05 * max(top, 0.05))
        ax.set(
            xlim=(float(t.min()), float(t.max())),
            xlabel="threshold probability",
            ylabel="net benefit",
            title=title,
        )
        look.grid_on(ax, False)
        ax.legend(loc="upper right")
        fig.tight_layout()
        look.save(fig, path)
        plt.close(fig)


def bland_altman_figure(
    first: np.ndarray,
    second: np.ndarray,
    limits: dict[str, float],
    levels: list[str],
    path: Path,
    title: str,
    look: Look = DEFAULT_LOOK,
) -> None:
    """Difference against mean of two replicates with bias and limits of agreement."""
    points, limit = look.color(0), look.color(1)
    with _context(look):
        fig, ax = plt.subplots(figsize=look.figsize(6, 4.5))
        ax.scatter((first + second) / 2, first - second, s=look.s(18), color=points, alpha=0.7)
        ax.axhline(0, color=GREY, linestyle=":", linewidth=look.lw(1))
        ax.axhline(limits["bias"], color=limit, label=f"mean difference {limits['bias']:.3g}")
        for key in ("loa_low", "loa_high"):
            ax.axhline(limits[key], color=limit, linestyle="--", linewidth=look.lw(1.2))
        ax.plot([], [], color=limit, linestyle="--", label="95% limits of agreement")
        ax.set(
            xlabel=f"mean of {levels[0]} and {levels[1]}",
            ylabel=f"{levels[0]} - {levels[1]}",
            title=title,
        )
        look.grid_on(ax, False)
        ax.legend(loc="best")
        fig.tight_layout()
        look.save(fig, path)
        plt.close(fig)


def _style(look: Look, i: int) -> dict[str, object]:
    """Colour and line style of category ``i`` (greyscale-safe, as the PCA markers)."""
    return {"color": look.color(i), "linestyle": look.linestyle(i)}


def _suptitle(fig, title: str, look: Look) -> None:
    """The figure title, wrapped to the figure's width (a long title was cut off when
    a figure had one narrow panel)."""
    size = look.fs(12)
    # NEW: display only - about 0.55 em per character of the default sans-serif font
    chars = max(20, int(fig.get_figwidth() * 72 / (0.55 * size)))
    fig.suptitle(textwrap.fill(title, chars), fontsize=size)


def _finish_multiples(fig, axes, title: str, path: Path, look: Look) -> None:
    """Title on top, one legend below the panels, saved and closed."""
    handles, labels = axes.flat[0].get_legend_handles_labels()
    _suptitle(fig, title, look)
    fig.legend(
        handles,
        labels,
        loc="outside lower center",
        ncol=min(len(labels), 4),
        frameon=False,
        markerscale=2,
    )
    with warnings.catch_warnings():  # a date range of minutes: the locator's fallback is fine
        warnings.filterwarnings("ignore", "AutoDateLocator was unable", UserWarning)
        look.save(fig, path)
    plt.close(fig)


def _grid(n: int, columns: int = 5) -> tuple[int, int]:
    columns = min(columns, max(n, 1))
    return -(-n // columns), columns


def dates_figure(
    dates: pd.Series,
    cohort: pd.Series,
    levels: list[str],
    path: Path,
    title: str,
    look: Look = DEFAULT_LOOK,
):
    """Measurement dates per cohort as points (one row per cohort, slight vertical
    jitter so equal dates stay visible). No sample labels."""
    dates, cohort = pd.Series(dates), pd.Series(cohort)
    rng = np.random.default_rng(0)  # display jitter only
    with _context(look):
        fig, ax = plt.subplots(figsize=look.figsize(8, 1.2 + 0.6 * len(levels)))
        for i, level in enumerate(levels):
            when = pd.to_datetime(dates[(cohort == level).to_numpy()]).dropna()
            y = np.full(len(when), float(i)) + rng.uniform(-0.2, 0.2, len(when))
            ax.scatter(
                when,
                y,
                s=look.s(16),
                color=look.color(i),
                marker=look.marker(i),
                alpha=0.7,
                linewidth=0,
            )
        ax.set_yticks(range(len(levels)), [f"{level}" for level in levels])
        ax.set_ylim(-0.6, len(levels) - 0.4)
        ax.set(xlabel="measurement date", title=title)
        look.grid_on(ax, True, axis="x")
        fig.autofmt_xdate()
        fig.tight_layout()
        look.save(fig, path)
        plt.close(fig)


def curves_figure(
    summary: pd.DataFrame,
    levels: list[str],
    path: Path,
    title: str,
    unit: str,
    look: Look = DEFAULT_LOOK,
):
    """Small multiples, one panel per sensor: per cohort the median over persons (line)
    and the quartiles (band) of the value at every second. ``summary``: cohort, sensor,
    t, q1, median, q3."""
    sensors = sorted(set(summary["sensor"]))
    rows, columns = _grid(len(sensors))
    with _context(look, small=True):
        fig, axes = plt.subplots(
            rows,
            columns,
            figsize=look.figsize(3.2 * columns, 2.6 * rows + 1.0),
            squeeze=False,
            layout="constrained",
        )
        for ax, sensor in zip(axes.flat, sensors, strict=False):
            part = summary[summary["sensor"] == sensor]
            for i, level in enumerate(levels):
                one = part[part["cohort"] == level].sort_values("t")
                if one.empty:
                    continue
                style = _style(look, i)
                ax.fill_between(one["t"], one["q1"], one["q3"], color=style["color"], alpha=0.15)
                ax.plot(one["t"], one["median"], linewidth=look.lw(1.6), label=level, **style)
            ax.set_title(sensor)
            look.grid_on(ax, True)
        for ax in axes.flat[len(sensors) :]:
            ax.axis("off")
        for ax in axes[-1]:
            ax.set_xlabel("s")
        for ax in axes[:, 0]:
            ax.set_ylabel(unit)
        _finish_multiples(fig, axes, title, path, look)


def sensor_time_figure(
    frame: pd.DataFrame,
    levels: list[str],
    path: Path,
    title: str,
    unit: str,
    log: bool = True,
    look: Look = DEFAULT_LOOK,
):
    """Small multiples, one panel per sensor: a value against the measurement date,
    coloured by cohort (log scale unless ``log`` is False; each panel its own scale).
    ``frame``: date, sensor, value, cohort."""
    sensors = sorted(set(frame["sensor"]))
    rows, columns = _grid(len(sensors))
    with _context(look, small=True):
        fig, axes = plt.subplots(
            rows,
            columns,
            figsize=look.figsize(3.2 * columns, 2.6 * rows + 1.0),
            squeeze=False,
            layout="constrained",
        )
        for ax, sensor in zip(axes.flat, sensors, strict=False):
            part = frame[frame["sensor"] == sensor]
            for i, level in enumerate(levels):
                one = part[part["cohort"] == level]
                ax.scatter(
                    pd.to_datetime(one["date"]),
                    one["value"],
                    s=look.s(10),
                    color=look.color(i),
                    marker=look.marker(i),
                    alpha=0.6,
                    linewidth=0,
                    label=level,
                )
            if log:
                ax.set_yscale("log")
            ax.set_title(sensor)
            look.grid_on(ax, True)
            locator = mdates.AutoDateLocator(maxticks=4)
            ax.xaxis.set_major_locator(locator)
            ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
            ax.tick_params(axis="x", labelsize=look.fs(8))
        for ax in axes.flat[len(sensors) :]:
            ax.axis("off")
        for ax in axes[:, 0]:
            ax.set_ylabel(unit)
        _finish_multiples(fig, axes, title, path, look)


def pca_panels_figure(
    panels: list[tuple], path: Path, title: str, look: Look = DEFAULT_LOOK
) -> None:
    """PC1 against PC2, one panel per device (``panels``: name, scores, variance, labels,
    flagged). The same colour and marker per label in every panel, one legend below;
    flagged points get a ring. No sample labels."""
    levels = sorted({str(v) for _, _, _, labels, _ in panels for v in labels})
    rows, columns = _grid(len(panels), 3)
    with _context(look, small=True):
        fig, axes = plt.subplots(
            rows,
            columns,
            figsize=look.figsize(4.2 * columns, 3.8 * rows + 1.0),
            squeeze=False,
            layout="constrained",
        )
        handles: dict[str, object] = {}
        ring = None
        for ax, (name, scores, variance, labels, flagged) in zip(axes.flat, panels, strict=False):
            labels = pd.Series(labels).astype(str).to_numpy()
            flagged = np.asarray(flagged, dtype=bool)
            for i, level in enumerate(levels):
                mask = labels == level
                if not mask.any():
                    continue
                handles[level] = ax.scatter(
                    scores[mask, 0],
                    scores[mask, 1],
                    s=look.s(30),
                    color=look.color(i),
                    marker=look.marker(i),
                    edgecolor="0.15",
                    linewidth=look.lw(0.5),
                    alpha=0.85,
                )
            if flagged.any():
                ring = ax.scatter(
                    scores[flagged, 0],
                    scores[flagged, 1],
                    s=look.s(130),
                    facecolors="none",
                    edgecolors="black",
                    linewidth=look.lw(1.1),
                )
            ax.set(
                title=f"{name} ({len(labels)})",
                xlabel=f"PC1 ({100 * variance[0]:.1f} %)",
                ylabel=f"PC2 ({100 * variance[1]:.1f} %)",
            )
            look.grid_on(ax, True)
        for ax in axes.flat[len(panels) :]:
            ax.axis("off")
        items = [(handles[level], level) for level in levels if level in handles]
        if ring is not None:
            items.append((ring, "outlier flag"))
        _suptitle(fig, title, look)
        fig.legend(
            [h for h, _ in items],
            [label for _, label in items],
            loc="outside lower center",
            ncol=min(len(items), 4),
            frameon=False,
        )
        look.save(fig, path)
        plt.close(fig)


def rsd_figure(
    rsd: np.ndarray, limit: float, path: Path, title: str, look: Look = DEFAULT_LOOK
) -> None:
    """Histogram of the RSD (%) of every feature in the QC samples with the acceptance
    value as a dashed line and the share of features below it."""
    with _context(look):
        fig, ax = plt.subplots(figsize=look.figsize(6.5, 4))
        upper = max(float(np.nanmax(rsd)), limit) * 1.05
        ax.hist(
            rsd, bins=np.linspace(0, upper, 31), color=look.color(0), alpha=0.85, edgecolor="white"
        )
        share = float(np.mean(rsd < limit))
        ax.axvline(limit, color=look.color(1), linestyle="--", linewidth=look.lw(1.8))
        ax.text(
            limit,
            ax.get_ylim()[1] * 0.95,
            f"  {limit:g} %: {100 * share:.0f} % of the features below",
            color=look.color(1),
            va="top",
            fontsize=look.fs(10),
        )
        ax.set(xlabel="RSD in the QC samples (%)", ylabel="features", title=title)
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        look.grid_on(ax, True)
        fig.tight_layout()
        look.save(fig, path)
        plt.close(fig)


# the drawing functions by kind (report/figdata.py stores the kind with the data)
DRAW: dict[str, Callable[..., None]] = {
    "roc": roc_figure,
    "calibration": calibration_figure,
    "permutation": permutation_figure,
    "pca": pca_figure,
    "decision_curve": decision_curve_figure,
    "bland_altman": bland_altman_figure,
    "dates": dates_figure,
    "curves": curves_figure,
    "sensor_time": sensor_time_figure,
    "pca_panels": pca_panels_figure,
    "rsd": rsd_figure,
}
