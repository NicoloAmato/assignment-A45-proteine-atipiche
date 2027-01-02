"""Grafiche sobrie in stile relazione scientifica/accademica per l'analisi Ecoli."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .analysis import fit_logistic_mle
from .data_loader import FEATURE_COLS

plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#444444",
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#bbbbbb",
        "grid.linestyle": ":",
        "grid.linewidth": 0.7,
        "grid.alpha": 0.6,
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Liberation Sans", "Arial"],
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "legend.fontsize": 8.5,
        "legend.frameon": False,
    }
)

PALETTE = {
    "primary": "#2b5c8f",
    "secondary": "#6c757d",
    "accent": "#4a7c59",
    "error": "#b84a39",
    "correct": "#4d7ea8",
    "sufficient": "#2b5c8f",
    "borderline": "#c48a2c",
    "insufficient": "#b84a39",
}


def plot_class_distribution(
    class_summary_df: pd.DataFrame,
    output_path: Path | None = None,
) -> plt.Figure:
    """Fig. 1: Distribuzione delle 8 classi di localizzazione."""
    df_plot = class_summary_df.sort_values("count", ascending=True).copy()
    status_labels = {
        "sufficient": "Sufficiente (n ≥ 10)",
        "borderline": "Ridotta / al limite (5 ≤ n < 10)",
        "insufficient": "Insufficiente (n < 5)",
    }
    colors = [PALETTE[s] for s in df_plot["sufficiency_status"]]

    fig, ax = plt.subplots(figsize=(7.6, 4.4), dpi=300)
    ax.grid(axis="y", visible=False)
    bars = ax.barh(
        df_plot["target_class"],
        df_plot["count"],
        color=colors,
        height=0.66,
        edgecolor="none",
    )
    ax.axvline(5, color="#b84a39", linestyle="--", linewidth=1.0, alpha=0.75, label="Soglia 5-fold CV (n = 5)")
    ax.axvline(10, color="#c48a2c", linestyle=":", linewidth=1.1, alpha=0.85, label="Soglia n = 10")

    for bar, (_, row) in zip(bars, df_plot.iterrows()):
        w = bar.get_width()
        ax.text(
            w + 2.2,
            bar.get_y() + bar.get_height() / 2.0,
            f"{int(row['count'])} ({row['percent']:.1f}%)",
            va="center",
            ha="left",
            fontsize=8.6,
            color="#333333",
        )

    ax.set_xlim(0, df_plot["count"].max() * 1.24)
    ax.set_xlabel("Numero di proteine")
    ax.set_ylabel("Classe di localizzazione")
    ax.set_title("Distribuzione delle classi nel dataset Ecoli (N = 336)", loc="left", pad=10)

    from matplotlib.patches import Patch

    handles = [
        Patch(facecolor=PALETTE[k], label=status_labels[k])
        for k in ("sufficient", "borderline", "insufficient")
    ]
    line_handles, _ = ax.get_legend_handles_labels()
    ax.legend(handles=handles + line_handles, loc="lower right")

    fig.tight_layout()
    if output_path is not None:
        fig.savefig(output_path, dpi=300, bbox_inches="tight", metadata={"Software": None})
    return fig


def plot_eda_features(
    df: pd.DataFrame,
    feature_cols: Sequence[str] = FEATURE_COLS,
    output_path: Path | None = None,
) -> plt.Figure:
    """Fig. 2: Correlazione tra descrittori e profili medi per compartimento principale."""
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.6), dpi=300)

    # Pannello a: matrice di correlazione di Pearson
    ax = axes[0]
    ax.grid(False)
    corr = df[list(feature_cols)].corr(method="pearson")
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        annot_kws={"size": 8.4},
        cmap="RdBu_r",
        center=0.0,
        vmin=-1.0,
        vmax=1.0,
        square=True,
        linewidths=0.5,
        linecolor="#f0f0f0",
        cbar_kws={"label": "Correlazione di Pearson (r)", "shrink": 0.82},
        ax=ax,
    )
    ax.set_title("a) Correlazione tra i 7 descrittori (N = 336)", loc="left", pad=8)

    # Pannello b: profili medi (z-score) delle 5 feature continue per le 5 classi principali
    ax = axes[1]
    cont_cols = ["mcg", "gvh", "aac", "alm1", "alm2"]
    main_classes = ["cp", "im", "imU", "pp", "om"]
    sub = df[df["target_class"].isin(main_classes)].copy()
    z_sub = sub[cont_cols].apply(lambda s: (s - s.mean()) / s.std(ddof=0))
    z_sub["target_class"] = sub["target_class"].values
    means = z_sub.groupby("target_class")[cont_cols].mean().loc[main_classes]

    class_styles = {
        "cp": ("#2b5c8f", "-o", "cp (n=143)"),
        "im": ("#b84a39", "-s", "im (n=77)"),
        "imU": ("#d97a2b", "--^", "imU (n=35)"),
        "pp": ("#4a7c59", "-D", "pp (n=52)"),
        "om": ("#6c5b7b", ":v", "om (n=20)"),
    }
    x = np.arange(len(cont_cols))
    for cls in main_classes:
        color, fmt, label = class_styles[cls]
        ax.plot(
            x,
            means.loc[cls].to_numpy(),
            fmt,
            color=color,
            linewidth=1.8,
            markersize=5.6,
            label=label,
        )

    ax.axhline(0.0, color="#888888", linestyle="--", linewidth=0.9, alpha=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(cont_cols)
    ax.set_ylabel("Valore medio standardizzato (z)")
    ax.set_xlabel("Descrittori continui")
    ax.set_title("b) Profilo medio per compartimento (classi con n ≥ 10)", loc="left", pad=8)
    ax.legend(loc="upper left", ncol=2, frameon=False)

    fig.tight_layout(w_pad=2.4)
    if output_path is not None:
        fig.savefig(output_path, dpi=300, bbox_inches="tight", metadata={"Software": None})
    return fig


def plot_error_distance_curve(
    q5_primary: pd.DataFrame,
    q5_benchmark: pd.DataFrame,
    q10_primary: pd.DataFrame,
    eval_primary_df: pd.DataFrame,
    stats_primary: dict,
    primary_label: str = "Regressione logistica",
    benchmark_label: str = "Nearest centroid",
    output_path: Path | None = None,
) -> plt.Figure:
    """Fig. 3: Curva errore/distanza per quintili, decili e distribuzione distanze."""
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.5), dpi=300)

    # Pannello a: Quintili
    ax = axes[0]
    ax.grid(axis="x", visible=False)
    x = np.arange(len(q5_primary))
    y_p = q5_primary["error_rate"].to_numpy() * 100.0
    yerr_p = np.vstack([
        (q5_primary["error_rate"] - q5_primary["ci_low"]).to_numpy() * 100.0,
        (q5_primary["ci_high"] - q5_primary["error_rate"]).to_numpy() * 100.0,
    ])
    ax.errorbar(
        x - 0.07,
        y_p,
        yerr=yerr_p,
        fmt="-o",
        color=PALETTE["primary"],
        capsize=3.2,
        linewidth=1.8,
        markersize=5.5,
        label=primary_label,
    )

    y_b = q5_benchmark["error_rate"].to_numpy() * 100.0
    yerr_b = np.vstack([
        (q5_benchmark["error_rate"] - q5_benchmark["ci_low"]).to_numpy() * 100.0,
        (q5_benchmark["ci_high"] - q5_benchmark["error_rate"]).to_numpy() * 100.0,
    ])
    ax.errorbar(
        x + 0.07,
        y_b,
        yerr=yerr_b,
        fmt="--s",
        color=PALETTE["secondary"],
        capsize=3.0,
        linewidth=1.4,
        markersize=4.8,
        alpha=0.88,
        label=benchmark_label,
    )

    for xi, row in zip(x, q5_primary.itertuples()):
        if xi < 4:
            y_pos = row.ci_high * 100.0 + 2.2
            va = "bottom"
        else:
            y_pos = row.ci_low * 100.0 - 3.5
            va = "top"
        ax.text(
            xi - 0.07,
            y_pos,
            f"{row.error_rate*100:.1f}%",
            ha="center",
            va=va,
            fontsize=8.1,
            color=PALETTE["primary"],
        )

    xtick_labels = [
        f"{r.bin_label}\n[{r.dist_min:.1f}-{r.dist_max:.1f}]"
        for r in q5_primary.itertuples()
    ]
    ax.set_xticks(x)
    ax.set_xticklabels(xtick_labels, fontsize=8.1)
    ax.set_ylabel("Tasso di errore (%) con IC 95%")
    ax.set_xlabel("Quintile di distanza dal centroide vero")
    ax.set_ylim(-2, max(y_p.max(), y_b.max()) * 1.32 + 6)
    ax.set_title("a) Errore per quintili di distanza", loc="left", pad=8)
    ax.legend(loc="upper left")

    # Pannello b: Decili + curva logistica
    ax = axes[1]
    ax.errorbar(
        q10_primary["dist_median"],
        q10_primary["error_rate"] * 100.0,
        yerr=np.vstack([
            (q10_primary["error_rate"] - q10_primary["ci_low"]).to_numpy() * 100.0,
            (q10_primary["ci_high"] - q10_primary["error_rate"]).to_numpy() * 100.0,
        ]),
        fmt="o",
        color=PALETTE["primary"],
        capsize=2.8,
        markersize=5.0,
        linewidth=1.2,
        label="Decili (mediana ± IC 95%)",
    )

    d_obs = eval_primary_df["dist_true_centroid"].to_numpy(dtype=float)
    e_obs = eval_primary_df["is_error"].to_numpy(dtype=int)
    uni_fit = fit_logistic_mle(np.column_stack([np.ones(len(d_obs)), d_obs]), e_obs)
    d_grid = np.linspace(d_obs.min(), min(float(np.percentile(d_obs, 98.5)), 4.2), 200)
    X_grid = np.column_stack([np.ones(len(d_grid)), d_grid])
    eta_grid = X_grid @ uni_fit["beta"]
    se_eta = np.sqrt(np.clip(np.einsum("ij,jk,ik->i", X_grid, uni_fit["cov"], X_grid), 0.0, None))
    p_grid = 1.0 / (1.0 + np.exp(-eta_grid))
    p_lo = 1.0 / (1.0 + np.exp(-(eta_grid - 1.96 * se_eta)))
    p_hi = 1.0 / (1.0 + np.exp(-(eta_grid + 1.96 * se_eta)))
    ax.fill_between(
        d_grid,
        p_lo * 100.0,
        p_hi * 100.0,
        color=PALETTE["error"],
        alpha=0.14,
        linewidth=0,
    )
    ax.plot(
        d_grid,
        p_grid * 100.0,
        color=PALETTE["error"],
        linewidth=1.8,
        label="Andamento logistico (IC 95%)",
    )
    ax.set_xlabel("Distanza euclidea dal centroide vero")
    ax.set_ylabel("Tasso / probabilità di errore (%)")
    ax.set_ylim(-2, 102)
    ax.set_title("b) Risoluzione per decili", loc="left", pad=8)
    ax.legend(loc="upper left")

    # Pannello c: Boxplot + stripplot distanze corrette vs errate
    ax = axes[2]
    ax.grid(axis="x", visible=False)
    plot_df = eval_primary_df.copy()
    plot_df["Esito"] = np.where(plot_df["is_error"] == 1, "Errata", "Corretta")
    order = ["Corretta", "Errata"]
    sns.boxplot(
        data=plot_df,
        x="Esito",
        y="dist_true_centroid",
        hue="Esito",
        order=order,
        palette={"Corretta": "#dbe7f2", "Errata": "#f2d8d5"},
        width=0.42,
        showfliers=False,
        linewidth=1.1,
        legend=False,
        ax=ax,
    )
    sns.stripplot(
        data=plot_df,
        x="Esito",
        y="dist_true_centroid",
        hue="Esito",
        order=order,
        palette={"Corretta": PALETTE["primary"], "Errata": PALETTE["error"]},
        alpha=0.42,
        jitter=0.16,
        size=3.5,
        legend=False,
        ax=ax,
    )
    ax.set_xlabel("Esito della predizione (out-of-fold)")
    ax.set_ylabel("Distanza dal centroide vero")
    ax.set_title("c) Distribuzione delle distanze per esito", loc="left", pad=8)
    ax.text(
        0.03,
        0.95,
        f"Mediane: {stats_primary['dist_median_correct']:.2f} vs {stats_primary['dist_median_error']:.2f}\n"
        f"AUC = {stats_primary['roc_auc_distance']:.3f}  (p = {stats_primary['mannwhitney_p_twosided']:.1e})",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=8.3,
        color="#333333",
    )

    fig.tight_layout(w_pad=2.2)
    if output_path is not None:
        fig.savefig(output_path, dpi=300, bbox_inches="tight", metadata={"Software": None})
    return fig


def plot_within_class_and_sensitivity(
    per_class_df: pd.DataFrame,
    q5_all7: pd.DataFrame,
    q5_cont5: pd.DataFrame,
    q5_rep20: pd.DataFrame,
    stats_primary: dict,
    output_path: Path | None = None,
) -> plt.Figure:
    """Fig. 4: Errore intra-classe e controllo di stabilità su feature continue e CV ripetuta."""
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.4), dpi=300)

    # Pannello a: Controllo intra-classe
    ax = axes[0]
    ax.grid(axis="x", visible=False)
    sub = per_class_df[per_class_df["sufficiency_status"] == "sufficient"].copy()
    x = np.arange(len(sub))
    width = 0.35
    b1 = ax.bar(
        x - width / 2,
        sub["err_rate_low_half"] * 100.0,
        width=width,
        color="#8fb1cc",
        edgecolor="none",
        label="Distanza ≤ mediana di classe",
    )
    b2 = ax.bar(
        x + width / 2,
        sub["err_rate_high_half"] * 100.0,
        width=width,
        color=PALETTE["error"],
        edgecolor="none",
        label="Distanza > mediana di classe",
    )
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 1.0,
                f"{h:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8.0,
                color="#333333",
            )

    ax.set_xticks(x)
    ax.set_xticklabels([f"{r.target_class}\n(n={int(r.n)})" for r in sub.itertuples()])
    ax.set_ylabel("Tasso di errore (%)")
    ax.set_xlabel("Classe (classi con n ≥ 10)")
    ax.set_ylim(0, max(sub["err_rate_high_half"].max(), sub["err_rate_low_half"].max()) * 100.0 + 13)
    ax.set_title("a) Errore intra-classe: proteine tipiche vs atipiche", loc="left", pad=8)
    ax.legend(loc="upper left")

    # Pannello b: Controllo su feature continue e CV ripetuta
    ax = axes[1]
    ax.grid(axis="x", visible=False)
    xq = np.arange(1, len(q5_all7) + 1)
    ax.plot(
        xq,
        q5_all7["error_rate"] * 100.0,
        "-o",
        color=PALETTE["primary"],
        linewidth=1.9,
        markersize=5.5,
        label="7 feature (5-fold CV)",
    )
    ax.plot(
        xq,
        q5_cont5["error_rate"] * 100.0,
        "--^",
        color=PALETTE["accent"],
        linewidth=1.6,
        markersize=5.5,
        label="5 feature continue (senza lip, chg)",
    )
    ax.plot(
        xq,
        q5_rep20["error_rate"] * 100.0,
        ":s",
        color=PALETTE["secondary"],
        linewidth=1.6,
        markersize=5.0,
        label="7 feature (20×5-fold CV)",
    )

    ax.set_xticks(xq)
    ax.set_xticklabels([f"Q{i}" for i in xq])
    ax.set_xlabel("Quintile di distanza dal centroide vero")
    ax.set_ylabel("Tasso di errore (%)")
    ax.set_ylim(-2, max(q5_all7["error_rate"].max(), q5_cont5["error_rate"].max(), q5_rep20["error_rate"].max()) * 100.0 + 10)
    ax.set_title("b) Stabilità rispetto alle feature binarie e ai fold", loc="left", pad=8)
    ax.legend(loc="upper left")

    fig.tight_layout(w_pad=2.4)
    if output_path is not None:
        fig.savefig(output_path, dpi=300, bbox_inches="tight", metadata={"Software": None})
    return fig


def plot_atypical_cases_heatmap(
    atypical_df: pd.DataFrame,
    feature_cols: Sequence[str] = FEATURE_COLS,
    output_path: Path | None = None,
) -> plt.Figure:
    """Fig. 5: Heatmap degli scostamenti Δz per le 12 proteine più lontane dal centroide."""
    dz_cols = [f"dz_{f}" for f in feature_cols]
    mat = atypical_df[dz_cols].to_numpy(dtype=float)

    row_labels = [
        f"{r.seq_name}  ({r.true_class} → {r.pred_class}, d={r.dist_true_centroid:.2f})"
        + (" *" if r.outcome_label == "Errata" else "")
        for r in atypical_df.itertuples()
    ]

    vmax = max(float(np.nanpercentile(np.abs(mat), 98)), 2.5)

    fig, ax = plt.subplots(figsize=(10.2, 5.8), dpi=300)
    ax.grid(False)
    sns.heatmap(
        mat,
        annot=True,
        fmt="+.2f",
        annot_kws={"size": 8.4},
        cmap="RdBu_r",
        center=0.0,
        vmin=-vmax,
        vmax=vmax,
        xticklabels=list(feature_cols),
        yticklabels=row_labels,
        linewidths=0.5,
        linecolor="#f0f0f0",
        cbar_kws={"label": "Scostamento dal centroide vero (Δz)", "shrink": 0.88},
        ax=ax,
    )

    for tick_label, outcome in zip(ax.get_yticklabels(), atypical_df["outcome_label"]):
        tick_label.set_color("#222222")
        if outcome == "Errata":
            tick_label.set_fontweight("bold")

    ax.set_xlabel("Descrittori (spazio standardizzato nel fold)")
    ax.set_ylabel("")
    ax.set_title(
        "Scostamento per descrittore delle 12 proteine più atipiche (* = classificazione errata)",
        loc="left",
        pad=10,
    )

    fig.tight_layout()
    if output_path is not None:
        fig.savefig(output_path, dpi=300, bbox_inches="tight", metadata={"Software": None})
    return fig
