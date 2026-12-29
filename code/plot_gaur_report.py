"""Generate 300 dpi publication-grade figures for the Gaur (2023) replication report.

All values are loaded directly from verified CSV/JSON files inside `results/` and
the raw DMDD archive (`dataset/deezer.zip`). The original
`results/figures/baseline_dmdd_traversal_plot.png` is intentionally left untouched.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

EXP_ROOT = Path(__file__).resolve().parents[1]
if str(EXP_ROOT) not in sys.path:
    sys.path.insert(0, str(EXP_ROOT))

from src.models.baseline_gaur.dmdd_loader import load_dmdd_raw  # noqa: E402

TABLES_DIR = EXP_ROOT / "results" / "tables"
PLAYLISTS_DIR = EXP_ROOT / "results" / "playlists"
FIGURES_DIR = EXP_ROOT / "results" / "figures"

# Cohesive muted academic palette (colorblind-safe)
COLOR_BLUE = "#1F4E79"
COLOR_TEAL = "#2E8B8B"
COLOR_ORANGE = "#C86D2D"
COLOR_RED = "#A63A3A"
COLOR_SLATE = "#6B7280"
COLOR_LIGHT_GRAY = "#CBD5E1"

METRIC_ORDER = ["euclidean", "manhattan", "jaccard", "cosine", "random"]
METRIC_LABELS = {
    "euclidean": "Euclidean",
    "manhattan": "Manhattan",
    "jaccard": "Jaccard",
    "cosine": "Cosine",
    "random": "Random",
}
METRIC_COLORS = {
    "euclidean": COLOR_BLUE,
    "manhattan": COLOR_TEAL,
    "jaccard": COLOR_SLATE,
    "cosine": COLOR_RED,
    "random": COLOR_ORANGE,
}

ROUTE_ORDER = [
    "Diagonal_Q3_to_Q1",
    "Diagonal_Q1_to_Q3",
    "Diagonal_Q4_to_Q2",
    "Diagonal_Q2_to_Q4",
    "Horizontal_Q3_to_Q4",
    "Horizontal_Q4_to_Q3",
    "Horizontal_Q1_to_Q2",
    "Horizontal_Q2_to_Q1",
    "Vertical_Q1_to_Q4",
    "Vertical_Q4_to_Q1",
    "Vertical_Q3_to_Q2",
    "Vertical_Q2_to_Q3",
]


def fmt_id(value: float, decimals: int = 3) -> str:
    """Format a number using Indonesian decimal comma and dot thousands separator."""
    formatted = f"{value:,.{decimals}f}"
    return formatted.replace(",", "_").replace(".", ",").replace("_", ".")


def comma_formatter(decimals: int = 2) -> FuncFormatter:
    return FuncFormatter(lambda x, _pos: fmt_id(x, decimals))


def route_label(route: str) -> str:
    direction, rest = route.split("_", 1)
    src, dst = rest.split("_to_")
    dir_map = {"Diagonal": "Diag.", "Horizontal": "Horiz.", "Vertical": "Vert."}
    return f"{dir_map[direction]} {src} -> {dst}"


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Serif",
            "font.size": 8.5,
            "axes.titlesize": 9.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.5,
            "axes.edgecolor": "#334155",
            "axes.linewidth": 0.7,
            "xtick.labelsize": 7.8,
            "ytick.labelsize": 7.8,
            "legend.fontsize": 7.6,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.dpi": 300,
            "savefig.facecolor": "white",
        }
    )


def plot_traversal_v2(out_path: Path) -> None:
    """Fixed visual version of the DMDD Q3->Q1 Euclidean traversal plot."""
    df_dmdd = load_dmdd_raw(download_if_missing=False)
    df_pl = pd.read_csv(PLAYLISTS_DIR / "baseline_euclidean_dmdd_playlist.csv")

    fig, ax = plt.subplots(figsize=(5.5, 5.1))

    # Background songs (all 18,644 DMDD points)
    ax.scatter(
        df_dmdd["valence"],
        df_dmdd["arousal"],
        s=9,
        alpha=0.22,
        color="#94A3B8",
        edgecolors="none",
        label=f"Lagu DMDD (n = {fmt_id(len(df_dmdd), 0)})",
        zorder=1,
    )

    # Quadrant dividers
    ax.axhline(0.0, color="#475569", linewidth=0.8, linestyle="--", alpha=0.65, zorder=2)
    ax.axvline(0.0, color="#475569", linewidth=0.8, linestyle="--", alpha=0.65, zorder=2)

    # Ideal linear path
    p_start = (float(df_pl.iloc[0]["valence"]), float(df_pl.iloc[0]["arousal"]))
    p_end = (float(df_pl.iloc[-1]["valence"]), float(df_pl.iloc[-1]["arousal"]))
    ax.plot(
        [p_start[0], p_end[0]],
        [p_start[1], p_end[1]],
        color=COLOR_RED,
        linestyle=":",
        linewidth=1.4,
        label="Lintasan linear ideal",
        zorder=3,
    )

    # Actual selected playlist trajectory
    ax.plot(
        df_pl["valence"],
        df_pl["arousal"],
        color=COLOR_BLUE,
        linewidth=1.7,
        label="Daftar putar terpilih (Euclidean, K = 7)",
        zorder=4,
    )
    ax.scatter(
        df_pl["valence"],
        df_pl["arousal"],
        s=42,
        color=COLOR_BLUE,
        edgecolors="white",
        linewidths=0.7,
        zorder=5,
    )
    ax.scatter(
        [p_start[0]],
        [p_start[1]],
        s=78,
        marker="s",
        color=COLOR_ORANGE,
        edgecolors="white",
        linewidths=0.9,
        label="Lagu awal (Q3: Foo Fighters)",
        zorder=6,
    )
    ax.scatter(
        [p_end[0]],
        [p_end[1]],
        s=95,
        marker="*",
        color=COLOR_TEAL,
        edgecolors="white",
        linewidths=0.7,
        label="Lagu tujuan (Q1: Taylor Swift)",
        zorder=6,
    )

    # Step index labels with alternating offsets to prevent overlap
    for idx, row in df_pl.iterrows():
        dy = 7 if idx % 2 == 0 else -11
        ax.annotate(
            str(int(row["step"])),
            (row["valence"], row["arousal"]),
            textcoords="offset points",
            xytext=(0, dy),
            ha="center",
            fontsize=6.8,
            fontweight="bold",
            color="#0F172A",
            zorder=7,
        )

    # Quadrant captions placed safely in corners away from points & legend
    quad_style = {"fontsize": 7.4, "color": "#334155", "fontweight": "bold"}
    ax.text(0.96, 0.96, "Q1: Senang / Bersemangat", ha="right", va="top", transform=ax.transAxes, **quad_style)
    ax.text(0.04, 0.96, "Q2: Marah / Cemas", ha="left", va="top", transform=ax.transAxes, **quad_style)
    ax.text(0.04, 0.04, "Q3: Sedih / Depresi", ha="left", va="bottom", transform=ax.transAxes, **quad_style)
    ax.text(0.96, 0.04, "Q4: Tenang / Puas", ha="right", va="bottom", transform=ax.transAxes, **quad_style)

    ax.set_xlim(-1.08, 1.08)
    ax.set_ylim(-1.08, 1.08)
    ax.set_xlabel("Valence (skala linear [-1,0; +1,0])")
    ax.set_ylabel("Arousal (skala linear [-1,0; +1,0])")
    ax.xaxis.set_major_formatter(comma_formatter(1))
    ax.yaxis.set_major_formatter(comma_formatter(1))
    ax.grid(True, linestyle="--", linewidth=0.45, alpha=0.4)
    ax.set_title(
        "Lintasan Daftar Putar Baseline Gaur (2023) pada DMDD\n"
        "Rute Q3 ke Q1 (Mode Mood-Only, N = 12, K = 7)",
        pad=10,
    )

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.14),
        ncol=2,
        frameon=True,
        edgecolor=COLOR_LIGHT_GRAY,
    )

    fig.subplots_adjust(left=0.14, right=0.97, top=0.88, bottom=0.25)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


def plot_quadrant_skew(out_path: Path) -> None:
    """Compare song counts vs unique V-A coordinate counts across DMDD quadrants."""
    stats = json.loads((TABLES_DIR / "dmdd_distribution_stats.json").read_text(encoding="utf-8"))
    keys = ["Q1_Happy", "Q2_Angry", "Q3_Sad", "Q4_Calm"]
    labels = ["Q1\n(Senang)", "Q2\n(Marah)", "Q3\n(Sedih)", "Q4\n(Tenang)"]

    songs = np.array([stats["quadrants_songs_raw_sign"][k] for k in keys], dtype=float)
    points = np.array([stats["quadrants_unique_points_raw_sign"][k] for k in keys], dtype=float)
    ratios = songs / points

    x = np.arange(len(keys))
    width = 0.36

    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    b_songs = ax.bar(x - width / 2, songs, width, color=COLOR_BLUE, label="Jumlah lagu (total 18.644)")
    b_pts = ax.bar(x + width / 2, points, width, color=COLOR_TEAL, label="Titik V-A unik (total 2.720)")

    for rect, val in zip(b_songs, songs, strict=True):
        ax.text(
            rect.get_x() + rect.get_width() / 2,
            val + 110,
            fmt_id(val, 0),
            ha="center",
            va="bottom",
            fontsize=7.3,
            color="#0F172A",
        )
    for rect, val, ratio in zip(b_pts, points, ratios, strict=True):
        ax.text(
            rect.get_x() + rect.get_width() / 2,
            val + 110,
            f"{fmt_id(val, 0)}\n({fmt_id(ratio, 1)}x)",
            ha="center",
            va="bottom",
            fontsize=6.9,
            color="#0F172A",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Jumlah entitas")
    ax.set_ylim(0, max(songs) * 1.18)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: fmt_id(v, 0)))
    ax.grid(axis="y", linestyle="--", linewidth=0.45, alpha=0.45)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title(
        "Ketimpangan Jumlah Lagu terhadap Titik Unik per Kuadran DMDD\n"
        "(Angka dalam kurung menunjukkan rasio lagu per titik unik)",
        pad=10,
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=True, edgecolor=COLOR_LIGHT_GRAY)

    fig.subplots_adjust(left=0.14, right=0.97, top=0.84, bottom=0.25)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


def plot_evenness_comparison(out_path: Path) -> None:
    """Compare step-size variance (evenness, lower is better) across 5 Stage 2 metrics."""
    dmdd = pd.read_csv(TABLES_DIR / "batch_quadrant_experiments_dmdd.csv")
    msd = pd.read_csv(TABLES_DIR / "batch_quadrant_experiments_dmdd_msd224.csv")

    dmdd_var = dmdd.groupby("Distance_Metric")["Evenness_VA_Var"].mean().reindex(METRIC_ORDER)
    msd_var = msd.groupby("Distance_Metric")["Evenness_Audio_Var"].mean().reindex(METRIC_ORDER)

    fig, axes = plt.subplots(1, 2, figsize=(6.2, 3.3), sharey=True)
    y = np.arange(len(METRIC_ORDER))
    labels = [METRIC_LABELS[m] for m in METRIC_ORDER]
    colors = [METRIC_COLORS[m] for m in METRIC_ORDER]

    panels = [
        (axes[0], dmdd_var * 1e4, r"DMDD Mood-Only (n = 4.500)" + "\n" + r"Variansi langkah V-A ($\times 10^{-4}$)", 2),
        (axes[1], msd_var * 1e3, r"DMDD $\cap$ MSD-224 (n = 1.800)" + "\n" + r"Variansi langkah audio ($\times 10^{-3}$)", 3),
    ]
    for ax, vals, title, decs in panels:
        bars = ax.barh(y, vals, color=colors, height=0.62)
        vmax = float(vals.max())
        for bar, v in zip(bars, vals, strict=True):
            ax.text(
                v + vmax * 0.025,
                bar.get_y() + bar.get_height() / 2,
                fmt_id(v, decs),
                va="center",
                ha="left",
                fontsize=7.3,
                color="#0F172A",
            )
        ax.set_xlim(0, vmax * 1.29)
        ax.set_title(title, pad=8, fontsize=8.5)
        ax.xaxis.set_major_formatter(comma_formatter(1))
        ax.grid(axis="x", linestyle="--", linewidth=0.45, alpha=0.45)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels)
    axes[0].invert_yaxis()

    ratio_dmdd = float(dmdd_var["cosine"] / dmdd_var["euclidean"])
    fig.suptitle(
        "Perbandingan Ketidakrataan Langkah (Evenness Variance) Lima Metrik Tahap Kedua",
        fontsize=9.5,
        fontweight="bold",
        y=1.01,
    )
    fig.supxlabel(
        "Rata-rata variansi langkah (lebih rendah lebih merata)",
        fontsize=8.2,
        y=0.02,
    )
    fig.text(
        0.5,
        -0.04,
        f"Catatan: pada DMDD mood-only, variansi Cosine {fmt_id(ratio_dmdd, 1)} kali lebih tinggi dibandingkan Euclidean.",
        ha="center",
        fontsize=7.2,
        style="italic",
        color="#334155",
    )

    fig.tight_layout(rect=(0.0, 0.05, 1.0, 0.98), w_pad=1.8)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


def plot_msd_k_tradeoff(out_path: Path) -> None:
    """Plot the K = 3, 7, 11 trade-off between Mood PCC and Audio PCC on MSD-224."""
    msd = pd.read_csv(TABLES_DIR / "batch_quadrant_experiments_dmdd_msd224.csv")
    euc = msd[msd["Distance_Metric"] == "euclidean"]

    k_vals = sorted(euc["K_Neighbors"].unique())
    n_vals = sorted(euc["Playlist_Length"].unique())

    fig, axes = plt.subplots(1, 2, figsize=(6.1, 3.35), sharex=True)
    n_styles = {
        5: (COLOR_BLUE, "o", "-"),
        12: (COLOR_ORANGE, "s", "--"),
    }

    specs = [
        (axes[0], "Smoothness_PCC", "Mood Smoothness (|PCC|)", (0.45, 0.88)),
        (axes[1], "Audio_Smoothness_PCC", "Audio Smoothness (|PCC|)", (0.20, 0.50)),
    ]
    for ax, col, ylabel, ylim in specs:
        for n_len in n_vals:
            sub = euc[euc["Playlist_Length"] == n_len].groupby("K_Neighbors")[col].mean().reindex(k_vals)
            color, marker, ls = n_styles[int(n_len)]
            ax.plot(
                k_vals,
                sub.values,
                color=color,
                marker=marker,
                linestyle=ls,
                linewidth=1.6,
                markersize=5.5,
                label=f"Panjang daftar putar N = {n_len}",
            )
            for kv, yv in zip(k_vals, sub.values, strict=True):
                dy = 7 if int(n_len) == 5 else -12
                ax.annotate(
                    fmt_id(float(yv), 3),
                    (kv, yv),
                    textcoords="offset points",
                    xytext=(0, dy),
                    ha="center",
                    fontsize=6.9,
                    color=color,
                )

        mean_all = euc.groupby("K_Neighbors")[col].mean().reindex(k_vals)
        ax.plot(
            k_vals,
            mean_all.values,
            color=COLOR_SLATE,
            linestyle=":",
            linewidth=1.2,
            label="Rata-rata gabungan",
        )

        ax.set_ylabel(ylabel)
        ax.set_xlabel("Jumlah titik tetangga K (Tahap 1)")
        ax.set_xticks(k_vals)
        ax.set_xlim(1.9, 12.1)
        ax.set_ylim(*ylim)
        ax.yaxis.set_major_formatter(comma_formatter(2))
        ax.grid(True, linestyle="--", linewidth=0.45, alpha=0.45)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_title("Penurunan Kelurusan Emosi", fontsize=8.8)
    axes[1].set_title("Peningkatan Kelurusan Audio", fontsize=8.8)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.01),
        ncol=3,
        frameon=True,
        edgecolor=COLOR_LIGHT_GRAY,
    )
    fig.suptitle(
        "Pertukaran (Trade-Off) Emosi terhadap Audio saat K Meningkat\n"
        "(DMDD ∩ MSD-224, Metrik Euclidean, n = 360 daftar putar)",
        fontsize=9.4,
        fontweight="bold",
        y=1.04,
    )

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


def plot_routes_heatmap(out_path: Path) -> None:
    """Plot a 2-column heatmap of Mood PCC across 12 bidirectional routes."""
    dmdd = pd.read_csv(TABLES_DIR / "batch_quadrant_experiments_dmdd.csv")
    msd = pd.read_csv(TABLES_DIR / "batch_quadrant_experiments_dmdd_msd224.csv")

    dmdd_r = dmdd[dmdd["Distance_Metric"] == "euclidean"].groupby("Route")["Smoothness_PCC"].mean().reindex(ROUTE_ORDER)
    msd_r = msd[msd["Distance_Metric"] == "euclidean"].groupby("Route")["Smoothness_PCC"].mean().reindex(ROUTE_ORDER)

    matrix = np.column_stack([dmdd_r.to_numpy(dtype=float), msd_r.to_numpy(dtype=float)])

    fig, ax = plt.subplots(figsize=(5.3, 4.9))
    im = ax.imshow(matrix, cmap="YlGnBu", aspect="auto", vmin=0.38, vmax=1.0)

    ax.set_xticks([0, 1])
    ax.set_xticklabels(["DMDD\nMood-Only\n(n = 900)", "DMDD ∩ MSD-224\n78 Fitur\n(n = 360)"])
    ax.set_yticks(np.arange(len(ROUTE_ORDER)))
    ax.set_yticklabels([route_label(r) for r in ROUTE_ORDER])

    # Subtle group separators between Diagonal / Horizontal / Vertical
    ax.axhline(3.5, color="white", linewidth=2.2)
    ax.axhline(7.5, color="white", linewidth=2.2)

    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            val = matrix[i, j]
            text_color = "white" if val >= 0.72 else "#0F172A"
            ax.text(j, i, fmt_id(val, 4), ha="center", va="center", color=text_color, fontsize=7.6, fontweight="bold")

    cbar = fig.colorbar(im, ax=ax, fraction=0.048, pad=0.04)
    cbar.set_label("Rata-rata Mood Smoothness (|PCC|)")
    cbar.ax.yaxis.set_major_formatter(comma_formatter(2))

    ax.set_title(
        "Peta Panas Mood Smoothness pada 12 Rute Dua Arah\n"
        "(Metrik Euclidean, Dikelompokkan per Arah Lintasan)",
        pad=10,
    )

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


def main() -> None:
    configure_style()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    outputs = [
        ("gaur_dmdd_traversal_plot_v2.png", plot_traversal_v2),
        ("gaur_dmdd_quadrant_skew.png", plot_quadrant_skew),
        ("gaur_evenness_cosine_vs_pnorms.png", plot_evenness_comparison),
        ("gaur_msd224_k_tradeoff.png", plot_msd_k_tradeoff),
        ("gaur_12routes_heatmap.png", plot_routes_heatmap),
    ]
    for filename, fn in outputs:
        target = FIGURES_DIR / filename
        fn(target)
        print(f"[+] Saved: {target} ({target.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
