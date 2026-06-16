import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


AP_METRICS = ["AP", "AP50", "AP75"]
AP_SCALE_METRICS = ["AP_small", "AP_medium", "AP_large"]
AR_METRICS = ["AR_1", "AR_10", "AR_100"]
AR_SCALE_METRICS = ["AR_small", "AR_medium", "AR_large"]

COLORS = {
    "AP": "#0F4D92",
    "AP50": "#3775BA",
    "AP75": "#42949E",
    "AP_small": "#B4C0E4",
    "AP_medium": "#7884B4",
    "AP_large": "#484878",
    "AR_1": "#E4CCD8",
    "AR_10": "#D293AA",
    "AR_100": "#B64342",
    "AR_small": "#F0C0CC",
    "AR_medium": "#C987A0",
    "AR_large": "#8A4E66",
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Plot corrected RT-DETRv2 VisDrone10 checkpoint metrics."
    )
    parser.add_argument("--metrics", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    return parser.parse_args()


def apply_style():
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans", "Liberation Sans"]
    plt.rcParams["svg.fonttype"] = "none"
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["font.size"] = 7
    plt.rcParams["axes.spines.right"] = False
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.linewidth"] = 0.8
    plt.rcParams["legend.frameon"] = False
    plt.rcParams["xtick.major.width"] = 0.7
    plt.rcParams["ytick.major.width"] = 0.7


def load_metrics(path):
    df = pd.read_csv(path)
    numeric_cols = ["epoch_index", "epoch_number"] + AP_METRICS + AP_SCALE_METRICS + AR_METRICS + AR_SCALE_METRICS
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    curve = df[df["checkpoint"] != "last"].copy()
    curve = curve.sort_values(["epoch_number", "checkpoint"]).drop_duplicates(
        subset=["epoch_number"], keep="last"
    )
    metric_cols = AP_METRICS + AP_SCALE_METRICS + AR_METRICS + AR_SCALE_METRICS
    curve[metric_cols] = curve[metric_cols] * 100.0
    df[metric_cols] = df[metric_cols] * 100.0
    return df, curve


def add_panel_label(ax, label):
    ax.text(
        -0.12,
        1.05,
        label,
        transform=ax.transAxes,
        fontsize=9,
        fontweight="bold",
        ha="left",
        va="bottom",
    )


def setup_axis(ax, ylabel="COCO metric (%)", xlabel="Epoch"):
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", color="#D8D8D8", linewidth=0.5, alpha=0.5)
    ax.tick_params(axis="both", labelsize=7)


def endpoint_label_positions(end_values, low, high, min_gap):
    items = sorted(end_values, key=lambda item: item[1])
    adjusted = []
    for metric, value in items:
        y = value
        if adjusted and y - adjusted[-1][1] < min_gap:
            y = adjusted[-1][1] + min_gap
        adjusted.append((metric, y))

    overflow = adjusted[-1][1] - high
    if overflow > 0:
        adjusted = [(metric, y - overflow) for metric, y in adjusted]

    underflow = low - adjusted[0][1]
    if underflow > 0:
        adjusted = [(metric, y + underflow) for metric, y in adjusted]

    return dict(adjusted)


def plot_lines(ax, curve, metrics, title, ylim_pad=2.0):
    x = curve["epoch_number"].to_numpy()
    ymin = float(curve[metrics].min().min())
    ymax = float(curve[metrics].max().max())
    ylow = max(0.0, ymin - ylim_pad)
    yhigh = ymax + ylim_pad
    label_positions = endpoint_label_positions(
        [(metric, float(curve[metric].iloc[-1])) for metric in metrics],
        ylow + 0.8,
        yhigh - 0.8,
        min_gap=max(1.6, (yhigh - ylow) * 0.08),
    )
    for metric in metrics:
        y = curve[metric].to_numpy()
        ax.plot(
            x,
            y,
            marker="o",
            markersize=3.5,
            linewidth=1.7,
            color=COLORS[metric],
            label=metric.replace("_", " "),
        )
        label_y = label_positions[metric]
        ax.text(
            x[-1] + 1.5,
            label_y,
            f"{metric.replace('_', ' ')} {y[-1]:.1f}",
            color=COLORS[metric],
            fontsize=6.5,
            va="center",
        )
        if abs(label_y - y[-1]) > 0.5:
            ax.plot(
                [x[-1], x[-1] + 1.1],
                [y[-1], label_y],
                color=COLORS[metric],
                linewidth=0.6,
                alpha=0.75,
            )
    ax.set_title(title, fontsize=8, pad=5)
    ax.set_xlim(float(x.min()) - 2, float(x.max()) + 13)
    ax.set_ylim(ylow, yhigh)
    setup_axis(ax)


def save_figure(fig, out_base, png_dpi=450, tiff_dpi=600):
    out_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_base.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(out_base.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(out_base.with_suffix(".png"), dpi=png_dpi, bbox_inches="tight")
    fig.savefig(out_base.with_suffix(".tiff"), dpi=tiff_dpi, bbox_inches="tight")
    plt.close(fig)


def make_overview(curve, out_dir):
    best = curve.loc[curve["AP"].idxmax()]
    first = curve.iloc[0]
    fig = plt.figure(figsize=(7.2, 5.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.0], wspace=0.36, hspace=0.45)
    axes = [
        fig.add_subplot(gs[0, 0]),
        fig.add_subplot(gs[0, 1]),
        fig.add_subplot(gs[1, 0]),
        fig.add_subplot(gs[1, 1]),
    ]

    plot_lines(axes[0], curve, AP_METRICS, "Detection precision across checkpoints")
    plot_lines(axes[1], curve, AP_SCALE_METRICS, "Average precision by object scale")
    plot_lines(axes[2], curve, AR_METRICS, "Recall under detection budget")
    plot_lines(axes[3], curve, AR_SCALE_METRICS, "Average recall by object scale")

    for label, ax in zip("abcd", axes):
        add_panel_label(ax, label)

    axes[0].axvline(best["epoch_number"], color="#767676", linestyle="--", linewidth=0.8, alpha=0.8)
    axes[0].annotate(
        f"best AP {best['AP']:.1f}\nepoch {int(best['epoch_number'])}",
        xy=(best["epoch_number"], best["AP"]),
        xytext=(best["epoch_number"] - 36, best["AP"] + 6.3),
        arrowprops=dict(arrowstyle="-", color="#767676", linewidth=0.8),
        fontsize=7,
        ha="left",
        va="bottom",
    )

    fig.suptitle(
        "Corrected RT-DETRv2-R18 VisDrone10 checkpoint evaluation",
        fontsize=9,
        fontweight="bold",
        y=0.99,
    )
    fig.text(
        0.01,
        0.005,
        f"Source: corrected checkpoint re-evaluation. AP improves from {first['AP']:.1f} to {best['AP']:.1f}; AP50 reaches {best['AP50']:.1f}.",
        fontsize=6.5,
        color="#4D4D4D",
    )
    save_figure(fig, out_dir / "rtdetrv2_visdrone10_corrected_eval_overview")


def make_single_line_figure(curve, metrics, title, filename, out_dir):
    fig, ax = plt.subplots(figsize=(3.5, 2.45))
    plot_lines(ax, curve, metrics, title)
    save_figure(fig, out_dir / filename)


def make_final_bar(curve, out_dir):
    final = curve.iloc[-1]
    metrics = AP_METRICS + AP_SCALE_METRICS + ["AR_100"] + AR_SCALE_METRICS
    labels = [m.replace("_", "\n") for m in metrics]
    values = [final[m] for m in metrics]
    colors = [COLORS[m] for m in metrics]

    fig, ax = plt.subplots(figsize=(6.9, 2.75))
    x = np.arange(len(metrics))
    bars = ax.bar(x, values, color=colors, edgecolor="#272727", linewidth=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=6.6)
    ax.set_ylabel("COCO metric at epoch 120 (%)")
    ax.set_title("Final corrected baseline metrics", fontsize=8, pad=5)
    ax.grid(axis="y", color="#D8D8D8", linewidth=0.5, alpha=0.5)
    ax.set_ylim(0, max(values) + 8)
    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 1.0,
            f"{value:.1f}",
            ha="center",
            va="bottom",
            fontsize=6.2,
        )
    add_panel_label(ax, "e")
    save_figure(fig, out_dir / "rtdetrv2_visdrone10_final_metrics_bar")


def write_notes(df, curve, out_dir):
    best = curve.loc[curve["AP"].idxmax()]
    last = df[df["checkpoint"] == "last"].iloc[0] if (df["checkpoint"] == "last").any() else curve.iloc[-1]
    lines = [
        "# Corrected Evaluation Figure Notes",
        "",
        "- figure_type: quantitative grid",
        "- source_data: corrected checkpoint-level metrics.csv",
        "- backend: Python / matplotlib only",
        "- metric_units: percentage points; source CSV stores fractions",
        "- curve_points: checkpoint evaluations every 10 epochs; duplicate last checkpoint removed from trend curves",
        f"- best_checkpoint_epoch: {int(best['epoch_number'])}",
        f"- best_AP: {best['AP']:.1f}",
        f"- best_AP50: {best['AP50']:.1f}",
        f"- best_AP75: {best['AP75']:.1f}",
        f"- best_AR_100: {best['AR_100']:.1f}",
        f"- last_AP: {last['AP']:.1f}",
        "",
        "The old training-time AP curve is intentionally not used because it was produced before correcting the VisDrone category-id mapping.",
    ]
    (out_dir / "figure_notes.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    args = parse_args()
    apply_style()
    df, curve = load_metrics(args.metrics)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    make_overview(curve, args.out_dir)
    make_single_line_figure(
        curve,
        AP_METRICS,
        "Corrected AP metrics",
        "rtdetrv2_visdrone10_ap_metrics",
        args.out_dir,
    )
    make_single_line_figure(
        curve,
        AP_SCALE_METRICS,
        "Corrected AP by object scale",
        "rtdetrv2_visdrone10_scale_ap",
        args.out_dir,
    )
    make_single_line_figure(
        curve,
        AR_METRICS,
        "Corrected recall metrics",
        "rtdetrv2_visdrone10_recall_metrics",
        args.out_dir,
    )
    make_single_line_figure(
        curve,
        AR_SCALE_METRICS,
        "Corrected recall by object scale",
        "rtdetrv2_visdrone10_scale_recall",
        args.out_dir,
    )
    make_final_bar(curve, args.out_dir)
    write_notes(df, curve, args.out_dir)

    print(f"wrote figures to: {args.out_dir}")


if __name__ == "__main__":
    main()
