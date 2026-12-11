"""Charts and markdown for the model report. Matplotlib PNGs (light theme)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

# reference palette: categorical slots 1-2, text inks, recessive grid
BLUE, ORANGE = "#257de0", "#f47230"
INK, INK2, GRID, BAND = "#191919", "#666666", "#e6e6e6", "#f1f1f1"


def _style(ax, title, xlabel, ylabel):
    ax.set_title(title, loc="left", fontsize=12, color=INK, pad=12)
    ax.set_xlabel(xlabel, color=INK2, fontsize=9)
    ax.set_ylabel(ylabel, color=INK2, fontsize=9)
    ax.tick_params(colors=INK2, labelsize=8, length=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def capacity_chart(curves: dict[str, pd.DataFrame], path: Path):
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=150)
    for (name, c), col, dy in zip(curves.items(), [BLUE, ORANGE], [7, -7]):
        x, y = c["share_flagged"] * 100, c["dnas_reached"] * 100
        ax.plot(x, y, color=col, lw=2, marker="o", ms=5, markeredgecolor="white", markeredgewidth=1.5, label=name)
        ax.annotate(name, (x.iloc[-1], y.iloc[-1]), xytext=(6, dy), textcoords="offset points",
                    color=INK, fontsize=8, va="center")
    ax.legend(loc="upper left", fontsize=8, frameon=False)
    rnd = curves[next(iter(curves))]
    ax.plot(rnd["share_flagged"] * 100, rnd["random_would_reach"] * 100, color=INK2, lw=1.2, ls="--")
    ax.annotate("Random", (50, 50), xytext=(6, 0), textcoords="offset points", color=INK2, fontsize=8, va="center")
    ten = curves[next(iter(curves))].iloc[1]
    ax.annotate(f"Top 10% flagged → {ten['dnas_reached']:.0%} of DNAs", (10, ten["dnas_reached"] * 100),
                xytext=(30, -30), textcoords="offset points", fontsize=8, color=INK,
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    ax.set_xlim(0, 60)
    ax.set_ylim(0, 100)
    _style(ax, "Share of missed appointments reached, by how many are flagged (test set)",
           "Appointments flagged (%, highest risk first)", "Missed appointments reached (%)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def calibration_chart(tab: pd.DataFrame, path: Path):
    fig, ax = plt.subplots(figsize=(5.2, 4.2), dpi=150)
    m = max(tab["predicted"].max(), tab["observed"].max()) * 100 * 1.1
    ax.plot([0, m], [0, m], color=INK2, lw=1, ls="--")
    ax.annotate("Perfect calibration", (m * 0.62, m * 0.62), xytext=(4, -12), textcoords="offset points",
                fontsize=8, color=INK2)
    ax.plot(tab["predicted"] * 100, tab["observed"] * 100, color=BLUE, lw=2, marker="o", ms=6,
            markeredgecolor="white", markeredgewidth=1.5)
    ax.set_xlim(0, m)
    ax.set_ylim(0, m)
    _style(ax, "Predicted vs actual DNA rate (test set, risk deciles)", "Predicted risk (%)",
           "Actual DNA rate (%)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


LABELS = {
    "prior_dna_rate": "Past DNA rate", "prior_dnas": "Previous DNAs", "prior_appointments": "Previous appointments",
    "days_since_last_appointment": "Days since last appointment", "prior_patient_cancellations": "Patient cancellations",
    "lead_time_days": "Booking lead time", "age_at_appointment": "Age", "deprivation_decile": "Deprivation decile",
    "distance_km": "Distance to site", "has_mobile": "Has mobile number", "hour_of_day": "Hour of slot",
    "day_of_week": "Day of week", "month": "Month", "treatment_function_code": "Specialty", "site_code": "Site",
    "slot_minutes": "Slot length", "is_first_attendance": "First vs follow-up",
    "consultation_medium": "Face to face / phone / video", "sex": "Sex",
    "clinic_dna_rate_90d": "Clinic's DNA rate (last 90 days)",
}


def importance_chart(imp: pd.DataFrame, path: Path, top: int = 15):
    d = imp.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 4.8), dpi=150)
    ax.barh([LABELS.get(f, f) for f in d["feature"]], d["mean_abs_shap"], color=BLUE, height=0.6)
    for y, v in enumerate(d["mean_abs_shap"]):
        ax.text(v, y, f" {v:.3f}", va="center", fontsize=7, color=INK2)
    _style(ax, "What drives the risk score: mean |SHAP| (log-odds, test set)", "Average impact on risk score", "")
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def dependence_chart(df: pd.DataFrame, shap_df: pd.DataFrame, path: Path):
    """How the score moves with the two most actionable drivers."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), dpi=150)
    pdna = df["prior_dnas"].clip(upper=5)
    g = shap_df["prior_dnas"].add(shap_df["prior_dna_rate"]).groupby(pdna).mean()
    axes[0].bar([str(int(i)) if i < 5 else "5+" for i in g.index], g.values, color=BLUE, width=0.6)
    axes[0].axhline(0, color=INK2, lw=0.8)
    _style(axes[0], "Previous missed appointments", "Number of previous DNAs", "Effect on risk (log-odds)")
    lt = pd.cut(df["lead_time_days"], [0, 14, 28, 56, 84, 126, 365],
                labels=["<2w", "2-4w", "4-8w", "8-12w", "12-18w", "18w+"])
    g2 = shap_df["lead_time_days"].groupby(lt, observed=True).mean()
    axes[1].bar(g2.index.astype(str), g2.values, color=BLUE, width=0.6)
    axes[1].axhline(0, color=INK2, lw=0.8)
    _style(axes[1], "Booking lead time", "Weeks between booking and appointment", "")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fairness_chart(fair: pd.DataFrame, path: Path):
    f = fair[fair["reportable"]].copy()
    dims = list(dict.fromkeys(f["dimension"]))
    fig, axes = plt.subplots(1, 2, figsize=(10, 0.32 * len(f) + 1.6), dpi=150, sharey=True)
    labels, ys, y = [], [], 0
    for d in dims:
        for _, r in f[f["dimension"] == d].iterrows():
            labels.append(f"{r['group']}")
            ys.append(y)
            y += 1
        y += 0.6
    f["y"] = ys
    for ax, col, title in [(axes[0], "calib_ratio", "Calibration (predicted ÷ actual)"),
                           (axes[1], "recall_ratio", "Share of DNAs found vs all patients (95% CI)")]:
        ax.axvspan(0.8, 1.25, color=BAND, zorder=0)
        ax.axvline(1, color=INK2, lw=0.8)
        key = "calibration" if col == "calib_ratio" else "recall"
        ok = ~(f["status"].str.startswith("REVIEW") & f["status"].str.contains(key, regex=False))
        if col == "recall_ratio":
            ax.hlines(f["y"], f["recall_ratio_lo"], f["recall_ratio_hi"], color=INK2, lw=1, zorder=2)
        ax.scatter(f.loc[ok, col], f.loc[ok, "y"], color=BLUE, s=36, zorder=3, edgecolor="white", lw=1.2,
                   label="No clear gap")
        ax.scatter(f.loc[~ok, col], f.loc[~ok, "y"], color=ORANGE, marker="D", s=36, zorder=3, edgecolor="white",
                   lw=1.2, label="Review (95% CI outside band)")
        _style(ax, title, "Ratio (shaded band = 0.8–1.25)", "")
        ax.grid(axis="y", visible=False)
        hi = f["recall_ratio_hi"].max() if col == "recall_ratio" else f[col].max()
        ax.set_xlim(0, max(2.0, hi * 1.05))
    axes[0].set_yticks(ys, labels)
    axes[0].invert_yaxis()
    # dimension headers
    start = 0
    for d in dims:
        k = (f["dimension"] == d).sum()
        axes[0].annotate(d.replace("_", " ").title(), (0, start - 0.7), xycoords=("axes fraction", "data"),
                         xytext=(-130, 0), textcoords="offset points", fontsize=8, color=INK, weight="bold")
        start += k + 0.6
    fig.legend(*axes[1].get_legend_handles_labels(), loc="lower center", ncol=2, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def fmt_pct(x):
    return "–" if pd.isna(x) else f"{x:.1%}"


def table(df: pd.DataFrame, cols: dict) -> str:
    head = "| " + " | ".join(cols.values()) + " |\n|" + "---|" * len(cols) + "\n"
    rows = []
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, float):
                cells.append(f"{v:.3f}" if c in ("calib_ratio", "recall_ratio", "fpr_ratio", "auc", "roc_auc",
                                                 "pr_auc", "brier", "ece", "min_recall_ratio",
                                                 "max_recall_ratio", "lift")
                             else fmt_pct(v))
            elif isinstance(v, (int, np.integer)):
                cells.append(f"{v:,}")
            else:
                cells.append(str(v))
        rows.append("| " + " | ".join(cells) + " |")
    return head + "\n".join(rows) + "\n"
