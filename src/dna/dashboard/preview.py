"""Static previews of the headline dashboard pages, drawn from the same exported numbers.

    python run_dashboard.py preview   -> powerbi/preview_value.png, preview_model.png, preview_location.png

These show what the Power BI pages will display (and give images for the funding bid). They are not
the dashboard: the live report is built in Power BI Desktop from powerbi/model.tmdl.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

BLUE, ORANGE, GREEN, RED = "#257de0", "#f47230", "#1b7a36", "#ec4647"
INK, INK2, GRID, BG, LINE = "#191919", "#666666", "#e6e6e6", "#f6f6f4", "#e4e4e0"
SPEC = {"100": "General Surgery", "101": "Urology", "110": "T&O", "120": "ENT", "130": "Ophthalmology",
        "300": "General Medicine", "301": "Gastro", "320": "Cardiology", "330": "Dermatology", "340": "Respiratory",
        "420": "Paediatrics", "502": "Gynaecology", "800": "Oncology"}


def _gbp(v):
    a = abs(v)
    s = f"£{a / 1e6:.2f}m" if a >= 1e6 else (f"£{a / 1e3:.0f}k" if a >= 1e3 else f"£{a:.0f}")
    return ("−" if v < 0 else "") + s


def _card(fig, x, y, w, h, label, value, sub=""):
    ax = fig.add_axes([x, y, w, h])
    ax.set_xticks([]), ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color(LINE)
    ax.text(0.06, 0.74, label, fontsize=9, color=INK2, transform=ax.transAxes)
    ax.text(0.06, 0.34, value, fontsize=20, color=INK, weight="bold", transform=ax.transAxes)
    ax.text(0.06, 0.1, sub, fontsize=7.5, color=INK2, transform=ax.transAxes)


def _style(ax, title):
    ax.set_title(title, loc="left", fontsize=11, color=INK, pad=10)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8, length=0)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def _header(fig, title, sub):
    fig.text(0.02, 0.955, title, fontsize=16, color=INK, weight="bold")
    fig.text(0.02, 0.925, sub, fontsize=9, color=INK2)


def value_page(roi_dir: Path, out: Path):
    s = json.loads((roi_dir / "roi_summary.json").read_text())
    c = s["value_policy_typical"]["central"]
    flows = pd.read_csv(roi_dir / "roi_cashflow.csv")
    sens = pd.read_csv(roi_dir / "roi_sensitivity.csv").head(8).iloc[::-1]
    fig = plt.figure(figsize=(16, 9), dpi=110, facecolor=BG)
    _header(fig, "Value case: what the DNA predictor is worth",
            f"Typical trust (52,700 DNAs a year), central assumptions, recommended policy · from held-out predictions "
            f"{s['test_period'][0]} to {s['test_period'][1]} · synthetic data")
    cards = [("DNAs prevented / year", f"{c['dnas_averted']:,.0f}",
              f"DNA rate {c['dna_rate_before']:.1%} → {c['dna_rate_after']:.1%}"),
             ("Slots recovered / year", f"{c['slots_recovered']:,.0f}", f"{c['clinic_hours_recovered']:,.0f} clinic hours"),
             ("Capacity value / year", _gbp(c["benefit_gbp"]), "at £120 per slot (not cash)"),
             ("Net benefit / year", _gbp(c["net_benefit_per_year_gbp"]), f"after {_gbp(c['running_cost_gbp'])} running cost"),
             ("Return on investment", f"{c['roi_steady_state']:.0%}", f"payback {c['payback_months']:.1f} months"),
             ("3-year NPV", _gbp(c["npv_3yr_gbp"]), "3.5% discount, after implementation")]
    for i, (l, v, sub) in enumerate(cards):
        _card(fig, 0.02 + i * 0.163, 0.76, 0.152, 0.13, l, v, sub)

    ax = fig.add_axes([0.04, 0.08, 0.28, 0.58])
    items = [("Capacity value", c["benefit_gbp"]), ("Staff call time", -c["call_staff_cost_gbp"]),
             ("Texts", -c["sms_cost_gbp"]), ("Licence", -c["licence_gbp"])]
    cum = 0
    for i, (l, v) in enumerate(items):
        ax.bar(i, v, bottom=cum if v < 0 else 0, color=BLUE if v > 0 else ORANGE, width=0.6)
        ax.text(i, (v + 4000) if v > 0 else (cum + v - 4000), _gbp(v), ha="center",
                va="bottom" if v > 0 else "top", fontsize=8, color=INK)
        cum += v
    ax.bar(len(items), cum, color=GREEN, width=0.6)
    ax.text(len(items), cum + 8000, _gbp(cum), ha="center", va="bottom", fontsize=8, color=INK, weight="bold")
    ax.set_xticks(range(len(items) + 1), [i[0] for i in items] + ["Net benefit"], fontsize=8)
    ax.set_ylim(0, c["benefit_gbp"] * 1.12)
    ax.yaxis.set_major_formatter(lambda v, _: _gbp(v))
    _style(ax, "Annual value bridge")

    ax = fig.add_axes([0.40, 0.08, 0.24, 0.58])
    sc = s["value_policy_typical"]
    names = ["conservative", "central", "optimistic"]
    vals = [sc[n]["npv_3yr_gbp"] for n in names]
    ax.barh(range(3), vals, color=[ORANGE, BLUE, GREEN], height=0.55)
    for i, (n, v) in enumerate(zip(names, vals)):
        pb = sc[n]["payback_months"]
        pbt = "" if pb != pb else (" (payback <1 month)" if pb < 1 else f" (payback {pb:.0f} months)")
        ax.text(v, i, f"  {_gbp(v)}{pbt}", va="center",
                fontsize=8.5, color=INK)
    ax.set_yticks(range(3), [n.title() for n in names], fontsize=9)
    ax.set_xlim(0, max(vals) * 1.45)
    ax.xaxis.set_major_formatter(lambda v, _: _gbp(v))
    _style(ax, "3-year NPV by scenario")
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID)

    ax = fig.add_axes([0.76, 0.1, 0.22, 0.56])
    base = sens["npv_central"].iloc[0]
    for i, (_, r) in enumerate(sens.iterrows()):
        lo, hi = sorted([r["npv_if_conservative"], r["npv_if_optimistic"]])
        ax.barh(i, hi - base, left=base, color=BLUE, height=0.6)
        ax.barh(i, lo - base, left=base, color=ORANGE, height=0.6)
    ax.axvline(base, color=INK, lw=1)
    short = {"extra_reminder_effect": "Extra text effect", "cost_per_dna_gbp": "Value per slot",
             "call_effect": "Call effect", "slot_refill_rate": "Slot refill rate", "reach_rate": "Reach rate",
             "call_minutes": "Minutes per call", "call_attempts": "Call attempts", "attend_share": "Attend share",
             "staff_cost_per_hour": "Staff cost / hour", "licence_gbp_per_year": "Licence", "implementation_gbp": "Implementation"}
    ax.set_yticks(range(len(sens)), [short.get(k, k) for k in sens["key"]], fontsize=8)
    ax.xaxis.set_major_formatter(lambda v, _: _gbp(v))
    ax.grid(axis="x", color=GRID)
    _style(ax, "3-year NPV: one assumption at a time")
    ax.text(0, -0.09, "orange = conservative value, blue = optimistic", transform=ax.transAxes, fontsize=7, color=INK2)
    ax.grid(axis="y", visible=False)
    fig.savefig(out, facecolor=BG)
    plt.close(fig)


def model_page(data_dir: Path, out: Path):
    f = pd.read_csv(data_dir / "fact_appointment.csv")
    t = f[f["held_out"] == 1].copy()
    clin = pd.read_csv(data_dir / "dim_clinic.csv", dtype={"treatment_function_code": str})
    t = t.merge(clin[["clinic_code", "treatment_function_code"]], on="clinic_code")
    t["week"] = pd.to_datetime(t["appointment_date"]).dt.to_period("W").dt.start_time
    wk = t.groupby("week").agg(pred=("risk_score", "sum"), act=("actual_dna", "sum"),
                               days=("appointment_date", "nunique"))
    wk = wk[wk["days"] >= 5]  # full working weeks only
    band = t.groupby("risk_band").agg(n=("risk_score", "size"), pred=("risk_score", "mean"), act=("actual_dna", "mean"))
    band = band.reindex(["Low", "Medium", "High"])
    sp = t.groupby("treatment_function_code").agg(pred=("risk_score", "mean"), act=("actual_dna", "mean")).sort_values("act")
    hi = t[t["risk_band"] == "High"]
    fig = plt.figure(figsize=(16, 9), dpi=110, facecolor=BG)
    _header(fig, "Model: predicted versus actual missed appointments",
            f"Held-out period {t['appointment_date'].min()} to {t['appointment_date'].max()} · "
            f"{len(t):,} appointments the model never trained on · synthetic data")
    cards = [("Predicted DNAs", f"{t['risk_score'].sum():,.0f}", "sum of risk scores"),
             ("Actual DNAs", f"{t['actual_dna'].sum():,.0f}", f"DNA rate {t['actual_dna'].mean():.1%}"),
             ("Calibration gap", f"{(t['risk_score'].mean() - t['actual_dna'].mean()) * 100:+.1f} pts", "predicted − actual rate"),
             ("DNAs in High band", f"{hi['actual_dna'].sum() / t['actual_dna'].sum():.0%}",
              f"from {len(hi) / len(t):.0%} of appointments"),
             ("High band precision", f"{hi['actual_dna'].mean():.0%}",
              f"{hi['actual_dna'].mean() / t['actual_dna'].mean():.1f}× the average rate")]
    for i, (l, v, sub) in enumerate(cards):
        _card(fig, 0.02 + i * 0.196, 0.76, 0.185, 0.13, l, v, sub)

    ax = fig.add_axes([0.04, 0.08, 0.40, 0.58])
    ax.plot(wk.index, wk["act"], color=BLUE, lw=2, label="Actual DNAs")
    ax.plot(wk.index, wk["pred"], color=ORANGE, lw=2, ls="--", label="Predicted DNAs")
    ax.set_ylim(0, max(wk.max()) * 1.2)
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    _style(ax, "Weekly predicted vs actual DNAs")

    ax = fig.add_axes([0.50, 0.08, 0.20, 0.58])
    x = range(len(band))
    ax.bar([i - 0.18 for i in x], band["pred"] * 100, width=0.34, color=ORANGE, label="Predicted")
    ax.bar([i + 0.18 for i in x], band["act"] * 100, width=0.34, color=BLUE, label="Actual")
    for i, (_, r) in enumerate(band.iterrows()):
        ax.text(i + 0.18, r["act"] * 100 + 0.3, f"{r['act']:.1%}", ha="center", fontsize=8, color=INK)
    ax.set_xticks(list(x), [f"{b}\n{int(n):,} appts" for b, n in zip(band.index, band["n"])], fontsize=8)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    _style(ax, "DNA rate by risk band")

    ax = fig.add_axes([0.80, 0.08, 0.18, 0.58])
    y = range(len(sp))
    ax.hlines(list(y), sp["pred"] * 100, sp["act"] * 100, color=GRID, lw=2)
    ax.scatter(sp["pred"] * 100, list(y), color=ORANGE, s=30, zorder=3, label="Predicted", edgecolor="white")
    ax.scatter(sp["act"] * 100, list(y), color=BLUE, s=30, zorder=3, label="Actual", edgecolor="white")
    ax.set_yticks(list(y), [SPEC.get(c, c) for c in sp.index], fontsize=8)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    _style(ax, "DNA rate by specialty")
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID)
    fig.savefig(out, facecolor=BG)
    plt.close(fig)


def location_page(data_dir: Path, out: Path):
    """Page 7: where patients travel from. Bubbles = postcode districts (all sites together)."""
    import numpy as np
    area = pd.read_csv(data_dir / "fact_area.csv", dtype={"postcode_district": str})
    sites = pd.read_csv(data_dir / "dim_site.csv")
    fa = pd.read_csv(data_dir / "fact_appointment.csv", usecols=["distance_band", "actual_dna"])
    up = pd.read_csv(data_dir / "fact_upcoming.csv", usecols=["distance_km", "travel_minutes"])
    lat0, lon0 = sites["latitude"].iloc[0], sites["longitude"].iloc[0]
    kx = 111.2 * np.cos(np.radians(lat0))

    ok = area[area["suppressed"] == 0]
    d = ok.groupby("postcode_district").agg(appointments=("appointments", "sum"), dnas=("dnas", "sum"),
                                           latitude=("latitude", "first"), longitude=("longitude", "first"))
    d["rate"] = d["dnas"] / d["appointments"]
    fig = plt.figure(figsize=(16, 9), dpi=110, facecolor=BG)
    _header(fig, "Where patients travel from", "Synthetic data, fictional geography. Postcode districts with fewer "
            "than 10 appointments are left out and DNA counts of 1-7 are hidden.")
    _card(fig, 0.02, 0.76, 0.2, 0.12, "Upcoming: median distance", f"{up['distance_km'].median():.1f} km",
          "straight line, patient postcode to booked site")
    _card(fig, 0.24, 0.76, 0.2, 0.12, "Upcoming: median drive", f"{up['travel_minutes'].median():.0f} min",
          "estimate unless the trust supplies times")
    _card(fig, 0.46, 0.76, 0.2, 0.12, "Districts shown", f"{d.shape[0]}", f"{int(area['suppressed'].sum())} cells "
          "hidden as small numbers")

    ax = fig.add_axes([0.04, 0.08, 0.46, 0.62])
    x, y = (d["longitude"] - lon0) * kx, (d["latitude"] - lat0) * 111.2
    sc = ax.scatter(x, y, s=d["appointments"] / d["appointments"].max() * 900 + 30, c=d["rate"], cmap="Blues", alpha=0.9,
                    vmin=max(0, d["rate"].min() - 0.02), vmax=d["rate"].max(), edgecolor="white", linewidth=1.5)
    big = d["appointments"] >= d["appointments"].quantile(0.5)
    for _, r in d[big & ((x ** 2 + y ** 2) > 25)].iterrows():   # label outer, larger districts only
        ax.text((r.longitude - lon0) * kx, (r.latitude - lat0) * 111.2, r.name, ha="center", va="center",
                fontsize=6.5, color="white" if r.rate > d["rate"].median() else INK)
    sx, sy = (sites["longitude"] - lon0) * kx, (sites["latitude"] - lat0) * 111.2
    ax.scatter(sx, sy, marker="D", s=70, color=INK, zorder=5)
    for i, (xx, yy, n) in enumerate(zip(sx, sy, sites["site_name"])):
        ax.annotate(n, (xx, yy), xytext=(28, [12, 16, -18][i % 3] if i < 3 else 12), textcoords="offset points",
                    fontsize=8, color=INK, weight="bold", zorder=6,
                    bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=LINE),
                    arrowprops=dict(arrowstyle="-", color=INK, lw=0.8))
    _style(ax, "DNA rate by postcode district (bubble size = appointments; diamonds = hospital sites)")
    ax.grid(axis="both", color=GRID, lw=0.8)
    ax.set_xlabel("km east of City General", fontsize=8, color=INK2)
    ax.set_ylabel("km north of City General", fontsize=8, color=INK2)
    ax.set_aspect("equal", adjustable="datalim")
    cb = fig.colorbar(sc, ax=ax, fraction=0.035, pad=0.02)
    cb.set_label("DNA rate", fontsize=8, color=INK2)
    cb.ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    cb.outline.set_visible(False)

    order = ["0-5 km", "5-10 km", "10-20 km", "20-40 km", "40 km or more"]
    b = fa.groupby("distance_band")["actual_dna"].agg(["mean", "size"]).reindex(order).dropna()
    ax = fig.add_axes([0.58, 0.08, 0.39, 0.6])
    ax.bar(range(len(b)), b["mean"], color=BLUE, width=0.6)
    for i, (m, n) in enumerate(zip(b["mean"], b["size"])):
        ax.text(i, m + 0.001, f"{m:.1%}", ha="center", va="bottom", fontsize=8.5, color=INK)
        ax.text(i, 0.002, f"n={n:,}", ha="center", va="bottom", fontsize=7, color="white")
    ax.set_xticks(range(len(b)), b.index)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    _style(ax, "DNA rate by distance to the booked site (all past appointments)")
    fig.savefig(out, facecolor=BG)
    plt.close(fig)


def render(data_dir="powerbi/data", roi_dir="reports/value", out_dir="powerbi"):
    out_dir = Path(out_dir)
    value_page(Path(roi_dir), out_dir / "preview_value.png")
    model_page(Path(data_dir), out_dir / "preview_model.png")
    outs = [out_dir / "preview_value.png", out_dir / "preview_model.png"]
    if (Path(data_dir) / "fact_area.csv").exists() and (Path(data_dir) / "dim_site.csv").exists():
        location_page(Path(data_dir), out_dir / "preview_location.png")
        outs.append(out_dir / "preview_location.png")
    return outs
