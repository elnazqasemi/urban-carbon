# Building shape factor (BSF = surface-to-volume ratio, S/V) CARBON ELASTICITY,
# estimated separately at each envelope standard.
#
# Motivation: the urban-morphology literature reports BSF-carbon coefficients as a single
# number per typology (e.g. J. Wang et al. 2023: +2.34-2.84 kgCO2/m2.yr of life-cycle carbon
# and +13.23-19.83 kgCO2/m2 of embodied carbon per 0.1 increase in BSF). Those studies were
# calibrated on one envelope stock. This script tests whether the coefficient is in fact
# CONDITIONAL on envelope performance, by running the same building at three attachment
# positions (mid-terrace / end-unit / detached -> three S/V values) at every rung of the
# envelope ladder (Existing -> IECC 2021 -> Deep -> Passive House).
#
# Input : assessment_analysis_outputs/full_matrix/matrix_results.csv (from run_full_matrix.py)
# Output: assessment_analysis_outputs/full_matrix/bsf_elasticity.csv
#         assessment_analysis_outputs/charts/fig12_bsf_elasticity.png
#
# Elasticities are reported per +0.1 S/V so they are directly comparable with the published
# coefficients above. Fits are OLS across the three attachment positions (n = 3, so R2 is
# reported as a linearity check, not as an inferential statistic).

import csv
import os

import matplotlib.pyplot as plt
import numpy as np

from wwr_archetype import load_existing_wwr, wwr_for

BASE = os.path.dirname(os.path.abspath(__file__))
MATRIX = os.path.join(BASE, "assessment_analysis_outputs", "full_matrix", "matrix_results.csv")
OUTCSV = os.path.join(BASE, "assessment_analysis_outputs", "full_matrix", "bsf_elasticity.csv")
CHARTDIR = os.path.join(BASE, "assessment_analysis_outputs", "charts")
from study_horizon import HORIZON as YEARS

# Published coefficients this study is benchmarked against (J. Wang et al. 2023,
# GIS-UMI workflow, 41 commercial blocks, cold-climate China), per +0.1 BSF.
WANG_LIFECYCLE = (2.34, 2.84)     # kgCO2/m2.yr
WANG_EMBODIED = (13.23, 19.83)    # kgCO2/m2

POS_ORDER = ["mid", "end", "detached"]
POS_LABEL = {"mid": "2 exposed", "end": "3 exposed", "detached": "4 exposed"}

# Envelope ladder labels. Key = (scenario, envelope).
LADDER = [
    ("S0", "E0", "Existing"),
    ("S1", "E1", "IECC 2021"),
    ("S1", "E2", "Deep"),
    ("S1", "E3", "Passive House"),
]
LADDER_NEW = [
    ("S3", "E1", "IECC 2021"),
    ("S3", "E2", "Deep"),
    ("S3", "E3", "Passive House"),
]

NUM = ("shape_factor_SV", "opC_kg_m2yr", "embC_kg_m2", "lc_kg_m2floor",
       "lc_static_t", "heat_load_kwh_m2", "cool_load_kwh_m2", "floors", "wwr")

# Measured existing-archetype WWR (or 0.10 if no measurement artifact exists yet).
EXISTING_WWR = load_existing_wwr()


def load():
    rows = []
    with open(MATRIX) as f:
        for r in csv.DictReader(f):
            for k in NUM:
                r[k] = float(r[k])
            rows.append(r)
    return rows


def fit(xs, ys):
    """OLS slope/intercept/R2 of y on x."""
    x, y = np.asarray(xs, float), np.asarray(ys, float)
    slope, intercept = np.polyfit(x, y, 1)
    pred = slope * x + intercept
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
    return slope, intercept, r2


def elasticity(rows, scen, env, mech):
    """Return the per-0.1-S/V elasticities for one envelope level at one mech level.

    The WWR is selected per envelope key rather than pinned to 0.10: the existing rung
    (S0E0) now carries the MEASURED archetype WWR while the retrofit and new-build
    rungs keep the 0.10 design value. Each rung is therefore internally consistent
    across the three attachment positions -- which is what the slope is fitted on --
    but the Existing rung is not at the same glazing ratio as the rungs above it, so
    the LEVEL difference between Existing and IECC mixes a glazing change with the
    envelope change. The elasticities themselves are unaffected.
    """
    want = wwr_for(f"{scen}{env}", EXISTING_WWR)
    sel = [r for r in rows
           if r["scenario"] == scen and r["envelope"] == env and r["mech"] == mech
           and r["floors"] == 2 and abs(r["wwr"] - want) < 1e-6
           and r["position"] in POS_ORDER]
    if len({r["position"] for r in sel}) < 3:
        return None
    sel.sort(key=lambda r: POS_ORDER.index(r["position"]))
    sv = [r["shape_factor_SV"] for r in sel]
    op = [r["opC_kg_m2yr"] for r in sel]                     # kg/m2.yr
    emb = [r["embC_kg_m2"] for r in sel]                     # kg/m2 (one-off)
    life = [r["lc_kg_m2floor"] / YEARS for r in sel]      # kg/m2.yr annualised

    s_op, _, r2_op = fit(sv, op)
    s_emb, _, r2_emb = fit(sv, emb)
    s_life, _, r2_life = fit(sv, life)
    mid = sel[0]                                             # mid-terrace reference
    return {
        "scenario": scen, "envelope": env, "mech": mech,
        "sv_min": sv[0], "sv_max": sv[-1],
        "op_mid_kg_m2yr": round(op[0], 2),
        "emb_mid_kg_m2": round(emb[0], 1),
        "life_mid_kg_m2yr": round(life[0], 2),
        # elasticities per +0.1 S/V
        "d_op_per_0.1SV": round(s_op * 0.1, 3),
        "d_emb_per_0.1SV": round(s_emb * 0.1, 2),
        "d_lifecycle_per_0.1SV": round(s_life * 0.1, 3),
        # relative (%) elasticity, referenced to the mid-terrace case
        "rel_op_pct_per_0.1SV": round(s_op * 0.1 / op[0] * 100, 1) if op[0] else None,
        "rel_life_pct_per_0.1SV": round(s_life * 0.1 / life[0] * 100, 1) if life[0] else None,
        "r2_op": round(r2_op, 4), "r2_emb": round(r2_emb, 4), "r2_life": round(r2_life, 4),
        "heat_mid": mid["heat_load_kwh_m2"],
        "_sv": sv, "_life": life, "_op": op, "_emb": emb,
    }


def main():
    rows = load()
    records, table = [], []

    # Primary: brick-rowhouse ladder at a CONSTANT mechanical system (M2 heat pump), so the
    # only thing changing between rungs is the envelope -- no fuel-switch confound.
    for scen, env, label in LADDER:
        rec = elasticity(rows, scen, env, "M2")
        if rec:
            rec["ladder"], rec["label"] = "brick_M2", label
            records.append(rec)
    # As-found comparison: existing envelope on its as-built gas furnace.
    rec = elasticity(rows, "S0", "E0", "M0")
    if rec:
        rec["ladder"], rec["label"] = "brick_M0", "Existing (as-found, gas)"
        records.append(rec)
    # New-construction ladder, same constant heat pump.
    for scen, env, label in LADDER_NEW:
        rec = elasticity(rows, scen, env, "M2")
        if rec:
            rec["ladder"], rec["label"] = "new_M2", label
            records.append(rec)

    cols = ["ladder", "label", "scenario", "envelope", "mech", "sv_min", "sv_max",
            "op_mid_kg_m2yr", "emb_mid_kg_m2", "life_mid_kg_m2yr",
            "d_op_per_0.1SV", "d_emb_per_0.1SV", "d_lifecycle_per_0.1SV",
            "rel_op_pct_per_0.1SV", "rel_life_pct_per_0.1SV",
            "r2_op", "r2_emb", "r2_life"]
    with open(OUTCSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in records:
            w.writerow(r)

    # ------------------------------------------------------------------ report
    print("\nBSF (S/V) CARBON ELASTICITY BY ENVELOPE STANDARD")
    print("S/V swept via attachment at FAR 1: mid-terrace 0.482 -> end-unit 0.716 -> detached 0.950")
    print("All values per +0.1 S/V.\n")
    hdr = (f"{'Ladder':10s} {'Envelope':24s} {'life kg/m2.yr':>13s} "
           f"{'d_op':>8s} {'d_emb':>8s} {'d_life':>8s} {'rel_life%':>10s} {'R2_life':>8s}")
    print(hdr)
    print("-" * len(hdr))
    for r in records:
        print(f"{r['ladder']:10s} {r['label']:24s} {r['life_mid_kg_m2yr']:13.2f} "
              f"{r['d_op_per_0.1SV']:8.2f} {r['d_emb_per_0.1SV']:8.2f} "
              f"{r['d_lifecycle_per_0.1SV']:8.2f} {r['rel_life_pct_per_0.1SV']:10.1f} "
              f"{r['r2_life']:8.4f}")

    brick = [r for r in records if r["ladder"] == "brick_M2"]
    if len(brick) >= 2:
        top, bot = brick[0]["d_lifecycle_per_0.1SV"], brick[-1]["d_lifecycle_per_0.1SV"]
        print(f"\nAttenuation across the envelope ladder (constant heat pump): "
              f"{top:.2f} -> {bot:.2f} kgCO2e/m2.yr per 0.1 S/V  = {top/bot:.1f}x")
    print(f"Published benchmark (J. Wang et al. 2023): life-cycle "
          f"{WANG_LIFECYCLE[0]}-{WANG_LIFECYCLE[1]} kgCO2/m2.yr, embodied "
          f"{WANG_EMBODIED[0]}-{WANG_EMBODIED[1]} kgCO2/m2 per 0.1 BSF")
    print(f"\nwrote {os.path.relpath(OUTCSV, BASE)}")

    make_fig(records)


def make_fig(records):
    # House style shared with fig1-11 of this study.
    plt.rcParams.update({"font.family": "Arial", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})
    # Envelope standard is an ORDERED variable, so it takes a single-hue sequential ramp
    # (light -> dark) rather than categorical hues: lightness-ordered ramps stay legible
    # under colour-vision deficiency and in greyscale print. Marker shape is carried as a
    # second, redundant encoding so identity is never colour-alone.
    RAMP = ["#c6d9ec", "#7ba3cc", "#3f6fa8", "#1b3f66"]
    MARKS = ["o", "s", "^", "D"]
    INK, MUTED = "#222222", "#666666"

    brick = [r for r in records if r["ladder"] == "brick_M2"]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.7))

    # (a) annualised life-cycle carbon vs S/V, one line per envelope standard
    ax = axes[0]
    for i, r in enumerate(brick):
        ax.plot(r["_sv"], r["_life"], MARKS[i] + "-", color=RAMP[i], markersize=7,
                linewidth=2, markeredgecolor="white", markeredgewidth=0.8,
                label=f"{r['label']}  ({r['d_lifecycle_per_0.1SV']:.2f})", zorder=3 + i)
    # headroom so the attachment labels sit above every line rather than across the markers
    ax.set_ylim(top=max(max(r["_life"]) for r in brick) * 1.20)
    for p, sv in zip(POS_ORDER, brick[0]["_sv"]):
        ax.axvline(sv, color="#dddddd", linewidth=0.8, zorder=1)
        ax.annotate(POS_LABEL[p], (sv, ax.get_ylim()[1]), rotation=90, xytext=(3, -3),
                    textcoords="offset points", ha="left", va="top",
                    fontsize=7.5, color=MUTED)
    ax.set_xlabel("Building shape factor S/V (1/m)")
    ax.set_ylabel("Life-cycle carbon (kgCO$_2$e/m$^2$ floor·yr)")
    ax.set_title("(a) Carbon–S/V gradient at each envelope standard", loc="left", fontsize=11)
    # centre-right is the one empty region: all four lines rise left-to-right and the
    # top line has cleared y~20 before the legend block starts.
    leg = ax.legend(frameon=False, fontsize=8.5, loc="center right",
                    title="Envelope (slope per +0.1 S/V)", title_fontsize=8.5)
    leg._legend_box.align = "left"
    for t in leg.get_texts():
        t.set_color(INK)

    # (b) the elasticity itself. The published benchmark band is no longer drawn
    # (author's choice); the comparison with it stays in the text only.
    ax = axes[1]
    labels = [r["label"] for r in brick]
    vals = [r["d_lifecycle_per_0.1SV"] for r in brick]
    bars = ax.bar(labels, vals, 0.58, color=RAMP, edgecolor="white", linewidth=1.4, zorder=3)
    ax.set_ylim(0, max(vals) * 1.15)
    for b, v in zip(bars, vals):
        ax.annotate(f"{v:.2f}", (b.get_x() + b.get_width() / 2, v), ha="center",
                    va="bottom", fontsize=9, color=INK)
    ax.set_ylabel("Δ life-cycle carbon per +0.1 S/V\n(kgCO$_2$e/m$^2$ floor·yr)")
    ax.set_title("(b) BSF coefficient is conditional on the envelope", loc="left", fontsize=11)
    ax.tick_params(axis="x", labelsize=9)

    fig.suptitle("Building shape factor coefficient by envelope standard "
                 "(brick rowhouse, FAR 1, constant heat pump)", fontsize=12.5, y=1.03)
    fig.tight_layout()
    out = os.path.join(CHARTDIR, "fig12_bsf_elasticity.png")
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {os.path.relpath(out, BASE)}")


if __name__ == "__main__":
    main()
