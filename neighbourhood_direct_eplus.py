#!/usr/bin/env python
"""Direct EnergyPlus simulation of every CARE townhouse, compared with the surrogate.

    python neighbourhood_direct_eplus.py [--jobs N]

neighbourhood_surrogate.py predicts each building's loads with the Gaussian-process
surrogate and composes carbon exactly. This script simulates the same buildings directly
in EnergyPlus, with the same model builder used for the 650 design-space runs
(dse_simulate.build_idf), at the same envelope levels, and composes carbon with the same
equations. It then compares the two building by building.

Population: every building that passes the categorical test (townhouse, 2-3 storeys),
INCLUDING the buildings the surrogate path excludes on GP predictive uncertainty, so the
comparison also shows how the surrogate behaves outside its accepted domain.

Outputs (assessment_analysis_outputs/neighbourhood/):
    neighbourhood_direct_eplus.csv          one row per building x tier, both methods
    neighbourhood_direct_vs_surrogate.json  agreement metrics and neighbourhood totals
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time

import geopandas as gpd
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import dse_design as D
import dse_simulate as S
import dse_surrogate as U
import neighbourhood_surrogate as N
from wwr_archetype import load_existing_wwr, parse_position, parse_storeys, parse_structure

BASE = os.path.dirname(os.path.abspath(__file__))
OUTDIR = N.OUTDIR
RUNROOT = os.path.join(OUTDIR, "direct_runs")
# as_found and as_found_hp share one envelope; only the mechanical system differs.
ENVELOPES = ("as_found", "iecc", "deep", "passive_house")


def idf_row(b: pd.Series, env: str, wwr: float, run_id: str) -> dict:
    """Inputs for dse_simulate.build_idf, built the way dse_design builds a sample."""
    t = N.TIERS[env]
    u_win, shgc, vt, glazing = N.GLAZING[t["glazing"]]
    vent = D.MECH_VENT_ACH if t["ach50"] <= D.MECH_VENT_ACH50_THRESHOLD else 0.0
    return {"run_id": run_id, "block": t["block"],
            "foot_short_m": b["foot_short_m"], "foot_long_m": b["foot_long_m"],
            "floors": int(b["floors"]), "attachment": b["attachment"], "wwr": wwr,
            "wall_ins_mm": t["wall_mm"], "roof_ins_mm": t["roof_mm"], "glazing": glazing,
            "window_U": u_win, "window_SHGC": shgc, "window_VT": vt,
            "ach_natural": round(t["ach50"] / D.N_FACTOR, 4),
            "vent_ach_effective": round(vent * (1.0 - t["hrv"]), 4)}


def carbon(b: pd.Series, tier: str, wwr: float, heat: float, cool: float) -> dict:
    """Same composition as neighbourhood_surrogate.evaluate, from given loads."""
    t = N.TIERS[tier]
    floors = int(b["floors"])
    heat, cool = max(heat, 0.0), max(cool, 0.0)
    gfa = b["foot_short_m"] * b["foot_long_m"] * floors
    fuel, eff_h, cop = S.MECH[t["mech"]]
    gas = heat * gfa / eff_h if fuel == "gas" else 0.0
    el = (heat * gfa / eff_h if fuel == "elec" else 0.0) + cool * gfa / cop
    op_t_yr = (gas * S.EF_GAS + el * S.EF_ELEC0) / 1000.0
    row = dict(block=t["block"], foot_short_m=b["foot_short_m"], foot_long_m=b["foot_long_m"],
               floors=floors, attachment=b["attachment"], structure="existing_masonry",
               wwr=wwr, wall_ins_mm=t["wall_mm"], roof_ins_mm=t["roof_mm"],
               glazing=N.GLAZING[t["glazing"]][3])
    emb_t, _ = S.embodied_carbon(row, t["mech"])
    cum = emb_t + op_t_yr * S.YEARS
    return {"op_t_yr": op_t_yr, "emb_t": emb_t, "lc_t": cum,
            "lc_kg_m2yr": cum * 1000 / gfa / S.YEARS}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 4) - 4))
    p.add_argument("--limit", type=int, default=None)
    args = p.parse_args(argv)

    gdf = gpd.read_file(N.SHAPEFILE)
    b = pd.concat([gdf[["Address", "Style_Desc", "cons_Code"]], N.building_geometry(gdf)], axis=1)
    b["floors"] = b["Style_Desc"].map(parse_storeys)
    b["attachment"] = b["Style_Desc"].map(parse_position).map(N.POSITION_TO_ATTACHMENT)
    cat = b.apply(N.categorical_ok, axis=1, result_type="expand")
    b = b[cat[0]].copy()
    if args.limit:
        b = b.head(args.limit)
    wwr = load_existing_wwr()

    # ---- surrogate predictions and its domain test, exactly as neighbourhood_surrogate
    sur = U.fit_surrogates(U.load_envelope_table())
    b["in_box"] = b.apply(N.in_box, axis=1)
    b["heat_std"] = [N.heat_std(r, wwr, sur) for _, r in b.iterrows()]
    std_limit = float(b.loc[b["in_box"], "heat_std"].max())
    b["in_domain"] = b["heat_std"] <= std_limit
    b["n_party"] = b["attachment"].map(U.PARTY)
    b["sv"] = [N.shape_factor(r.foot_short_m, r.foot_long_m, int(r.floors), int(r.n_party))
               for r in b.itertuples()]

    # ---- direct EnergyPlus
    jobs = [idf_row(r, env, wwr, f"B{idx}_{env}") for idx, r in b.iterrows() for env in ENVELOPES]
    os.makedirs(RUNROOT, exist_ok=True)
    print(f"[direct] {len(b)} buildings, {len(jobs)} EnergyPlus runs on {args.jobs} workers")
    t0 = time.time()
    loads = Parallel(n_jobs=args.jobs, prefer="threads", verbose=2)(
        delayed(S.run_one)(r, RUNROOT, False) for r in jobs)
    minutes = (time.time() - t0) / 60
    loads = pd.DataFrame(loads).set_index("run_id")
    failed = loads[loads["status"] != "OK"]
    print(f"[direct] {len(loads) - len(failed)}/{len(loads)} succeeded in {minutes:.1f} min")
    shutil.rmtree(RUNROOT, ignore_errors=True)

    recs = []
    for idx, r in b.iterrows():
        for tier in N.TIERS:
            env = "as_found" if tier == "as_found_hp" else tier
            lr = loads.loc[f"B{idx}_{env}"]
            if lr["status"] != "OK":
                continue
            x = N.features_for(r, tier, wwr)
            sh = float(sur["targets"]["heat_load_kwh_m2"]["model"].predict(x)[0])
            sc = float(sur["targets"]["cool_load_kwh_m2"]["model"].predict(x)[0])
            e = carbon(r, tier, wwr, lr["heat_load_kwh_m2"], lr["cool_load_kwh_m2"])
            s = carbon(r, tier, wwr, sh, sc)
            recs.append({"building": idx, "tier": tier, "in_domain": bool(r["in_domain"]),
                         "floors": int(r["floors"]), "attachment": r["attachment"],
                         "sv": r["sv"], "gfa_m2": r["foot_short_m"] * r["foot_long_m"] * r["floors"],
                         "heat_ep": lr["heat_load_kwh_m2"], "heat_sur": max(sh, 0.0),
                         "cool_ep": lr["cool_load_kwh_m2"], "cool_sur": max(sc, 0.0),
                         **{f"{k}_ep": v for k, v in e.items()},
                         **{f"{k}_sur": v for k, v in s.items()}})
    res = pd.DataFrame(recs)
    res.to_csv(os.path.join(OUTDIR, "neighbourhood_direct_eplus.csv"), index=False)

    def agree(g: pd.DataFrame) -> dict:
        out = {"n_buildings": int(g["building"].nunique())}
        for q in ("heat", "cool", "lc_t"):
            m = U.metrics(g[f"{q}_ep"], g[f"{q}_sur"])
            out[q] = m
        rel = (g["lc_t_sur"] / g["lc_t_ep"] - 1) * 100
        out["lc_rel_err_pct_p50_p95_max"] = [round(float(rel.abs().quantile(.5)), 2),
                                                round(float(rel.abs().quantile(.95)), 2),
                                                round(float(rel.abs().max()), 2)]
        return out

    def coeffs(g: pd.DataFrame, col: str) -> dict:
        out = {}
        for tier, h in g.groupby("tier"):
            slope, _ = np.polyfit(h["sv"], h[col], 1)
            out[tier] = round(float(slope * 0.1), 3)
        return out

    dom, out_dom = res[res["in_domain"]], res[~res["in_domain"]]
    tot = lambda g, c: {t: round(float(v), 0) for t, v in g.groupby("tier")[c].sum().items()}
    summary = {
        "buildings_simulated": int(res["building"].nunique()),
        "in_surrogate_domain": int(dom["building"].nunique()),
        "outside_surrogate_domain": int(out_dom["building"].nunique()),
        "energyplus_runs": len(loads), "failed_runs": int(len(failed)), "minutes": round(minutes, 1),
        "agreement_in_domain_by_tier": {t: agree(g) for t, g in dom.groupby("tier")},
        "agreement_in_domain_all_tiers": agree(dom),
        "agreement_outside_domain_all_tiers": agree(out_dom) if len(out_dom) else None,
        "totals_in_domain_t": {"energyplus": tot(dom, "lc_t_ep"), "surrogate": tot(dom, "lc_t_sur")},
        "totals_all_direct_t": tot(res, "lc_t_ep"),
        "bsf_coeff_in_domain": {"energyplus": coeffs(dom, "lc_kg_m2yr_ep"),
                                "surrogate": coeffs(dom, "lc_kg_m2yr_sur")},
        "bsf_coeff_all_direct": coeffs(res, "lc_kg_m2yr_ep"),
    }
    with open(os.path.join(OUTDIR, "neighbourhood_direct_vs_surrogate.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
