# Design-space exploration: run the LHS design through EnergyPlus and compose carbon.
#
#   dse_samples.csv  ->  650 EnergyPlus runs (parallel)  ->  dse_results.csv
#
# The IDF builder here is the parameterised twin of run_full_matrix.py's: same materials,
# same constructions, same schedules, same shoebox geometry and the same S/V definition.
# It is verified against the published matrix in test_dse.py -- ten discrete cases
# (S0E0, S1E1/E2/E3, S3E1/E2, the 9- and 12-storey cases, and the end/detached legs) must
# reproduce their heating and cooling loads. Where the two disagree, this file is wrong.
#
# What is simulated and what is composed:
#   simulated  heating and cooling IDEAL LOADS. That is the only thing EnergyPlus is
#              asked for, and the only thing the surrogate is later fitted to.
#   composed   site EUI, operational carbon and embodied carbon, all closed-form given the
#              loads. Mechanical efficiency is applied in post-processing, so the three
#              mechanical levels cost no extra simulations -- 650 runs expand to ~1600
#              result rows. Embodied carbon is analytic throughout: fitting a surrogate to
#              it would be fitting arithmetic, so it is always computed exactly.

from __future__ import annotations

import argparse
import csv
import os
import shutil
import subprocess
import sys
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

BASE = os.path.dirname(os.path.abspath(__file__))
EPLUS = os.environ.get("ENERGYPLUS_EXE", r"C:\EnergyPlusV23-1-0\energyplus.exe")
EPW = os.path.join(BASE, "USA_MD_Baltimore.Downtown.745944_TMYx.2011-2025.epw")
OUTDIR = os.path.join(BASE, "assessment_analysis_outputs", "dse")
RUNROOT = os.path.join(OUTDIR, "runs")
SAMPLES = os.path.join(OUTDIR, "dse_samples.csv")
RESULTS = os.path.join(OUTDIR, "dse_results.csv")

FLOOR_HEIGHT = 2.9
BASEMENT_HEIGHT = 2.13
COVERAGE = 0.5
from study_horizon import HORIZON as YEARS, equipment_kg_per_m2, window_installs, elec_factor

# ------------------------------------------------------------------ carbon factors
EF_GAS = 0.181        # EPA GHG Emission Factors Hub
EF_ELEC0 = 0.30       # eGRID2022 RFCE
EF_ELEC_END = 0.10    # declining-grid end value (Cambium-style)
MECH = {              # heat_fuel, heat_eff, cool_cop
    "M0": ("gas", 0.80, 2.8),     # existing furnace + room AC
    "M1": ("gas", 0.95, 4.19),    # DOE 2023 federal minimum
    "M2": ("elec", 2.50, 4.45),   # ENERGY STAR / NEEP ccASHP
}
# equipment over the analysis period, replacements included (study_horizon.py)
MECH_EC_PER_M2 = {m: equipment_kg_per_m2(m) for m in ("M0", "M1", "M2")}

# EC3 / openEPD category medians (A1-A3), from ec3_gwp_cache.csv where available.
_GWP = {}
_cache = os.path.join(BASE, "ec3_gwp_cache.csv")
if os.path.exists(_cache):
    with open(_cache) as _f:
        for _r in csv.DictReader(_f):
            _GWP[_r["material"]] = float(_r["gwp_a1a3"])


def gwp(material, fallback):
    return _GWP.get(material, fallback)


G = {
    "brick": gwp("clay_brick", 0.24), "gyp": gwp("gypsum_board", 0.28),
    "lumber_m3": gwp("softwood_lumber", 88.4), "osb_m3": gwp("osb", 206.0),
    "concrete_m3": gwp("ready_mix_concrete", 356.0), "rebar": gwp("rebar", 0.76),
    "clt_m3": gwp("clt", 128.0),
    "ins_board": gwp("polyiso", 4.26),        # per m2*RSI
    "ins_blanket": gwp("mineral_wool", 2.28),
    "win": gwp("window_double_loe", 110.0), "membrane": gwp("roof_membrane", 4.82),
}

# Structural embodied carbon per m2 GFA, quoted AT TWO STOREYS and then scaled with height.
#
# Height scaling matters more than it looks. Holding structural intensity flat per m2 makes
# both the embodied and the operational term fall with storey count, so a density sweep
# declines monotonically BY CONSTRUCTION and the result is an artefact of the assumption
# rather than a finding. run_full_matrix.py already scales concrete 0.15 -> 0.30 m3/m2
# between 2 and 9 storeys (62.5 -> 129.6 kgCO2e/m2, a factor of 2.07); report Section 9.6
# asks for that step to be made continuous, which is what STOREY_FACTOR does. It is
# calibrated to reproduce the published matrix at both of its anchor points.
STOREY_FACTOR_K = (129.6 / 62.5 - 1) / 7.0   # 2 -> 9 storeys


def storey_factor(floors: int) -> float:
    """Structural quantity per m2 GFA relative to a 2-storey building.

    Taller buildings need more structure per unit floor area: larger columns, a lateral
    system, and a deeper foundation. Linear in storey count, anchored on the published
    matrix (1.00 at 2 storeys, 2.07 at 9).
    """
    return 1.0 + STOREY_FACTOR_K * max(0, floors - 2)


# Base intensities at 2 storeys. Light wood and concrete are the values already used in
# run_full_matrix.py. Mass timber is new here and is an ENGINEERING ESTIMATE: a CLT
# floor/roof plate plus glulam frame (0.12 m3/m2), plus the concrete core, topping and
# foundation a timber building still needs (0.04 m3/m2 + 4 kg rebar). It lands at ~52% of
# the reinforced-concrete figure, inside the 40-60% range reported for mass-timber mid-rise.
STRUCTURE_EC_BASE = {
    "existing_masonry": 0.0,                                   # sunk
    # framing lumber + structural sheathing (18 mm subfloor x2 plates, 15 mm roof deck),
    # matching run_full_matrix.py STRUCT_EC[2]
    "light_wood": 0.05 * G["lumber_m3"] + 0.025 * G["osb_m3"],
    "mass_timber": 0.12 * G["clt_m3"] + 0.04 * G["concrete_m3"] + 4 * G["rebar"],
    "concrete": 0.15 * G["concrete_m3"] + 12 * G["rebar"],
}
STRUCTURE_TIMBER_M3_BASE = {"existing_masonry": 0.0, "light_wood": 0.075,
                            "mass_timber": 0.12, "concrete": 0.0}
# Biogenic carbon stored in the timber, reported SEPARATELY per EN 15978 and never netted
# against the totals (report Section 7). Softwood ~820 kgCO2e/m3 at 12% MC.
BIOGENIC_M3 = -820.0


def structure_ec(structure: str, floors: int) -> float:
    """Structural embodied carbon, kgCO2e per m2 GFA, at this height."""
    return STRUCTURE_EC_BASE[structure] * storey_factor(floors)


def structure_timber_m3(structure: str, floors: int) -> float:
    return STRUCTURE_TIMBER_M3_BASE[structure] * storey_factor(floors)

K_POLYISO = 0.026
K_FIBERGLASS = 0.043


# --------------------------------------------------------------------------- #
# IDF
# --------------------------------------------------------------------------- #
BASE_MATERIALS = """
Material, BrickCommon30, MediumRough, 0.30,  0.72, 1920, 790, 0.9, 0.7, 0.7;
Material, BrickParty20,  MediumRough, 0.20,  0.72, 1920, 790, 0.9, 0.7, 0.7;
Material, FaceBrick9,    MediumRough, 0.09,  0.89, 2082, 790, 0.9, 0.7, 0.7;
Material, OSB11,         MediumSmooth,0.011, 0.12,  650, 1880,0.9, 0.7, 0.7;
Material, PlasterInt,    Smooth,      0.019, 0.42, 1200, 840, 0.9, 0.5, 0.5;
Material, GypBoard,      Smooth,      0.0127,0.16,  800, 1090,0.9, 0.5, 0.5;
Material, Stud140Eff,    MediumSmooth,0.140, 0.0607, 112, 1210,0.9, 0.6, 0.6;
Material, RoofMembrane,  VeryRough,   0.010, 0.16, 1120, 1460,0.9, 0.7, 0.7;
Material, WoodDeck,      MediumSmooth,0.025, 0.12,  510, 1380,0.9, 0.7, 0.7;
Material, WoodPlank,     MediumSmooth,0.025, 0.12,  510, 1380,0.9, 0.7, 0.7;
Material, Concrete10,    MediumRough, 0.10,  1.73, 2243, 837, 0.9, 0.65,0.65;
Material:AirGap, VeneerAirGap, 0.15;

Construction, PartyWall_C, BrickParty20;
Construction, MidFloor_C, WoodPlank;
Construction, IZFloor_C,  WoodPlank;
Construction, BsmtWall_C, BrickCommon30;
Construction, Slab_C,     Concrete10;
"""


def surf(name, stype, constr, zone, obc, obc_obj, sun, wind, verts):
    v = ",\n    ".join(f"{x:.3f},{y:.3f},{z:.3f}" for x, y, z in verts)
    return (f"BuildingSurface:Detailed, {name}, {stype}, {constr}, {zone}, ,"
            f" {obc}, {obc_obj}, {sun}, {wind}, autocalculate, {len(verts)},\n    {v};\n")


def wall_layers(block: str, wall_mm: int) -> str:
    """Wall assembly, following the construction scenario exactly as run_full_matrix does."""
    if block == "new":
        core = "OSB11, Stud140Eff, GypBoard"
        if wall_mm <= 0:
            return f"FaceBrick9, VeneerAirGap, {core}"
        return f"FaceBrick9, VeneerAirGap, Polyiso_{wall_mm}, {core}"
    # existing / retrofit: solid brick with interior continuous insulation
    if wall_mm <= 0:
        return "BrickCommon30, PlasterInt"
    return f"BrickCommon30, Polyiso_{wall_mm}, GypBoard"


def build_idf(row) -> str:
    W = float(row["foot_short_m"])
    D = float(row["foot_long_m"])
    n = int(row["floors"])
    H = n * FLOOR_HEIGHT
    wwr = float(row["wwr"])
    attachment = row["attachment"]
    wall_mm = int(row["wall_ins_mm"])
    roof_mm = int(row["roof_ins_mm"])

    west_exposed = attachment == "detached"
    east_exposed = attachment in ("end", "detached")

    s = ["Version, 23.1;",
         "SimulationControl, No, No, No, No, Yes, No, 1;",
         "Building, Rowhouse, 0, City, 0.04, 0.4, FullExterior, 25, 6;",
         "Timestep, 4;",
         "RunPeriod, Annual, 1, 1, , 12, 31, , , Yes, Yes, No, Yes, Yes, No;",
         "GlobalGeometryRules, UpperLeftCorner, CounterClockWise, World;",
         "Site:GroundTemperature:BuildingSurface, 13.0,12.0,12.5,14.0,16.5,"
         "19.5,21.5,22.0,21.0,18.5,16.0,14.0;",
         BASE_MATERIALS]

    # sampled-thickness materials, generated per run
    if wall_mm > 0:
        s.append(f"Material, Polyiso_{wall_mm}, MediumSmooth, {wall_mm/1000.0:.4f}, "
                 f"{K_POLYISO}, 32, 1210, 0.9, 0.6, 0.6;")
    s.append(f"Material, FG_{roof_mm}, VeryRough, {roof_mm/1000.0:.4f}, "
             f"{K_FIBERGLASS}, 12, 840, 0.9, 0.6, 0.6;")
    s.append(f"WindowMaterial:SimpleGlazingSystem, Win_C, {row['window_U']}, "
             f"{row['window_SHGC']}, {row['window_VT']};")
    s.append(f"Construction, ExtWall_C, {wall_layers(row['block'], wall_mm)};")
    s.append(f"Construction, Roof_C, RoofMembrane, WoodDeck, FG_{roof_mm}, GypBoard;")
    s.append("Construction, Window_C, Win_C;")

    s.append("Zone, Living, 0, 0,0,0, 1, 1, autocalculate, autocalculate, autocalculate, , , Yes;")
    s.append("Zone, Basement, 0, 0,0,0, 1, 1, autocalculate, autocalculate, autocalculate, , , No;")

    s.append(surf("L_South", "Wall", "ExtWall_C", "Living", "Outdoors", "",
                  "SunExposed", "WindExposed",
                  [(0, 0, H), (0, 0, 0), (W, 0, 0), (W, 0, H)]))
    s.append(surf("L_North", "Wall", "ExtWall_C", "Living", "Outdoors", "",
                  "SunExposed", "WindExposed",
                  [(W, D, H), (W, D, 0), (0, D, 0), (0, D, H)]))
    wc, wb, ws, ww = (("ExtWall_C", "Outdoors", "SunExposed", "WindExposed")
                      if west_exposed else ("PartyWall_C", "Adiabatic", "NoSun", "NoWind"))
    s.append(surf("L_West", "Wall", wc, "Living", wb, "", ws, ww,
                  [(0, D, H), (0, D, 0), (0, 0, 0), (0, 0, H)]))
    ec, eb, es, ew = (("ExtWall_C", "Outdoors", "SunExposed", "WindExposed")
                      if east_exposed else ("PartyWall_C", "Adiabatic", "NoSun", "NoWind"))
    s.append(surf("L_East", "Wall", ec, "Living", eb, "", es, ew,
                  [(W, 0, H), (W, 0, 0), (W, D, 0), (W, D, H)]))
    s.append(surf("L_Roof", "Roof", "Roof_C", "Living", "Outdoors", "",
                  "SunExposed", "WindExposed",
                  [(0, 0, H), (W, 0, H), (W, D, H), (0, D, H)]))
    s.append(surf("L_Floor", "Floor", "IZFloor_C", "Living", "Surface", "B_Ceil",
                  "NoSun", "NoWind",
                  [(0, 0, 0), (0, D, 0), (W, D, 0), (W, 0, 0)]))

    # one WWR-sized strip window per exposed facade (same convention as run_full_matrix)
    win_w = 0.8 * W
    win_h = min(wwr * W * H / win_w, H - 0.6)
    x1, x2 = (W - win_w) / 2, (W + win_w) / 2
    z1, z2 = (H - win_h) / 2, (H + win_h) / 2
    s.append(f"FenestrationSurface:Detailed, WinS, Window, Window_C, L_South, , autocalculate, , 1, 4,\n"
             f"    {x1:.3f},0,{z2:.3f}, {x1:.3f},0,{z1:.3f}, {x2:.3f},0,{z1:.3f}, {x2:.3f},0,{z2:.3f};")
    s.append(f"FenestrationSurface:Detailed, WinN, Window, Window_C, L_North, , autocalculate, , 1, 4,\n"
             f"    {x2:.3f},{D},{z2:.3f}, {x2:.3f},{D},{z1:.3f}, {x1:.3f},{D},{z1:.3f}, {x1:.3f},{D},{z2:.3f};")

    s.append(f"InternalMass, MidFloors, MidFloor_C, Living, , {W*D*(n-1)*2:.2f};")

    s.append(surf("B_South", "Wall", "BsmtWall_C", "Basement", "Ground", "", "NoSun", "NoWind",
                  [(0, 0, 0), (0, 0, -BASEMENT_HEIGHT), (W, 0, -BASEMENT_HEIGHT), (W, 0, 0)]))
    s.append(surf("B_North", "Wall", "BsmtWall_C", "Basement", "Ground", "", "NoSun", "NoWind",
                  [(W, D, 0), (W, D, -BASEMENT_HEIGHT), (0, D, -BASEMENT_HEIGHT), (0, D, 0)]))
    s.append(surf("B_West", "Wall", "BsmtWall_C", "Basement", "Adiabatic", "", "NoSun", "NoWind",
                  [(0, D, 0), (0, D, -BASEMENT_HEIGHT), (0, 0, -BASEMENT_HEIGHT), (0, 0, 0)]))
    s.append(surf("B_East", "Wall", "BsmtWall_C", "Basement", "Adiabatic", "", "NoSun", "NoWind",
                  [(W, 0, 0), (W, 0, -BASEMENT_HEIGHT), (W, D, -BASEMENT_HEIGHT), (W, D, 0)]))
    s.append(surf("B_Ceil", "Ceiling", "IZFloor_C", "Basement", "Surface", "L_Floor",
                  "NoSun", "NoWind",
                  [(0, 0, 0), (W, 0, 0), (W, D, 0), (0, D, 0)]))
    s.append(surf("B_Slab", "Floor", "Slab_C", "Basement", "Ground", "", "NoSun", "NoWind",
                  [(0, 0, -BASEMENT_HEIGHT), (0, D, -BASEMENT_HEIGHT),
                   (W, D, -BASEMENT_HEIGHT), (W, 0, -BASEMENT_HEIGHT)]))

    s.append("ScheduleTypeLimits, Fraction, 0, 1, Continuous;")
    s.append("ScheduleTypeLimits, Temperature, -60, 100, Continuous;")
    s.append("ScheduleTypeLimits, ControlType, 0, 4, Discrete;")
    s.append("ScheduleTypeLimits, AnyNumber;")
    s.append("Schedule:Constant, AlwaysOn, Fraction, 1.0;")
    s.append("Schedule:Compact, OccSched, Fraction, Through: 12/31, For: AllDays,"
             " Until: 07:00, 1.0, Until: 08:00, 0.75, Until: 16:00, 0.35,"
             " Until: 22:00, 0.75, Until: 24:00, 1.0;")
    s.append("Schedule:Compact, LightSched, Fraction, Through: 12/31, For: AllDays,"
             " Until: 06:00, 0.05, Until: 08:00, 0.35, Until: 17:00, 0.10,"
             " Until: 23:00, 0.60, Until: 24:00, 0.10;")
    s.append("Schedule:Compact, EquipSched, Fraction, Through: 12/31, For: AllDays,"
             " Until: 07:00, 0.30, Until: 09:00, 0.55, Until: 17:00, 0.40,"
             " Until: 23:00, 0.65, Until: 24:00, 0.35;")
    s.append("Schedule:Constant, ActivityLevel, AnyNumber, 120;")
    s.append("Schedule:Constant, HeatSP, Temperature, 21.1;")
    s.append("Schedule:Constant, CoolSP, Temperature, 24.4;")
    s.append("Schedule:Constant, DualCtrl, ControlType, 4;")

    s.append(f"People, Occupants, Living, OccSched, People, {1.25*n:.2f}, , , 0.3, autocalculate, ActivityLevel;")
    s.append(f"Lights, Lighting, Living, LightSched, Watts/Area, , {2.5*n:.1f}, , 0, 0.4, 0.2, 1;")
    s.append(f"ElectricEquipment, PlugLoads, Living, EquipSched, Watts/Area, , {3.0*n:.1f}, , 0, 0.3, 0;")

    s.append(f"ZoneInfiltration:DesignFlowRate, LivingInfil, Living, AlwaysOn, "
             f"AirChanges/Hour, , , , {float(row['ach_natural']):.4f}, 1, 0, 0, 0;")
    s.append("ZoneInfiltration:DesignFlowRate, BsmtInfil, Basement, AlwaysOn, "
             "AirChanges/Hour, , , , 0.3, 1, 0, 0, 0;")

    s.append("ZoneControl:Thermostat, LivingTstat, Living, DualCtrl, "
             "ThermostatSetpoint:DualSetpoint, DualSP;")
    s.append("ThermostatSetpoint:DualSetpoint, DualSP, HeatSP, CoolSP;")
    vent = float(row["vent_ach_effective"])
    if vent > 0:
        s.append(f"ZoneVentilation:DesignFlowRate, VentLiving, Living, AlwaysOn, "
                 f"AirChanges/Hour, , , , {vent:.4f}, Balanced, , , 1, 0, 0, 0;")
    s.append("ZoneHVAC:IdealLoadsAirSystem, LivingIdeal, , LivingSupply, , , "
             "50, 13, 0.0156, 0.0077, NoLimit, , , NoLimit, , , , , None, , None;")
    s.append("ZoneHVAC:EquipmentList, LivingEquip, SequentialLoad, "
             "ZoneHVAC:IdealLoadsAirSystem, LivingIdeal, 1, 1;")
    s.append("ZoneHVAC:EquipmentConnections, Living, LivingEquip, LivingSupply, , "
             "LivingAirNode, LivingReturn;")
    s.append("Output:Meter, DistrictHeating:Facility, RunPeriod;")
    s.append("Output:Meter, DistrictCooling:Facility, RunPeriod;")
    s.append("OutputControl:Table:Style, Comma;")
    return "\n".join(s)


# --------------------------------------------------------------------------- #
# run
# --------------------------------------------------------------------------- #
def run_one(row: dict, runroot: str, keep: bool = False) -> dict:
    run_id = row["run_id"]
    rundir = os.path.join(runroot, run_id)
    os.makedirs(rundir, exist_ok=True)
    idf = os.path.join(rundir, run_id + ".idf")
    with open(idf, "w") as f:
        f.write(build_idf(row))

    # cwd=rundir matters: the -r (ReadVarsESO) post-process writes `readvars.audit` into
    # the CURRENT WORKING DIRECTORY, not into -d. Run in parallel from a shared cwd and
    # every worker but one dies on a file-lock error.
    proc = subprocess.run([EPLUS, "-w", EPW, "-d", rundir, "-r", idf],
                          capture_output=True, text=True, cwd=rundir)
    severe = []
    errf = os.path.join(rundir, "eplusout.err")
    if os.path.exists(errf):
        with open(errf, errors="replace") as f:
            severe = [ln.strip() for ln in f if "** Severe" in ln or "**  Fatal" in ln]

    out = {"run_id": run_id, "status": "OK", "heat_load_kwh_m2": np.nan,
           "cool_load_kwh_m2": np.nan, "error": ""}
    mtr = os.path.join(rundir, "eplusmtr.csv")
    if proc.returncode != 0 or severe or not os.path.exists(mtr):
        out["status"] = "FAILED"
        out["error"] = "; ".join(severe[:2]) or f"exit {proc.returncode}"
    else:
        with open(mtr) as f:
            rows = list(csv.reader(f))
        heat_J = cool_J = 0.0
        for i, col in enumerate(rows[0]):
            if "DistrictHeating" in col:
                heat_J = float(rows[-1][i])
            if "DistrictCooling" in col:
                cool_J = float(rows[-1][i])
        gfa = float(row["foot_short_m"]) * float(row["foot_long_m"]) * int(row["floors"])
        out["heat_load_kwh_m2"] = heat_J / 3.6e6 / gfa
        out["cool_load_kwh_m2"] = cool_J / 3.6e6 / gfa

    if not keep:
        shutil.rmtree(rundir, ignore_errors=True)
    return out


# --------------------------------------------------------------------------- #
# carbon composition (analytic -- never surrogated)
# --------------------------------------------------------------------------- #
# elec_factor: study_horizon.py (linear 0.30 -> 0.10 over 30 years, then held)


def embodied_carbon(row, mech: str) -> tuple[float, float]:
    """Embodied carbon (tCO2e) and separately-reported biogenic storage (tCO2e).

    Retrofit adds insulation, board and glazing over a wall whose own embodied carbon is
    sunk; new construction carries the whole assembly plus its structural system.
    """
    W, D = float(row["foot_short_m"]), float(row["foot_long_m"])
    n = int(row["floors"])
    H = n * FLOOR_HEIGHT
    foot = W * D
    gfa = foot * n
    n_party = {"mid": 0, "end": 1, "detached": 2}[row["attachment"]]

    win_area = 2 * float(row["wwr"]) * W * H
    wall_area = 2 * W * H - win_area + n_party * D * H
    wall_mm = int(row["wall_ins_mm"])
    block = row["block"]

    if block == "existing":
        wall_ec = 0.0
    elif block == "new":
        wall_ec = (0.09 * 2082 * G["brick"]                       # brick veneer
                   + (wall_mm / 1000.0 / K_POLYISO) * G["ins_board"]
                   + 0.011 * G["osb_m3"]
                   + 0.23 * 0.140 * G["lumber_m3"]                # 2x6 framing at 23%
                   + 3.52 * G["ins_blanket"]                      # R-20 cavity batt
                   + 0.0127 * 800 * G["gyp"])
    else:  # retrofit: added insulation + new interior finish only
        wall_ec = 0.0 if wall_mm <= 0 else (
            (wall_mm / 1000.0 / K_POLYISO) * G["ins_board"] + 0.0127 * 800 * G["gyp"])

    # Triple glazing carries a +25% engineering adjustment: the EC3 Glazing category does
    # not separate double from triple (report Section 9.3, still open).
    win_ec = 0.0 if row["glazing"] == "single" else (
        G["win"] * (1.25 if "triple" in row["glazing"] else 1.0))
    roof_rsi = int(row["roof_ins_mm"]) / 1000.0 / K_FIBERGLASS
    roof_ec = 0.0 if block == "existing" else roof_rsi * G["ins_blanket"]

    struct_ec = structure_ec(row["structure"], n) if block == "new" else 0.0
    total_kg = (wall_ec * wall_area + win_ec * window_installs(row["glazing"] != "single") * win_area + roof_ec * foot
                + MECH_EC_PER_M2[mech] * gfa + struct_ec * gfa)

    timber_m3 = structure_timber_m3(row["structure"], n) * gfa if block == "new" else 0.0
    return total_kg / 1000.0, timber_m3 * BIOGENIC_M3 / 1000.0


def compose(design: pd.DataFrame, loads: pd.DataFrame) -> pd.DataFrame:
    """Expand each envelope run over the applicable mechanical levels and cost the carbon."""
    frame = design.merge(loads, on="run_id", how="inner", validate="1:1")
    frame = frame[frame["status"] == "OK"].copy()

    rows = []
    for row in frame.to_dict("records"):
        W, D, n = row["foot_short_m"], row["foot_long_m"], int(row["floors"])
        gfa = W * D * n
        site = W * D / COVERAGE
        # New construction is never built with an existing furnace; retrofit and existing
        # keep M0 so the as-found case is representable.
        mechs = ("M1", "M2") if row["block"] == "new" else ("M0", "M1", "M2")
        for mech in mechs:
            fuel, eff_h, cop = MECH[mech]
            gas_kwh = row["heat_load_kwh_m2"] * gfa / eff_h if fuel == "gas" else 0.0
            el_heat = row["heat_load_kwh_m2"] * gfa / eff_h if fuel == "elec" else 0.0
            el_cool = row["cool_load_kwh_m2"] * gfa / cop
            eui = (gas_kwh + el_heat + el_cool) / gfa
            op_static = (gas_kwh * EF_GAS + (el_heat + el_cool) * EF_ELEC0) / 1000.0
            op_decl = sum(gas_kwh * EF_GAS + (el_heat + el_cool) * elec_factor(y)
                          for y in range(YEARS)) / 1000.0
            emb, biogenic = embodied_carbon(row, mech)
            cum = emb + op_static * YEARS

            out = dict(row)
            out.pop("status", None)
            out.pop("error", None)
            out.update({
                "case": f"{row['run_id']}_{mech}",
                "mech": mech,
                "heat_eff": eff_h, "cool_cop": cop, "heat_fuel": fuel,
                "gfa_m2": round(gfa, 1),
                "site_EUI_kwh_m2": round(eui, 2),
                "opC_t_yr": round(op_static, 4),
                "opC_kg_m2yr": round(op_static * 1000 / gfa, 3),
                "embC_t": round(emb, 3),
                "embC_kg_m2": round(emb * 1000 / gfa, 2),
                "biogenic_t": round(biogenic, 3),
                "lc_static_t": round(cum, 2),
                "lc_declining_t": round(emb + op_decl, 2),
                "lc_kg_m2floor": round(cum * 1000 / gfa, 1),
                "lc_kg_m2site_yr": round(cum * 1000 / site / YEARS, 2),
            })
            rows.append(out)
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--samples", default=SAMPLES)
    p.add_argument("--outdir", default=OUTDIR)
    p.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 4) - 4))
    p.add_argument("--limit", type=int, default=None, help="run only the first N samples")
    p.add_argument("--keep-runs", action="store_true", help="keep the EnergyPlus output dirs")
    args = p.parse_args(argv)

    if not os.path.exists(EPLUS):
        sys.exit(f"EnergyPlus not found at {EPLUS}")
    design = pd.read_csv(args.samples)
    if args.limit:
        design = design.head(args.limit)
    os.makedirs(RUNROOT, exist_ok=True)

    print(f"[dse] {len(design)} EnergyPlus runs on {args.jobs} workers")
    t0 = time.time()
    records = design.to_dict("records")
    loads = Parallel(n_jobs=args.jobs, prefer="threads", verbose=5)(
        delayed(run_one)(r, RUNROOT, args.keep_runs) for r in records)
    loads = pd.DataFrame(loads)
    elapsed = time.time() - t0

    failed = loads[loads["status"] != "OK"]
    print(f"\n[dse] {len(loads) - len(failed)}/{len(loads)} succeeded in {elapsed/60:.1f} min")
    if len(failed):
        print("failures:")
        print(failed[["run_id", "error"]].head(10).to_string(index=False))

    results = compose(design, loads)
    path = os.path.join(args.outdir, os.path.basename(RESULTS))
    results.to_csv(path, index=False)
    print(f"\n{len(results)} result rows -> {path}")
    print("\nby block and tier (median life-cycle over the analysis period, kgCO2e/m2 floor):")
    print(results.pivot_table(index="block", columns="tier",
                              values="lc_kg_m2floor", aggfunc="median").round(0).to_string())
    if not args.keep_runs:
        shutil.rmtree(RUNROOT, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
