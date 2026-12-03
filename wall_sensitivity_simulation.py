# Wall-construction sensitivity for the dominant Baltimore archetype:
# pre-1940, 2-story, center-unit rowhouse with basement (SDAT medians:
# ~14 ft x 44 ft, 1,232 sq ft conditioned).
#
# 4 EnergyPlus cases, identical except the exterior (street/rear) wall:
#   A_base   solid 3-wythe brick masonry, uninsulated  (assessment-supported)
#   B_base   wood stud + brick veneer, uninsulated     (ResStock-sampled)
#   A_retro  A + 50 mm interior polyiso + gypsum board (masonry retrofit)
#   B_retro  B + 89 mm fiberglass cavity fill          (frame retrofit)
#
# Held constant: geometry, adiabatic brick party walls, roof (R-11 attic),
# unconditioned basement, single-pane windows (U=5.8, SHGC=0.67, VT=0.72, ~19% WWR
# front/back), infiltration 1.0 ACH, internal gains, 21.1/24.4 C setpoints,
# ideal-loads HVAC. Loads reported per conditioned floor area (114.5 m2).

import csv
import os
import subprocess

import matplotlib.pyplot as plt
import numpy as np

EPLUS = os.environ.get("ENERGYPLUS_EXE", r"C:\EnergyPlusV23-1-0\energyplus.exe")
# Standardized on the Downtown Baltimore TMYx 2011-2025 file (same as run_full_matrix.py).
EPW = os.path.join(os.path.dirname(os.path.abspath(__file__)), "USA_MD_Baltimore.Downtown.745944_TMYx.2011-2025.epw")
BASE = os.path.dirname(os.path.abspath(__file__))
OUTROOT = os.path.join(BASE, "assessment_analysis_outputs", "wall_sensitivity")
CHARTDIR = os.path.join(BASE, "assessment_analysis_outputs", "charts")
os.makedirs(OUTROOT, exist_ok=True)
os.makedirs(CHARTDIR, exist_ok=True)

W, D = 4.27, 13.41          # plan (m): 14 ft x 44 ft
H, BH = 5.80, 2.13          # 2 stories combined; basement depth (7 ft)
COND_AREA = W * D * 2       # 114.5 m2 conditioned (both stories)

MATERIALS = """
Material, BrickCommon30, MediumRough, 0.30,  0.72, 1920, 790, 0.9, 0.7, 0.7;
Material, BrickParty20,  MediumRough, 0.20,  0.72, 1920, 790, 0.9, 0.7, 0.7;
Material, FaceBrick9,    MediumRough, 0.09,  0.89, 2082, 790, 0.9, 0.7, 0.7;
Material, WoodSheathing, MediumSmooth,0.019, 0.12,  510, 1380,0.9, 0.7, 0.7;
Material, PlasterInt,    Smooth,      0.019, 0.42, 1200, 840, 0.9, 0.5, 0.5;
Material, GypBoard,      Smooth,      0.0127,0.16,  800, 1090,0.9, 0.5, 0.5;
Material, Polyiso50,     MediumSmooth,0.05,  0.026,  32, 1210,0.9, 0.6, 0.6;
Material, FiberglassB89, VeryRough,   0.089, 0.043,  12,  840,0.9, 0.6, 0.6;
Material, FiberglassR19, VeryRough,   0.144, 0.043,  12,  840,0.9, 0.6, 0.6;
Material, RoofMembrane,  VeryRough,   0.010, 0.16, 1120, 1460,0.9, 0.7, 0.7;
Material, WoodDeck,      MediumSmooth,0.025, 0.12,  510, 1380,0.9, 0.7, 0.7;
Material, WoodPlank,     MediumSmooth,0.025, 0.12,  510, 1380,0.9, 0.7, 0.7;
Material, Concrete10,    MediumRough, 0.10,  1.73, 2243, 837, 0.9, 0.65,0.65;
Material:AirGap, VeneerAirGap, 0.15;
Material:AirGap, CavityAirGap, 0.16;
! Existing window fully standardised on the main matrix's Win_E0 (rev 7): U 5.8 W/m2K,
! SHGC 0.67 (ResStock stock-weighted single-pane, bare window -- no interior shading),
! VT 0.72. This sub-study previously used U 5.1 / SHGC 0.75 while run_full_matrix used
! 5.8 / 0.49, so the study described two different existing windows; there is now one.
WindowMaterial:SimpleGlazingSystem, SinglePane, 5.8, 0.67, 0.72;

Construction, PartyWall_C,   BrickParty20;
Construction, Roof_C,        RoofMembrane, WoodDeck, FiberglassR19, GypBoard;
Construction, MidFloor_C,    WoodPlank;
Construction, IZFloor_C,     WoodPlank;
Construction, BsmtWall_C,    BrickCommon30;
Construction, Slab_C,        Concrete10;
Construction, Window_C,      SinglePane;
"""

WALLS = {
    "A_base":  "Construction, ExtWall_C, BrickCommon30, PlasterInt;",
    "B_base":  "Construction, ExtWall_C, FaceBrick9, VeneerAirGap, WoodSheathing, CavityAirGap, PlasterInt;",
    "A_retro": "Construction, ExtWall_C, BrickCommon30, Polyiso50, GypBoard;",
    "B_retro": "Construction, ExtWall_C, FaceBrick9, VeneerAirGap, WoodSheathing, FiberglassB89, PlasterInt;",
}
LABELS = {
    "A_base":  "Solid 3-wythe masonry\n(existing)",
    "B_base":  "Wood stud + brick veneer\n(existing)",
    "A_retro": "Masonry + interior\npolyiso retrofit",
    "B_retro": "Stud + cavity-fill\nfiberglass retrofit",
}

# R-value bookkeeping for reporting (RSI, with 0.13 int + 0.04 ext films)
LAYER_RSI = {
    "BrickCommon30": 0.30 / 0.72, "FaceBrick9": 0.09 / 0.89,
    "WoodSheathing": 0.019 / 0.12, "PlasterInt": 0.019 / 0.42,
    "GypBoard": 0.0127 / 0.16, "Polyiso50": 0.05 / 0.026,
    "FiberglassB89": 0.089 / 0.043, "VeneerAirGap": 0.15, "CavityAirGap": 0.16,
}

def wall_u(constr_line):
    layers = [x.strip().rstrip(";") for x in constr_line.split(",")[2:]]
    rsi = 0.13 + 0.04 + sum(LAYER_RSI[l] for l in layers)
    return 1.0 / rsi

def surf(name, stype, constr, zone, obc, obc_obj, sun, wind, verts):
    v = ",\n    ".join(f"{x:.3f},{y:.3f},{z:.3f}" for x, y, z in verts)
    return (f"BuildingSurface:Detailed, {name}, {stype}, {constr}, {zone}, ,"
            f" {obc}, {obc_obj}, {sun}, {wind}, autocalculate, {len(verts)},\n    {v};\n")

def win(name, host, x1, x2, y, z1, z2, flip):
    if not flip:
        verts = [(x1, y, z2), (x1, y, z1), (x2, y, z1), (x2, y, z2)]
    else:
        verts = [(x2, y, z2), (x2, y, z1), (x1, y, z1), (x1, y, z2)]
    v = ",\n    ".join(f"{a:.3f},{b:.3f},{c:.3f}" for a, b, c in verts)
    return (f"FenestrationSurface:Detailed, {name}, Window, Window_C, {host}, ,"
            f" autocalculate, , 1, 4,\n    {v};\n")

def build_idf(case):
    s = []
    s.append("Version, 23.1;")
    s.append("SimulationControl, No, No, No, No, Yes, No, 1;")
    s.append("Building, Rowhouse, 0, City, 0.04, 0.4, FullExterior, 25, 6;")
    s.append("Timestep, 4;")
    s.append("RunPeriod, Annual, 1, 1, , 12, 31, , , Yes, Yes, No, Yes, Yes, No;")
    s.append("GlobalGeometryRules, UpperLeftCorner, CounterClockWise, World;")
    s.append("Site:GroundTemperature:BuildingSurface, 13.0,12.0,12.5,14.0,16.5,"
             "19.5,21.5,22.0,21.0,18.5,16.0,14.0;")
    s.append(MATERIALS)
    s.append(WALLS[case])

    s.append("Zone, Living, 0, 0,0,0, 1, 1, autocalculate, autocalculate, "
             "autocalculate, , , Yes;")
    s.append("Zone, Basement, 0, 0,0,0, 1, 1, autocalculate, autocalculate, "
             "autocalculate, , , No;")

    # Living zone (z = 0..H); party walls adiabatic
    s.append(surf("L_South", "Wall", "ExtWall_C", "Living", "Outdoors", "",
                  "SunExposed", "WindExposed",
                  [(0, 0, H), (0, 0, 0), (W, 0, 0), (W, 0, H)]))
    s.append(surf("L_North", "Wall", "ExtWall_C", "Living", "Outdoors", "",
                  "SunExposed", "WindExposed",
                  [(W, D, H), (W, D, 0), (0, D, 0), (0, D, H)]))
    s.append(surf("L_West", "Wall", "PartyWall_C", "Living", "Adiabatic", "",
                  "NoSun", "NoWind",
                  [(0, D, H), (0, D, 0), (0, 0, 0), (0, 0, H)]))
    s.append(surf("L_East", "Wall", "PartyWall_C", "Living", "Adiabatic", "",
                  "NoSun", "NoWind",
                  [(W, 0, H), (W, 0, 0), (W, D, 0), (W, D, H)]))
    s.append(surf("L_Roof", "Roof", "Roof_C", "Living", "Outdoors", "",
                  "SunExposed", "WindExposed",
                  [(0, 0, H), (W, 0, H), (W, D, H), (0, D, H)]))
    s.append(surf("L_Floor", "Floor", "IZFloor_C", "Living", "Surface", "B_Ceil",
                  "NoSun", "NoWind",
                  [(0, 0, 0), (0, D, 0), (W, D, 0), (W, 0, 0)]))

    # Windows: two per exposed facade (one per story), ~19% WWR
    s.append(win("WinS1", "L_South", 0.93, 3.33, 0.0, 1.0, 2.0, False))
    s.append(win("WinS2", "L_South", 0.93, 3.33, 0.0, 3.9, 4.9, False))
    s.append(win("WinN1", "L_North", 0.93, 3.33, D, 1.0, 2.0, True))
    s.append(win("WinN2", "L_North", 0.93, 3.33, D, 3.9, 4.9, True))

    # Intermediate wood floor as internal mass (both sides exposed)
    s.append(f"InternalMass, MidFloor, MidFloor_C, Living, , {W*D*2:.2f};")

    # Basement (z = -BH..0), unconditioned
    s.append(surf("B_South", "Wall", "BsmtWall_C", "Basement", "Ground", "",
                  "NoSun", "NoWind",
                  [(0, 0, 0), (0, 0, -BH), (W, 0, -BH), (W, 0, 0)]))
    s.append(surf("B_North", "Wall", "BsmtWall_C", "Basement", "Ground", "",
                  "NoSun", "NoWind",
                  [(W, D, 0), (W, D, -BH), (0, D, -BH), (0, D, 0)]))
    s.append(surf("B_West", "Wall", "BsmtWall_C", "Basement", "Adiabatic", "",
                  "NoSun", "NoWind",
                  [(0, D, 0), (0, D, -BH), (0, 0, -BH), (0, 0, 0)]))
    s.append(surf("B_East", "Wall", "BsmtWall_C", "Basement", "Adiabatic", "",
                  "NoSun", "NoWind",
                  [(W, 0, 0), (W, 0, -BH), (W, D, -BH), (W, D, 0)]))
    s.append(surf("B_Ceil", "Ceiling", "IZFloor_C", "Basement", "Surface", "L_Floor",
                  "NoSun", "NoWind",
                  [(0, 0, 0), (W, 0, 0), (W, D, 0), (0, D, 0)]))
    s.append(surf("B_Slab", "Floor", "Slab_C", "Basement", "Ground", "",
                  "NoSun", "NoWind",
                  [(0, 0, -BH), (0, D, -BH), (W, D, -BH), (W, 0, -BH)]))

    # Schedules
    s.append("ScheduleTypeLimits, Fraction, 0, 1, Continuous;")
    s.append("ScheduleTypeLimits, Temperature, -60, 100, Continuous;")
    s.append("ScheduleTypeLimits, ControlType, 0, 4, Discrete;")
    s.append("ScheduleTypeLimits, AnyNumber;")
    s.append("Schedule:Constant, AlwaysOn, Fraction, 1.0;")
    s.append("Schedule:Constant, OccSched, Fraction, 0.7;")
    s.append("Schedule:Constant, LightSched, Fraction, 0.35;")
    s.append("Schedule:Constant, EquipSched, Fraction, 0.5;")
    s.append("Schedule:Constant, ActivityLevel, AnyNumber, 120;")
    s.append("Schedule:Constant, HeatSP, Temperature, 21.1;")
    s.append("Schedule:Constant, CoolSP, Temperature, 24.4;")
    s.append("Schedule:Constant, DualCtrl, ControlType, 4;")

    # Internal gains (W/m2 doubled: zone floor surface is one story of two)
    s.append("People, Occupants, Living, OccSched, People, 2.5, , , 0.3, "
             "autocalculate, ActivityLevel;")
    s.append("Lights, Lighting, Living, LightSched, Watts/Area, , 5.0, , "
             "0, 0.4, 0.2, 1;")
    s.append("ElectricEquipment, PlugLoads, Living, EquipSched, Watts/Area, , "
             "6.0, , 0, 0.3, 0;")

    # Infiltration (leaky pre-1940 stock, held constant across all four cases).
    # 1.0 ACH nat = 20 ACH50 / N=20, the ResStock 2024.2 weighted median for this
    # archetype -- same as run_full_matrix.py, so the two independent implementations
    # still describe the same as-found building. Was 0.9 (18 ACH50), unsourced.
    s.append("ZoneInfiltration:DesignFlowRate, LivingInfil, Living, AlwaysOn, "
             "AirChanges/Hour, , , , 1.0, 1, 0, 0, 0;")
    s.append("ZoneInfiltration:DesignFlowRate, BsmtInfil, Basement, AlwaysOn, "
             "AirChanges/Hour, , , , 0.3, 1, 0, 0, 0;")

    # Ideal loads HVAC on Living only
    s.append("ZoneControl:Thermostat, LivingTstat, Living, DualCtrl, "
             "ThermostatSetpoint:DualSetpoint, DualSP;")
    s.append("ThermostatSetpoint:DualSetpoint, DualSP, HeatSP, CoolSP;")
    s.append("ZoneHVAC:IdealLoadsAirSystem, LivingIdeal, , LivingSupply, , , "
             "50, 13, 0.0156, 0.0077, NoLimit, , , NoLimit, , , , , None, , None;")
    s.append("ZoneHVAC:EquipmentList, LivingEquip, SequentialLoad, "
             "ZoneHVAC:IdealLoadsAirSystem, LivingIdeal, 1, 1;")
    s.append("ZoneHVAC:EquipmentConnections, Living, LivingEquip, LivingSupply, , "
             "LivingAirNode, LivingReturn;")

    # Outputs
    s.append("Output:Meter, DistrictHeating:Facility, RunPeriod;")
    s.append("Output:Meter, DistrictCooling:Facility, RunPeriod;")
    s.append("OutputControl:Table:Style, Comma;")
    s.append("Output:Table:SummaryReports, AnnualBuildingUtilityPerformanceSummary;")
    return "\n".join(s)

results = {}
for case in WALLS:
    rundir = os.path.join(OUTROOT, case)
    os.makedirs(rundir, exist_ok=True)
    idf = os.path.join(rundir, f"{case}.idf")
    with open(idf, "w") as f:
        f.write(build_idf(case))
    r = subprocess.run([EPLUS, "-w", EPW, "-d", rundir, "-r", idf],
                       capture_output=True, text=True)
    err_file = os.path.join(rundir, "eplusout.err")
    severe = []
    if os.path.exists(err_file):
        with open(err_file) as f:
            severe = [ln.strip() for ln in f if "** Severe" in ln or "**  Fatal" in ln]
    if r.returncode != 0 or severe:
        print(f"{case}: FAILED (rc={r.returncode})")
        for ln in severe[:10]:
            print("   ", ln)
        continue

    heat_J = cool_J = 0.0
    with open(os.path.join(rundir, "eplusmtr.csv")) as f:
        rows = list(csv.reader(f))
    hdr = rows[0]
    data = rows[-1]
    for i, col in enumerate(hdr):
        if "DistrictHeating" in col:
            heat_J = float(data[i])
        if "DistrictCooling" in col:
            cool_J = float(data[i])
    results[case] = {
        "heat_kwh_m2": heat_J / 3.6e6 / COND_AREA,
        "cool_kwh_m2": cool_J / 3.6e6 / COND_AREA,
        "u_value": wall_u(WALLS[case]),
    }
    print(f"{case}: U={results[case]['u_value']:.2f} W/m2K | "
          f"heating {results[case]['heat_kwh_m2']:.1f}, "
          f"cooling {results[case]['cool_kwh_m2']:.1f} kWh/m2-yr")

if len(results) == 4:
    order = ["A_base", "B_base", "A_retro", "B_retro"]
    heat = [results[c]["heat_kwh_m2"] for c in order]
    cool = [results[c]["cool_kwh_m2"] for c in order]

    plt.rcParams.update({"font.family": "Arial", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    x = np.arange(4)
    bw = 0.38
    b1 = ax.bar(x - bw / 2, heat, bw, label="Heating", color="#b5443c")
    b2 = ax.bar(x + bw / 2, cool, bw, label="Cooling", color="#5b7db1")
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1,
                    f"{b.get_height():.0f}", ha="center", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels([LABELS[c] for c in order], fontsize=9)
    ax.set_ylabel("Annual ideal load (kWh/m$^2$·yr, conditioned area)")
    ax.set_title("Wall-construction sensitivity — pre-1940 Baltimore rowhouse archetype",
                 loc="left", fontsize=12)
    ax.legend(frameon=False)
    dh_base = (heat[1] - heat[0]) / heat[0] * 100
    dh_retro = (heat[3] - heat[2]) / heat[2] * 100
    fig.text(0.01, -0.06,
             "EnergyPlus 23.1, BWI TMY. 2-story center-unit rowhouse (14 ft x 44 ft, "
             "1,232 sq ft), adiabatic party walls, unconditioned basement, single-pane "
             "windows, 1.0 ACH, ideal loads. Only the street/rear wall construction "
             f"varies. Wood-stud case vs masonry: heating {dh_base:+.0f}% (existing), "
             f"{dh_retro:+.0f}% (retrofit).",
             fontsize=8, color="0.35")
    fig.tight_layout()
    fig.savefig(os.path.join(CHARTDIR, "fig5_wall_construction_sensitivity.png"),
                dpi=300, bbox_inches="tight")
    print("wrote fig5_wall_construction_sensitivity.png")

    with open(os.path.join(OUTROOT, "wall_sensitivity_results.csv"), "w", newline="") as f:
        wtr = csv.writer(f)
        wtr.writerow(["case", "wall_U_W_m2K", "heating_kWh_m2yr", "cooling_kWh_m2yr"])
        for c in order:
            wtr.writerow([c, round(results[c]["u_value"], 3),
                          round(results[c]["heat_kwh_m2"], 2),
                          round(results[c]["cool_kwh_m2"], 2)])
    print("wrote wall_sensitivity_results.csv")
