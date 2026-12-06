"""Every table and figure of the README.

    python experiments/mask_studies.py                 # all studies
    python experiments/mask_studies.py --only m3d opc  # a subset

Tables go to ``results/`` (CSV) with the headline numbers in ``results/summary.json``;
figures go to ``docs/images/``.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from euv_mask import ilt, opc
from euv_mask import plotting as P
from euv_mask.imaging import (
    Abbe2D,
    Projection,
    Source,
    focus_summary,
    image_1d,
    line_metrics,
    threshold_to_size,
)
from euv_mask.layout import (
    Layout,
    Polygon,
    contact_array,
    coverage_to_rects,
    elbow,
    isolated_line,
    line_end,
    line_space,
    rasterize,
    read_gds,
    tee,
    write_gds,
)
from euv_mask.multilayer import (
    CRA,
    LAMBDA0,
    Absorber,
    MaskBlank,
    optimize_period,
    reflectance,
    reflection,
)
from euv_mask.rcwa import LineSpaceMask
from euv_mask.run import build, dense_threshold, line_space_study
from euv_mask.thinmask import (
    Defect,
    apply_defects,
    diffraction,
    from_layout,
    line_space_orders,
    mask_field,
    thin_optics,
)
from euv_mask.validation import run as run_validation

ROOT = Path(__file__).resolve().parents[1]
RES, IMG = ROOT / "results", ROOT / "docs" / "images"
K0 = 2 * np.pi / LAMBDA0
PROJ = Projection()
ANNULAR = Source("annular", 0.9, 0.5, n=11)
SUMMARY: dict = {}


def pitch_axis(ax, ticks):
    """Log x axis with plain tick labels (no minor labels)."""
    from matplotlib.ticker import NullFormatter

    ax.set_xscale("log")
    ax.set_xticks(ticks, labels=[str(t) for t in ticks])
    ax.xaxis.set_minor_formatter(NullFormatter())


def eff(o, m):
    return float(o.efficiency[o.m == m][0])


# ------------------------------------------------------------------------ blank
def blank():
    b = MaskBlank()
    st = b.stack()
    th = np.linspace(0, 25, 251)
    R = {p: reflectance(st, np.radians(th), LAMBDA0, p) for p in ("TE", "TM")}
    wl = np.linspace(12.8e-9, 14.2e-9, 561)
    Rw = np.array([float(reflectance(st, CRA, w, "avg")) for w in wl])
    pd.DataFrame({"theta_deg": th, "R_TE": R["TE"], "R_TM": R["TM"]}).to_csv(
        RES / "blank_angle.csv", index=False
    )
    pd.DataFrame({"wavelength_nm": wl * 1e9, "R": Rw}).to_csv(
        RES / "blank_wavelength.csv", index=False
    )
    P.save(P.blank_plot(th, R, wl * 1e9, Rw), IMG / "blank.png")
    half = wl[Rw >= Rw.max() / 2]
    rows = []
    for n in (5, 10, 20, 30, 40, 50, 60, 80):
        rows.append(
            {
                "bilayers": n,
                "R": float(reflectance(b.with_(bilayers=n).stack(), CRA, LAMBDA0, "avg")),
            }
        )
    pd.DataFrame(rows).to_csv(RES / "blank_bilayers.csv", index=False)
    d_opt, R_opt = optimize_period(b)
    k1 = K0 * (np.sin(CRA) + LAMBDA0 / 128e-9)  # +1 order of a 128 nm mask pitch
    edge = {p: float(abs(complex(reflection(st, k1, LAMBDA0, p)))) for p in ("TE", "TM")}
    half_angle = {p: float(th[np.flatnonzero(R[p] < R[p][0] / 2)[0]]) for p in ("TE", "TM")}
    depth = {}
    for p in ("TE", "TM"):  # lateral beam shift -d(phase)/d(kx) = 2 d_eff tan(theta)
        kx, dk = K0 * np.sin(CRA), K0 * 1e-4
        ph = [np.angle(complex(reflection(st, kx + s * dk, LAMBDA0, p))) for s in (-1, 1)]
        depth[p] = float(-(ph[1] - ph[0]) / (2 * dk) / (2 * np.tan(CRA)) * 1e9)
    SUMMARY["blank"] = {
        "R_at_cra": float(reflectance(st, CRA, LAMBDA0, "avg")),
        "R_TE": float(reflectance(st, CRA, LAMBDA0, "TE")),
        "R_TM": float(reflectance(st, CRA, LAMBDA0, "TM")),
        "peak_wavelength_nm": float(wl[np.argmax(Rw)] * 1e9),
        "peak_R": float(Rw.max()),
        "fwhm_nm": float((half[-1] - half[0]) * 1e9),
        "optimal_period_nm": d_opt * 1e9,
        "R_at_optimal_period": R_opt,
        "half_reflectance_angle_deg": half_angle,
        "effective_mirror_depth_nm": depth,
        "amplitude_at_12p1_deg": edge,
        "bilayers": {str(r["bilayers"]): r["R"] for r in rows},
    }


# --------------------------------------------------------------------- absorber
def absorber():
    t = np.linspace(10e-9, 90e-9, 161)
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.6))
    rows = []
    for i, mat in enumerate(("TaN", "Ni")):
        Rr, ph = [], []
        for h in t:
            o = thin_optics(absorber=Absorber((mat,), (h,)))
            Rr.append(o.reflectance_abs / o.reflectance_clear)
            ph.append(np.degrees(np.angle(o.relative_absorber)))
        Rr, ph = np.array(Rr), np.unwrap(np.radians(ph))
        ph = np.degrees(ph)
        a.semilogy(t * 1e9, Rr * 100, color=P.SERIES[i], lw=2, label=mat)
        b.plot(t * 1e9, ph, color=P.SERIES[i], lw=2, label=mat)
        rows.append(
            pd.DataFrame(
                {
                    "material": mat,
                    "thickness_nm": t * 1e9,
                    "relative_reflectance": Rr,
                    "phase_deg": ph,
                }
            )
        )
    a.set_xlabel("absorber thickness [nm]")
    a.set_ylabel("reflectance relative to the blank [%]")
    a.set_title("Absorber darkness (swing curve)", loc="left")
    a.legend()
    b.axhline(-180, color="#bdbdbd", lw=1)
    b.text(11, -172, "−180°", color=P.TEXT2, fontsize=8)
    b.set_ylim(-400, 20)
    b.legend()
    b.set_xlabel("absorber thickness [nm]")
    b.set_ylabel("phase relative to the blank [deg, unwrapped]")
    b.set_title("Absorber phase", loc="left")
    fig.tight_layout()
    P.save(fig, IMG / "absorber.png")
    df = pd.concat(rows)
    df.to_csv(RES / "absorber.csv", index=False)
    out = {}
    for mat, h in (("TaN", 60e-9), ("TaN", 70e-9), ("Ni", 32e-9)):
        o = thin_optics(absorber=Absorber((mat,), (h,)))
        out[f"{mat}_{h * 1e9:.0f}nm"] = {
            "relative_reflectance": o.reflectance_abs / o.reflectance_clear,
            "phase_deg": float(np.degrees(o.phase_shift)),
        }
    SUMMARY["absorber"] = out


# ----------------------------------------------------------------------- orders
def orders():
    mk = LineSpaceMask(176e-9, 88e-9)
    rig = {p: mk.rigorous(CRA, p, 20) for p in ("TE", "TM")}
    kir = mk.kirchhoff(CRA, "TE", 20)
    P.save(P.orders_plot(rig, kir), IMG / "orders.png")
    P.save(P.cross_section(mk), IMG / "cross_section.png")
    rows = []
    for pw in (28, 32, 36, 40, 44, 52, 64, 80, 100, 128, 160):
        m = LineSpaceMask(4 * pw * 1e-9, 2 * pw * 1e-9)
        te, tm, k = m.rigorous(CRA, "TE", 20), m.rigorous(CRA, "TM", 20), m.kirchhoff(CRA, "TE", 20)
        rows.append(
            {
                "wafer_pitch_nm": pw,
                **{f"TE_{o:+d}": eff(te, o) for o in (-1, 0, 1)},
                **{f"TM_{o:+d}": eff(tm, o) for o in (-1, 0, 1)},
                **{f"thin_{o:+d}": eff(k, o) for o in (-1, 0, 1)},
                "imbalance_TE": (eff(te, -1) - eff(te, 1)) / (eff(te, -1) + eff(te, 1)),
                "imbalance_TM": (eff(tm, -1) - eff(tm, 1)) / (eff(tm, -1) + eff(tm, 1)),
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(RES / "orders_pitch.csv", index=False)
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.6))
    for o, ls in ((-1, "-"), (1, "--")):
        a.plot(
            df.wafer_pitch_nm,
            df[f"TE_{o:+d}"] * 100,
            ls,
            color=P.POL["TE"],
            lw=2,
            label=f"rigorous TE, order {o:+d}",
        )
        a.plot(
            df.wafer_pitch_nm,
            df[f"TM_{o:+d}"] * 100,
            ls,
            color=P.POL["TM"],
            lw=2,
            label=f"rigorous TM, order {o:+d}",
        )
    a.plot(
        df.wafer_pitch_nm,
        df["thin_+1"] * 100,
        color=P.MODEL["kirchhoff"],
        lw=2,
        label="thin mask, orders ±1",
    )
    pitch_axis(a, [32, 44, 64, 100, 160])
    a.set_xlabel("wafer pitch [nm]  (line = pitch / 2)")
    a.set_ylabel("first-order efficiency [%]")
    a.set_title("First orders against pitch", loc="left")
    a.legend(fontsize=7)
    b.plot(
        df.wafer_pitch_nm, df.imbalance_TE * 100, "o-", color=P.POL["TE"], lw=2, ms=4, label="TE"
    )
    b.plot(
        df.wafer_pitch_nm, df.imbalance_TM * 100, "o-", color=P.POL["TM"], lw=2, ms=4, label="TM"
    )
    b.axhline(0, color=P.MODEL["kirchhoff"], lw=2, label="thin mask")
    pitch_axis(b, [32, 44, 64, 100, 160])
    b.set_xlabel("wafer pitch [nm]")
    b.set_ylabel("(η₋₁ − η₊₁) / (η₋₁ + η₊₁) [%]")
    b.set_title("Order imbalance from the oblique chief ray", loc="left")
    b.legend()
    fig.tight_layout()
    P.save(fig, IMG / "orders_pitch.png")
    SUMMARY["orders"] = {
        "pitch_44nm": {
            "TE": {str(o): eff(rig["TE"], o) for o in (-2, -1, 0, 1, 2)},
            "TM": {str(o): eff(rig["TM"], o) for o in (-2, -1, 0, 1, 2)},
            "thin": {str(o): eff(kir, o) for o in (-2, -1, 0, 1, 2)},
            "total_TE": rig["TE"].total,
            "total_thin": kir.total,
        },
        "imbalance_TE_by_pitch": {str(r.wafer_pitch_nm): r.imbalance_TE for r in df.itertuples()},
        "imbalance_TM_by_pitch": {str(r.wafer_pitch_nm): r.imbalance_TM for r in df.itertuples()},
    }


# ------------------------------------------------------------------ convergence
def convergence():
    mk = LineSpaceMask(176e-9, 88e-9)
    rows = []
    ref = {p: mk.rigorous(CRA, p, 80) for p in ("TE", "TM")}
    for N in (2, 3, 5, 8, 12, 16, 20, 30, 40, 60):
        row = {"harmonics": N}
        for p in ("TE", "TM"):
            t = time.perf_counter()
            o = mk.rigorous(CRA, p, N)
            row[f"time_ms_{p}"] = (time.perf_counter() - t) * 1e3
            row[f"error_{p}"] = max(abs(o.order(m) - ref[p].order(m)) for m in (-1, 0, 1)) / abs(
                ref[p].order(0)
            )
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(RES / "convergence.csv", index=False)
    srows = []
    sref = LineSpaceMask(176e-9, 88e-9, sidewall_deg=80, slices=64).rigorous(CRA, "TE", 20)
    for s in (1, 2, 4, 8, 16, 32):
        o = LineSpaceMask(176e-9, 88e-9, sidewall_deg=80, slices=s).rigorous(CRA, "TE", 20)
        srows.append(
            {
                "slices": s,
                "error": max(abs(o.order(m) - sref.order(m)) for m in (-1, 0, 1))
                / abs(sref.order(0)),
            }
        )
    sdf = pd.DataFrame(srows)
    sdf.to_csv(RES / "convergence_slices.csv", index=False)
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.6))
    for p in ("TE", "TM"):
        a.loglog(df.harmonics, df[f"error_{p}"], "o-", color=P.POL[p], lw=2, ms=4, label=p)
    pitch_axis(a, [2, 5, 10, 20, 40])
    a.set_xlabel("harmonics N (orders −N … N)")
    a.set_ylabel("error of orders −1, 0, +1 (vs N = 80)")
    a.set_title("Convergence in the number of orders", loc="left")
    a.legend()
    b.loglog(sdf.slices, sdf.error, "o-", color=P.SERIES[0], lw=2, ms=4, label="80° sidewall, TE")
    pitch_axis(b, [1, 2, 4, 8, 16, 32])
    b.set_xlabel("slabs through the absorber")
    b.set_ylabel("error (vs 64 slabs)")
    b.set_title("Convergence of the staircase sidewall", loc="left")
    b.legend()
    fig.tight_layout()
    P.save(fig, IMG / "convergence.png")
    r20 = df[df.harmonics == 20].iloc[0]
    SUMMARY["convergence"] = {
        "error_TE_N20": float(r20.error_TE),
        "error_TM_N20": float(r20.error_TM),
        "time_ms_TE_N20": float(r20.time_ms_TE),
        "time_ms_TM_N20": float(r20.time_ms_TM),
        "error_TE_N8": float(df[df.harmonics == 8].error_TE.iloc[0]),
        "error_TM_N8": float(df[df.harmonics == 8].error_TM.iloc[0]),
        "slices_error": {str(r.slices): float(r.error) for r in sdf.itertuples()},
    }


# -------------------------------------------------------------------------- m3d
def _summ(mk, cd_w, source, models=("rigorous", "hopkins", "kirchhoff"), z=None):
    z = np.linspace(-60e-9, 60e-9, 13) if z is None else z
    p_w = mk.pitch / PROJ.demag
    out = {}
    for model in models:
        img = image_1d(mk, PROJ, source, z, model)
        thr = threshold_to_size(img, cd_w, p_w / 2)
        out[model] = {**focus_summary(line_metrics(img, thr, p_w / 2, cd_w)), "threshold": thr}
    return out


def m3d():
    B = build()
    ls = line_space_study(B)
    P.save(P.focus_plot(ls["images"], ls["metrics"], ls["summaries"], B["cd"]), IMG / "focus.png")
    src = Source("disc", 0.5, n=9)
    rows = []
    for pw in (32, 36, 40, 44, 52, 64, 80, 100, 128):
        s = _summ(LineSpaceMask(4 * pw * 1e-9, 2 * pw * 1e-9), pw / 2 * 1e-9, src)
        for model, v in s.items():
            rows.append(
                {
                    "wafer_pitch_nm": pw,
                    "model": model,
                    "best_focus_nm": v["best_focus"] * 1e9,
                    "shift_nm": v["shift_at_best_focus"] * 1e9,
                    "telecentricity_mrad": v["telecentricity"] * 1e3,
                    "nils": v["nils_max"],
                }
            )
    df = pd.DataFrame(rows)
    df.to_csv(RES / "m3d_pitch.csv", index=False)
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.6))
    cols = [
        ("best_focus_nm", "best focus [nm]", "Best-focus shift"),
        ("shift_nm", "pattern shift at best focus [nm]", "Pattern shift"),
        ("telecentricity_mrad", "shift per defocus [mrad]", "Telecentricity error"),
    ]
    for ax, (col, yl, title) in zip(axs, cols, strict=True):
        for model in ("rigorous", "hopkins", "kirchhoff"):
            d = df[df.model == model]
            ax.plot(
                d.wafer_pitch_nm,
                d[col],
                "o-",
                ms=4,
                lw=2,
                color=P.MODEL[model],
                label=P.MODEL_LABEL[model],
            )
        pitch_axis(ax, [32, 44, 64, 100, 128])
        ax.set_xlabel("wafer pitch [nm]  (line = pitch / 2)")
        ax.set_ylabel(yl)
        ax.set_title(title, loc="left")
    axs[0].legend(fontsize=7)
    fig.tight_layout()
    P.save(fig, IMG / "m3d_pitch.png")

    trows = []
    for mat, hs in (("TaN", (40, 50, 60, 70, 80)), ("Ni", (24, 32, 40))):
        for h in hs:
            ab = Absorber((mat,), (h * 1e-9,))
            for pw in (36, 44, 128):
                v = _summ(
                    LineSpaceMask(4 * pw * 1e-9, 2 * pw * 1e-9, absorber=ab),
                    pw / 2 * 1e-9,
                    src,
                    ("rigorous",),
                )["rigorous"]
                trows.append(
                    {
                        "absorber": mat,
                        "thickness_nm": h,
                        "wafer_pitch_nm": pw,
                        "best_focus_nm": v["best_focus"] * 1e9,
                        "shift_nm": v["shift_at_best_focus"] * 1e9,
                        "telecentricity_mrad": v["telecentricity"] * 1e3,
                        "nils": v["nils_max"],
                    }
                )
    tdf = pd.DataFrame(trows)
    tdf.to_csv(RES / "m3d_absorber.csv", index=False)
    spread = (
        tdf.groupby(["absorber", "thickness_nm"])
        .agg(
            best_focus_range_nm=("best_focus_nm", np.ptp),
            shift_range_nm=("shift_nm", np.ptp),
            nils_44=("nils", lambda s: s.iloc[1]),
        )
        .reset_index()
    )
    spread.to_csv(RES / "m3d_absorber_spread.csv", index=False)
    r = df[df.model == "rigorous"]
    SUMMARY["m3d"] = {
        "default_44nm": {
            m: {k: float(v) for k, v in s.items()} for m, s in ls["summaries"].items()
        },
        "through_pitch": {
            model: {
                "best_focus_range_nm": float(np.ptp(df[df.model == model].best_focus_nm)),
                "shift_range_nm": float(np.ptp(df[df.model == model].shift_nm)),
                "telecentricity_min_mrad": float(df[df.model == model].telecentricity_mrad.min()),
                "telecentricity_max_mrad": float(df[df.model == model].telecentricity_mrad.max()),
            }
            for model in ("rigorous", "hopkins", "kirchhoff")
        },
        "rigorous_shift_mean_nm": float(r.shift_nm.mean()),
        "absorber_spread": spread.to_dict(orient="records"),
    }


# ---------------------------------------------------------------------- defects
def _space_width(x, I, thr, centre):
    """Width of the bright region around ``centre`` on a periodic cut."""
    n = x.size
    i0 = int(round(centre / (x[1] - x[0]) - 0.5)) % n
    if I[i0] <= thr:
        return 0.0
    J = np.roll(I, n // 2 - i0)
    c = n // 2
    r = c
    while J[r + 1] > thr:
        r += 1
    left = c
    while J[left - 1] > thr:
        left -= 1
    xr = r + (J[r] - thr) / (J[r] - J[r + 1])
    xl = left - (J[left] - thr) / (J[left] - J[left - 1])
    return (xr - xl) * (x[1] - x[0])


def defects():
    o = thin_optics()
    rho = o.relative_absorber
    src = Source("disc", 0.5, n=9)
    n, px = 88, 2e-9
    lay = line_space(44e-9, 22e-9, periods=4, height=176e-9)
    mf = from_layout(lay, o, n, n)
    thr = dense_threshold(rho, 22e-9, PROJ, src)
    x = (np.arange(n) + 0.5) * px
    focus = (-50e-9, 0.0, 50e-9)
    ims = {z: Abbe2D(n, n, px, px, PROJ, src, defocus=z) for z in focus}
    row = n // 2  # the cut through the defect centre (y = 88 nm)
    base = {
        z: 0.5
        * (
            _space_width(x, ims[z].image(mf.field / o.r_clear)[row], thr, 88e-9)
            + _space_width(x, ims[z].image(mf.field / o.r_clear)[row - 1], thr, 88e-9)
        )
        for z in focus
    }
    rows = []
    for h in (-2, -1.5, -1, -0.5, -0.25, 0.25, 0.5, 1, 1.5, 2):
        d = Defect("phase", 88e-9, 88e-9, 20e-9, height=h * 1e-9)
        f = apply_defects(mf, [d]).field / o.r_clear
        for z in focus:
            I = ims[z].image(f)
            w = 0.5 * (
                _space_width(x, I[row], thr, 88e-9) + _space_width(x, I[row - 1], thr, 88e-9)
            )
            rows.append(
                {
                    "kind": "phase",
                    "value": h,
                    "focus_nm": z * 1e9,
                    "space_cd_change_nm": (w - base[z]) * 1e9,
                }
            )
    for loss in (0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5):
        d = Defect("amplitude", 88e-9, 88e-9, 20e-9, loss=loss)
        f = apply_defects(mf, [d]).field / o.r_clear
        for z in focus:
            I = ims[z].image(f)
            w = 0.5 * (
                _space_width(x, I[row], thr, 88e-9) + _space_width(x, I[row - 1], thr, 88e-9)
            )
            rows.append(
                {
                    "kind": "amplitude",
                    "value": loss,
                    "focus_nm": z * 1e9,
                    "space_cd_change_nm": (w - base[z]) * 1e9,
                }
            )
    df = pd.DataFrame(rows)
    df.to_csv(RES / "defects.csv", index=False)

    fig = plt.figure(figsize=(13, 3.7), layout="constrained")
    a, b, c = fig.subplots(1, 3)
    bad = apply_defects(mf, [Defect("phase", 88e-9, 88e-9, 20e-9, height=2e-9)])
    I = ims[0.0].image(bad.field / o.r_clear)
    im = a.imshow(I, origin="lower", extent=(0, 176, 0, 176), cmap=P.RAMP, vmin=0)
    a.contour(I, [thr], origin="lower", extent=(0, 176, 0, 176), colors=P.SERIES[1], linewidths=1.4)
    fig.colorbar(im, ax=a, shrink=0.85, label="intensity (clear = 1)")
    a.grid(False)
    a.set_xlabel("x [nm]")
    a.set_ylabel("y [nm]")
    a.set_title("2 nm bump in a space, in focus", loc="left")
    zc = {-50.0: P.SERIES[6], 0.0: "#555555", 50.0: P.SERIES[3]}
    for z in focus:
        d = df[(df.kind == "phase") & (df.focus_nm == z * 1e9)]
        b.plot(
            d.value,
            d.space_cd_change_nm,
            "o-",
            ms=4,
            lw=2,
            color=zc[z * 1e9],
            label=f"defocus {z * 1e9:+.0f} nm",
        )
        d = df[(df.kind == "amplitude") & (df.focus_nm == z * 1e9)]
        c.plot(
            d.value * 100,
            d.space_cd_change_nm,
            "o-",
            ms=4,
            lw=2,
            color=zc[z * 1e9],
            label=f"defocus {z * 1e9:+.0f} nm",
        )
    b.axhline(0, color="#bdbdbd", lw=1)
    b.set_xlabel("multilayer bump height [nm]  (negative: pit)")
    b.set_ylabel("change of the printed space width [nm]")
    b.set_title("Phase defect", loc="left")
    b.legend(fontsize=8)
    c.set_xlabel("amplitude removed at the defect centre [%]")
    c.set_ylabel("change of the printed space width [nm]")
    c.set_title("Amplitude defect", loc="left")
    c.legend(fontsize=8)
    P.save(fig, IMG / "defects.png")
    g = lambda kind, v, z: float(  # noqa: E731
        df[(df.kind == kind) & (df.value == v) & (df.focus_nm == z)].space_cd_change_nm.iloc[0]
    )
    SUMMARY["defects"] = {
        "threshold": thr,
        "bump_1nm": {str(int(z * 1e9)): g("phase", 1.0, z * 1e9) for z in focus},
        "pit_1nm": {str(int(z * 1e9)): g("phase", -1.0, z * 1e9) for z in focus},
        "bump_2nm": {str(int(z * 1e9)): g("phase", 2.0, z * 1e9) for z in focus},
        "amplitude_40pct": {str(int(z * 1e9)): g("amplitude", 0.4, z * 1e9) for z in focus},
    }


# -------------------------------------------------------------------------- opc
TRAIN = {"isolated_line": isolated_line(20e-9, 256e-9), "elbow": elbow(20e-9, 140e-9, 256e-9)}
HELD = {
    "line_end": line_end(20e-9, 30e-9, 256e-9),
    "tee": tee(20e-9, 140e-9, 256e-9),
    "dense_lines_p48": line_space(48e-9, 20e-9, periods=4, height=192e-9),
    "dots_p64": contact_array(64e-9, 26e-9),
}


def _imager(lay, px=2e-9, defocus=0.0):
    nx, ny = int(round(lay.width / px)), int(round(lay.height / px))
    return Abbe2D(nx, ny, lay.width / nx, lay.height / ny, PROJ, ANNULAR, defocus=defocus)


def opc_study():
    rho = thin_optics().relative_absorber
    thr = dense_threshold(rho, 20e-9, PROJ, ANNULAR)
    rec = []
    for gain in (0.3, 0.6, 0.9):
        for frag in (10e-9, 20e-9, 40e-9):
            rules = opc.Rules(fragment=frag, gain=gain)
            t = time.perf_counter()
            rms = [opc.correct(lay, _imager(lay), rho, thr, rules).rms for lay in TRAIN.values()]
            rec.append(
                {
                    "gain": gain,
                    "fragment_nm": frag * 1e9,
                    "train_rms_epe_nm": float(np.sqrt(np.mean(np.square(rms)))) * 1e9,
                    "time_s": time.perf_counter() - t,
                }
            )
    rdf = pd.DataFrame(rec)
    rdf.to_csv(RES / "opc_recipe.csv", index=False)
    best = rdf.sort_values(["train_rms_epe_nm", "gain"]).iloc[0]
    rules = opc.Rules(fragment=best.fragment_nm * 1e-9, gain=float(best.gain))
    rows, hist = [], {}
    conditions = {
        "nominal": (0.0, 1.0),
        "defocus +40 nm": (40e-9, 1.0),
        "dose +5 %": (0.0, 1 / 1.05),
        "dose −5 %": (0.0, 1 / 0.95),
    }
    for group, pats in (("train", TRAIN), ("held-out", HELD)):
        for name, lay in pats.items():
            im = _imager(lay)
            res = opc.correct(lay, im, rho, thr, rules)
            hist[name] = [h["rms"] * 1e9 for h in res.history]
            target = rasterize(lay, *im.shape[::-1])
            for cond, (z, tf) in conditions.items():
                imz = _imager(lay, defocus=z)
                e0 = opc.edge_errors(
                    imz.image(1 + (rho - 1) * target),
                    res.fragments,
                    thr * tf,
                    imz.dx,
                    imz.dy,
                    rules.search,
                )
                e1 = opc.edge_errors(
                    imz.image(1 + (rho - 1) * res.coverage),
                    res.fragments,
                    thr * tf,
                    imz.dx,
                    imz.dy,
                    rules.search,
                )
                rows.append(
                    {
                        "set": group,
                        "pattern": name,
                        "condition": cond,
                        "fragments": len(res.fragments),
                        "rms_before_nm": float(np.sqrt(np.mean(e0**2))) * 1e9,
                        "rms_after_nm": float(np.sqrt(np.mean(e1**2))) * 1e9,
                        "max_after_nm": float(np.abs(e1).max()) * 1e9,
                        "max_bias_nm": float(np.abs(res.bias).max()) * 1e9,
                        "at_bound": int(
                            np.sum(
                                (res.bias <= np.array([f.lo for f in res.fragments]))
                                | (res.bias >= np.array([f.hi for f in res.fragments]))
                            )
                        ),
                        "violations": opc.rule_violations(res, rules),
                    }
                )
    df = pd.DataFrame(rows)
    df.to_csv(RES / "opc.csv", index=False)
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    for i, (name, h) in enumerate(hist.items()):
        ax.semilogy(
            range(len(h)),
            h,
            marker="o",
            ms=3,
            lw=1.8,
            color=P.SERIES[i % 7],
            ls="-" if name in TRAIN else "--",
            label=name + ("" if name in TRAIN else " (held-out)"),
        )
    ax.set_xlabel("iteration (last point: biases snapped to the grid)")
    ax.set_ylabel("rms edge-placement error [nm]")
    ax.set_title("OPC convergence", loc="left")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    P.save(fig, IMG / "opc_convergence.png")
    nom = df[df.condition == "nominal"]
    SUMMARY["opc"] = {
        "threshold": thr,
        "rms_before_snapping_nm": {k: float(v[-2]) for k, v in hist.items()},
        "rms_after_snapping_nm": {k: float(v[-1]) for k, v in hist.items()},
        "recipe": {"gain": float(best.gain), "fragment_nm": float(best.fragment_nm)},
        "nominal": {
            r.pattern: {
                "set": r.set,
                "before": r.rms_before_nm,
                "after": r.rms_after_nm,
                "fragments": r.fragments,
                "at_bound": r.at_bound,
            }
            for r in nom.itertuples()
        },
        "held_out_mean_before_nm": float(nom[nom.set == "held-out"].rms_before_nm.mean()),
        "held_out_mean_after_nm": float(nom[nom.set == "held-out"].rms_after_nm.mean()),
        "off_nominal_held_out": {
            c: {
                "before": float(
                    df[(df.set == "held-out") & (df.condition == c)].rms_before_nm.mean()
                ),
                "after": float(
                    df[(df.set == "held-out") & (df.condition == c)].rms_after_nm.mean()
                ),
            }
            for c in conditions
        },
        "violations": int(df.violations.sum()),
    }
    return rules, thr, rho


# -------------------------------------------------------------------------- ilt
def ilt_study():
    rho = thin_optics().relative_absorber
    thr = dense_threshold(rho, 20e-9, PROJ, ANNULAR)
    rules = opc.Rules()
    rows = []
    keep = {}
    for name, lay in {
        "elbow": TRAIN["elbow"],
        "line_end": HELD["line_end"],
        "tee": HELD["tee"],
    }.items():
        ims = {z: _imager(lay, defocus=z) for z in (0.0, 40e-9, -40e-9)}
        im = ims[0.0]
        target = rasterize(lay, *im.shape[::-1])
        frags = opc.fragments(lay, rules)
        masks = {"none": target}
        t = time.perf_counter()
        masks["opc"] = opc.correct(lay, im, rho, thr, rules).coverage
        times = {"none": 0.0, "opc": time.perf_counter() - t}
        t = time.perf_counter()
        r1 = ilt.optimize(target, [im], rho, thr)
        times["ilt"] = time.perf_counter() - t
        masks["ilt"] = r1.binary
        t = time.perf_counter()
        r3 = ilt.optimize(target, list(ims.values()), rho, thr, weights=[2, 1, 1])
        times["ilt, 3 focus planes"] = time.perf_counter() - t
        masks["ilt, 3 focus planes"] = r3.binary
        for mname, cov in masks.items():
            row = {
                "pattern": name,
                "mask": mname,
                "time_s": times[mname],
                "rectangles": len(coverage_to_rects(cov, im.dx, im.dy)),
            }
            for z, imz in ims.items():
                I = imz.image(1 + (rho - 1) * cov)
                e = opc.edge_errors(I, frags, thr, im.dx, im.dy, rules.search)
                tag = f"{z * 1e9:+.0f}"
                row[f"epe_rms_nm_{tag}"] = float(np.sqrt(np.mean(e**2))) * 1e9
                row[f"pattern_error_{tag}"] = opc.pattern_error(I, target, thr)
            rows.append(row)
        if name == "line_end":
            keep = {
                "target": target,
                "thr": thr,
                "stages": {
                    k: (masks[k], im.image(1 + (rho - 1) * masks[k]))
                    for k in ("none", "opc", "ilt")
                },
                "history": r1.history,
                "evals": r1.evaluations,
            }
    df = pd.DataFrame(rows)
    df.to_csv(RES / "ilt.csv", index=False)
    P.save(
        P.correction_plot(keep["target"], keep["stages"], keep["thr"], 256.0),
        IMG / "correction.png",
    )
    mean = df.groupby("mask").mean(numeric_only=True)
    SUMMARY["ilt"] = {
        "mean_over_patterns": {
            m: {k: float(mean.loc[m, k]) for k in mean.columns} for m in mean.index
        },
        "line_end_iterations": len(keep["history"]),
        "line_end_evaluations": keep["evals"],
    }


# ----------------------------------------------------------------------- raster
def raster():
    rng = np.random.default_rng(11)
    polys = []
    for _ in range(20):
        k = int(rng.integers(3, 8))
        ang = (np.arange(k) + rng.uniform(0.1, 0.9, k)) * 2 * np.pi / k
        rad = rng.uniform(12e-9, 40e-9, k)
        polys.append(
            Polygon(
                tuple(
                    (50e-9 + r * np.cos(a), 50e-9 + r * np.sin(a))
                    for r, a in zip(rad, ang, strict=True)
                )
            )
        )
    rows = []
    for px in (4, 2, 1):
        n = 100 // px
        for s in (1, 2, 4, 8, 16):
            e = [
                abs(
                    rasterize(Layout(100e-9, 100e-9, (p,)), n, n, s).sum()
                    * (px * 1e-9) ** 2
                    / p.area
                    - 1
                )
                for p in polys
            ]
            rows.append(
                {
                    "pixel_nm": px,
                    "supersample": s,
                    "max_error": max(e),
                    "rms_error": float(np.sqrt(np.mean(np.square(e)))),
                }
            )
    df = pd.DataFrame(rows)
    df.to_csv(RES / "raster.csv", index=False)
    o = thin_optics()
    frows = []
    L = line_space(128e-9, 48e-9)
    for nx in (16, 32, 64, 128, 256, 512):
        for dec in (True, False):
            p, _, c = diffraction(from_layout(L, o, nx, 4), deconvolve_pixel=dec)
            ref = line_space_orders(o, 48 / 128, p)
            sel = np.abs(p) <= 5
            frows.append(
                {
                    "nx": nx,
                    "pixel_correction": dec,
                    "error": float(np.abs(c[0][sel] - ref[sel]).max() / abs(ref[p == 0][0])),
                }
            )
    fdf = pd.DataFrame(frows)
    fdf.to_csv(RES / "fft_orders.csv", index=False)
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.6))
    for i, px in enumerate((4, 2, 1)):
        d = df[df.pixel_nm == px]
        a.loglog(
            d.supersample,
            d.max_error * 100,
            "o-",
            ms=4,
            lw=2,
            color=P.SERIES[i],
            label=f"{px} nm pixel",
        )
    a.axhline(1, color=P.TEXT2, ls=":", lw=1.2)
    a.text(1.05, 1.15, "1 % requirement", color=P.TEXT2, fontsize=8)
    a.set_xticks([1, 2, 4, 8, 16], labels=["1", "2", "4", "8", "16"])
    a.set_xlabel("sub-pixels per side")
    a.set_ylabel("worst area error of 20 polygons [%]")
    a.set_title("Rasterised area", loc="left")
    a.legend()
    for dec, col, lab in (
        (True, P.SERIES[0], "with pixel correction"),
        (False, P.SERIES[1], "raw FFT"),
    ):
        d = fdf[fdf.pixel_correction == dec]
        b.loglog(d.nx, d.error * 100, "o-", ms=4, lw=2, color=col, label=lab)
    b.axhline(2, color=P.TEXT2, ls=":", lw=1.2)
    b.text(17, 2.3, "2 % requirement", color=P.TEXT2, fontsize=8)
    pitch_axis(b, [16, 32, 64, 128, 256, 512])
    b.set_xlabel("pixels per period")
    b.set_ylabel("error of orders |p| ≤ 5 vs closed form [%]")
    b.set_title("FFT diffraction of a line/space mask", loc="left")
    b.legend()
    fig.tight_layout()
    P.save(fig, IMG / "raster.png")
    rnd = {"raw": [], "corrected": []}
    for _ in range(30):  # lines of random width and position: edges off the pixel grid
        w, c = rng.uniform(30e-9, 80e-9), rng.uniform(40e-9, 90e-9)
        mf = from_layout(
            Layout(128e-9, 128e-9, (Polygon.rect(c - w / 2, c + w / 2, 0, 128e-9),)), o, 64, 4
        )
        for key, dec in (("raw", False), ("corrected", True)):
            p, _, cc = diffraction(mf, deconvolve_pixel=dec)
            ref = line_space_orders(o, w / 128e-9, p, center=c / 128e-9)
            sel = np.abs(p) <= 5
            rnd[key].append(float(np.abs(cc[0][sel] - ref[sel]).max() / abs(ref[p == 0][0])))
    lay = tee(20e-9, 140e-9, 256e-9).scaled(4)
    path = RES / "example_tee_mask.gds"
    write_gds(lay, path)
    back = read_gds(path)
    g = lambda px, s: float(df[(df.pixel_nm == px) & (df.supersample == s)].max_error.iloc[0])  # noqa: E731
    f = lambda nx, dec: float(fdf[(fdf.nx == nx) & (fdf.pixel_correction == dec)].error.iloc[0])  # noqa: E731
    SUMMARY["raster"] = {
        "area_error_2nm_8x": g(2, 8),
        "area_error_2nm_1x": g(2, 1),
        "area_error_4nm_8x": g(4, 8),
        "fft_error_64": f(64, True),
        "fft_error_64_raw": f(64, False),
        "fft_error_256": f(256, True),
        "fft_random_lines_64": {
            k: {"mean": float(np.mean(v)), "max": float(np.max(v))} for k, v in rnd.items()
        },
        "gds_bytes": path.stat().st_size,
        "gds_vertex_error_m": float(
            max(np.abs(a.xy - b.xy).max() for a, b in zip(back.polygons, lay.polygons, strict=True))
        ),
    }


# ----------------------------------------------------------------------- fields
def fields():
    o = thin_optics()
    lay = elbow(20e-9, 140e-9, 256e-9)
    cov = rasterize(lay, 128, 128)
    mf = mask_field(cov, o, 8e-9, 8e-9, 4.0)
    P.save(P.field_plot(mf), IMG / "mask_field.png")
    P.save(P.diffraction_plot(*diffraction(mf)), IMG / "diffraction.png")
    SUMMARY["fields"] = {
        "r_clear": [o.r_clear.real, o.r_clear.imag],
        "r_abs": [o.r_abs.real, o.r_abs.imag],
        "relative_absorber_abs": abs(o.relative_absorber),
        "phase_deg": float(np.degrees(o.phase_shift)),
    }


def validation():
    rows = run_validation()
    pd.DataFrame(rows).to_csv(RES / "validation.csv", index=False)
    SUMMARY["validation"] = {"passed": sum(r["pass"] for r in rows), "total": len(rows)}


STUDIES = {
    "blank": blank,
    "absorber": absorber,
    "orders": orders,
    "convergence": convergence,
    "m3d": m3d,
    "defects": defects,
    "opc": opc_study,
    "ilt": ilt_study,
    "raster": raster,
    "fields": fields,
    "validation": validation,
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--only", nargs="*", choices=list(STUDIES))
    args = ap.parse_args()
    RES.mkdir(exist_ok=True)
    IMG.mkdir(parents=True, exist_ok=True)
    path = RES / "summary.json"
    if path.exists():
        SUMMARY.update(json.loads(path.read_text()))
    for name in args.only or STUDIES:
        t = time.perf_counter()
        STUDIES[name]()
        print(f"{name}: {time.perf_counter() - t:.1f} s")
    path.write_text(json.dumps(SUMMARY, indent=1, default=float))


if __name__ == "__main__":
    main()
