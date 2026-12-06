"""EUV Mask Simulator: interactive front end.

Run with ``streamlit run app/streamlit_app.py``.
"""

from __future__ import annotations

import io
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from euv_mask import ilt as ilt_mod
from euv_mask import opc as opc_mod
from euv_mask import plotting as pl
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
    contact_array,
    coverage_to_rects,
    elbow,
    isolated_line,
    line_end,
    line_space,
    rasterize,
    tee,
    write_gds,
)
from euv_mask.multilayer import LAMBDA0, Absorber, MaskBlank, reflectance, reflection
from euv_mask.rcwa import LineSpaceMask
from euv_mask.run import dense_threshold
from euv_mask.thinmask import Defect, apply_defects, mask_field, thin_optics

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
IMAGES = ROOT / "docs" / "images"
MODELS = ("rigorous", "hopkins", "kirchhoff")

st.set_page_config(page_title="EUV Mask Simulator", page_icon="🔲", layout="wide")


@st.cache_data(show_spinner=False)
def summary() -> dict:
    p = RESULTS / "summary.json"
    return json.loads(p.read_text()) if p.exists() else {}


def fig_show(fig) -> None:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight")
    pl.plt.close(fig)
    st.image(buf.getvalue())


# ---------------------------------------------------------------- model inputs
def sidebar() -> dict:
    sb = st.sidebar
    sb.header("Mask model")
    sb.caption("Illustrative inputs, not a product recipe. Pattern sizes are wafer-scale.")
    sb.subheader("Absorber and blank")
    p = {
        "material": sb.selectbox("Absorber material", ["TaN", "Ta", "Ni", "Cr"], key="material"),
        "thickness": sb.slider("Absorber thickness [nm]", 10, 90, 60, 1, key="thickness"),
        "sidewall": sb.slider("Sidewall angle [deg]", 70, 90, 90, 1, key="sidewall"),
        "bilayers": sb.slider("Mo/Si bilayers", 10, 60, 40, 1, key="bilayers"),
        "period": sb.slider("Bilayer period [nm]", 6.80, 7.10, 6.96, 0.01, key="period"),
    }
    sb.subheader("Line/space pattern")
    p |= {
        "pitch": sb.slider("Wafer pitch [nm]", 28, 160, 44, 2, key="pitch"),
        "duty": sb.slider("Line width / pitch", 0.30, 0.70, 0.50, 0.01, key="duty"),
    }
    sb.subheader("Illumination and projection")
    p |= {
        "na": sb.select_slider("Numerical aperture", [0.25, 0.33], 0.33, key="na"),
        "cra": sb.slider("Chief-ray angle at the mask [deg]", 0.0, 8.0, 6.0, 0.5, key="cra"),
        "shape": sb.selectbox(
            "Source shape", ["disc", "annular", "dipole_x", "point"], key="shape"
        ),
        "sigma": sb.slider("σ (outer, or pole centre)", 0.1, 0.9, 0.5, 0.05, key="sigma"),
        "sigma_in": sb.slider(
            "σ inner (annular) / pole radius", 0.0, 0.8, 0.2, 0.05, key="sigma_in"
        ),
        "harmonics": sb.slider("RCWA harmonics N", 8, 40, 20, 1, key="harmonics"),
    }
    return p


def objects(p: dict):
    blank = MaskBlank(period=p["period"] * 1e-9, bilayers=p["bilayers"])
    absorber = Absorber((p["material"],), (p["thickness"] * 1e-9,))
    proj = Projection(na=p["na"], cra=np.radians(p["cra"]))
    sig_in = p["sigma_in"]
    if p["shape"] == "annular":
        sig_in = min(sig_in, p["sigma"] - 0.05)
    if p["shape"] == "dipole_x":
        sig_in = float(np.clip(sig_in, 0.05, 1 - p["sigma"]))
    source = Source(p["shape"], p["sigma"], sig_in, n=9)
    pitch = p["pitch"] * 1e-9
    cd = round(p["duty"] * p["pitch"], 2) * 1e-9
    mask = LineSpaceMask(pitch * proj.demag, cd * proj.demag, blank, absorber, float(p["sidewall"]))
    return blank, absorber, proj, source, mask, pitch, cd


@st.cache_data(show_spinner="Solving the grating…", max_entries=32)
def orders_live(key: str, _mask, cra: float, n: int):
    rig = {pol: _mask.rigorous(cra, pol, n) for pol in ("TE", "TM")}
    return rig, _mask.kirchhoff(cra, "TE", n)


@st.cache_data(show_spinner="Imaging through focus…", max_entries=32)
def focus_live(key: str, _mask, _proj, _source, pitch: float, cd: float, n: int):
    z = np.linspace(-60e-9, 60e-9, 13)
    images, metrics, summ = {}, {}, {}
    for model in MODELS:
        img = image_1d(_mask, _proj, _source, z, model, harmonics=n)
        thr = threshold_to_size(img, cd, pitch / 2)
        mt = line_metrics(img, thr, pitch / 2, cd)
        images[model], metrics[model], summ[model] = img, mt, focus_summary(mt)
    return images, metrics, summ


def make_layout(kind: str, cd: float) -> Layout:
    if kind == "elbow":
        return elbow(cd, 140e-9, 256e-9)
    if kind == "line_end":
        return line_end(cd, 30e-9, 256e-9)
    if kind == "tee":
        return tee(cd, 140e-9, 256e-9)
    if kind == "isolated_line":
        return isolated_line(cd, 256e-9)
    if kind == "contact_array":
        return contact_array(64e-9, max(cd, 24e-9))
    return line_space(48e-9, cd, periods=4, height=192e-9)


def gds_bytes(layout: Layout) -> bytes:
    with tempfile.TemporaryDirectory() as d:
        write_gds(layout, Path(d) / "m.gds")
        return (Path(d) / "m.gds").read_bytes()


p = sidebar()
blank, absorber, proj, source, mask, pitch, cd = objects(p)
key = json.dumps(p, sort_keys=True)
optics = thin_optics(blank, absorber, proj.cra)
rho = optics.relative_absorber

st.title("EUV Mask Simulator")
st.caption(
    "A reflective EUV photomask: Mo/Si multilayer blank, absorber stack, rigorous "
    "coupled-wave analysis of line/space topography against the thin-mask model, "
    "defects, through-focus imaging, edge OPC and pixel ILT. Verified against closed "
    "forms and independent methods; not validated against measured masks."
)
tabs = st.tabs(
    [
        "Overview",
        "Blank & absorber",
        "Diffraction",
        "Through focus",
        "3-D view",
        "Defects",
        "OPC & ILT",
        "Validation",
        "Studies",
        "Theory",
    ]
)

with tabs[0]:
    s = summary()
    st.subheader("Default illustrative mask (from the committed studies)")
    if s:
        c = st.columns(4)
        c[0].metric("Blank reflectance at 6°", f"{s['blank']['R_at_cra']:.1%}")
        c[1].metric(
            "Best-focus range through pitch",
            f"{s['m3d']['through_pitch']['rigorous']['best_focus_range_nm']:.1f} nm",
        )
        c[2].metric("Held-out OPC error (rms)", f"{s['opc']['held_out_mean_after_nm']:.2f} nm")
        v = s.get("validation", {})
        c[3].metric("Validation checks", f"{v.get('passed', '–')}/{v.get('total', '–')}")
    else:
        st.info("Run `make studies` to produce the committed results.")
    if (IMAGES / "m3d_pitch.png").exists():
        st.image(
            str(IMAGES / "m3d_pitch.png"),
            caption="Mask-3D effects through pitch: rigorous solver against the thin mask",
        )
    st.markdown(
        """
**Pipeline.** Layout (rectangles, GDSII) → supersampled coverage → multilayer and
absorber reflection `r(k_x)` (Parratt recursion) → mask diffraction: thin mask
`m = r_clear + (r_abs − r_clear) c` by FFT, or RCWA for line/space topography at the
oblique chief ray → orders through an ideal pupil → aerial image through focus →
CD, pattern shift, telecentricity, best focus → edge OPC and pixel ILT on the
thin-mask model → `MaskField`, `DiffractionOrders`, GDSII for the next engine.
"""
    )

with tabs[1]:
    st.subheader("Multilayer blank and absorber, solved live")
    st_blank = blank.stack()
    k0 = 2 * np.pi / LAMBDA0
    kx, dk = k0 * np.sin(proj.cra), k0 * 1e-4
    ph = [np.angle(complex(reflection(st_blank, kx + q * dk))) for q in (-1, 1)]
    lateral = -(ph[1] - ph[0]) / (2 * dk)
    c = st.columns(4)
    c[0].metric(
        "Blank reflectance", f"{float(reflectance(st_blank, proj.cra, LAMBDA0, 'avg')):.1%}"
    )
    c[1].metric(
        "Absorber reflectance (of the blank)",
        f"{optics.reflectance_abs / optics.reflectance_clear:.2%}",
    )
    c[2].metric("Absorber phase", f"{np.degrees(optics.phase_shift):.0f}°")
    c[3].metric(
        "Mirror depth",
        f"{lateral / (2 * np.tan(proj.cra)) * 1e9:.0f} nm" if proj.cra > 0 else "n/a",
        help="Effective reflection plane below the multilayer top, from −dφ/dk_x.",
    )
    th = np.linspace(0, 25, 126)
    R = {pol: reflectance(st_blank, np.radians(th), LAMBDA0, pol) for pol in ("TE", "TM")}
    wl = np.linspace(12.8e-9, 14.2e-9, 141)
    Rw = np.array([float(reflectance(st_blank, proj.cra, w, "avg")) for w in wl])
    fig_show(pl.blank_plot(th, R, wl * 1e9, Rw, p["cra"]))
    fig_show(pl.cross_section(mask))

with tabs[2]:
    st.subheader("Reflected diffraction orders at the chief-ray angle")
    rig, kir = orders_live(key, mask, proj.cra, p["harmonics"])
    e = lambda o, m: float(o.efficiency[o.m == m][0])  # noqa: E731
    c = st.columns(4)
    c[0].metric("Zero order, rigorous TE", f"{e(rig['TE'], 0):.2%}")
    c[1].metric("Zero order, thin mask", f"{e(kir, 0):.2%}")
    den = e(rig["TE"], -1) + e(rig["TE"], 1)
    c[2].metric(
        "Order imbalance (TE)",
        f"{(e(rig['TE'], -1) - e(rig['TE'], 1)) / den:+.1%}" if den > 0 else "n/a",
        help="(η₋₁ − η₊₁) / (η₋₁ + η₊₁); exactly 0 for the thin mask.",
    )
    c[3].metric("Total reflected (TE)", f"{rig['TE'].total:.1%}")
    fig_show(pl.orders_plot(rig, kir))
    ms = np.arange(-3, 4)
    tbl = pd.DataFrame(
        {
            "order": ms,
            "rigorous TE": [e(rig["TE"], m) for m in ms],
            "rigorous TM": [e(rig["TM"], m) for m in ms],
            "thin mask": [e(kir, m) for m in ms],
            "phase TE [deg]": [np.degrees(np.angle(rig["TE"].order(m))) for m in ms],
        }
    )
    st.dataframe(tbl, hide_index=True, key="orders_table")
    st.download_button(
        "Download orders (CSV)", tbl.to_csv(index=False), "orders.csv", key="dl_orders"
    )

with tabs[3]:
    st.subheader("Aerial image of the line/space pattern through focus")
    st.caption(
        "Three mask models: RCWA at every source point's own angle, RCWA at the chief ray "
        "reused for all source points, and the thin mask. The threshold of each model is "
        "set so that the line prints at its target width in focus."
    )
    images, metrics, summ = focus_live(key, mask, proj, source, pitch, cd, p["harmonics"])
    r = summ["rigorous"]
    c = st.columns(4)
    c[0].metric("Best focus (rigorous)", f"{r['best_focus'] * 1e9:+.1f} nm")
    c[1].metric("Pattern shift (rigorous)", f"{r['shift_at_best_focus'] * 1e9:+.2f} nm")
    c[2].metric("Telecentricity (rigorous)", f"{r['telecentricity'] * 1e3:+.1f} mrad")
    c[3].metric("NILS (rigorous)", f"{r['nils_max']:.2f}")
    if not np.isfinite(r["nils_max"]):
        st.warning("The line does not print at this pitch and illumination.")
    fig_show(pl.focus_plot(images, metrics, summ, cd))
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "model": pl.MODEL_LABEL[m],
                    "best focus [nm]": v["best_focus"] * 1e9,
                    "pattern shift [nm]": v["shift_at_best_focus"] * 1e9,
                    "telecentricity [mrad]": v["telecentricity"] * 1e3,
                    "NILS": v["nils_max"],
                }
                for m, v in summ.items()
            ]
        ),
        hide_index=True,
        key="focus_table",
    )

with tabs[4]:
    st.subheader("3-D view of the mask topography")
    st.caption(
        "Absorber blocks of the chosen layout (mask scale, four times the wafer pattern) on "
        "the capped multilayer; heights and widths share one scale. The orange line is the "
        "chief ray, tilted in the x-z plane, which is why edges across x cast a shadow."
    )
    c1, c2 = st.columns([3, 2])
    with c2:
        kind3 = st.selectbox(
            "Pattern",
            ["elbow", "line_end", "tee", "isolated_line", "contact_array", "line_space"],
            key="pattern3d",
        )
        lay3 = make_layout(kind3, 20e-9).scaled(proj.demag)
        st.metric("Absorber height", f"{p['thickness']} nm")
        st.metric("Tile size (mask)", f"{lay3.width * 1e9:.0f} nm")
        st.metric("Absorber coverage", f"{lay3.absorber_area / (lay3.width * lay3.height):.1%}")
        st.metric(
            "Shadow length",
            f"{p['thickness'] * np.tan(proj.cra):.1f} nm",
            help="Absorber height × tan(chief-ray angle), at mask scale.",
        )
    with c1:
        rects = [tuple(v * 1e9 for v in poly.bounds) for poly in lay3.polygons]
        fig_show(
            pl.scene3d(
                rects, (lay3.width * 1e9, lay3.height * 1e9), float(p["thickness"]), p["cra"]
            )
        )

with tabs[5]:
    st.subheader("A defect on the thin mask")
    c = st.columns(4)
    dkind = c[0].selectbox("Defect", ["phase", "amplitude"], key="dkind")
    dheight = c[1].slider("Bump height [nm] (negative: pit)", -3.0, 3.0, 1.0, 0.25, key="dheight")
    dloss = c[2].slider("Amplitude removed [%]", 0, 100, 30, 5, key="dloss")
    dfocus = c[3].slider("Wafer defocus [nm]", -80, 80, 0, 10, key="dfocus")
    n = 88
    tile = 4 * pitch
    lay_d = line_space(pitch, cd, periods=4, height=tile)
    cov = rasterize(lay_d, n, n)
    mf = mask_field(cov, optics, tile / n, tile / n)
    d = Defect(
        dkind,
        2 * pitch,
        tile / 2,
        20e-9,
        height=dheight * 1e-9 if dkind == "phase" else 0.0,
        loss=dloss / 100 if dkind == "amplitude" else 0.0,
    )
    bad = apply_defects(mf, [d])
    im = Abbe2D(n, n, tile / n, tile / n, proj, source, defocus=dfocus * 1e-9)
    thr_d = dense_threshold(rho, cd, proj, source) if abs(p["duty"] - 0.5) < 1e-9 else 0.3
    I0, I1 = im.image(mf.field / optics.r_clear), im.image(bad.field / optics.r_clear)
    c = st.columns(3)
    c[0].metric("Largest intensity change", f"{np.abs(I1 - I0).max():.3f}")
    c[1].metric(
        "Defect phase",
        f"{np.degrees(-2 * 2 * np.pi / LAMBDA0 * np.cos(proj.cra) * d.height):.0f}°",
    )
    c[2].metric("Print threshold", f"{thr_d:.3f}")
    c1, c2 = st.columns(2)
    with c1:
        fig_show(pl.defect_plot(I1, thr_d, (tile * 1e9, tile * 1e9)))
    with c2:
        fig_show(pl.field_plot(bad))
    st.caption(
        "A 20 nm (wafer-scale) Gaussian defect in a space between lines. A phase defect "
        "prints differently on the two sides of focus; an amplitude defect does not."
    )

with tabs[6]:
    st.subheader("Mask correction on the thin-mask model")
    c = st.columns(4)
    kind = c[0].selectbox(
        "Pattern", ["line_end", "elbow", "tee", "isolated_line", "contact_array"], key="pattern"
    )
    cd2 = c[1].slider("Feature width [nm]", 16, 30, 20, 1, key="cd2") * 1e-9
    max_bias = c[2].slider("Largest edge bias [nm]", 1.0, 8.0, 6.0, 0.5, key="max_bias") * 1e-9
    do_ilt = c[3].checkbox("Also run pixel ILT (a few seconds)", False, key="do_ilt")
    if st.button("Correct the mask", key="run_opc", type="primary"):
        lay = make_layout(kind, cd2)
        px = 2e-9
        nx, ny = int(round(lay.width / px)), int(round(lay.height / px))
        imc = Abbe2D(nx, ny, lay.width / nx, lay.height / ny, proj, source)
        thr = dense_threshold(rho, cd2, proj, source)
        target = rasterize(lay, nx, ny)
        rules = opc_mod.Rules(max_bias=max_bias)
        res = opc_mod.correct(lay, imc, rho, thr, rules)
        stages = {
            "none": (target, imc.image(1 + (rho - 1) * target)),
            "opc": (res.coverage, res.image),
        }
        if do_ilt:
            with st.spinner("Optimising pixels…"):
                r_ilt = ilt_mod.optimize(target, [imc], rho, thr)
            stages["ilt"] = (r_ilt.binary, r_ilt.image)
        rows = []
        for name, (_cov, img) in stages.items():
            err = opc_mod.edge_errors(img, res.fragments, thr, imc.dx, imc.dy, rules.search)
            rows.append(
                {
                    "mask": name,
                    "rms EPE [nm]": float(np.sqrt(np.mean(err**2))) * 1e9,
                    "max EPE [nm]": float(np.abs(err).max()) * 1e9,
                    "pattern error": opc_mod.pattern_error(img, target, thr),
                }
            )
        grid = rules.grid
        gx, gy = int(round(lay.width / grid)), int(round(lay.height / grid))
        fine = opc_mod.coverage(lay, res.fragments, res.bias, gx, gy)
        out = Layout(
            lay.width,
            lay.height,
            tuple(coverage_to_rects(fine, grid, grid)),
            name=lay.name + "_opc",
        ).scaled(proj.demag)
        st.session_state["opc"] = {
            "stages": stages,
            "target": target,
            "thr": thr,
            "size": lay.width * 1e9,
            "table": pd.DataFrame(rows),
            "violations": opc_mod.rule_violations(res, rules),
            "fragments": len(res.fragments),
            "at_bound": int(np.sum(np.abs(np.abs(res.bias) - max_bias) < 1e-13)),
            "gds": gds_bytes(out),
            "name": out.name,
        }
    r = st.session_state.get("opc")
    if r:
        t = r["table"].set_index("mask")
        c = st.columns(4)
        c[0].metric("EPE before (rms)", f"{t.loc['none', 'rms EPE [nm]']:.2f} nm")
        c[1].metric("EPE after OPC (rms)", f"{t.loc['opc', 'rms EPE [nm]']:.2f} nm")
        c[2].metric("Rule violations", f"{r['violations']}")
        c[3].metric("Fragments at the bias limit", f"{r['at_bound']} of {r['fragments']}")
        fig_show(pl.correction_plot(r["target"], r["stages"], r["thr"], r["size"]))
        st.dataframe(r["table"], hide_index=True, key="opc_table")
        st.download_button(
            "Download corrected mask (GDSII, mask scale)",
            r["gds"],
            f"{r['name']}.gds",
            key="dl_gds",
        )
    else:
        st.info("Choose a pattern and press the button.")

with tabs[7]:
    st.subheader("Validation suite")
    p_val = RESULTS / "validation.csv"
    if st.button("Re-run the validation suite (about 5 s)", key="run_validation"):
        from euv_mask.validation import run as run_validation

        st.session_state["validation"] = pd.DataFrame(run_validation())
    df = st.session_state.get("validation")
    if df is None and p_val.exists():
        df = pd.read_csv(p_val)
    if df is not None:
        n_ok = int(df["pass"].sum())
        st.metric("Checks passed", f"{n_ok}/{len(df)}")
        st.dataframe(
            df[["group", "check", "value", "kind", "limit", "pass"]],
            hide_index=True,
            key="val_table",
        )

with tabs[8]:
    st.subheader("Studies (from `make studies`)")
    figs = [
        (
            "orders_pitch.png",
            "First diffraction orders against pitch: shadowing breaks the symmetry",
        ),
        ("m3d_pitch.png", "Best focus, pattern shift and telecentricity through pitch"),
        ("absorber.png", "Absorber reflectance and phase against thickness"),
        ("defects.png", "Printing of phase and amplitude defects through focus"),
        ("opc_convergence.png", "OPC convergence on training and held-out patterns"),
        ("correction.png", "Uncorrected mask, edge OPC and pixel ILT"),
        ("convergence.png", "Convergence of the rigorous solver"),
        ("raster.png", "Rasterisation and FFT diffraction accuracy"),
    ]
    for f, cap in figs:
        if (IMAGES / f).exists():
            st.image(str(IMAGES / f), caption=cap)
    csvs = sorted(RESULTS.glob("*.csv"))
    if csvs:
        pick = st.selectbox("Result table", [c.name for c in csvs], key="csv_pick")
        tbl = pd.read_csv(RESULTS / pick)
        st.dataframe(tbl, hide_index=True, key="csv_table")
        st.download_button(f"Download {pick}", tbl.to_csv(index=False), pick, key="dl_csv")

with tabs[9]:
    st.markdown((ROOT / "app" / "theory.md").read_text())
