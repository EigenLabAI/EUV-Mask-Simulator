"""Physics and CLI tests."""

from __future__ import annotations

import json
import struct

import numpy as np
import pytest

from euv_mask import validation
from euv_mask.__main__ import main
from euv_mask.common.contracts import DiffractionOrders, MaskField
from euv_mask.common.provenance import load_h5
from euv_mask.imaging import (
    Projection,
    Source,
    focus_summary,
    image_1d,
    line_metrics,
    threshold_to_size,
)
from euv_mask.layout import (
    PATTERNS,
    Layout,
    Polygon,
    contact_array,
    elbow,
    line_space,
    rasterize,
    read_gds,
    write_gds,
)
from euv_mask.mask import MaskEngine
from euv_mask.materials import material
from euv_mask.multilayer import CRA, LAMBDA0, Absorber, MaskBlank, optimize_period, reflectance
from euv_mask.rcwa import GratingLayer, LineSpaceMask
from euv_mask.run import build, correction_study, make_layout, run
from euv_mask.thinmask import Defect, apply_defects, from_layout, thin_optics


@pytest.mark.parametrize("group", list(validation.GROUPS))
def test_validation_group(group):
    rows = validation.GROUPS[group]()
    assert rows
    bad = [r for r in rows if not r["pass"]]
    assert not bad, bad


# ------------------------------------------------------------------- multilayer
def test_blank_peak_and_period():
    blank = MaskBlank()
    period, R = optimize_period(blank)
    assert 6.85e-9 < period < 7.05e-9  # near lambda / (2 cos theta), pushed up by refraction
    assert R >= float(reflectance(blank.stack(), CRA, LAMBDA0, "avg"))
    assert 0.70 < R < 0.76


def test_more_bilayers_reflect_more_until_saturation():
    R = [float(reflectance(MaskBlank(bilayers=n).stack(), CRA)) for n in (10, 20, 40, 60)]
    assert R[0] < R[1] < R[2]
    assert abs(R[3] - R[2]) < 0.01


def test_absorber_darkens_and_te_tm_agree_at_normal_incidence():
    eng = MaskEngine()
    o = eng.optics()
    assert o.reflectance_abs < 0.03 < 0.7 < o.reflectance_clear
    st = MaskBlank().stack()
    assert float(reflectance(st, 0.0, pol="TE")) == pytest.approx(
        float(reflectance(st, 0.0, pol="TM")), rel=1e-12
    )


def test_materials():
    n = complex(material("TaN").index(LAMBDA0))
    assert 0.9 < n.real < 1.0 and 0.02 < n.imag < 0.05
    with pytest.raises(ValueError):
        material("Mo").index(1e-12)


# ------------------------------------------------------------------------- rcwa
def test_shadowing_breaks_order_symmetry_only_off_normal():
    mk = LineSpaceMask(128e-9, 64e-9)
    n = mk.rigorous(0.0, "TE")
    assert n.efficiency[n.m == 1][0] == pytest.approx(n.efficiency[n.m == -1][0], rel=1e-9)
    t = mk.rigorous(CRA, "TE")
    assert abs(t.efficiency[t.m == 1][0] - t.efficiency[t.m == -1][0]) > 0.01
    k = mk.kirchhoff(CRA, "TE")
    assert k.efficiency[k.m == 1][0] != pytest.approx(0.0)
    assert abs(k.order(1)) == pytest.approx(abs(k.order(-1)), rel=1e-12)


def test_sidewall_and_bad_inputs():
    a = LineSpaceMask(128e-9, 64e-9, sidewall_deg=80, slices=8)
    layers = a.grating_layers()
    assert len(layers) == 8 and layers[0].fill < layers[-1].fill  # wider at the bottom
    assert a.rigorous(CRA).total < 1
    with pytest.raises(ValueError):
        LineSpaceMask(100e-9, 100e-9)
    with pytest.raises(ValueError):
        GratingLayer(1e-9, 1.0, ((0.5, 0.2),))
    with pytest.raises(ValueError):
        a.rigorous(CRA, pol="X")


# ----------------------------------------------------------------------- layout
def test_patterns_and_scale():
    assert set(PATTERNS) == {
        "line_space",
        "isolated_line",
        "contact_array",
        "elbow",
        "line_end",
        "tee",
    }
    lay = elbow(20e-9, 140e-9, 256e-9)
    m = lay.scaled(4)
    assert m.scale == 4 and m.width == pytest.approx(4 * lay.width)
    assert m.absorber_area == pytest.approx(16 * lay.absorber_area)
    cov = rasterize(contact_array(64e-9, 26e-9), 32, 32)
    assert cov.min() == 0 and cov.max() == 1
    assert cov.mean() == pytest.approx((26 / 64) ** 2, rel=1e-12)


def test_raster_wraps_across_the_tile_edge():
    L = Layout(100e-9, 100e-9, (Polygon.rect(80e-9, 120e-9, 10e-9, 30e-9),))
    cov = rasterize(L, 50, 50)
    assert cov[:, :10].sum() > 0 and cov[:, 40:].sum() > 0
    assert cov.sum() * 4e-18 == pytest.approx(40e-9 * 20e-9, rel=1e-12)


def test_gds_layers_and_hierarchy(tmp_path):
    lay = line_space(44e-9, 22e-9, periods=3)
    p = tmp_path / "a.gds"
    assert write_gds(lay, p) == 3
    assert len(read_gds(p).polygons) == 3
    assert len(read_gds(p, layer=7).polygons) == 0
    raw = p.read_bytes()
    assert raw[2:4] == b"\x00\x02" and raw[-4:] == struct.pack(">HH", 4, 0x0400)
    bad = raw[:-4] + struct.pack(">HH", 4, 0x0A00) + raw[-4:]
    (tmp_path / "b.gds").write_bytes(bad)
    with pytest.raises(NotImplementedError):
        read_gds(tmp_path / "b.gds")


# --------------------------------------------------------------------- thinmask
def test_defect_prints_and_phase_defect_is_focus_asymmetric():
    from euv_mask.imaging import Abbe2D

    o = thin_optics()
    lay = line_space(44e-9, 22e-9, periods=4, height=176e-9)
    mf = from_layout(lay, o, 88, 88)
    d = Defect("phase", 88e-9, 88e-9, 20e-9, height=3e-9)  # in a space
    bad = apply_defects(mf, [d])
    cds = []
    for z in (-50e-9, 0.0, 50e-9):
        im = Abbe2D(88, 88, 2e-9, 2e-9, defocus=z)
        cds.append(
            float(np.abs(im.image(bad.field / o.r_clear) - im.image(mf.field / o.r_clear)).max())
        )
    assert min(cds) > 1e-3
    assert (
        abs(cds[0] - cds[2]) > 0.2 * cds[1]
    )  # a phase defect prints differently on either side of focus
    with pytest.raises(ValueError):
        apply_defects(mf, [Defect("dust", 0, 0, 1e-9)])


# ---------------------------------------------------------------------- imaging
def test_source_shapes_and_limits():
    for shape in ("point", "disc", "annular", "dipole_x", "dipole_y"):
        x, y, w = Source(shape, 0.7, 0.3, n=9).points()
        assert w.sum() == pytest.approx(1) and np.hypot(x, y).max() <= 1
    x, y, _ = Source("annular", 0.9, 0.5, n=11).points()
    assert np.hypot(x, y).min() >= 0.5 - 1e-9
    with pytest.raises(ValueError):
        Source("ring").points()
    with pytest.raises(ValueError):
        Source("dipole_x", 0.9, 0.3).points()
    assert Projection().rayleigh == pytest.approx(13.5e-9 / 0.33)


def test_mask_3d_effects_are_absent_in_the_thin_mask():
    mk = LineSpaceMask(176e-9, 88e-9)
    z = np.linspace(-60e-9, 60e-9, 9)
    s = {}
    for model in ("rigorous", "kirchhoff"):
        img = image_1d(mk, source=Source("disc", 0.5, n=7), focus=z, model=model)
        thr = threshold_to_size(img, 22e-9, 22e-9)
        s[model] = focus_summary(line_metrics(img, thr, 22e-9, 22e-9))
    assert abs(s["kirchhoff"]["shift_at_best_focus"]) < 1e-12
    assert abs(s["rigorous"]["shift_at_best_focus"]) > 0.5e-9
    assert abs(s["rigorous"]["best_focus"] - s["kirchhoff"]["best_focus"]) > 2e-9
    with pytest.raises(ValueError):
        image_1d(mk, model="magic")


# -------------------------------------------------------------------------- run
def test_contracts_and_engine():
    eng = MaskEngine()
    o = eng.solve()
    assert isinstance(o, DiffractionOrders) and o.meta.fidelity == "high"
    k = eng.solve({"model": "kirchhoff"})
    assert k.meta.flags == ["thin_mask"]
    with pytest.raises(ValueError):
        eng.solve({"model": "x"})
    mf = eng.field(elbow(20e-9, 140e-9, 256e-9), 32, 32)
    assert isinstance(mf, MaskField) and mf.shape == (32, 32)
    with pytest.raises(ValueError):
        MaskField(np.zeros((4, 4)), 1e-9, 1e-9).validate()


def test_config_units_and_layout_kinds():
    B = build({"pattern": {"pitch": "0.044 um", "cd": 22e-9}, "optics": {"cra": "0.1047 rad"}})
    assert B["pitch"] == pytest.approx(44e-9) and B["engine"].pitch == pytest.approx(176e-9)
    with pytest.raises(ValueError):
        build({"pattern": {"pitch": "44 J"}})
    for kind in PATTERNS:
        c = dict(build()["cfg"]["layout"], kind=kind)
        assert make_layout(c).polygons
    with pytest.raises(ValueError):
        make_layout(dict(build()["cfg"]["layout"], kind="spiral"))


def test_correction_study_opc_beats_none_and_ilt_runs():
    B = build(
        {
            "layout": {"kind": "line_end", "pixel": "4 nm"},
            "ilt": {"enabled": True, "iterations": 30},
            "source": {"shape": "annular", "sigma": 0.9, "sigma_in": 0.5},
        }
    )
    t = correction_study(B)["table"].set_index("mask")
    assert t.loc["opc", "epe_rms_nm"] < 0.3 * t.loc["none", "epe_rms_nm"]
    assert t.loc["ilt", "pattern_error"] < t.loc["none", "pattern_error"]


def test_run_writes_outputs(tmp_path):
    out = run(
        {"solver": {"focus_steps": 7, "nx": 128}, "layout": {"pixel": "4 nm"}}, tmp_path / "r"
    )
    files = {p.name for p in (tmp_path / "r").iterdir()}
    assert {
        "manifest.json",
        "orders.csv",
        "focus.csv",
        "summary.csv",
        "correction.csv",
        "mask_field.h5",
        "layout.gds",
        "layout_opc.gds",
        "focus.png",
        "correction.png",
        "cross_section.png",
    } <= files
    man = json.loads((tmp_path / "r" / "manifest.json").read_text())
    assert man["engine"] == "euv_mask" and man["metrics"]["blank_reflectance"] > 0.7
    h5 = load_h5(tmp_path / "r" / "mask_field.h5")
    assert h5["target_real"].shape == (64, 64) == h5["opc_imag"].shape
    g = read_gds(tmp_path / "r" / "layout.gds")
    assert max(p.bounds[1] for p in g.polygons) > 4 * 150e-9  # mask scale
    assert out["metrics"]["epe_rms_nm_opc"] < out["metrics"]["epe_rms_nm_none"]


def test_cli(tmp_path, capsys):
    assert main(["info"]) == 0
    assert "numpy" in capsys.readouterr().out
    assert main(["validate", "--group", "layout"]) == 0
    assert "checks passed" in capsys.readouterr().out
    cfg = tmp_path / "c.yaml"
    cfg.write_text(
        "solver: {focus_steps: 5, nx: 64}\nlayout: {pixel: 4 nm}\n"
        "absorber: {materials: [Ni], thicknesses: [32 nm]}\n"
    )
    assert main(["run", "--config", str(cfg), "--out", str(tmp_path / "o"), "--no-plots"]) == 0
    assert (tmp_path / "o" / "manifest.json").exists() and not (
        tmp_path / "o" / "focus.png"
    ).exists()


def test_absorber_thickness_changes_phase():
    a = thin_optics(absorber=Absorber(("TaN",), (40e-9,)))
    b = thin_optics(absorber=Absorber(("TaN",), (70e-9,)))
    assert a.reflectance_abs > b.reflectance_abs
    assert a.phase_shift != pytest.approx(b.phase_shift, abs=0.05)
