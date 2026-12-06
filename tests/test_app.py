"""Front-end tests with Streamlit's AppTest (runs the script headlessly)."""

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")


@pytest.fixture
def at():
    a = AppTest.from_file(APP, default_timeout=300)
    a.run()
    assert not a.exception, a.exception
    return a


def _metric(at, label):
    for m in at.metric:
        if m.label == label:
            return m.value
    raise AssertionError(f"metric {label!r} not found; have {[m.label for m in at.metric]}")


def _num(s):
    return float(
        str(s).replace(",", "").replace("%", "").replace("°", "").replace("+", "").split()[0]
    )


def test_default_page(at):
    assert not at.error
    assert [t.label for t in at.tabs][:4] == [
        "Overview",
        "Blank & absorber",
        "Diffraction",
        "Through focus",
    ]
    assert len(at.tabs) == 10
    assert 60 < _num(_metric(at, "Blank reflectance")) < 76
    assert any("Pipeline." in m.value for m in at.markdown)


def test_thicker_absorber_is_darker(at):
    r0 = _num(_metric(at, "Absorber reflectance (of the blank)"))
    at.slider(key="thickness").set_value(80).run()
    assert not at.exception, at.exception
    assert _num(_metric(at, "Absorber reflectance (of the blank)")) < r0


def test_fewer_bilayers_reflect_less(at):
    r0 = _num(_metric(at, "Blank reflectance"))
    at.slider(key="bilayers").set_value(15).run()
    assert not at.exception, at.exception
    assert _num(_metric(at, "Blank reflectance")) < r0 - 10


def test_normal_incidence_removes_the_imbalance(at):
    assert abs(_num(_metric(at, "Order imbalance (TE)"))) > 1
    at.slider(key="cra").set_value(0.0).run()
    assert not at.exception, at.exception
    assert abs(_num(_metric(at, "Order imbalance (TE)"))) < 0.05
    assert abs(_num(_metric(at, "Pattern shift (rigorous)"))) < 0.01


def test_through_focus_models_and_other_inputs(at):
    assert _num(_metric(at, "NILS (rigorous)")) > 2
    at.selectbox(key="material").set_value("Ni")
    at.slider(key="thickness").set_value(32)
    at.slider(key="sidewall").set_value(82)
    at.selectbox(key="shape").set_value("annular")
    at.slider(key="pitch").set_value(64).run()
    assert not at.exception, at.exception
    t = next(d.value for d in at.dataframe if "NILS" in d.value.columns)
    assert len(t) == 3 and abs(t["pattern shift [nm]"].iloc[2]) < 1e-6  # thin mask: no shift
    at.selectbox(key="shape").set_value("dipole_x")
    at.slider(key="sigma").set_value(0.7).run()
    assert not at.exception, at.exception


def test_3d_view(at):
    at.selectbox(key="pattern3d").set_value("contact_array").run()
    assert not at.exception, at.exception
    assert _num(_metric(at, "Tile size (mask)")) == 256
    assert _num(_metric(at, "Shadow length")) == pytest.approx(6.3, abs=0.05)  # 60 nm x tan 6°


def test_defect_controls(at):
    d0 = _num(_metric(at, "Largest intensity change"))
    assert d0 > 0.01
    assert _num(_metric(at, "Defect phase")) == pytest.approx(-53, abs=1)  # 1 nm bump
    at.slider(key="dheight").set_value(0.0).run()
    assert _num(_metric(at, "Largest intensity change")) == 0
    at.selectbox(key="dkind").set_value("amplitude").run()
    assert not at.exception, at.exception
    assert _num(_metric(at, "Largest intensity change")) > 0.01


def test_opc_and_ilt(at):
    at.checkbox(key="do_ilt").set_value(True)
    at.button(key="run_opc").click().run()
    assert not at.exception, at.exception
    assert _num(_metric(at, "EPE after OPC (rms)")) < 0.3 * _num(_metric(at, "EPE before (rms)"))
    assert _num(_metric(at, "Rule violations")) == 0
    t = next(d.value for d in at.dataframe if "pattern error" in d.value.columns)
    assert list(t["mask"]) == ["none", "opc", "ilt"]
    assert t["pattern error"].iloc[2] < t["pattern error"].iloc[0]
    assert str(_metric(at, "Fragments at the bias limit")).startswith("0 of")  # 6 nm is not reached
    labels = {b.label for b in at.get("download_button")}
    assert "Download corrected mask (GDSII, mask scale)" in labels
    assert "Download orders (CSV)" in labels


def test_bias_limit_is_reported(at):
    at.slider(key="max_bias").set_value(1.0)
    at.button(key="run_opc").click().run()
    assert not at.exception, at.exception
    assert _num(_metric(at, "Rule violations")) == 0
    assert _num(_metric(at, "Fragments at the bias limit")) > 0


def test_validation_tab_runs_suite(at):
    at.button(key="run_validation").click().run()
    assert not at.exception, at.exception
    passed, total = (int(x) for x in str(_metric(at, "Checks passed")).split("/"))
    assert passed == total >= 40


def test_theory(at):
    assert any("What this model is not" in m.value for m in at.markdown)
