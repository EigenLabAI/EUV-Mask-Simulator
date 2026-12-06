# Contributing

Thanks for your interest. Bug reports, physics corrections, better optical
constants (with sources), conical-incidence and two-dimensional rigorous solvers,
benchmarks against published mask simulations or measurements, new validation cases
and documentation fixes are all welcome.

## Development setup

You need Python ≥ 3.11. Everything is pure Python (NumPy, SciPy, h5py, Pint,
pandas, matplotlib, periodictable).

```bash
git clone https://github.com/CommonCapital/EUV-Mask-Simulator.git
cd EUV-Mask-Simulator
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

## Before you open a pull request

```bash
ruff check . && ruff format --check .        # lint and formatting
pytest                                        # physics, CLI, AppTest
euv-mask validate                           # closed-form, independent-method and conservation checks
playwright install chromium && pytest -m e2e  # browser end-to-end tests
```

## Ground rules

- **Units.** Everything inside the package is SI (metres, seconds, joules, kelvin).
  Unit strings such as `"13.5 um"` or `"50 kHz"` are accepted only at the
  configuration boundary.
- **Validate new physics.** A new model needs a test against a closed form, an
  independent method or a conservation law, and ideally a new entry in
  `validation.py`.
- **State the regime of validity.** The rigorous solver handles line/space masks in
  the classical mount only and OPC/ILT use the thin-mask model; a new solver or
  material needs sourced data, and the README must say what it does and does not
  capture.
- **Report numbers honestly.** If a change moves a README number, regenerate it with
  `make studies` and say so in the pull request, including when it gets worse.
- **Self-contained.** The project must keep working on its own; do not add a
  dependency on another simulator package.
- Update `CHANGELOG.md` under *Unreleased*.

By contributing you agree that your work is released under the MIT licence and that
you follow the [Code of Conduct](CODE_OF_CONDUCT.md).
