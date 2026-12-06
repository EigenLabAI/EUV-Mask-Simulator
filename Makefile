PY ?= python

.PHONY: install build test e2e lint format validate demo app studies

install:      ## editable install with dev tools (pytest, ruff, streamlit, playwright)
	$(PY) -m pip install -e ".[dev]"

build:        ## wheel + sdist into dist/
	$(PY) -m pip wheel --no-deps -w dist .

lint:         ## ruff lint + format check
	ruff check . && ruff format --check .

format:
	ruff format . && ruff check . --fix

test:         ## physics, CLI and Streamlit (AppTest) tests
	$(PY) -m pytest -q

e2e:          ## browser end-to-end tests (needs: playwright install chromium)
	$(PY) -m pytest -m e2e -q

validate:     ## validation suite
	$(PY) -m euv_mask validate

demo:         ## default mask and a thin nickel absorber -> runs/
	$(PY) -m euv_mask run --config configs/default.yaml --out runs/default --ilt
	$(PY) -m euv_mask run --config configs/thin_absorber.yaml --out runs/thin_absorber

app:          ## interactive front end
	streamlit run app/streamlit_app.py

studies:      ## every README table and figure
	$(PY) experiments/mask_studies.py
