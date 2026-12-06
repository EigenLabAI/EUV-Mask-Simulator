# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [0.1.0] - 2026-12-07

### Added
- Optical constants from the Henke tables and planar thin-film reflection by Parratt's
  recursion at any in-plane wavenumber, including evanescent ones; Mo/Si blank with a
  capping layer, absorber stacks, period optimisation.
- Rigorous coupled-wave analysis of line/space absorber gratings on the multilayer
  (TE and TM with Li's factorisation rules, enhanced transmittance-matrix recursion,
  sliced sidewalls), in the classical mount at the oblique chief ray.
- Layouts: polygons on a periodic tile, six test patterns, exact rectangle
  rasterisation and supersampled polygons, a minimal GDSII reader and writer.
- Thin-mask (Kirchhoff) complex reflection maps, FFT diffraction with a pixel
  correction, phase and amplitude defects.
- Abbe imaging through an ideal pupil: an order-sum model for line/space masks with
  three mask models (RCWA per source point, RCWA at the chief ray, thin mask) and an
  FFT model for two-dimensional thin masks; CD, pattern shift, telecentricity, best
  focus and NILS.
- Edge-fragment OPC with bias, width, space and grid rules; pixel ILT with an adjoint
  gradient, total-variation and binarisation terms and multiple focus planes.
- `MaskEngine` behind the common `solve` contract, with `MaskField` and
  `DiffractionOrders` payloads; HDF5, CSV and GDSII exports with provenance.
- Validation suite (`euv-mask validate`, 45 checks) and CLI (`euv-mask run`).
- Studies in `experiments/`: blank, absorber, orders through pitch, solver
  convergence, mask-3D effects through pitch and absorber, defects, OPC on held-out
  patterns, OPC against ILT, rasterisation and FFT accuracy.
- Streamlit app with overview, blank and absorber, diffraction, through focus, 3-D
  view, defects, OPC and ILT, validation, studies and theory tabs.
- Tests (pytest, Streamlit AppTest, Playwright end-to-end) and CI on Ubuntu and macOS
  with Python 3.11 and 3.12.
