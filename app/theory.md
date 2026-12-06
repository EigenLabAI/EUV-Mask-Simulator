## Theory in brief

**Conventions.** Time dependence $e^{-i\omega t}$, fields $\propto e^{i(k_x x + k_z z)}$ with $z$
pointing into the mask, complex index $n + i\kappa$ ($\kappa > 0$ absorbs). Optical constants
come from the Henke tables. The chief ray arrives at $\theta_c = 6°$ in the $x$–$z$ plane.

### 1. Multilayer blank

In layer $j$, $k_{z,j} = \sqrt{n_j^2 k_0^2 - k_x^2}$ (decaying branch). With the admittance
$Y = k_z$ (TE) or $Y = k_z / n^2$ (TM), the interface coefficient is
$F_j = (Y_j - Y_{j+1}) / (Y_j + Y_{j+1})$ and the reflection amplitude is built from the substrate up:

$$r_j = \frac{F_j + r_{j+1}\,e^{2 i k_{z,j+1} d_{j+1}}}{1 + F_j\, r_{j+1}\,e^{2 i k_{z,j+1} d_{j+1}}}$$

Only decaying exponentials appear, so the recursion is stable for evanescent orders. A Mo/Si
stack reflects when the bilayer period is close to $\lambda / (2\cos\theta)$; the reflected
wave seems to come from a plane a depth $d_\mathrm{eff} = -\tfrac{1}{2\tan\theta}\,\partial\varphi/\partial k_x$
below the surface.

### 2. Thin mask (Kirchhoff)

$$m(x, y) = r_\mathrm{clear} + (r_\mathrm{abs} - r_\mathrm{clear})\,c(x, y)$$

with $c \in [0, 1]$ the absorber coverage of a pixel. The diffraction orders of a periodic
tile are its Fourier coefficients (an FFT). For lines of width $w$ on pitch $p$, $f = w / p$:

$$c_m = r_\mathrm{clear}\,\delta_{m0} + (r_\mathrm{abs} - r_\mathrm{clear})\, f\,\mathrm{sinc}(m f)$$

Orders $+m$ and $-m$ are equal in magnitude: the thin mask has no shadowing.

### 3. Rigorous coupled-wave analysis

Inside the absorber layer the field is a sum of orders $k_{x,m} = k_0\sin\theta + 2\pi m / p$.
With $K = \mathrm{diag}(k_{x,m}/k_0)$ and the Toeplitz matrices $E = [[\varepsilon]]$,
$E_\mathrm{inv} = [[1/\varepsilon]]$ of the permittivity's Fourier coefficients:

$$\frac{d^2 S}{dz'^2} = (K^2 - E)\,S \quad\text{(TE)}, \qquad
\frac{d^2 U}{dz'^2} = E_\mathrm{inv}^{-1}\,(K E^{-1} K - 1)\,U \quad\text{(TM)}$$

($z' = k_0 z$; the TM form uses Li's factorisation rules). Each layer is solved by an
eigen-decomposition and the layers are joined by a recursion that carries only decaying
exponentials. The multilayer under the grating is uniform in $x$, so each order reflects
from it with the planar $r(k_{x,m})$ of section 1. Because the mirror's reflection depends on
angle and the absorber is tall, orders $+m$ and $-m$ differ: this is the mask-3D effect.

### 4. Imaging

A source point $(s_x, s_y)$ arrives at $\sin\theta = \sin\theta_c + s_x\,\mathrm{NA}/M$. Order $m$
crosses the pupil at $u_m = s_x + m\lambda/(p\,\mathrm{NA})$ and is collected when
$u_m^2 + s_y^2 \le 1$. At wafer defocus $z$,

$$I(x; z) = \sum_s w_s \left| \sum_m A_m(s)\, e^{2\pi i m x / p}\, e^{i k z \gamma_m} \right|^2,
\qquad \gamma_m = \sqrt{1 - \mathrm{NA}^2 (u_m^2 + s_y^2)}$$

From the image: the printed width at a threshold (CD), the shift of the line centre, its
slope with focus (telecentricity error) and the normalised image log-slope
$\mathrm{NILS} = w\,|\partial_x \ln I|$ at the edge.

### 5. Defects

A multilayer bump of height $h(x, y)$ multiplies the reflection by $e^{-2 i k \cos\theta\, h}$ (a
phase defect); an absorbing particle multiplies it by $1 - a\,g(x, y)$ (an amplitude defect).

### 6. OPC and ILT

Edge OPC cuts every edge into fragments, measures the edge-placement error (EPE) of the printed
contour at each fragment and moves the fragment against it, $b \leftarrow \mathrm{clip}(b - g\,\mathrm{EPE})$,
with the clip enforcing the largest bias, the smallest width and the smallest space.

Pixel ILT optimises every pixel, $c = \sigma(\vartheta)$, against

$$L = \sum_k w_k \left\langle (Z_k - Z^\ast)^2 \right\rangle + \mu_\mathrm{tv}\left\langle \sqrt{|\nabla c|^2 + \epsilon^2} \right\rangle
+ \mu_\mathrm{bin} \left\langle 4 c (1 - c) \right\rangle, \qquad Z = \sigma\big(a (I - t)\big)$$

with the gradient from the adjoint of the imaging operator,
$\partial L / \partial c = 2\,\mathrm{Re}\big[\overline{(\rho - 1)} \sum_s w_s\, \mathcal{F}^{-1}\{\overline{H_s}\,\mathcal{F}[g\,E_s]\}\big]$,
$g = \partial L/\partial I$.

### What this model is not

- **Not validated against measured masks.** Every number is checked against closed forms,
  independent methods and conservation laws; none is compared with a real mask.
- **Rigorous only for lines.** RCWA here handles line/space patterns with the chief ray tilted
  across the lines. Lines along the tilt (conical incidence) and two-dimensional topography are
  not modelled, so there is no horizontal–vertical bias.
- **OPC and ILT use the thin mask.** Corrections ignore shadowing; a production flow would
  correct against a mask-3D model.
- **An ideal projector.** No aberrations, flare, central obscuration, resist chemistry or
  stochastics; the print model is a threshold on the aerial image.
- **Illustrative materials.** Bulk densities, sharp interfaces, no interdiffusion or roughness;
  the real blank reflects a few percent less.
