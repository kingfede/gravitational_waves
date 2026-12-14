# Gravitational waves as polarized singularities — numerical experiments in dimension four

Simulations illustrating the Lorentzian, four-dimensional part of

> F. Ferri, *Geometric radiation: polarization of singularities for the linearized Ricci and scalar curvature equations* (preprint)

namely Example 10.1, Theorem C and Section 12 (the Schwarzschild metric). Companion of the two-dimensional repository `geometric-radiation-2d`, where no gravitational waves exist.

![rings](figures/binary_rings.gif)

*Rings of free test particles hit by the gravitational wave of a circular binary, seen along three directions.*

## The setting

For a Ricci-flat Lorentzian metric $g$ in dimension $n\ge3$, solutions of $\mathrm{Ric}'(g)u = f$ can be singular on the light cone $\Sigma = \{|\xi|_g^2 = 0\}$, and there the meaningful part of their polarization lives in

$$
Q(\rho) = \operatorname{Ker} b(\rho)/\operatorname{Im} l(\rho), \qquad \dim Q(\rho) = \frac{n(n-3)}{2},
$$

with $l(\rho)\omega = \xi\otimes\omega + \omega\otimes\xi$ (the gauge directions) and $b(\rho)h = hg^{-1}\xi - \frac12\mathrm{Tr}_g(h)\,\xi$ (the Bianchi constraint). For $n = 4$, $Q$ is two-dimensional: the trace-free symmetric tensors on the screen $\xi^\perp/\mathbb R\xi$, i.e. the $+$ and $\times$ polarizations. Theorem C says that this class is transported along the null bicharacteristics.

The experiments make each of these objects visible.

## What the experiments show

### Example 10.1: plane waves, and why only $Q$ is physical

For $u = \varepsilon\, w(\langle x,k\rangle)$ on Minkowski space, with $k$ null, the linearized Ricci tensor (3.1), the Bianchi operator and the linearized Riemann tensor were computed symbolically with `sympy`, for an arbitrary function $w$:

| polarization $\varepsilon$ | $\mathrm{Ric}'(g)u = 0$ | $Bu = 0$ | tidal field $R'_{i0j0}$ |
|---|---|---|---|
| $+$ (in $\operatorname{Ker}b$) | yes | yes | $-\frac12 w''\,\varepsilon_{ij}$ |
| $\times$ (in $\operatorname{Ker}b$) | yes | yes | $-\frac12 w''\,\varepsilon_{ij}$ |
| $k\otimes\omega + \omega\otimes k$ (in $\operatorname{Im}l$) | yes | yes | **0** |
| longitudinal $e_z\otimes e_z$ | no | no | — |

The same holds for oblique $k$ and, for the gauge row, for $u = \alpha_g\omega$ with $\omega$ completely arbitrary. Both the physical and the gauge polarizations solve the equation, but only the first produce curvature:

![plane rings](figures/plane_rings.png)

*Free particles on a circle in the plane $z = 0$, hit by a Gaussian pulse travelling along $z$ (geodesic deviation $\ddot\xi^i = -R'_{i0j0}\xi^j$, integrated numerically). (a) $+$: stretched along $x$, squeezed along $y$. (b) $\times$: the same rotated by $45°$. (c) Pure gauge: the components of $u$ are just as large, but the ring does not move. This is the quotient by $\operatorname{Im}l$ in $Q = \operatorname{Ker}b/\operatorname{Im}l$.*

### The two polarizations of a real source

![binary](figures/binary.png)

*Far field of a circular binary (leading-order quadrupole formula: $h_+ \propto (1+\cos^2\iota)/2$, $h_\times\propto\cos\iota$). (a) Polarization content against the inclination $\iota$ of the line of sight. (b–d) Rings over half a wave period: along the orbital axis the polarization is circular (the deformation rotates), at $60°$ elliptical, in the orbital plane purely $+$. The pair $(h_+, h_\times)$ is a point of $Q(\rho)$ for the outgoing null direction.*

### Schwarzschild: singularities on the light cone, and the ringdown

Axial gravitational perturbations of the Schwarzschild metric with angular number $l$ reduce to the Regge–Wheeler equation $\partial_t^2\Psi - \partial_{r_*}^2\Psi + V_l(r)\Psi = 0$, $V_l = (1-2M/r)\big(l(l+1)/r^2 - 6M/r^3\big)$, whose characteristics are the radial null geodesics $r_* = \pm t + c$: the outgoing and ingoing light cones of Section 12.3. Far away $\Psi(t - r_*)$ is the waveform (for $l = 2$, $m = 0$ an axial mode is pure $\times$ polarization).

![ringdown](figures/ringdown.png)

*(a) An ingoing Gaussian pulse of the $l = 2$ master function: part of it crosses the potential barrier and falls into the black hole, part is reflected outward. (b) At the observer, the reflected signal rings down as a damped sinusoid. Fitting it gives $M\omega = 0.3720 - 0.0889\,i$, against Leaver's value $0.37367 - 0.08896\,i$ for the fundamental $l = 2$ quasinormal mode (0.4 % and 0.1 %; moving the fit window gives $0.371$–$0.374$ and $0.0887$–$0.0900$). After $t \approx 200M$ the late-time tail takes over.*

![ringdown animation](figures/ringdown.gif)

![kinks](figures/kinks.png)

*Theorem C in this reduced setting. A tent-shaped datum has kinks at three points. (a) $\partial\Psi/\partial r_*$: each kink splits into an ingoing and an outgoing one, which travel exactly along the radial null lines, through the potential, without spreading. (b) Their strength (the jump of $\partial\Psi/\partial r_*$) stays at its initial value: the potential, a lower-order term, does not change it. The deviations are numerical, $O(h)$: at $h = 0.0125M$ they are at most $1.3\%$ for the ingoing fronts, which cross the potential, and $0.2\%$ for the outgoing ones. This is computed with a scheme whose characteristics are exact (time step equal to the mesh size), so that a kink stays a kink.*

### Schwarzschild: transport of the polarization along null geodesics

![rays](figures/rays.png)

*(a) Equatorial null geodesics from a source at $r = 50M$, for several impact parameters: capture ($b < 3\sqrt3\,M$), winding near the photon sphere $r = 3M$ ($b = 5.2M$), deflection. (b) Along each ray the screen basis $(e_\perp, e_\parallel)$ is parallel transported (Remark 11.3(c) conjectures that the Dencker transport of Theorem C is Levi-Civita parallel transport). The transported $e_\parallel$ is compared with the screen vector $e_\parallel^{\rm stat}$ of the static observer at the same point: $e_\parallel = \alpha\, e_\parallel^{\rm stat} + \beta\, k$, with $|\alpha - 1| < 10^{-8}$ on every ray, while $\beta$ grows to $2.5$ for the winding ray. So the transported polarization tensor $e_\parallel\otimes e_\parallel - e_\perp\otimes e_\perp$ differs from the observer's $+$ tensor by $k\otimes\omega + \omega\otimes k$, an element of $\operatorname{Im}l(k)$: its class in $Q$ does not change. A wave polarized $+$ stays $+$, also on rays that wind around the black hole. This extends to non-radial rays the observation of Section 12.3 for radial ones.*

## Numerical method

* **Linearized operators:** `sympy`, exactly as written in the paper ((3.1), the Bianchi operator $B = \operatorname{div} - \frac12 d\,\mathrm{Tr}_g$, gauge $\alpha_g\omega = \mathcal L_{\omega^\sharp}g$), plus the linearized Riemann tensor.
* **Rings:** geodesic deviation with the tidal field evaluated from the symbolic Riemann tensor (`scipy` `solve_ivp`); binary rings from $\xi = \xi_0 + \frac12 h\xi_0$.
* **Regge–Wheeler:** tortoise coordinate inverted with the Lambert $W$ function. Ringdown: fourth-order finite differences and RK4, $h = 0.05M$, domain $r_*\in[-300M, 500M]$ so that nothing reaches the boundary. Kinks: the three-level scheme at $\Delta t = h$ with the potential averaged over the levels $n\pm1$, which is exact for $V = 0$ and stable for $V\ge 0$ (the explicit version is unstable at $\Delta t = h$).
* **Geodesics and transport:** Schwarzschild Christoffel symbols in closed form; geodesic and parallel-transport equations integrated together (`solve_ivp`, tolerance $10^{-10}$); $g(k,k)$, $g(k,e)$, $g(e,e)$ are conserved to $10^{-8}$ or better.

The tests (`pytest -q`) cover Example 10.1 for $+$, $\times$ and gauge polarizations along two directions, the gauge invariance of the curvature for an arbitrary $\omega$, the ring formula, exact kink transport for $V = 0$, the quasinormal frequency, and the conservation laws of parallel transport.

## Reproduce

```bash
pip install -r requirements.txt
pytest -q                          # ~15 s
python scripts/run_all.py          # ~10 s, results in data/
python scripts/make_figures.py     # figures/ from data/ (~30 s)
```

## Layout

```
gw4d/
  linearized.py     Ric'(g), B, alpha_g, linearized Riemann on Minkowski (sympy); plane waves
  waves.py          test-particle rings, binary far field
  schwarzschild.py  Regge-Wheeler solvers, quasinormal-mode fit, geodesics and parallel transport
  experiments.py    the experiments
  plotting.py       figures and animations
scripts/            run_all.py, make_figures.py
tests/              symbolic identities, exact solutions, conservation laws
figures/            the figures shown here
```

## Limitations

* The perturbations on Schwarzschild are reduced to one $(l, m)$ mode of the Regge–Wheeler equation (axial, $l = 2$); the full linearized Einstein system in $3+1$ dimensions is not solved.
* The binary far field is the leading term of the quadrupole formula, not an exact solution of $\mathrm{Ric}'(g)u = 0$.
* Polarization transport is computed with Levi-Civita parallel transport: this illustrates Remark 11.3(c), it does not prove it.

## License

MIT (code). The paper is the author's.
