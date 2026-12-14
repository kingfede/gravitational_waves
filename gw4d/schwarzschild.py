"""Gravitational perturbations of the Schwarzschild metric (M = 1)

    g = -f dt^2 + f^{-1} dr^2 + r^2 (dtheta^2 + sin^2 theta dphi^2),  f = 1 - 2M/r.

1. Regge-Wheeler equation. Odd-parity (axial) metric perturbations with
   angular number l reduce, in the Regge-Wheeler gauge, to a scalar master
   function Psi(t, r_*) with

       d_t^2 Psi - d_{r*}^2 Psi + V_l(r) Psi = 0,
       V_l = f (l(l+1)/r^2 - 6M/r^3),   r_* = r + 2M log(r/2M - 1).

   Its characteristics are the radial null geodesics r_* = +-t + const, the
   outgoing and ingoing light cones of Section 12.3 of the paper; far away
   Psi(t - r_*) is the waveform of the outgoing wave (for l = 2, m = 0 an
   axial mode is pure x polarization).

2. Null geodesics and parallel transport of a polarization tensor on the
   screen (Remark 11.3(c) of the paper).
"""
from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares
from scipy.special import lambertw

M = 1.0


# -------------------------------------------------------- tortoise coordinate
def r_of_rstar(rs):
    """Invert r_* = r + 2M log(r/2M - 1) (Lambert W)."""
    return 2 * M * (1 + np.real(lambertw(np.exp(np.asarray(rs) / (2 * M) - 1))))


def rstar_of_r(r):
    return r + 2 * M * np.log(r / (2 * M) - 1)


def rw_potential(rs, l=2):
    r = r_of_rstar(rs)
    f = 1 - 2 * M / r
    return f * (l * (l + 1) / r ** 2 - 6 * M / r ** 3)


# --------------------------------------------------------- Regge-Wheeler solver
def d2_4(u, h):
    """4th-order second derivative, interior; 2nd order at the two edges."""
    out = np.empty_like(u)
    out[2:-2] = (-u[4:] + 16 * u[3:-1] - 30 * u[2:-2] + 16 * u[1:-3] - u[:-4]) / (12 * h * h)
    out[1] = (u[2] - 2 * u[1] + u[0]) / h ** 2
    out[-2] = (u[-1] - 2 * u[-2] + u[-3]) / h ** 2
    out[0] = out[-1] = 0.0
    return out


def solve_rw(psi0, pi0, rs, T, *, l=2, cfl=0.5, n_store=800, observers=()):
    """Psi_tt = Psi_r*r* - V Psi on the grid rs (uniform), RK4 in time.
    The domain is taken large enough that nothing reaches its edges.
    Returns stored times, Psi(t, r*) and the time series at the observers."""
    h = rs[1] - rs[0]
    V = rw_potential(rs, l)
    dt = cfl * h
    n = int(np.ceil(T / dt))
    dt = T / n
    obs_idx = [int(np.argmin(np.abs(rs - o))) for o in observers]

    def rhs(p, q):
        return q, d2_4(p, h) - V * p

    p, q = psi0.copy(), pi0.copy()
    every = max(1, n // n_store)
    ts, ps = [0.0], [p.copy()]
    tob, sob = [0.0], [[p[i] for i in obs_idx]]
    for k in range(1, n + 1):
        a1, b1 = rhs(p, q)
        a2, b2 = rhs(p + dt / 2 * a1, q + dt / 2 * b1)
        a3, b3 = rhs(p + dt / 2 * a2, q + dt / 2 * b2)
        a4, b4 = rhs(p + dt * a3, q + dt * b3)
        p = p + dt / 6 * (a1 + 2 * a2 + 2 * a3 + a4)
        q = q + dt / 6 * (b1 + 2 * b2 + 2 * b3 + b4)
        tob.append(k * dt)
        sob.append([p[i] for i in obs_idx])
        if k % every == 0:
            ts.append(k * dt)
            ps.append(p.copy())
    return np.array(ts), np.array(ps), np.array(tob), np.array(sob)


def solve_rw_leapfrog(psi0, pi0, rs, T, *, l=2, n_store=800, observers=()):
    """Same equation with the three-level scheme at dt = h:

        (1 + h^2 V_j / 2) (Psi^{n+1}_j + Psi^{n-1}_j) = Psi^n_{j+1} + Psi^n_{j-1}.

    For V = 0 this is d'Alembert's formula on the grid, exact: kinks and
    jumps travel along the grid diagonals r_* = const +- t without smearing,
    which makes the transport of singularities directly measurable. The
    potential is averaged over the levels n +- 1: the explicit choice
    (- h^2 V Psi^n) is unstable at dt = h (the grid-scale mode grows like
    exp(t sqrt V)), the averaged one keeps every mode on the unit circle."""
    h = rs[1] - rs[0]
    V = rw_potential(rs, l)
    n = int(round(T / h))
    obs_idx = [int(np.argmin(np.abs(rs - o))) for o in observers]
    p0 = psi0.copy()
    p1 = np.zeros_like(p0)
    # first step: d'Alembert with the initial velocity, plus the potential term
    p1[1:-1] = 0.5 * (p0[2:] + p0[:-2]) + 0.5 * h * (pi0[2:] + pi0[:-2]) \
        - 0.5 * h * h * V[1:-1] * p0[1:-1]
    every = max(1, n // n_store)
    ts, ps = [0.0], [p0.copy()]
    tob, sob = [0.0, h], [[p0[i] for i in obs_idx], [p1[i] for i in obs_idx]]
    c = 1 + 0.5 * h * h * V[1:-1]
    for k in range(2, n + 1):
        p2 = np.zeros_like(p1)
        p2[1:-1] = (p1[2:] + p1[:-2]) / c - p0[1:-1]
        p0, p1 = p1, p2
        tob.append(k * h)
        sob.append([p1[i] for i in obs_idx])
        if k % every == 0:
            ts.append(k * h)
            ps.append(p1.copy())
    return np.array(ts), np.array(ps), np.array(tob), np.array(sob)


def fit_qnm(t, s, t0, t1):
    """Fit s(t) = A exp(-w_I t) cos(w_R t + phi) on [t0, t1]; returns (w_R, w_I)."""
    sel = (t >= t0) & (t <= t1)
    tt, ss = t[sel] - t0, s[sel]

    def res(p):
        A, wr, wi, ph = p
        return A * np.exp(-wi * tt) * np.cos(wr * tt + ph) - ss
    best = None
    for ph in np.linspace(0, 2 * np.pi, 8, endpoint=False):
        r = least_squares(res, [np.abs(ss).max(), 0.37, 0.09, ph])
        if best is None or r.cost < best.cost:
            best = r
    return best.x[1], best.x[2], best


# ---------------------------------------------- geodesics and parallel transport
def christoffel(xv):
    """Nonzero Christoffel symbols Gamma^a_{bc} of Schwarzschild at x = (t, r, th, ph)."""
    _, r, th, _ = xv
    f = 1 - 2 * M / r
    G = np.zeros((4, 4, 4))
    G[0, 0, 1] = G[0, 1, 0] = M / (r * r * f)
    G[1, 0, 0] = M * f / r ** 2
    G[1, 1, 1] = -M / (r * r * f)
    G[1, 2, 2] = -r * f
    G[1, 3, 3] = -r * f * np.sin(th) ** 2
    G[2, 1, 2] = G[2, 2, 1] = 1 / r
    G[2, 3, 3] = -np.sin(th) * np.cos(th)
    G[3, 1, 3] = G[3, 3, 1] = 1 / r
    G[3, 2, 3] = G[3, 3, 2] = np.cos(th) / np.sin(th)
    return G


def metric(xv):
    _, r, th, _ = xv
    f = 1 - 2 * M / r
    return np.diag([-f, 1 / f, r * r, (r * np.sin(th)) ** 2])


def transport(x0, k0, vecs0, lam_max, stop_r=(2.05, 60.0), n=2000):
    """Integrate the null geodesic x(lam), k = dx/dlam, and parallel-transport
    the vectors vecs0 (e.g. a screen basis) along it:
        dk/dlam = -Gamma(k, k),   dv/dlam = -Gamma(k, v)."""
    nv = len(vecs0)

    def rhs(lam, Y):
        xv, k = Y[:4], Y[4:8]
        G = christoffel(xv)
        out = [k, -np.einsum("abc,b,c->a", G, k, k)]
        for i in range(nv):
            v = Y[8 + 4 * i: 12 + 4 * i]
            out.append(-np.einsum("abc,b,c->a", G, k, v))
        return np.concatenate(out)

    def horizon(lam, Y):
        return Y[1] - stop_r[0]
    horizon.terminal = True

    def far(lam, Y):
        return Y[1] - stop_r[1]
    far.terminal = True
    Y0 = np.concatenate([x0, k0, *vecs0])
    sol = solve_ivp(rhs, (0, lam_max), Y0, events=[horizon, far], rtol=1e-10, atol=1e-12,
                    dense_output=True, max_step=0.5)
    lam = np.linspace(0, sol.t[-1], n)
    Y = sol.sol(lam)
    return lam, Y[:4], Y[4:8], [Y[8 + 4 * i: 12 + 4 * i] for i in range(nv)]


def static_screen_vector(xv, k):
    """Screen vector of the static observer at x for an equatorial ray: unit,
    spatial, orthogonal to the spatial part of k and lying in the plane."""
    g = metric(xv)
    a = np.array([0.0, -k[3] * g[3, 3], 0.0, k[1] * g[1, 1]])
    return a / np.sqrt(a @ g @ a)


def equatorial_ray(b, r0=50.0, phi0=0.0):
    """Ingoing equatorial null geodesic with impact parameter b, starting at r0:
    returns x0, k0 (with E = 1, L = b) and a screen basis (e_perp, e_par),
    e_perp = d_theta / r orthogonal to the orbital plane, e_par in the plane."""
    th = np.pi / 2
    f = 1 - 2 * M / r0
    E, Lz = 1.0, b
    kt = E / f
    kph = Lz / r0 ** 2
    kr = -np.sqrt(max(E ** 2 - f * Lz ** 2 / r0 ** 2, 0.0))
    x0 = np.array([0.0, r0, th, phi0])
    k0 = np.array([kt, kr, 0.0, kph])
    e_perp = np.array([0.0, 0.0, 1 / r0, 0.0])
    # in-plane screen vector: orthogonal to k and to the static observer's time
    # direction, i.e. purely spatial and orthogonal to the spatial part of k
    g = metric(x0)
    sp_k = np.array([0.0, kr, 0.0, kph])
    a = np.array([0.0, -kph * g[3, 3], 0.0, kr * g[1, 1]])   # g-orthogonal to sp_k
    e_par = a / np.sqrt(a @ g @ a)
    return x0, k0, e_perp, e_par
