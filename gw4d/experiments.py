"""The experiments of the README (driven by scripts/run_all.py)."""
from __future__ import annotations

import numpy as np
import sympy as sp

from . import linearized as L
from . import schwarzschild as S
from . import waves as W

QNM_L2 = (0.37367, 0.08896)   # fundamental l = 2 quasinormal mode, M omega (Leaver 1985)


# ---------------------------------------------------------- Minkowski: Example 10.1
def exp_plane_checks():
    """Symbolic: Ric'(g)u, Bu and the tidal field for u = eps w(<x,k>)."""
    rows = []
    cases = [("+", L.polarization("+")), ("x", L.polarization("x")),
             ("gauge  k w + w k", L.polarization("gauge"))]
    eps_long = sp.zeros(4, 4)
    eps_long[3, 3] = 1
    cases.append(("longitudinal  e_z e_z", eps_long))
    wf = sp.Function("w")
    for name, eps in cases:
        u = eps * wf(-L.t + L.z)
        ric0 = sp.simplify(L.ric_lin(u)) == sp.zeros(4, 4)
        b0 = sp.simplify(L.bianchi(u)) == sp.zeros(4, 1)
        tid0 = sp.simplify(L.tidal_matrix(u)) == sp.zeros(3, 3)
        rows.append(dict(case=name, ric_zero=bool(ric0), bianchi_zero=bool(b0),
                         tidal_zero=bool(tid0)))
    return rows


def exp_plane_rings(amp=0.4, sigma=0.6, n_t=161):
    """Rings of test particles in the plane z = 0 hit by a pulse
    w(s) = amp exp(-s^2 / 2 sigma^2) travelling along z, for the +, x and
    gauge polarizations."""
    times = np.linspace(-3.0, 3.0, n_t)
    wfun = lambda s: amp * sp.exp(-s ** 2 / (2 * sigma ** 2))
    out = {"t": times, "profile": amp * np.exp(-times ** 2 / (2 * sigma ** 2))}
    for kind in ("+", "x", "gauge"):
        u = L.plane_wave(kind, w=wfun)
        out[kind] = W.ring_motion(u, times)
    return out


# ------------------------------------------------------- Minkowski: binary far field
def exp_binary(n_t=97, iotas=(0.0, np.pi / 3, np.pi / 2), amp=0.5):
    t = np.linspace(0, np.pi, n_t)        # one gravitational-wave period (omega = 1)
    rings = {}
    strains = {}
    for io in iotas:
        hp, hx = W.binary_strain(t, io, amp=amp)
        strains[io] = (hp, hx)
        rings[io] = np.array([W.ring_from_strain(a, b) for a, b in zip(hp, hx)])
    iota = np.linspace(0, np.pi, 181)
    Ap = amp * (1 + np.cos(iota) ** 2) / 2
    Ax = amp * np.abs(np.cos(iota))
    return dict(t=t, iotas=np.array(iotas), rings=rings, strains=strains,
                iota=iota, Ap=Ap, Ax=Ax)


# ---------------------------------------------------- Schwarzschild: Regge-Wheeler
def exp_ringdown(h=0.05, obs=60.0, T=250.0, r0=20.0, width=2.0):
    """Ingoing Gaussian pulse of the l = 2 axial master function; waveform at
    r_* = obs and fit of the fundamental quasinormal mode."""
    rs = np.arange(-300.0, 500.0, h)
    psi0 = np.exp(-(rs - r0) ** 2 / (2 * width ** 2))
    pi0 = np.gradient(psi0, rs)               # Psi(t + r_*): ingoing
    ts, ps, tob, sob = S.solve_rw(psi0, pi0, rs, T, observers=(obs,), n_store=500)
    s = sob[:, 0]
    # ringdown window: from 20 M after the peak of |Psi| at the observer, 70 M long
    t_peak = tob[np.argmax(np.abs(s))]
    t0, t1 = t_peak + 20.0, t_peak + 90.0
    wr, wi, _ = S.fit_qnm(tob, s, t0, t1)
    # sensitivity to the window
    spread = []
    for off, length in ((15, 60), (20, 50), (25, 50), (30, 50)):
        spread.append(S.fit_qnm(tob, s, t_peak + off, t_peak + off + length)[:2])
    spread = np.array(spread)
    keep = (rs > -80) & (rs < 160)
    return dict(t=ts, rs=rs[keep][::4], psi=ps[:, keep][:, ::4], t_obs=tob, s_obs=s,
                obs=obs, fit_window=np.array([t0, t1]), omega=np.array([wr, wi]),
                omega_spread=spread,
                V=S.rw_potential(rs[keep][::4]))


def exp_kinks(hs=(0.05, 0.025, 0.0125), r0=15.0, a=6.0, T=80.0):
    """Tent-shaped initial datum (kinks at r0 - a, r0, r0 + a), at rest. Each
    kink splits into an ingoing and an outgoing one, moving along r_* = c +- t;
    their strength (jump of d Psi/d r_*) must stay constant: half the initial
    one. Measured on three grids with the exact-characteristics scheme."""
    out = {"hs": np.array(hs), "r0": r0, "a": a}
    fronts = {"r0-a, in": (r0 - a, -1, 0.5 / a), "r0, in": (r0, -1, -1.0 / a),
              "r0, out": (r0, 1, -1.0 / a), "r0+a, out": (r0 + a, 1, 0.5 / a)}
    out["fronts"] = fronts
    for h in hs:
        rs = np.arange(-200.0, 200.0, h)
        p0 = np.maximum(0, 1 - np.abs(rs - r0) / a)
        ts, ps, _, _ = S.solve_rw_leapfrog(p0, np.zeros_like(rs), rs, T, n_store=160)
        jumps = {}
        for name, (c, sgn, _) in fronts.items():
            vals = []
            for k, tk in enumerate(ts):
                xk = c + sgn * tk
                j = int(round((xk - rs[0]) / h))
                vals.append((ps[k][j + 2] - ps[k][j + 1]) / h - (ps[k][j - 1] - ps[k][j - 2]) / h)
            jumps[name] = np.array(vals)
        out[h] = dict(t=ts, jumps=jumps)
        if h == hs[0]:
            keep = (rs > -60) & (rs < 90)
            out["picture"] = dict(t=ts, rs=rs[keep], psi=ps[:, keep],
                                  dpsi=np.gradient(ps[:, keep], h, axis=1))
    return out


# -------------------------------------------------- Schwarzschild: polarization transport
def exp_rays(bs=(2.0, 4.0, 5.0, 5.2, 5.3, 6.5, 9.0)):
    """Equatorial null geodesics with impact parameter b, and parallel
    transport of the screen basis (e_perp, e_par). The transported e_par is
    compared with the static observer's screen vector e_par^stat:
    e_par = alpha e_par^stat + beta k with alpha = +-1, so the transported
    polarization tensor differs from the observer's + tensor by an element of
    Im l(k): its class in Q = Ker b / Im l is unchanged."""
    rays = []
    for b in bs:
        x0, k0, ep, epar = S.equatorial_ray(b)
        lam, X, K, (EP, EPAR) = S.transport(x0, k0, [ep, epar], 600.0)
        alpha, beta, theta_dev = [], [], []
        for i in range(X.shape[1]):
            xi, ki = X[:, i], K[:, i]
            es = S.static_screen_vector(xi, ki)
            g = S.metric(xi)
            # solve EPAR = alpha es + beta k + c ep in the basis of k^perp
            A = np.stack([es, ki, EP[:, i]], 1)
            coef, *_ = np.linalg.lstsq(A, EPAR[:, i], rcond=None)
            alpha.append(coef[0])
            beta.append(coef[1])
            theta_dev.append(np.abs(EP[[0, 1, 3], i]).max())
        rays.append(dict(b=b, lam=lam, r=X[1], phi=X[3], alpha=np.array(alpha),
                         beta=np.array(beta), theta_dev=np.array(theta_dev)))
    return rays
