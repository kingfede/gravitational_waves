"""Consistency tests: run with `pytest -q` from the repository root."""
import os
import sys

import numpy as np
import pytest
import sympy as sp

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from gw4d import linearized as L  # noqa: E402
from gw4d import schwarzschild as S  # noqa: E402
from gw4d import waves as W  # noqa: E402

Z4 = sp.zeros(4, 4)


@pytest.mark.parametrize("kind", ["+", "x", "gauge"])
@pytest.mark.parametrize("direction", [(0, 0, 1), (1, 2, 2)])
def test_example_10_1(kind, direction):
    """u = eps w(<x, k>) with eps in Ker b (TT on the screen) or in Im l solves
    Ric'(g) u = 0 and B u = 0 (Example 10.1 of the paper)."""
    u = L.plane_wave(kind, direction=direction)
    assert sp.simplify(L.ric_lin(u)) == Z4
    assert sp.simplify(L.bianchi(u)) == sp.zeros(4, 1)


def test_tidal_field_of_plus_wave():
    u = L.plane_wave("+")
    E = L.tidal_matrix(u)
    w2 = sp.Subs(sp.Derivative(sp.Function("w")(sp.Symbol("s")), (sp.Symbol("s"), 2)),
                 sp.Symbol("s"), -L.t + L.z)
    expect = sp.diag(-w2 / 2, w2 / 2, 0)
    assert sp.simplify((E - expect).doit()) == sp.zeros(3, 3)


def test_gauge_is_invisible_to_curvature():
    """R'(alpha_g w) = 0 for an arbitrary 1-form w: pure gauge has no tidal field
    (this is why only the class in Q = Ker b / Im l is physical)."""
    w = [sp.Function(f"w{i}")(*L.X) for i in range(4)]
    u = L.gauge(w)
    assert sp.simplify(L.ric_lin(u)) == Z4
    assert sp.simplify(L.tidal_matrix(u)) == sp.zeros(3, 3)


def test_longitudinal_polarization_is_not_a_solution():
    eps = sp.zeros(4, 4)
    eps[3, 3] = 1
    u = eps * sp.Function("w")(-L.t + L.z)
    assert sp.simplify(L.ric_lin(u)) != Z4


def test_ring_plus_wave_matches_formula():
    """For a + pulse the ring obeys xi = xi0 + h xi0 / 2 up to O(h^2) (the
    linearized theory is first order in h)."""
    amp, sig = 0.3, 0.7
    u = L.plane_wave("+", w=lambda s: amp * sp.exp(-s ** 2 / (2 * sig ** 2)))
    times = np.linspace(-4, 0, 81)
    P = W.ring_motion(u, times, n_part=8)
    h = amp * np.exp(-times ** 2 / (2 * sig ** 2))
    xi0 = P[0]
    pred_x = xi0[:, 0][None, :] * (1 + h[:, None] / 2)
    assert np.abs(P[:, :, 0] - pred_x).max() < amp ** 2 / 4


def test_tortoise_inverse():
    r = np.array([2.1, 3.0, 10.0, 100.0])
    assert np.allclose(S.r_of_rstar(S.rstar_of_r(r)), r)


def test_kink_strength_constant_without_potential():
    """For V = 0 the dt = h scheme is exact: the kink strength is preserved
    to round-off."""
    h = 0.05
    rs = np.arange(-50, 50, h)
    p0 = np.maximum(0, 1 - np.abs(rs - 5) / 3)
    orig = S.rw_potential
    S.rw_potential = lambda r, l=2: 0 * r
    try:
        ts, ps, _, _ = S.solve_rw_leapfrog(p0, np.zeros_like(rs), rs, 20, n_store=20)
    finally:
        S.rw_potential = orig
    j = int(round((5 + ts[-1] - rs[0]) / h))
    jump = (ps[-1][j + 2] - ps[-1][j + 1]) / h - (ps[-1][j - 1] - ps[-1][j - 2]) / h
    assert abs(jump - (-1 / 3)) < 1e-9


def test_ringdown_frequency():
    rs = np.arange(-300.0, 500.0, 0.05)
    psi0 = np.exp(-(rs - 20) ** 2 / 8)
    _, _, t, s = S.solve_rw(psi0, np.gradient(psi0, rs), rs, 200, observers=(60.0,), n_store=10)
    tp = t[np.argmax(np.abs(s[:, 0]))]
    wr, wi, _ = S.fit_qnm(t, s[:, 0], tp + 20, tp + 90)
    assert abs(wr - 0.37367) < 0.005 and abs(wi - 0.08896) < 0.002


def test_parallel_transport_preserves_screen():
    x0, k0, ep, epar = S.equatorial_ray(6.0)
    lam, X, K, (EP, EPAR) = S.transport(x0, k0, [ep, epar], 300.0)
    for i in range(0, X.shape[1], 50):
        g = S.metric(X[:, i])
        assert abs(K[:, i] @ g @ K[:, i]) < 1e-7
        assert abs(K[:, i] @ g @ EP[:, i]) < 1e-9
        assert abs(K[:, i] @ g @ EPAR[:, i]) < 1e-9
        assert abs(EP[:, i] @ g @ EP[:, i] - 1) < 1e-8
