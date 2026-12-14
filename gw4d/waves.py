"""Test-particle rings and the far field of a quadrupole source (Minkowski).

A ring of free particles at rest, initially on a circle of radius rho in the
screen plane of a wave, moves according to the geodesic deviation equation

    d^2 xi^i/dt^2 = -E_ij(t) xi^j,   E_ij = R'_{i0j0}                     (*)

(E from linearized.tidal_matrix). For a transverse-traceless wave
h_ij(t - n.x), E = -h''/2 and (*) integrates to xi = xi_0 + h xi_0 / 2 + O(h^2): the
ring is stretched along e1 and squeezed along e2 (+), or the same rotated by
45 degrees (x). A pure-gauge perturbation has E = 0: the ring does not move,
whatever the coordinate components of u do.
"""
from __future__ import annotations

import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp

from . import linearized as L


def ring_motion(u: sp.Matrix, times, rho=1.0, n_part=24, centre=(0.0, 0.0, 0.0),
                plane=((1, 0, 0), (0, 1, 0))):
    """Integrate (*) for particles on a circle in the given plane, starting at
    rest at t = times[0]. Returns positions (len(times), n_part, 3)."""
    E = L.tidal_matrix(u)
    Ef = sp.lambdify((L.t, L.x, L.y, L.z), E, "numpy")
    e1, e2 = (np.asarray(v, float) for v in plane)
    ang = np.linspace(0, 2 * np.pi, n_part, endpoint=False)
    xi0 = rho * (np.outer(np.cos(ang), e1) + np.outer(np.sin(ang), e2))
    c = np.asarray(centre, float)

    def rhs(tt, Y):
        xi = Y[:3 * n_part].reshape(n_part, 3)
        v = Y[3 * n_part:].reshape(n_part, 3)
        Em = np.array(Ef(tt, *c), float)          # tidal field at the centre
        return np.concatenate([v.ravel(), (-xi @ Em.T).ravel()])

    Y0 = np.concatenate([xi0.ravel(), np.zeros(3 * n_part)])
    sol = solve_ivp(rhs, (times[0], times[-1]), Y0, t_eval=times, rtol=1e-10, atol=1e-12,
                    max_step=(times[1] - times[0]))
    return sol.y[:3 * n_part].T.reshape(len(times), n_part, 3)


# ------------------------------------------------------------- binary far field
def binary_strain(t_ret, iota, phi=0.0, omega=1.0, amp=1.0):
    """Leading-order (quadrupole formula) strain of a circular binary with
    orbital frequency omega, seen along a direction with inclination iota
    and azimuth phi, at retarded time t_ret (the 1/r factor is in amp):

        h_+ = amp (1 + cos^2 iota)/2 cos(2 omega t_ret + 2 phi),
        h_x = amp cos(iota) sin(2 omega t_ret + 2 phi).

    The pair (h_+, h_x) is an element of Q(rho), the two-dimensional space of
    trace-free tensors on the screen orthogonal to the direction of propagation."""
    ph = 2 * omega * t_ret + 2 * phi
    return amp * (1 + np.cos(iota) ** 2) / 2 * np.cos(ph), amp * np.cos(iota) * np.sin(ph)


def ring_from_strain(hp, hx, rho=1.0, n_part=48):
    """Ring on the screen plane for a TT strain (h_+, h_x): xi = xi0 + h xi0/2."""
    ang = np.linspace(0, 2 * np.pi, n_part, endpoint=False)
    X0, Y0 = rho * np.cos(ang), rho * np.sin(ang)
    return X0 + 0.5 * (hp * X0 + hx * Y0), Y0 + 0.5 * (hx * X0 - hp * Y0)
