"""Linearized gravity on Minkowski space R^{1+3}, symbolically (sympy).

Conventions of Ferri, "Geometric radiation", Section 3, specialized to the
flat metric eta = diag(-1, 1, 1, 1) in coordinates X = (t, x, y, z):

  (Ric'(g) u)_{mn} = 1/2 eta^{lk} (d_l d_n u_{mk} + d_l d_m u_{nk}
                                   - d_l d_k u_{mn} - d_m d_n u_{lk})      (3.1)
  (B u)_m          = eta^{nl} d_l u_{mn} - 1/2 d_m (eta^{lk} u_{lk})       (Bianchi)
  (alpha_g w)_{mn} = d_m w_n + d_n w_m                                       (gauge)

and the linearized Riemann tensor (all indices down)

  R'_{abcd} = 1/2 (d_b d_c u_{ad} + d_a d_d u_{bc} - d_a d_c u_{bd} - d_b d_d u_{ac}),

which is gauge invariant: R'(alpha_g w) = 0. Free test particles at rest obey
the geodesic deviation equation  d^2 xi^i / dt^2 = - R'_{i0j0} xi^j.
"""
from __future__ import annotations

import sympy as sp

t, x, y, z = sp.symbols("t x y z", real=True)
X = (t, x, y, z)
ETA = sp.diag(-1, 1, 1, 1)


def ric_lin(u: sp.Matrix) -> sp.Matrix:
    d = sp.diff
    return sp.Matrix(4, 4, lambda m, n: sp.Rational(1, 2) * sum(
        ETA[l, k] * (d(u[m, k], X[l], X[n]) + d(u[n, k], X[l], X[m])
                     - d(u[m, n], X[l], X[k]) - d(u[l, k], X[m], X[n]))
        for l in range(4) for k in range(4)))


def bianchi(u: sp.Matrix) -> sp.Matrix:
    tr = sum(ETA[l, k] * u[l, k] for l in range(4) for k in range(4))
    return sp.Matrix(4, 1, lambda m, _: sum(ETA[n, l] * sp.diff(u[m, n], X[l])
                                            for n in range(4) for l in range(4))
                     - sp.Rational(1, 2) * sp.diff(tr, X[m]))


def gauge(w) -> sp.Matrix:
    """alpha_g w = L_{w^sharp} eta for a 1-form w (list of 4 expressions)."""
    return sp.Matrix(4, 4, lambda m, n: sp.diff(w[n], X[m]) + sp.diff(w[m], X[n]))


def riemann_lin(u: sp.Matrix):
    d = sp.diff

    def R(a, b, c, e):
        return sp.Rational(1, 2) * (d(u[a, e], X[b], X[c]) + d(u[b, c], X[a], X[e])
                                    - d(u[b, e], X[a], X[c]) - d(u[a, c], X[b], X[e]))
    return R


def tidal_matrix(u: sp.Matrix) -> sp.Matrix:
    """E_ij = R'_{i0j0}, i, j = 1..3 (the electric part felt by test particles)."""
    R = riemann_lin(u)
    return sp.Matrix(3, 3, lambda i, j: R(i + 1, 0, j + 1, 0))


# ------------------------------------------------- Example 10.1: plane waves
def polarization(kind: str, direction=(0, 0, 1)) -> sp.Matrix:
    """Constant symmetric 4x4 tensor eps, trace free and transverse to the null
    vector k = (1, n) (i.e. eps g^{-1} k = 0, Tr_g eps = 0): the + or x
    polarization on the screen orthogonal to n, or a pure-gauge ("longitudinal")
    tensor  k (x) w + w (x) k  in Im l(k)."""
    n = sp.Matrix(direction) / sp.sqrt(sum(c ** 2 for c in direction))
    # orthonormal screen basis e1, e2 orthogonal to n
    a = sp.Matrix([1, 0, 0]) if abs(float(n[0])) < 0.9 else sp.Matrix([0, 1, 0])
    e1 = (a - (a.dot(n)) * n)
    e1 = e1 / sp.sqrt(e1.dot(e1))
    e2 = n.cross(e1)
    E = sp.zeros(4, 4)
    if kind == "+":
        S = e1 * e1.T - e2 * e2.T
    elif kind == "x":
        S = e1 * e2.T + e2 * e1.T
    elif kind == "gauge":
        k_low = sp.Matrix([-1, *n])           # k^flat for k = (1, n)
        w = sp.Matrix([0, *e1])
        return k_low * w.T + w * k_low.T
    else:
        raise ValueError(kind)
    E[1:, 1:] = S
    return E


def plane_wave(kind: str, w=None, direction=(0, 0, 1)) -> sp.Matrix:
    """u(x) = eps * w(<x, k>) with k = (1, n), <x, k> = -t + n.x  (Example 10.1)."""
    n = sp.Matrix(direction) / sp.sqrt(sum(c ** 2 for c in direction))
    phase = -t + n[0] * x + n[1] * y + n[2] * z
    w = w or sp.Function("w")
    return polarization(kind, direction) * w(phase)
