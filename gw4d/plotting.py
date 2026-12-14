"""Figures and animations (plain matplotlib)."""
from __future__ import annotations

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle  # noqa: E402

PAGE_W = 7.2
BLUE, ORANGE, GREY, PURPLE = "#2166ac", "#e08214", "#555555", "#7b3294"


def setup_style():
    plt.rcParams.update({
        "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
        "legend.fontsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlelocation": "left", "legend.frameon": False,
        "xtick.direction": "out", "ytick.direction": "out",
        "savefig.dpi": 200, "savefig.bbox": "tight", "mathtext.fontset": "dejavusans",
    })


def letter(ax, s, dx=-0.2, dy=1.04):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=10, fontweight="bold",
            va="bottom", ha="left")


def _ring_axes(ax, lim=1.45):
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def _closed(xs, ys):
    return np.append(xs, xs[0]), np.append(ys, ys[0])


# ------------------------------------------------------------- plane waves
def fig_plane_rings(pr):
    setup_style()
    fig, axs = plt.subplots(1, 3, figsize=(PAGE_W, 2.6))
    t = pr["t"]
    k0 = np.argmin(np.abs(t))
    titles = {"+": "+ polarization", "x": "× polarization", "gauge": "pure gauge (Im l)"}
    cols = {"+": BLUE, "x": ORANGE, "gauge": GREY}
    for ax, kind, l in zip(axs, ("+", "x", "gauge"), "abc"):
        P = pr[kind]
        ax.plot(*_closed(P[0, :, 0], P[0, :, 1]), color=GREY, lw=0.8, ls="--")
        ax.plot(*_closed(P[k0, :, 0], P[k0, :, 1]), color=cols[kind], lw=1.6)
        ax.plot(P[k0, :, 0], P[k0, :, 1], "o", color=cols[kind], ms=2.5)
        _ring_axes(ax)
        ax.set_title(titles[kind], loc="center")
        letter(ax, l, dx=0.0)
    axs[2].text(0, -1.45, "the ring does not move:\nthe tidal field R'_{i0j0} vanishes",
                ha="center", va="top", fontsize=7, color=GREY)
    axs[0].text(0, -1.45, "dashed: before the pulse", ha="center", va="top", fontsize=7,
                color=GREY)
    return fig


# ------------------------------------------------------------- binary
def fig_binary(bn):
    setup_style()
    fig = plt.figure(figsize=(PAGE_W, 2.5))
    gs = fig.add_gridspec(1, 4, width_ratios=[1.35, 1, 1, 1], wspace=0.25)
    ax = fig.add_subplot(gs[0, 0])
    deg = np.degrees(bn["iota"])
    ax.plot(deg, bn["Ap"], color=BLUE, lw=1.6, label="|h₊|")
    ax.plot(deg, bn["Ax"], color=ORANGE, lw=1.6, label="|h×|")
    ax.set_xlabel("inclination ι (degrees)")
    ax.set_ylabel("strain amplitude (× r)")
    ax.set_xticks([0, 45, 90, 135, 180])
    ax.set_title("Polarization content vs direction")
    ax.legend(loc="upper center")
    letter(ax, "a", dx=-0.3)
    cmap = plt.get_cmap("viridis")
    t = bn["t"]
    phases = [0, len(t) // 8, len(t) // 4, 3 * len(t) // 8]
    for j, (io, l) in enumerate(zip(bn["iotas"], "bcd")):
        a = fig.add_subplot(gs[0, j + 1])
        R = bn["rings"][io]
        for m, k in enumerate(phases):
            a.plot(*_closed(R[k][0], R[k][1]), color=cmap(m / (len(phases) - 1) * 0.85), lw=1.3)
        _ring_axes(a, 1.4)
        kind = {0: "circular", 60: "elliptical", 90: "linear (+)"}[int(round(np.degrees(io)))]
        a.set_title(f"ι = {np.degrees(io):.0f}°: {kind}", loc="center")
        letter(a, l, dx=0.0, dy=1.2)
    fig.text(0.62, 0.02, "rings at four instants over half a wave period (dark → light)",
             fontsize=7, color=GREY, ha="center")
    return fig


# ------------------------------------------------------------- ringdown
def fig_ringdown(rd, qnm_ref):
    setup_style()
    fig, axs = plt.subplots(1, 2, figsize=(PAGE_W, 2.7),
                            gridspec_kw=dict(width_ratios=[1, 1.25], wspace=0.35))
    vm = 0.5
    ext = (rd["rs"][0], rd["rs"][-1], rd["t"][0], rd["t"][-1])
    im = axs[0].imshow(rd["psi"], origin="lower", aspect="auto", extent=ext, cmap="RdBu_r",
                       vmin=-vm, vmax=vm, interpolation="bilinear")
    axs[0].set_ylim(0, 160)
    axs[0].axvline(rd["obs"], color="k", lw=0.6, ls=":")
    axs[0].text(rd["obs"] + 2, 150, "observer", fontsize=7, va="top")
    axs[0].axvline(1.64, color="k", lw=0.6, ls="--")
    axs[0].text(4, 5, "peak of V (r = 3M)", fontsize=7)
    axs[0].set_xlabel("tortoise coordinate r* / M")
    axs[0].set_ylabel("t / M")
    axs[0].set_title("Master function Ψ (l = 2)")
    cb = fig.colorbar(im, ax=axs[0], pad=0.03, aspect=20)
    cb.set_label("Ψ")
    t, s = rd["t_obs"], rd["s_obs"]
    axs[1].semilogy(t, np.abs(s), color=BLUE, lw=1.0)
    t0, t1 = rd["fit_window"]
    wr, wi = rd["omega"]
    sel = (t >= t0) & (t <= t1)
    A = np.abs(s[sel]).max()
    axs[1].axvspan(t0, t1, color=GREY, alpha=0.12, lw=0)
    env = A * np.exp(-wi * (t[sel] - t[sel][np.argmax(np.abs(s[sel]))]))
    axs[1].semilogy(t[sel], env, color=ORANGE, lw=1.0, ls="--")
    axs[1].set_ylim(1e-8, 2)
    axs[1].set_xlim(0, t[-1])
    axs[1].set_xlabel("t / M")
    axs[1].set_ylabel(f"|Ψ| at r* = {rd['obs']:g} M")
    axs[1].set_title("Ringdown at the observer")
    axs[1].text(0.97, 0.95,
                f"fit:   Mω = {wr:.4f} − {wi:.4f} i\nLeaver: Mω = {qnm_ref[0]:.4f} − {qnm_ref[1]:.4f} i",
                transform=axs[1].transAxes, ha="right", va="top", fontsize=7)
    axs[1].text(t0 + 2, 3e-8, "fit window", fontsize=7, color=GREY)
    letter(axs[0], "a", dx=-0.3)
    letter(axs[1], "b", dx=-0.22)
    return fig


def fig_kinks(kk):
    setup_style()
    fig, axs = plt.subplots(1, 2, figsize=(PAGE_W, 2.7),
                            gridspec_kw=dict(width_ratios=[1, 1.2], wspace=0.5))
    P = kk["picture"]
    ext = (P["rs"][0], P["rs"][-1], P["t"][0], P["t"][-1])
    vm = 0.17
    im = axs[0].imshow(P["dpsi"], origin="lower", aspect="auto", extent=ext, cmap="RdBu_r",
                       vmin=-vm, vmax=vm, interpolation="nearest")
    axs[0].axvline(1.64, color="k", lw=0.6, ls="--")
    axs[0].set_xlabel("r* / M")
    axs[0].set_ylabel("t / M")
    axs[0].set_title("∂Ψ/∂r*: kinks on the null lines")
    cb = fig.colorbar(im, ax=axs[0], pad=0.03, aspect=20)
    cb.set_label("∂Ψ/∂r*")
    names = list(kk["fronts"])
    cols = [PURPLE, ORANGE, BLUE, GREY]
    styles = {kk["hs"][0]: ":", kk["hs"][1]: "--", kk["hs"][2]: "-"}
    for name, c in zip(names, cols):
        exact = kk["fronts"][name][2]
        for h in kk["hs"]:
            d = kk[h]
            m = d["t"] > 5.0          # fronts of different kinks overlap before t = 3
            axs[1].plot(d["t"][m], d["jumps"][name][m] / exact, styles[h], color=c, lw=1.1,
                        label=name if h == kk["hs"][-1] else None)
    axs[1].axhline(1, color="k", lw=0.6)
    axs[1].set_xlim(0, kk[kk["hs"][0]]["t"][-1])
    axs[1].legend(loc="lower left", fontsize=7, ncol=2, title="front (initial kink, direction)",
                  title_fontsize=7)
    axs[1].set_ylim(0.88, 1.02)
    axs[1].set_xlabel("t / M")
    axs[1].set_ylabel("kink strength / exact value")
    axs[1].set_title("Strength transported unchanged\n(h = " + ", ".join(f"{h:g}" for h in kk["hs"])
                     + " M: dotted, dashed, solid)", fontsize=9)
    letter(axs[0], "a", dx=-0.3)
    letter(axs[1], "b", dx=-0.22)
    return fig


# ------------------------------------------------------------- rays
def fig_rays(rays):
    setup_style()
    fig, axs = plt.subplots(1, 2, figsize=(PAGE_W, 3.0),
                            gridspec_kw=dict(width_ratios=[1, 1.15], wspace=0.35))
    ax = axs[0]
    ax.add_patch(Circle((0, 0), 2, color="k"))
    ax.add_patch(Circle((0, 0), 3, fill=False, color=GREY, ls="--", lw=0.8))
    cmap = plt.get_cmap("viridis")
    for i, r in enumerate(rays):
        c = cmap(i / (len(rays) - 1) * 0.9)
        X, Y = r["r"] * np.cos(r["phi"]), r["r"] * np.sin(r["phi"])
        ax.plot(X, Y, color=c, lw=1.1)
    ax.set_xlim(-14, 26)
    ax.set_ylim(-14, 14)
    ax.set_aspect("equal")
    ax.set_xlabel("x / M")
    ax.set_ylabel("y / M")
    ax.set_title("Null geodesics (equatorial plane)")
    for i, r in enumerate(rays):
        c = cmap(i / (len(rays) - 1) * 0.9)
        axs[1].plot(r["lam"], r["beta"], color=c, lw=1.2, label=f"b = {r['b']:g}")
    axs[1].set_xlabel("affine parameter λ")
    axs[1].set_ylabel("β   (e∥ = α e∥ˢᵗᵃᵗ + β k)")
    axs[1].set_title("Transported polarization: gauge drift only")
    amax = max(np.abs(r["alpha"] - 1).max() for r in rays)
    axs[1].text(0.03, 0.95, f"|α − 1| < {max(amax, 1e-12):.0e} on all rays", transform=axs[1].transAxes,
                fontsize=7, va="top")
    axs[1].legend(loc="upper left", bbox_to_anchor=(0.0, 0.88), fontsize=7,
                  title="impact parameter", title_fontsize=7, ncol=2)
    letter(axs[0], "a", dx=-0.25)
    letter(axs[1], "b", dx=-0.22)
    return fig


# ------------------------------------------------------------- animations
def _save_gif(frames, path, fps):
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=int(1000 / fps),
                   loop=0, optimize=True)


def _grab(fig):
    from PIL import Image
    fig.canvas.draw()
    im = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
    plt.close(fig)
    return im


def gif_binary(bn, path, fps=16, dpi=110, cycles=2):
    setup_style()
    t = bn["t"]
    frames = []
    for c in range(cycles):
        for k in range(len(t) - 1):
            fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.7), dpi=dpi)
            fig.subplots_adjust(left=0.01, right=0.99, bottom=0.03, top=0.8, wspace=0.05)
            for a, io in zip(axs, bn["iotas"]):
                R = bn["rings"][io]
                th = np.linspace(0, 2 * np.pi, 200)
                a.plot(np.cos(th), np.sin(th), color=GREY, lw=0.6, ls="--")
                a.plot(*_closed(R[k][0], R[k][1]), color=BLUE, lw=1.6)
                a.plot(R[k][0], R[k][1], "o", color=BLUE, ms=2.5)
                _ring_axes(a, 1.4)
                kind = {0: "circular", 60: "elliptical", 90: "linear, + only"}[int(round(np.degrees(io)))]
                a.set_title(f"ι = {np.degrees(io):.0f}°: {kind}", loc="center")
            fig.suptitle("Test particles hit by the gravitational wave of a circular binary",
                         fontsize=9)
            frames.append(_grab(fig))
    _save_gif(frames, path, fps)
    return path


def gif_ringdown(rd, path, fps=14, dpi=110, t_max=160.0):
    setup_style()
    sel = np.nonzero(rd["t"] <= t_max)[0][::2]
    V = rd["V"]
    frames = []
    for k in sel:
        fig, ax = plt.subplots(figsize=(7.0, 2.8), dpi=dpi)
        fig.subplots_adjust(left=0.08, right=0.98, bottom=0.18, top=0.86)
        ax.fill_between(rd["rs"], 0, V / V.max() * 0.5, color=GREY, alpha=0.2, lw=0)
        ax.plot(rd["rs"], rd["psi"][k], color=BLUE, lw=1.4)
        ax.axvline(rd["obs"], color="k", lw=0.6, ls=":")
        ax.set_ylim(-0.7, 1.1)
        ax.set_xlim(rd["rs"][0], rd["rs"][-1])
        ax.set_xlabel("tortoise coordinate r* / M   (horizon at −∞, infinity at +∞)")
        ax.set_ylabel("Ψ")
        ax.set_title(f"l = 2 gravitational perturbation of a Schwarzschild black hole,  t = {rd['t'][k]:5.1f} M")
        ax.text(1.6, 0.53, "potential V", fontsize=7, color=GREY, ha="center")
        frames.append(_grab(fig))
    _save_gif(frames, path, fps)
    return path
