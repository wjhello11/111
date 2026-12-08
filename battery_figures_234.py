#!/usr/bin/env python3
"""
Figures 2--4: short-time power noise in overlapping quantum batteries.

Install:
    python -m pip install numpy scipy matplotlib
Run:
    python battery_figures_234.py
    python battery_figures_234.py --out figures_234

Units: hbar = omega_0 = g = 1; horizontal time coordinate u = |g| t.
No LaTeX installation is needed to generate the figures.

Algorithms:
  1. Exact block-subset expansion of centered work/power vectors.
  2. Independent sparse matrix exponential in the physical spin basis.
  3. Finite-size noise floor from the exact overlap sum.
"""
import argparse
import csv
from itertools import combinations
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import expm_multiply


COLORS = {2: "#2166ac", 3: "#d87512", 4: "#27804b", 8: "#88419d"}
GRAY = "#404040"


def configure_plotting():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.labelsize": 10,
        "axes.titlesize": 10,
        "legend.fontsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "lines.linewidth": 1.65,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 300,
    })


def save_figure(fig, out, name):
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def write_csv(out, filename, fields, rows):
    with (out / filename).open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(fields)
        writer.writerows(rows)


def chain_blocks(N, s):
    if not 1 <= s <= N:
        raise ValueError("Require 1 <= s <= N.")
    return [tuple(range(a, a + s)) for a in range(N - s + 1)]


def disjoint_blocks(N, s):
    if N % s:
        raise ValueError("The disjoint benchmark requires s to divide N.")
    return [tuple(range(a, a + s)) for a in range(0, N, s)]


def block_mask(block):
    return sum(1 << q for q in block)


def floor_exact(N, s):
    """Exact finite sum, evaluated via integer power sums (O(1) cost)."""
    if not 1 <= s <= N:
        raise ValueError("Require 1 <= s <= N.")
    N, s = int(N), int(s)
    M = N - s + 1
    D = min(s - 1, M - 1)
    S1 = D * (D + 1) // 2
    S2 = D * (D + 1) * (2 * D + 1) // 6
    S3 = S1 * S1
    # sum_{d=1}^D (M-d)(s-d)^2
    total = M*s*s*D - (2*M*s + s*s)*S1 + (M + 2*s)*S2 - S3
    return 4 * total / (s*s*M*M)


def floor_bulk(alpha):
    """Thermodynamic limit for 0 < alpha=s/N < 1, not the endpoint s=N."""
    a = np.asarray(alpha, dtype=float)
    if np.any((a <= 0) | (a >= 1)):
        raise ValueError("floor_bulk requires 0 < alpha < 1.")
    out = np.empty_like(a)
    left = a <= 0.5
    out[left] = a[left]*(4 - 5*a[left]) / (3*(1-a[left])**2)
    r = (1-a[~left])/a[~left]
    out[~left] = 2 - 4*r/3 + r*r/3
    return out


def fixed_s_limit(s):
    """Limit of N*floor for N -> infinity at fixed s."""
    return 2*(s-1)*(2*s-1)/(3*s)


def fixed_M_limit(M):
    """Limit for N -> infinity with s=N-M+1 and M fixed."""
    return 2*(M-1)/M


def r0_exact(N, s):
    """Short-time limit of the trade-off RHS R, from the manuscript."""
    blocks = chain_blocks(N, s)
    M = len(blocks)
    m = np.zeros(N, dtype=int)
    for b in blocks:
        m[list(b)] += 1
    return (3*np.dot(m, m)/(s*M*M) - 2/M - floor_exact(N, s))**2


def xpower_minus_one(m, u, x):
    """cos(2u)^m - 1, retaining accuracy near u=0."""
    if abs(u) < 0.3:
        # cos(2u) = 1 - 2 sin(u)^2; do not first round it to 1.
        return np.expm1(m*np.log1p(-2*np.sin(u)**2))
    return x**m - 1.0


class ExactVectors:
    """
    Exact expansion on block-subset states for independent X blocks.

    Write A_q = {blocks containing q}, m_q = |A_q|.
    For a nonempty subset J of A_q, k=|J|, the contribution of
    sigma_z(q,t)/2 to the coefficient of |J> is
        -i^k sin(2u)^k cos(2u)^(m_q-k) / 2.
    |J> means the physical spin configuration obtained by XORing
    all blocks in J. Distinct subsets are orthogonal for these chains.

    Work fluctuations: keep the nonempty-subset coefficients.
    Power fluctuations: differentiate the coefficients w.r.t. u and
    subtract their u=0 derivatives. The empty-subset coefficients
    give the means and are handled separately.
    """
    def __init__(self, N, blocks):
        self.N = N
        self.blocks = list(blocks)
        incident = [[j for j, b in enumerate(blocks) if q in b]
                    for q in range(N)]
        self.m = np.array([len(v) for v in incident], dtype=int)

        # Build sparse incidence counts grouped by (k,m).
        # Only enumerate subsets incident on an individual site:
        # good for the small interaction ranges in Figs. 2 and 4.
        index = {}
        groups = {}
        for ids in incident:
            m = len(ids)
            for k in range(1, m + 1):
                for J in combinations(ids, k):
                    if J not in index:
                        index[J] = len(index)
                    j = index[J]
                    counts = groups.setdefault((k, m), {})
                    counts[j] = counts.get(j, 0) + 1
        self.size = len(index)
        self.groups = [
            (k, m, np.array(list(cnt), dtype=int),
             np.array(list(cnt.values()), dtype=float))
            for (k, m), cnt in groups.items()
        ]

    def evaluate(self, u):
        x, y = np.cos(2*u), np.sin(2*u)
        w = np.zeros(self.size, dtype=complex)
        p = np.zeros(self.size, dtype=complex)

        for k, m, idx, counts in self.groups:
            b = m - k
            phase = -(1j)**k
            wc = 0.5*phase*y**k*x**b
            # (1/2) d/du [y^k x^b], minus its value at u=0.
            # k=1 is the only sector with a nonzero initial derivative.
            if k == 1:
                dc = xpower_minus_one(b+1, u, x)
            else:
                dc = k*y**(k-1)*x**(b+1)
            if b:
                dc -= b*y**(k+1)*x**(b-1)
            w[idx] += wc*counts
            p[idx] += phase*dc*counts

        mean_w = -0.5*np.sum(xpower_minus_one(self.m, u, x))
        active = self.m > 0
        ma = self.m[active]
        mean_p = y*np.sum(ma*x**(ma-1))
        return vector_metrics(w, p, float(mean_w), float(mean_p))


def vector_metrics(w, p, mean_w, mean_p):
    """Pure-state means, variances, NSRs, RS bound and saturation fraction."""
    vw = float(np.vdot(w, w).real)
    vp = float(np.vdot(p, p).real)
    z = np.vdot(w, p)
    nw = vw/mean_w**2 if mean_w != 0 else np.nan
    npow = vp/mean_p**2 if mean_p != 0 else np.nan
    rhs = abs(z)**2/(mean_w*mean_p)**2 if mean_w*mean_p != 0 else np.nan
    eta = abs(z)**2/(vw*vp) if vw*vp > 0 else np.nan
    return dict(mean_w=mean_w, mean_p=mean_p, var_w=vw, var_p=vp,
                nw=nw, npow=npow, product=nw*npow, R=rhs, eta=eta,
                cov=float(z.real), overlap_imag=float(z.imag))


class PhysicalSpinEvolution:
    """
    Independent calculation: sparse H in the full 2^N spin basis.
    Bit 0 means spin down; the initial battery state has integer index 0.
    kind='X': flip the whole bit mask for every input configuration.
    kind='ladder': flip only all-down or all-up blocks.
    No block-subset correlation formula is used.
    """
    def __init__(self, N, blocks, kind):
        dim = 1 << N
        basis = np.arange(dim, dtype=np.int64)
        rows, cols = [], []
        if kind not in ("X", "ladder"):
            raise ValueError("Unknown coupling kind.")
        for block in blocks:
            mask = block_mask(block)
            if kind == "X":
                src = basis
            else:
                v = basis & mask
                src = basis[(v == 0) | (v == mask)]
            rows.append(src ^ mask)
            cols.append(src)
        row, col = np.concatenate(rows), np.concatenate(cols)
        H = coo_matrix((np.ones(len(row)), (row, col)),
                       shape=(dim, dim)).tocsr()
        self.H = H
        self.energy = np.array([int(i).bit_count() - N/2 for i in basis])
        HB = diags(self.energy, format="csr")
        self.P = (1j*(H@HB - HB@H)).tocsr()
        self.psi0 = np.zeros(dim, dtype=complex)
        self.psi0[0] = 1
        self.p0 = self.P @ self.psi0

    def evaluate(self, u):
        A = (-1j*u)*self.H
        psi = expm_multiply(A, self.psi0, traceA=0.)
        # Work: use HB-E0 rather than subtract two O(N) vectors.
        rhs_w = (self.energy - self.energy[0])*psi
        rhs_p = self.P @ psi
        wp = expm_multiply(-A, np.column_stack((rhs_w, rhs_p)), traceA=0.)
        w = wp[:, 0].copy()
        p = wp[:, 1].copy() - self.p0
        mw, mp = float(w[0].real), float(p[0].real)
        # Since psi0 is the 0th basis vector, projection orthogonal to
        # psi0 is exactly implemented by dropping the 0th component.
        return vector_metrics(w[1:], p[1:], mw, mp)


def figure2(out):
    N = 10
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.25, 2.95),
                                 constrained_layout=True)
    ucurve = np.geomspace(1e-3, 0.22, 210)
    ucheck = np.geomspace(1.3e-3, 0.20, 12)
    rows = []
    fields = ("model", "method", "N", "s", "u", "power_NSR", "floor",
              "abs_correction", "mean_power", "power_variance")
    maxima = []

    def record(model, method, s, u, v, f):
        rows.append((model, method, N, s, u, v["npow"], f,
                     abs(v["npow"]-f), v["mean_p"], v["var_p"]))

    for s in (2, 3, 4):
        color = COLORS[s]
        blocks = chain_blocks(N, s)
        exact = ExactVectors(N, blocks)
        direct = PhysicalSpinEvolution(N, blocks, "X")
        f = floor_exact(N, s)
        vals = [exact.evaluate(u) for u in ucurve]
        ns = np.array([v["npow"] for v in vals])
        for u, v in zip(ucurve, vals):
            record("X", "subset", s, u, v, f)

        ax.plot(ucurve, ns, color=color, label=fr"$X$, $s={s}$")
        ax.axhline(f, color=color, ls=":", lw=0.9, alpha=0.85)
        bx.plot(ucurve, abs(ns-f), color=color, label=fr"$s={s}$")

        checks = [direct.evaluate(u) for u in ucheck]
        nc = np.array([v["npow"] for v in checks])
        expected = np.array([exact.evaluate(u)["npow"] for u in ucheck])
        rel = np.max(abs(nc-expected)/expected)
        maxima.append(rel)
        np.testing.assert_allclose(nc, expected, rtol=2e-7, atol=1e-11)
        ax.plot(ucheck, nc, "o", ms=3.7, mfc="white", mec=color, mew=0.9)
        bx.plot(ucheck, abs(nc-f), "o", ms=3.5,
                mfc="white", mec=color, mew=0.9)
        for u, v in zip(ucheck, checks):
            record("X", "spin_expm", s, u, v, f)

        # Numerical slopes and coefficients are diagnostics, not inputs.
        fit = (ucurve >= 0.001) & (ucurve <= 0.008)
        slope = np.polyfit(np.log(ucurve[fit]), np.log(abs(ns[fit]-f)), 1)[0]
        a0 = np.polyfit(ucurve[fit]**2, (ns[fit]-f)/ucurve[fit]**2, 1)[1]
        print(f"Fig 2: s={s}, floor={f:.10f}, correction slope={slope:.5f},"
              f" extrapolated a={a0:.8f}, cross-check rel.err={rel:.2e}")
        if s == 2:
            print(f"       manuscript a=2177/1458={2177/1458:.8f};"
                  f" difference={a0-2177/1458:+.3e}")

    # Same blocks, g, and mean initial acceleration as the X chain at s=3.
    ladder = PhysicalSpinEvolution(N, chain_blocks(N, 3), "ladder")
    ulad = np.geomspace(1.e-3, 0.22, 52)
    vl = [ladder.evaluate(u) for u in ulad]
    ax.plot(ulad, [v["npow"] for v in vl], "--", color=GRAY,
            label=r"block ladder, $s=3$")
    for u, v in zip(ulad, vl):
        record("ladder", "spin_expm", 3, u, v, 0.)
    measured_acc = vl[0]["mean_p"]/ulad[0]
    print(f"Fig 2 ladder: <Pdiff>/u at smallest u = {measured_acc:.8f};"
          f" limiting acceleration = {2*3*(N-3+1)}")

    ax.set_xscale("log")
    # Linear y-axis lets the finite platforms be read directly.
    ax.set_ylim(bottom=-0.015)
    ax.set_xlabel(r"$u=|g|t$")
    ax.set_ylabel(r"Two-time power NSR $\mathcal{N}^{\mathcal{P}}_t$")
    ax.set_title("(a) Finite floor and matched control", loc="left")
    ax.legend(frameon=False, loc="upper left")
    bx.loglog(ucurve, 0.55*ucurve**2, "--", color=GRAY, lw=1.1,
              label=r"slope $2$")
    bx.set_xlabel(r"$u=|g|t$")
    bx.set_ylabel(r"$|\mathcal{N}^{\mathcal{P}}_t-\mathcal{N}^{\mathcal{P}}_{0^+}|$")
    bx.set_title("(b) First correction to the floor", loc="left")
    bx.legend(frameon=False)
    save_figure(fig, out, "fig2_noise_floor")
    write_csv(out, "fig2_noise_floor.csv", fields, rows)
    print(f"Fig 2: maximum relative error of independent NSRs = {max(maxima):.2e}")


def figure3(out):
    fig, (ax, bx, cx) = plt.subplots(1, 3, figsize=(9.75, 3.05),
                                     constrained_layout=True)
    rows = []
    fields = ("regime", "N", "s", "M", "s_over_N", "floor",
              "plotted_y", "asymptotic_y")

    # (a) Fixed s: multiply by N to expose both exponent and coefficient.
    for s in (2, 3, 4, 8):
        Ns = np.unique(np.geomspace(2*s, 1e5, 100).astype(int))
        fs = np.array([floor_exact(int(n), s) for n in Ns])
        c = fixed_s_limit(s)
        ax.semilogx(Ns, Ns*fs, color=COLORS[s], label=fr"$s={s}$")
        ax.axhline(c, ls=":", lw=0.9, alpha=.8, color=COLORS[s])
        for n, f in zip(Ns, fs):
            rows.append(("fixed_s", n, s, n-s+1, s/n, f, n*f, c))
    ax.set_xlabel(r"Number of sites $N$")
    ax.set_ylabel(r"$N\mathcal{N}^{\mathcal{P}}_{0^+}$")
    ax.set_title("(a) Fixed interaction range", loc="left")
    ax.legend(frameon=False, ncol=2)

    # (b) Do not join the exactly single-block point to the bulk curve.
    aa = np.linspace(1e-5, 1-1e-5, 900)
    bulk = floor_bulk(aa)
    bx.plot(aa, bulk, color="black", lw=2, label="bulk limit", zorder=3)
    for n, col, mk in [(24, "#a6bddb", "o"), (80, "#67a9cf", "s"),
                       (320, "#2166ac", "^")]:
        # Use every integer near the endpoint and fewer in the smooth interior.
        ss = np.unique(np.r_[np.linspace(1, n-1, min(n-1, 53)).astype(int),
                             np.arange(max(1, n-9), n)])
        fs = np.array([floor_exact(n, int(s)) for s in ss])
        bx.plot(ss/n, fs, ls="none", marker=mk, ms=2.8, color=col,
                alpha=.85, label=fr"$N={n}$")
        for s, f in zip(ss, fs):
            ref = float(floor_bulk(np.array([s/n]))[0])
            rows.append(("fixed_ratio_scan", n, s, n-s+1, s/n, f, f, ref))
        rows.append(("single_block", n, n, 1, 1., 0., 0., 0.))
    bx.plot(1., 0., marker="*", color="#b2182b", ms=9, ls="none",
            label=r"$s=N$")
    bx.plot(1., 2., "o", mfc="white", mec="black", ms=5)
    bx.set(xlim=(-.025, 1.04), ylim=(-.07, 2.12), xlabel=r"$s/N$",
           ylabel=r"$\mathcal{N}^{\mathcal{P}}_{0^+}$")
    bx.set_title("(b) Extensive interaction range", loc="left")
    bx.legend(frameon=False, loc="upper left", labelspacing=.25)

    # (c) Endpoint family: M fixed. s=N is M=1, not the generic endpoint.
    for M, col in [(1, "#333333"), (2, "#1b9e77"),
                   (4, "#d95f02"), (12, "#7570b3")]:
        Ns = np.unique(np.geomspace(max(16, 2*M), 1e5, 100).astype(int))
        ss = Ns-M+1
        fs = np.array([floor_exact(int(n), int(s)) for n, s in zip(Ns, ss)])
        lim = fixed_M_limit(M)
        cx.semilogx(Ns, fs, color=col, label=fr"$M={M}$")
        cx.axhline(lim, ls=":", lw=.9, color=col, alpha=.8)
        for n, s, f in zip(Ns, ss, fs):
            rows.append(("fixed_M", n, s, M, s/n, f, f, lim))
    cx.set(xlabel=r"Number of sites $N$",
           ylabel=r"$\mathcal{N}^{\mathcal{P}}_{0^+}$",
           ylim=(-.07, 2.05))
    cx.set_title(r"(c) Endpoint: fixed block count", loc="left")
    cx.legend(frameon=False, ncol=2, loc="center right")
    save_figure(fig, out, "fig3_size_scaling")
    write_csv(out, "fig3_size_scaling.csv", fields, rows)
    write_csv(out, "fig3_bulk_curve.csv", ("alpha", "bulk_floor"), zip(aa, bulk))


def figure4(out):
    N = 10
    # Charging means remain nonzero on this displayed interval for all cases.
    us = np.geomspace(0.003, 0.70, 340)
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.25, 3.0),
                                 constrained_layout=True)
    fields = ("model", "N", "s", "u", "work_NSR", "power_NSR", "product",
              "R", "eta", "cov", "imag_vector_overlap")
    rows = []
    for s in (2, 3, 4):
        model = ExactVectors(N, chain_blocks(N, s))
        vs = [model.evaluate(u) for u in us]
        prod = np.array([v["product"] for v in vs])
        rhs = np.array([v["R"] for v in vs])
        eta = np.array([v["eta"] for v in vs])
        if np.any(~np.isfinite(eta)) or np.any(eta > 1+1e-11):
            raise AssertionError("Invalid work-power saturation fraction.")
        np.testing.assert_allclose(rhs, eta*prod, rtol=2e-12, atol=1e-14)
        for u, v in zip(us, vs):
            rows.append(("X_overlap", N, s, u, v["nw"], v["npow"],
                         v["product"], v["R"], v["eta"], v["cov"],
                         v["overlap_imag"]))
        bx.semilogx(us, eta, color=COLORS[s], label=fr"overlap, $s={s}$")
        if s == 3:
            M = N-s+1
            ax.loglog(us, prod, color=COLORS[3], label="NSR product")
            ax.loglog(us, rhs, color=COLORS[2], label=r"lower bound $R_t$")
            short = us[us < .035]
            ax.loglog(short, floor_exact(N, s)/(M*short**2), "--",
                      color="black", lw=1.1, label=r"$F/(M u^2)$")
            ax.loglog(short, np.full_like(short, r0_exact(N, s)), ":",
                      color="black", lw=1.25, label=r"$R_{0^+}$")
            # Independent verification for the actual quantities in Fig. 4.
            physical = PhysicalSpinEvolution(N, chain_blocks(N, s), "X")
            for u in (0.015, 0.12, 0.4, 0.66):
                a, b = model.evaluate(u), physical.evaluate(u)
                for key in ("nw", "npow", "R", "eta"):
                    np.testing.assert_allclose(a[key], b[key],
                                               rtol=3e-7, atol=2e-12)
                ax.plot(u, b["product"], "o", ms=3.6, mfc="white",
                        mec=COLORS[3], mew=.9)
                ax.plot(u, b["R"], "o", ms=3.6, mfc="white",
                        mec=COLORS[2], mew=.9)
            probe = model.evaluate(1e-4)
            print(f"Fig 4: N={N}, s={s}, R(1e-4)={probe['R']:.9f},"
                  f" theoretical R0={r0_exact(N,s):.9f}")
        j = int(np.argmax(eta))
        print(f"Fig 4: s={s}, maximum sampled eta={eta[j]:.6f}"
              f" at u={us[j]:.5f} (displayed interval only)")

    # Disjoint k=2 benchmark computed using the same vector algorithm.
    # This is saturation of the product trade-off, NOT a Fisher-bound test.
    dis = ExactVectors(N, disjoint_blocks(N, 2))
    dv = [dis.evaluate(u) for u in us]
    ed = np.array([v["eta"] for v in dv])
    np.testing.assert_allclose(ed, 1., rtol=0., atol=2e-12)
    bx.semilogx(us, ed, "--", color=GRAY, label=r"disjoint, $k=2$")
    for u, v in zip(us, dv):
        rows.append(("X_disjoint", N, 2, u, v["nw"], v["npow"],
                     v["product"], v["R"], v["eta"], v["cov"],
                     v["overlap_imag"]))

    ax.set(xlabel=r"$u=|g|t$", ylabel="Dimensionless product or bound")
    ax.set_title(r"(a) Product versus bound: $N=10$, $s=3$", loc="left")
    ax.legend(frameon=False)
    bx.set(xlabel=r"$u=|g|t$", ylabel=r"Saturation fraction $\eta(t)$",
           ylim=(-.025, 1.07))
    bx.set_title("(b) Alignment of fluctuation vectors", loc="left")
    bx.legend(frameon=False, loc="center left")
    save_figure(fig, out, "fig4_tradeoff")
    write_csv(out, "fig4_tradeoff.csv", fields, rows)


def self_checks():
    # Check the O(1) formula against the actual finite sum, including
    # small systems, disjoint endpoints and both truncation regimes.
    for N in range(1, 51):
        for s in range(1, N+1):
            M = N-s+1
            ref = 4*sum((M-d)*(s-d)**2
                        for d in range(1, min(s, M)))/(s*M)**2
            np.testing.assert_allclose(floor_exact(N, s), ref,
                                       rtol=1e-14, atol=1e-15)
    for s, target in [(2, 8/81), (3, 17/72), (4, 39/98)]:
        np.testing.assert_allclose(floor_exact(10, s), target)
        v = ExactVectors(10, chain_blocks(10, s)).evaluate(1e-5)
        np.testing.assert_allclose(v["npow"], target, rtol=2e-8)
    np.testing.assert_allclose(floor_bulk(np.array([.5])), [1.])
    np.testing.assert_allclose(r0_exact(10, 2), (25/81)**2)
    dis = ExactVectors(10, disjoint_blocks(10, 2))
    for u in (.01, .2, .54):
        v = dis.evaluate(u)
        np.testing.assert_allclose(v["nw"], .2/np.tan(u)**2, rtol=1e-12)
        np.testing.assert_allclose(v["npow"], .2*np.tan(u)**2, rtol=1e-12)
        np.testing.assert_allclose(v["product"], .04, rtol=1e-12)
    print("Analytic self-checks passed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="figures_234", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    configure_plotting()
    self_checks()
    figure2(args.out)
    figure3(args.out)
    figure4(args.out)
    print("Finished. Figures and CSV tables:", args.out.resolve())


if __name__ == "__main__":
    main()