import numpy as np
from functools import reduce

X = np.array([[0, 1], [1, 0]], float); Z = np.diag([1., -1.]); I2 = np.eye(2)

def op(N, sites, m):
    return reduce(np.kron, [m if q in sites else I2 for q in range(N)])

def nsr_two_time(N, s, ts):
    HB = sum((np.eye(2**N) - op(N, [q], Z)) / 2 for q in range(N))
    HT = -sum(op(N, range(i, i + s), X) for i in range(N - s + 1))
    P = 1j * (HT @ HB - HB @ HT)
    w, V = np.linalg.eigh(HT)
    e0 = np.zeros(2**N); e0[0] = 1.0          # 基态 |00...0>
    P0 = P @ e0
    out = []
    for t in ts:
        psi = V @ (np.exp(-1j * w * t) * (V.T @ e0))
        back = V @ (np.exp(1j * w * t) * (V.T @ (P @ psi)))   # U†PU|0>
        d = back - P0                                          # (U†PU - P)|0>
        m = np.vdot(e0, d).real
        out.append((np.vdot(d, d).real - m**2) / m**2)
    return out

N = 10
for s in (2, 3, 4):
    pred = 4 * sum((N - s + 1 - d) * (s - d)**2 for d in range(1, s)) / (s * (N - s + 1))**2
    vals = nsr_two_time(N, s, [0.005, 0.01, 0.02])
    print(f"s={s}: 预测={pred:.6f}  t=0.005/0.01/0.02处NSR="
          + " ".join(f"{v:.6f}" for v in vals))
def work_nsr(N, s, ts):
    HB = sum((np.eye(2**N) - op(N, [q], Z)) / 2 for q in range(N))
    HT = -sum(op(N, range(i, i + s), X) for i in range(N - s + 1))
    w, V = np.linalg.eigh(HT)
    e0 = np.zeros(2**N); e0[0] = 1.0
    hb = np.diag(HB)
    out = []
    for t in ts:
        psi = V @ (np.exp(-1j * w * t) * (V.T @ e0))
        p = np.abs(psi)**2
        m = p @ hb
        out.append((p @ hb**2 - m**2) / m**2)
    return out

ts = [0.01, 0.02, 0.05, 0.1, 0.2, 0.4]
for s in (2, 3, 4):
    M = N - s + 1
    pred = 4 * sum((M - d) * (s - d)**2 for d in range(1, s)) / (s * M)**2
    nw, npw = work_nsr(N, s, ts), nsr_two_time(N, s, ts)
    for t, a, b in zip(ts, nw, npw):
        print(f"s={s} t={t}: 功NSR={a:.4f}  功率NSR={b:.5f}  "
              f"乘积={a*b:.4f}  短时预测={pred/(M*t*t):.4f}")
def closed(N, s, t):
    M = N - s + 1; x = 2 * t; c, sn = np.cos(x), np.sin(x)
    m = [sum(1 for i in range(M) if i <= q < i + s) for q in range(N)]
    com = lambda q, p: sum(1 for i in range(M) if i <= q < i + s and i <= p < i + s)
    mean = sum(mq * c**(mq - 1) * sn for mq in m)
    E = sum(1 - c**mq for mq in m) / 2
    D2 = M * s * s - 2 * s * sum(
        mq * (c**mq - ((mq - 1) * c**(mq - 2) * sn**2 if mq > 1 else 0)) for mq in m)
    VW = 0.0
    for q in range(N):
        for p in range(N):
            k = com(q, p); a, b = m[q] - k, m[p] - k
            D2 += k * c**(a + b) + (a * b * sn**2 * c**(a + b - 2) if a * b else 0)
            VW += (c**(a + b) - c**(m[q] + m[p])) / 4
    return D2 / mean**2 - 1, VW / E**2

for s in (2, 3, 4):
    ts = [0.02, 0.1, 0.4, 0.8]
    num_p, num_w = nsr_two_time(N, s, ts), work_nsr(N, s, ts)
    for t, a, b in zip(ts, num_p, num_w):
        cp, cw = closed(N, s, t)
        print(f"s={s} t={t}: 功率NSR 闭式={cp:.6f} 数值={a:.6f} | 功NSR 闭式={cw:.6f} 数值={b:.6f}")

for s in (2, 3, 4):
    M = N - s + 1; t = 0.002
    pred = 4 * sum((M - d) * (s - d)**2 for d in range(1, s)) / (s * M)**2
    cp, cw = closed(N, s, t)
    print(f"s={s}: t²系数={(cp - pred) / t**2:.4f}  乘积常数={cp * cw - pred / (M * t * t):.4f}")
def bound6(N, s, ts):
    HB = sum((np.eye(2**N) - op(N, [q], Z)) / 2 for q in range(N))
    HT = -sum(op(N, range(i, i + s), X) for i in range(N - s + 1))
    P = 1j * (HT @ HB - HB @ HT)
    w, V = np.linalg.eigh(HT)
    e0 = np.zeros(2**N); e0[0] = 1.0
    out = []
    for t in ts:
        psi = V @ (np.exp(-1j * w * t) * (V.T @ e0))
        back = lambda O: V @ (np.exp(1j * w * t) * (V.T @ (O @ psi)))
        dP = back(P) - P @ e0                      # (U†PU - P)|0>
        dW = back(HB) - HB @ e0                    # (U†H_B U - H_B)|0>
        mP, mW = np.vdot(e0, dP).real, np.vdot(e0, dW).real
        nP = (np.vdot(dP, dP).real - mP**2) / mP**2
        nW = (np.vdot(dW, dW).real - mW**2) / mW**2
        c = np.vdot(dW, dP) / (mW * mP)
        out.append((nW * nP, c.imag**2 + (c.real - 1)**2))
    return out

ts = [0.01, 0.05, 0.2, 0.4, 0.6, 0.8]
for s in (2, 3, 4):
    M = N - s + 1
    m = [sum(1 for i in range(M) if i <= q < i + s) for q in range(N)]
    floor = 4 * sum((M - d) * (s - d)**2 for d in range(1, s)) / (s * M)**2
    r0 = (floor - sum(3 * k * k - 2 * k for k in m) / (s * M * M))**2
    print(f"s={s}: 式(6)右端的短时预测={r0:.4f}")
    for t, (lhs, rhs) in zip(ts, bound6(N, s, ts)):
        print(f"  t={t}: 左端={lhs:.4f}  右端={rhs:.4f}  比值={lhs/rhs:.2f}")
ts = np.linspace(0.05, 0.85, 81)
for s in (2, 3, 4):
    res = bound6(N, s, ts)
    ratios = [l / r for l, r in res]
    i = int(np.argmin(ratios))
    print(f"s={s}: 最小比值={ratios[i]:.3f} 在 t={ts[i]:.2f}"
          f"（左端={res[i][0]:.4f} 右端={res[i][1]:.4f}）")
def bound5(N, s, kind, coarse, ts_out, dt=0.002):
    HB = sum((np.eye(2**N) - op(N, [q], Z)) / 2 for q in range(N))
    HT = -sum(op(N, range(i, i + s), X) for i in range(N - s + 1))
    O = 1j * (HT @ HB - HB @ HT) if kind == "P" else HB.astype(complex)
    lam, Q = np.linalg.eigh(O)
    lab = (np.concatenate([[0], np.cumsum(np.diff(lam) > 1e-8)])
           if coarse else np.arange(2**N))
    ng = lab[-1] + 1
    w, V = np.linalg.eigh(HT)
    e0 = np.zeros(2**N); e0[0] = 1.0
    O0 = O @ e0; m0 = np.vdot(e0, O0).real
    v0 = max(np.vdot(O0, O0).real - m0**2, 0.0)
    n = int(round(max(ts_out) / dt)); rate = np.zeros(n + 1); rows = {}
    for k in range(1, n + 1):
        t = k * dt
        psi = V @ (np.exp(-1j * w * t) * (V.T @ e0))
        a, b = Q.conj().T @ psi, Q.conj().T @ (HT @ psi)
        p = np.bincount(lab, np.abs(a)**2, ng)
        dp = np.bincount(lab, 2 * (a.conj() * b).imag, ng)
        ok = p > 1e-13
        rate[k] = np.sqrt(np.sum(dp[ok]**2 / p[ok])) / 2      # sqrt(I/4)
        Opsi = O @ psi
        mt = np.vdot(psi, Opsi).real
        vt = max(np.vdot(Opsi, Opsi).real - mt**2, 0.0)
        back = V @ (np.exp(1j * w * t) * (V.T @ Opsi))        # U†OU|0>
        rows[k] = (mt - m0, vt, np.vdot(O0, back).real - mt * m0)
    rate[0] = rate[1] - (rate[2] - rate[1]) / 3
    L = np.concatenate([[0], np.cumsum((rate[1:] + rate[:-1]) / 2) * dt])
    out = []
    for t in ts_out:
        k = int(round(t / dt)); d, vt, cov = rows[k]
        nsr = (vt + v0 - 2 * cov) / d**2
        f = 2 * (cov + np.sqrt(vt * v0)) / d**2
        out.append((t, 4 * rate[k]**2, L[k], nsr, 1 / np.tan(L[k])**2 - f))
    return out

ts_out = [0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.8]
for s in (2, 3, 4):
    M = N - s + 1
    floor = 4 * sum((M - d) * (s - d)**2 for d in range(1, s)) / (s * M)**2
    for name, kind, coarse in (("功, 计算基", "W", False),
                               ("功, 按能量粗粒化", "W", True),
                               ("功率, 按本征值粗粒化", "P", True)):
        print(f"s={s} {name}" + (f"  噪声底={floor:.4f}" if kind == "P" else ""))
        for t, I, L, nsr, bd in bound5(N, s, kind, coarse, ts_out):
            flag = "" if L < np.pi / 2 else "  (L>π/2, 下界不适用)"
            print(f"  t={t}: I={I:.3f}  L={L:.4f}  NSR={nsr:.5f}  下界={bd:.5f}{flag}")
# ===== 换 N 检验式 (5)、(6) =====
ts6 = np.linspace(0.05, 0.85, 81)
ts5 = [round(0.02 * j, 2) for j in range(1, 41)]        # 0.02 … 0.80

for NN in (6, 8, 10, 12):
    for s in (2, 3, 4):
        M = NN - s + 1
        floor = 4 * sum((M - d) * (s - d)**2 for d in range(1, s)) / (s * M)**2
        print(f"--- N={NN} s={s} M={M} 噪声底={floor:.4f}", flush=True)

        # 式 (6)
        res = bound6(NN, s, ts6)
        ratios = [l / r for l, r in res]
        i = int(np.argmin(ratios))
        edge = "（在扫描边界，真正的最小值可能在范围外）" if i in (0, len(ts6) - 1) else ""
        print(f"  式(6): 最小比值={ratios[i]:.3f} 在 t={ts6[i]:.2f}{edge}", flush=True)

        # 式 (5)，按本征值粗粒化
        for name, kind in (("功率", "P"), ("功", "W")):
            out = bound5(NN, s, kind, True, ts5)         # 每行: (t, I, L, NSR, 下界)
            ins = [r for r in out if r[2] < np.pi / 2]
            outs = [r for r in out if r[2] >= np.pi / 2]
            bad = [r for r in ins if r[3] < r[4] - 1e-8]
            over = [r for r in outs if r[4] > r[3]]
            bds = [r[4] for r in ins]
            print(f"  式(5) {name}: I(0.02)={out[0][1]:.3f} (4M={4 * M})  "
                  f"下界(0.02)={out[0][4]:.5f}  "
                  f"适用范围内下界∈[{min(bds):.4f}, {max(bds):.4f}]  "
                  f"违反数={len(bad)}", flush=True)
            cross = f"t={outs[0][0]}" if outs else "0.8 之前未越过"
            first = f"，首次在 t={over[0][0]}" if over else ""
            print(f"       L 越过 π/2: {cross}；之后下界高于 NSR 的时刻数={len(over)}{first}",
                  flush=True)
