import numpy as np
from scipy.linalg import eigh

sp = np.array([[0., 0.], [1., 0.]])   # 升算符，基矢顺序 (下, 上)
nn = np.diag([0., 1.])
sx = sp + sp.T

def site(o, i, N):
    out = np.array([[1.0]])
    for j in range(N):
        out = np.kron(out, o if j == i else np.eye(2))
    return out

def build(N, edges, kind, g=1.0, w=1.0):
    """edges: [(i, j, 权重)]; kind: 'xx' 或 'pair'"""
    HB = w * sum(site(nn, i, N) for i in range(N))
    HT = np.zeros((2**N, 2**N))
    for i, j, c in edges:
        if kind == 'xx':
            HT += g * c * site(sx, i, N) @ site(sx, j, N)
        else:
            B = site(sp, i, N) @ site(sp, j, N)
            HT += g * c * (B + B.T)
    psi = np.zeros(2**N); psi[0] = 1.0
    return HT, HB, psi

def floor(HT, HB, psi):
    C = HT @ HB - HB @ HT
    A = -(HT @ C - C @ HT)
    v = A @ psi
    mean = psi @ v
    return (v @ v - mean**2) / mean**2, mean

def scan(HT, HB, psi, ts):
    E, V = eigh(HT)
    P0 = 1j * (HT @ HB - HB @ HT)
    rows = []
    for t in ts:
        U = (V * np.exp(-1j * E * t)) @ V.T
        phi = U @ psi
        d = U.conj().T @ (P0 @ phi) - P0 @ psi      # (P_t - P_0)|psi>
        mean = np.vdot(psi, d).real
        var = np.vdot(d, d).real - mean**2
        rows.append((t, np.vdot(phi, HB @ phi).real, mean,
                     var / mean**2 if abs(mean) > 1e-12 else np.nan))
    return np.array(rows), E.max() - E.min()

chain = lambda N: [(i, i + 1, 1.0) for i in range(N - 1)]

# 检验 A：噪声底
for N in (3, 10):
    for kind in ('xx', 'pair'):
        f, a = floor(*build(N, chain(N), kind))
        print(f"N={N} {kind:4s} floor={f:.6f}  a={a:.4f}")
print("预期: N=3 xx 0.25; N=10 xx", 8 / 81, "; pair 均为 0; 同 N 的 a 相同")

# 检验 B：N=3 pair 链应等于 tan^2(sqrt(2) t)
ts = np.linspace(0.02, 1.0, 6)
r, _ = scan(*build(3, chain(3), 'pair'), ts)
print(np.c_[ts, r[:, 3], np.tan(np.sqrt(2) * ts)**2])

# 检验 C：N=10 两条链的全程对比
ts = np.linspace(0.01, 3.0, 300)
for kind in ('xx', 'pair'):
    r, width = scan(*build(10, chain(10), kind), ts)
    np.savetxt(f"scan_{kind}.txt", r, header="t  E  <dP>  NSR")
    print(kind, "谱宽 =", width, " 最大能量 =", r[:, 1].max())
ts = np.linspace(0.01, 3.0, 300)
for kind in ('xx', 'pair'):
    r, width = scan(*build(10, chain(10), kind), ts)
    k = r[:, 1].argmax()
    print(f"{kind}: 谱宽={width:.4f}  t=0.01处NSR={r[0,3]:.6f}  "
          f"最大能量={r[k,1]:.4f} (t={r[k,0]:.3f})")
    for frac in (0.25, 0.5, 0.75, 0.95):
        j = np.argmax(r[:, 1] >= frac * r[k, 1])
        print(f"   能量达到峰值的{int(frac*100)}%: t={r[j,0]:.3f}  NSR={r[j,3]:.4f}")
def report(label, N, edges):
    ts = np.linspace(0.01, 3.0, 300)
    r, width = scan(*build(N, edges, 'pair'), ts)
    k = r[:, 1].argmax()
    j = np.argmax(r[:, 1] >= 0.5 * r[k, 1])
    print(f"{label}: 谱宽={width:.3f}  t²系数={r[0,3]/1e-4:.3f}  "
          f"峰值能量={r[k,1]:.3f}/{N} (t={r[k,0]:.2f})  50%处NSR={r[j,3]:.4f}")

for N in (4, 6, 8, 10):
    report(f"pair链 N={N}", N, chain(N))

dimers = [(i, i + 1, 1.0) for i in range(0, 10, 2)]
report("不相交二体块 N=10", 10, dimers)
print("二体块预期: t²系数 0.2, 峰值能量 10 (t=1.57), 50%处NSR 0.2")
