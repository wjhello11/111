import numpy as np
from functools import reduce
from math import factorial

def build(N, blocks, d, delta, g=1.0, w0=1.0):
    s = len(blocks[0]); wc = s * w0 + delta
    sp = np.array([[0, 0], [1, 0.]]); nq = np.diag([0., 1.]); I2 = np.eye(2)
    qop = lambda sites, mat: reduce(np.kron, [mat if q in sites else I2 for q in range(N)])
    a = np.diag(np.sqrt(np.arange(1, d)), 1)
    Bd = sum(qop(b, sp) for b in blocks)
    HB = w0 * np.kron(np.eye(d), sum(qop([q], nq) for q in range(N)))
    H = wc * np.kron(a.T @ a, np.eye(2**N)) + HB + g * (np.kron(a, Bd) + np.kron(a.T, Bd.T))
    return H, 1j * (H @ HB - HB @ H)

def floor_num(N, blocks, cav, t, delta=0.0, d=40):
    """cav: [(概率, 腔模态矢量), ...]，纯态时只有一项"""
    H, P = build(N, blocks, d, delta)
    w, V = np.linalg.eigh(H)
    m1 = m2 = 0.0
    for p, vec in cav:
        psi = np.zeros(d * 2**N); psi[::2**N] = vec          # 腔模态 ⊗ 电池基态
        phi = V @ (np.exp(-1j * w * t) * (V.T @ psi))
        D = V @ (np.exp(1j * w * t) * (V.T @ (P @ phi))) - P @ psi
        m1 += p * np.vdot(psi, D).real; m2 += p * np.vdot(D, D).real
    return (m2 - m1**2) / m1**2

d = 40
fock = lambda n: [(1.0, np.eye(d)[n])]
def coherent(nbar):
    v = np.array([np.sqrt(np.exp(-nbar) * nbar**k / factorial(k)) for k in range(d)])
    return [(1.0, v / np.linalg.norm(v))]
thermal = lambda nbar: [((nbar / (1 + nbar))**k / (1 + nbar), np.eye(d)[k]) for k in range(26)]

chain4 = [(0, 1), (1, 2), (2, 3)]        # 重叠链, M=3
dimer4 = [(0, 1), (2, 3)]                # 不相交块, M=2
cases = [("Fock n=5, 共振, 链",       chain4, fock(5),     0.0, 0.0),
         ("相干 <n>=4, 共振, 链",     chain4, coherent(4), 0.0, 0.25),
         ("相干 <n>=4, 共振, 二体块", dimer4, coherent(4), 0.0, 0.25),
         ("热态 <n>=1, 共振, 链",     chain4, thermal(1),  0.0, 2.0),
         ("Fock n=5, Δ=2, 链",        chain4, fock(5),     2.0, 4 / (4 * 3 * 5)),
         ("相干 <n>=4, Δ=2, 链",      chain4, coherent(4), 2.0, 0.25 + 4 / (4 * 3 * 4))]
for name, blocks, cav, delta, pred in cases:
    vals = [floor_num(4, blocks, cav, t, delta) for t in (0.002, 0.005, 0.01)]
    print(f"{name}: 预测={pred:.5f}  t=0.002/0.005/0.01处=" + " ".join(f"{v:.5f}" for v in vals))
