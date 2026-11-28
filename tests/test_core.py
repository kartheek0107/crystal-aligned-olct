"""Checks of the statements in the letter. Run: python3 test_obma.py"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
import crystal_olct as obma
rng = np.random.default_rng(0)
db = lambda x: 10 * np.log10(x)
# 1) aligned slope: every sensor stays on its bins, any eps, any Ts, any symbol
w = 1e9
for Ts in (0.25, 0.5):
    S = obma.System(Ts=Ts)
    for _ in range(20):
        eps = rng.uniform(-20e-6, 20e-6, 16)
        w = min(w, db(obma.sir(S.matrices("crystal", eps, int(rng.integers(0, 90))), np.ones(16))).min())
print(f"aligned slope: worst sensor SIR {w:.1f} dB"); assert w > 40
# 2) the shift of one sensor equals (eps fc + gamma eps Ts) T bins for any gamma (offset-shift law)
S = obma.System(); worst = 0
for _ in range(50):
    e, g = rng.uniform(-20e-6, 20e-6), rng.uniform(-2, 2) * S.fc / S.Ts
    y = S.tx(np.array([0]), e, 0, g)[:, 0] * np.exp(-1j * np.pi * g * S.t ** 2)
    f = np.polyfit(S.t, np.unwrap(np.angle(y)), 1)[0] / (2 * np.pi) * S.T
    worst = max(worst, abs(f - (e * S.fc + g * e * S.Ts) * S.T))
print(f"offset-shift law: worst error {worst:.2e} bins"); assert worst < 5e-3
# 3) full lattice: common residual delta gives SIR sinc^2/(1-sinc^2) (middle sensors)
for d in (0.02, 0.1, 0.3):
    e = np.zeros(16); G = S.matrices("crystal", e, eps_t=e - d / (S.fc * S.T))
    s = np.median(obma.sir(G, np.ones(16))); th = np.sinc(d) ** 2 / (1 - np.sinc(d) ** 2)
    print(f"delta={d}: simulated {db(s):.2f} dB, formula {db(th):.2f} dB"); assert abs(db(s / th)) < 0.6
# 4) crystal drift during Ts (0.1 ppm/s) moves the bin by fc*e1*Ts*T/2
print(f"drift 0.1 ppm/s: {S.fc*0.1e-6*S.Ts*S.T/2:.4f} bins")
