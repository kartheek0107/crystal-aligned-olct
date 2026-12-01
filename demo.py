"""Minimal demo: one drop of 16 asynchronous body sensors (+-20 ppm crystals).

Prints the signal-to-interference ratio (SIR) of each receiver, then the SIR along a burst
with the slope following the beacon age and with a fixed slope.
    python3 demo.py
"""
import numpy as np
import crystal_olct as co

S = co.System()
rng = np.random.default_rng(1)
eps = rng.uniform(-S.eps_max, S.eps_max, S.U)          # one unknown crystal error per sensor
ones = np.ones(S.U)
db = lambda x: 10 * np.log10(x)

print(f"aligned chirp rate gamma = {S.gamma():.3e} Hz/s, sweep {abs(S.gamma()) * S.T / 1e6:.2f} MHz")
print("mean SIR over 16 sensors (no offset is estimated by the proposed hub):")
for name, label in [("crystal", "proposed (crystal-aligned OLCT)"), ("guard", "OFDMA + guards, CFO known"),
                    ("genie", "OFDMA, CFO known"), ("ofdma", "OFDMA")]:
    print(f"  {label:34s} {np.mean(db(co.sir(S.matrices(name, eps), ones))):7.1f} dB")

print("SIR along a burst (symbol k):")
for k in (0, 40, 80):
    a = np.mean(db(co.sir(S.matrices("crystal", eps, k, adapt=True), ones)))
    f = np.mean(db(co.sir(S.matrices("crystal", eps, k, adapt=False), ones)))
    print(f"  k={k:2d}: slope follows drift {a:5.1f} dB | fixed slope {f:5.1f} dB")
