"""Asynchronous body-area uplink with one crystal per sensor: exact signal model and receivers.

Hub time t = 0 is the start of the first useful symbol; the beacon left the hub at t = -Ts.
A sensor whose crystal is fast by eps counts local time
    theta(t) = (1+eps)(t + Ts) - Ts
and its carrier phase is 2 pi fc theta(t).  No small-eps approximation is made anywhere below.
"""
import numpy as np


class System:
    def __init__(self, fc=2.38e9, Ts=0.5, T=128e-6, Tg=11e-6, U=16, Q=16, Ns=512, eps_max=20e-6):
        self.fc, self.Ts, self.T, self.Tg, self.U, self.Q, self.Ns, self.eps_max = fc, Ts, T, Tg, U, Q, Ns, eps_max
        self.Tsym = T + 2 * Tg
        self.t = np.arange(Ns) * T / Ns                       # receive window of one symbol
