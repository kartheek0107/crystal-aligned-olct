"""Asynchronous body-area uplink with one crystal per sensor: exact signal model and receivers.

Hub time t = 0 is the start of the first useful symbol; the beacon left the hub at t = -Ts.
A sensor whose crystal is fast by eps counts local time
    theta(t) = (1+eps)(t + Ts - zeta) - Ts        (zeta: beacon timestamp error)
and its carrier phase is 2 pi fc theta(t).  No small-eps approximation is made anywhere below.
"""
import numpy as np


class System:
    def __init__(self, fc=2.38e9, Ts=0.5, T=128e-6, Tg=11e-6, U=16, Q=16, Ns=512, eps_max=20e-6):
        self.fc, self.Ts, self.T, self.Tg, self.U, self.Q, self.Ns, self.eps_max = fc, Ts, T, Tg, U, Q, Ns, eps_max
        self.Tsym = T + 2 * Tg
        self.t = np.arange(Ns) * T / Ns                       # receive window of one symbol
        self.guard = int(np.ceil(2 * eps_max * fc * T))       # OFDMA guard between neighbouring users (bins)

    def gamma(self, k=0, adapt=True):
        """Crystal-aligned chirp rate (Hz/s); adapt=True follows the drift of symbol k."""
        return -self.fc / (self.Ts + (k * self.Tsym if adapt else 0.0))

    def bins(self, guard=0):
        step = self.Q + guard
        b = np.arange(self.U)[:, None] * step + np.arange(self.Q)[None, :]
        return b - (self.U * step - guard) // 2                # U x Q signed subcarrier indices

    def tx(self, u_bins, eps, k, gam, zeta=0.0, eps_t=None):
        """Received samples (Ns x Q) of every subcarrier of one sensor in symbol k, before the hub transform.
        eps_t: error of a separate timer crystal (default: same crystal as the carrier)."""
        et = eps if eps_t is None else eps_t
        t = self.t + k * self.Tsym
        th = (1 + et) * (t + self.Ts - zeta) - self.Ts         # timer: decides when the waveform plays
        x = th - k * self.Tsym
        if np.any(x < -self.Tg - 1e-9) or np.any(x > self.T + self.Tg + 1e-9):
            raise ValueError("timing error exceeds the guard interval")
        ph_rf = self.fc * ((1 + eps) * (t + self.Ts - zeta) - self.Ts - t)
        ph_rf -= np.round(ph_rf[0])
        base = np.exp(2j * np.pi * (ph_rf + 0.5 * gam * x ** 2))
        return base[:, None] * np.exp(2j * np.pi * np.outer(x, u_bins) / self.T)

    def rx(self, y, gam, bins, cfo=0.0):
        """Hub transform: dechirp (and optional per-user CFO removal) then FFT, read at `bins`."""
        w = np.exp(-2j * np.pi * (0.5 * gam * self.t ** 2 + cfo * self.t))
        Y = np.fft.fft(w[:, None] * y, axis=0) / self.Ns
        return Y[np.mod(bins, self.Ns)]

    def matrices(self, scheme, eps, k=0, zeta=None, eps_t=None, adapt=True):
        """Per-user lists G[v][u]: Q x Q map from sensor u's symbols to the outputs used to detect sensor v."""
        U = self.U
        zeta = np.zeros(U) if zeta is None else zeta
        guard = self.guard if scheme == "guard" else 0
        B = self.bins(guard)
        gam = {"crystal": self.gamma(k, adapt), "ocdm": self.U * self.Q / self.T ** 2}.get(scheme, 0.0)
        S = [self.tx(B[u], eps[u], k, gam, zeta[u], None if eps_t is None else eps_t[u]) for u in range(U)]
        G = np.empty((U, U, self.Q, self.Q), complex)
        if scheme in ("genie", "guard"):                       # hub knows every carrier error: one FFT per sensor
            for v in range(U):
                for u in range(U):
                    G[v, u] = self.rx(S[u], 0.0, B[v], self.fc * eps[v])
        else:                                                  # one transform for all sensors
            for u in range(U):
                Y = self.rx(S[u], gam, B.ravel())
                G[:, u] = Y.reshape(U, self.Q, self.Q)
        return G


def sir(G, amp):
    """Signal-to-interference ratio per sensor (own subcarrier vs everything else), noise-free."""
    U, Q = len(amp), G.shape[2]
    out = np.empty(U)
    for v in range(U):
        P = np.abs(G[v]) ** 2 * (amp ** 2)[:, None, None]
        d = np.trace(P[v])
        out[v] = d / (P.sum() - d)
    return out
