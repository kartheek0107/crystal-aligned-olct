# Crystal-Aligned Uplink Access with the Offset Linear Canonical Transform

Reference code for the letter *"Crystal-Aligned Uplink Access for Healthcare Body Sensors Using Offset Linear Canonical Transform"* (under review).

A body sensor's wake-up timer and its carrier run from one crystal, so its timing error and carrier frequency offset are both proportional to the same unknown error ε. Every sensor's offset therefore lies on one line of the time–frequency plane. A hub that dechirps at the rate

$$\gamma_k = -\frac{f_c}{T_k}, \qquad T_k = \text{beacon age at symbol } k,$$

maps that whole line to zero shift: all sensors stay orthogonal **without estimating any offset**.

## Contents

| File | Description |
|---|---|
| `crystal_olct.py` | Exact asynchronous uplink model (timer drift, carrier offset, clock scaling, beacon jitter), the one-transform hub receiver, OFDMA reference receivers, pilot detection, SIR and BER helpers |
| `demo.py` | One drop of 16 sensors at ±20 ppm: SIR of each receiver, and SIR along a burst |
| `tests/test_core.py` | Checks of the alignment condition, the offset-shift law and the closed-form SIR |

## Quick start

```bash
pip install -r requirements.txt
python3 demo.py
python3 tests/test_core.py
```

## Not included

The scripts for the full Monte-Carlo study, the ECG transmission experiment, the joint-MMSE baseline and the figures are not part of this release.

## Citation

The citation will be added after publication.

## License

MIT, see `LICENSE`.
