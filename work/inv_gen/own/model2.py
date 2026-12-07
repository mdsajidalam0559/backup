"""own/model2.py -- circuit-level integer model (own code; chain structure after ThemBones' FC, Apache-2.0).
NORM -> ROOT (m+1-bit root of n >> 2(10-m)) -> CENTRE delta = n - 4^(9-m) d^2 -> DIV1 non-restoring (delta<<F1)/d, D1 rows
-> DIV2 non-restoring (theta<<F2)/d, D2 rows -> HO: U = round(2^(Kp-m-1) (S(u)-1)) from P exactly, plus a truncation
offset tau (in U units, worst case +-tau tested) -> MAIN non-restoring N/d, w rows, final sign fix (floor) -> phase.
usage: model2.py m w D1 F1 D2 F2 J tau"""
import sys, math, numpy as np
from model import norm, isqrt_np, report, MAXX


def nr_div(R0, d, rows, shift0):
    """non-restoring: rows t = shift0..shift0-rows+1 on R (int64): R -= s d 2^t; quotient q = sum s 2^t' (odd form);
    returns q (signed, odd) and final remainder."""
    R = R0.copy(); q = np.zeros_like(R)
    for j in range(rows):
        t = shift0 - j
        s = np.where(R >= 0, 1, -1)
        R = R - s * (d << t)
        q = q + s * (1 << t)
    return q, R


def chain(m, w, D1, F1, D2, F2, J, tau):
    x = np.arange(1, MAXX + 1, dtype=np.int64)
    n, k = norm(x)
    Q = isqrt_np(n >> (2 * (10 - m))); d = 2 * Q + 1
    delta = n - (4 ** (9 - m)) * d * d
    # DIV1: theta ~ (delta << F1) / d, quotient digits at weights 2^(D1-1) .. 2^0
    D1 = int((np.abs(delta << F1) // d).max()).bit_length() + 1   # rows needed (D1 arg ignored -> reported)
    th, R1 = nr_div(delta << F1, d, D1, D1 - 1)
    th = th - (R1 < 0)                               # floor form (final sign)
    D2 = int((np.abs(th << F2) // d).max()).bit_length() + 1
    P, R2 = nr_div(th << F2, d, D2, D2 - 1)
    P = P - (R2 < 0)
    # u = delta / (4^(9-m) d^2) ~ P / 2^(F1 + F2 + 2(9-m))
    u = P.astype(np.float64) / 2.0 ** (F1 + F2 + 2 * (9 - m))
    S1 = np.zeros_like(u)
    for j in range(1, J + 1):
        S1 += math.comb(2 * j, j) * (-0.25) ** j * u ** j
    Kp = w + 1 + m
    res = {}
    for off in sorted({-tau, 0, tau}):
        U = np.round(S1 * 2.0 ** (Kp - (m + 1)) + off).astype(np.int64)
        N = (np.int64(1) << Kp) + (U << (m + 1))
        Y, R = nr_div(N, d, w + 1, w)               # w+1 rows: digits 2^w .. 2^0
        Y = Y - (R < 0)
        # round-to-nearest of N/d: floor + [2R >= d] (circuit: one compare at the end; modelled ideal here)
        R = np.where(R < 0, R + d, R)
        Y = Y + (2 * R >= d)
        res[off] = Y
    Pmax = int(np.abs(P).max()); thmax = int(np.abs(th).max())
    return res, k, dict(D1=D1, D2=D2, theta_bits=thmax.bit_length() + 1, P_bits=Pmax.bit_length() + 1,
                        delta_bits=int(np.abs(delta).max()).bit_length() + 1)


if __name__ == '__main__':
    m, w, D1, F1, D2, F2, J, tau = [int(a) for a in sys.argv[1:9]]
    res, k, info = chain(m, w, D1, F1, D2, F2, J, tau)
    for off, Y in res.items():
        report(f'm={m} w={w} D1={D1} F1={F1} D2={D2} F2={F2} J={J} off={off:+d} {info}', Y, k, w)
