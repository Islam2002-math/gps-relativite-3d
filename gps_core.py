#!/usr/bin/env python3
"""
GPS en 3D : constellation en orbite, trilatération, horloges et relativité.
Modèle simplifié et pédagogique :
 - 24 satellites sur 6 plans orbitaux circulaires (a = 26 559,7 km, inclinaison 55°)
 - Terre sphérique de rayon 6371 km, en rotation
 - pseudodistance = distance géométrique + c·(biais d'horloge du récepteur) + bruit

Usage : python gps_core.py        (auto-tests)
"""
import math

import numpy as np

MU = 3.986004418e14          # m^3/s^2
C = 299792458.0              # m/s
RE = 6371e3                  # m
A_GPS = 26559.7e3            # m (rayon orbital nominal)
INCL = math.radians(55.0)
OMEGA_E = 7.2921159e-5       # rad/s (rotation de la Terre)
LAT = math.radians(36.75)    # récepteur : Alger
LON = math.radians(3.06)
ELEV_MIN = math.radians(10.0)
N_PLANES, PER_PLANE = 6, 4
MEAN_MOTION = math.sqrt(MU / A_GPS ** 3)
PERIOD = 2 * math.pi / MEAN_MOTION


def sat_positions(t):
    """Positions ECI (m) des 24 satellites à l'instant t (s). Retourne (positions (24,3), plan (24,))."""
    pos, plane = [], []
    for p in range(N_PLANES):
        raan = math.radians(60 * p)
        for k in range(PER_PLANE):
            u = math.radians(90 * k + 15 * p) + MEAN_MOTION * t
            x, y = A_GPS * math.cos(u), A_GPS * math.sin(u)
            y2, z2 = y * math.cos(INCL), y * math.sin(INCL)
            X = x * math.cos(raan) - y2 * math.sin(raan)
            Y = x * math.sin(raan) + y2 * math.cos(raan)
            pos.append((X, Y, z2))
            plane.append(p)
    return np.array(pos), np.array(plane)


def orbit_ring(p, n=240):
    raan = math.radians(60 * p)
    u = np.linspace(0, 2 * math.pi, n)
    x, y = A_GPS * np.cos(u), A_GPS * np.sin(u)
    y2, z2 = y * math.cos(INCL), y * math.sin(INCL)
    return np.c_[x * math.cos(raan) - y2 * math.sin(raan), x * math.sin(raan) + y2 * math.cos(raan), z2]


def receiver_eci(t, lat=LAT, lon=LON):
    th = lon + OMEGA_E * t
    return RE * np.array([math.cos(lat) * math.cos(th), math.cos(lat) * math.sin(th), math.sin(lat)])


def visible(t, rec=None):
    rec = receiver_eci(t) if rec is None else rec
    S, _ = sat_positions(t)
    d = S - rec
    up = rec / np.linalg.norm(rec)
    elev = np.arcsin((d @ up) / np.linalg.norm(d, axis=1))
    return np.where(elev >= ELEV_MIN)[0], elev


def solve(sats, rho, iters=8):
    """Gauss-Newton sur (x, y, z, c·b) depuis le centre de la Terre. Retourne l'historique."""
    x = np.zeros(3)
    b = 0.0
    hist = [(x.copy(), b)]
    Q = None
    for _ in range(iters):
        d = sats - x
        r = np.linalg.norm(d, axis=1)
        res = rho - (r + b)
        J = np.hstack([-d / r[:, None], np.ones((len(r), 1))])
        dx = np.linalg.lstsq(J, res, rcond=None)[0]
        x = x + dx[:3]
        b = b + dx[3]
        hist.append((x.copy(), b))
        Q = np.linalg.inv(J.T @ J)
    return x, b, hist, Q


def make_obs(t, idx, sigma=5.0, clock_bias_s=1e-4, rng=None, extra_clock_ns=None):
    rec = receiver_eci(t)
    S, _ = sat_positions(t)
    S = S[idx]
    rho = np.linalg.norm(S - rec, axis=1) + C * clock_bias_s
    if sigma:
        rho = rho + (rng or np.random.default_rng(0)).normal(0, sigma, len(rho))
    if extra_clock_ns is not None:  # erreur d'horloge sur le 1er satellite visible
        rho = rho.copy()
        rho[0] += C * extra_clock_ns * 1e-9
    return rec, S, rho


def relativity():
    gr = (MU / C ** 2) * (1 / RE - 1 / A_GPS) * 86400   # effet gravitationnel (s/jour), horloge satellite plus rapide
    v = math.sqrt(MU / A_GPS)
    sr = -(v ** 2) / (2 * C ** 2) * 86400               # effet de vitesse (s/jour), horloge satellite plus lente
    net = gr + sr
    return gr, sr, net, net * C


def pick_time():
    """Premier instant (pas de 5 min, sur 12 h) avec au moins 8 satellites visibles."""
    best = (0, 0)
    for t in np.arange(0, 12 * 3600, 300):
        n = len(visible(t)[0])
        if n >= 8:
            return float(t), n
        if n > best[1]:
            best = (float(t), n)
    return best


def selftest():
    lines = []
    alt = (A_GPS - RE) / 1e3
    lines.append("1. Constellation nominale : 24 satellites, 6 plans à 55°, a = 26 559,7 km")
    lines.append(f"   - altitude ≈ {alt:,.0f} km, période orbitale = {PERIOD / 3600:.3f} h = {int(PERIOD // 3600)} h {int(round((PERIOD % 3600) / 60))} min".replace(",", " "))

    # 2. Visibilité sur 24 h
    ts = np.arange(0, 24 * 3600, 300)
    nv = np.array([len(visible(t)[0]) for t in ts])
    lines.append(f"2. Satellites visibles (élévation ≥ 10°) depuis Alger, échantillon toutes les 5 min sur 24 h : "
                 f"min {nv.min()}, moyenne {nv.mean():.1f}, max {nv.max()} ; au moins 4 visibles : {100 * np.mean(nv >= 4):.1f} % du temps")
    assert nv.min() >= 4

    # 3. Sans bruit, la trilatération retrouve la position exacte
    t0, n0 = pick_time()
    idx, _ = visible(t0)
    rec, S, rho = make_obs(t0, idx, sigma=0.0)
    x, b, hist, Q = solve(S, rho)
    err0 = np.linalg.norm(x - rec)
    assert err0 < 1e-6 and abs(b - C * 1e-4) < 1e-6
    lines.append(f"3. Trilatération sans bruit (t = {t0 / 3600:.2f} h, {len(idx)} satellites, biais d'horloge 100 µs = 30 km) :")
    lines.append(f"   - départ au centre de la Terre ({np.linalg.norm(rec) / 1e3:.0f} km de la vraie position), erreur finale {err0:.1e} m, biais retrouvé exact")

    # 4. Monte Carlo avec bruit de 5 m
    rng = np.random.default_rng(1)
    errs, pdops = [], []
    for t in rng.uniform(0, 24 * 3600, 600):
        idx, _ = visible(t)
        for _ in range(3):
            rec, S, rho = make_obs(t, idx, sigma=5.0, rng=rng)
            x, b, _, Q = solve(S, rho)
            errs.append(np.linalg.norm(x - rec))
            pdops.append(math.sqrt(Q[0, 0] + Q[1, 1] + Q[2, 2]))
    errs, pdops = np.array(errs), np.array(pdops)
    lines.append("4. Bruit gaussien de 5 m sur chaque pseudodistance (1800 tirages, instants aléatoires sur 24 h) :")
    lines.append(f"   - erreur de position 3D : médiane {np.median(errs):.1f} m, RMS {np.sqrt(np.mean(errs ** 2)):.1f} m, "
                 f"95e centile {np.percentile(errs, 95):.1f} m ; PDOP médian {np.median(pdops):.2f}")

    # 5. Une erreur d'horloge sur un seul satellite
    lines.append("5. Erreur d'horloge sur un seul satellite (bruit nul), erreur de position 3D moyenne sur 200 instants :")
    rng = np.random.default_rng(2)
    for ns in (1, 10, 100, 1000):
        e = []
        for t in rng.uniform(0, 24 * 3600, 200):
            idx, _ = visible(t)
            rec, S, rho = make_obs(t, idx, sigma=0.0, extra_clock_ns=ns)
            x, b, _, _ = solve(S, rho)
            e.append(np.linalg.norm(x - rec))
        lines.append(f"   - {ns:>4} ns (= {C * ns * 1e-9:.2f} m de distance) : {np.mean(e):.2f} m")

    # 6. Relativité
    gr, sr, net, km = relativity()
    lines.append("6. Relativité (horloge de bord comparée à une horloge au sol, Terre sphérique, rotation négligée) :")
    lines.append(f"   - gravitation (relativité générale) : {gr * 1e6:+.1f} µs/jour ; vitesse (relativité restreinte) : {sr * 1e6:+.1f} µs/jour ; net : {net * 1e6:+.1f} µs/jour")
    lines.append(f"   - c × {net * 1e6:.1f} µs = {km / 1e3:.1f} km de distance par jour si on ne corrigeait pas ; décalage de fréquence {net / 86400:.2e} (fraction)")
    return lines


if __name__ == "__main__":
    print("\n".join(selftest()))
