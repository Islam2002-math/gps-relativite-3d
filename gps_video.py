#!/usr/bin/env python3
"""
Vidéo 3D : le GPS dans l'espace.
 1. La constellation en orbite (24 satellites, 6 plans) autour de la Terre en rotation
 2. Trilatération depuis Alger : 4 inconnues, Gauss-Newton depuis le centre de la Terre
 3. Les horloges : relativité et erreur d'horloge d'un satellite
 4. Bilan et limites

Usage : python gps_video.py            (tout)
        python gps_video.py stats      (calcule results/stats.json)
        python gps_video.py part 1..4
        python gps_video.py finish
"""
import json
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter, FuncAnimation

import coast
import gps_core as G

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT, exist_ok=True)
STATS = os.path.join(OUT, "stats.json")
COAST_PATH = os.environ.get("GPS_GEOJSON")  # GeoJSON optionnel (par exemple Natural Earth) pour de vraies côtes
BG = "#04060c"
PAL = ["#ff6b6b", "#ffd166", "#06d6a0", "#4cc9f0", "#b794f6", "#ff9f68"]
A_R = G.A_GPS / G.RE


def fr(x, d=1):
    return f"{x:.{d}f}".replace(".", ",")


def fmt_dist(m):
    if m >= 1e4:
        return f"{m / 1e3:.0f} km".replace(",", " ")
    if m >= 1e3:
        return fr(m / 1e3, 1) + " km"
    if m >= 10:
        return f"{m:.0f} m"
    return fr(m, 1) + " m"


def compute_stats():
    t0, n0 = G.pick_time()
    idx, _ = G.visible(t0)
    rng = np.random.default_rng(11)
    rec, S, rho = G.make_obs(t0, idx, sigma=5.0, rng=rng)
    x, b, hist, Q = G.solve(S, rho)
    ts = np.arange(0, 24 * 3600, 300)
    nv = np.array([len(G.visible(t)[0]) for t in ts])
    rng = np.random.default_rng(1)
    errs, pdops = [], []
    for t in rng.uniform(0, 24 * 3600, 300):
        ii, _ = G.visible(t)
        for _ in range(3):
            r_, S_, rho_ = G.make_obs(t, ii, sigma=5.0, rng=rng)
            x_, b_, _, Q_ = G.solve(S_, rho_)
            errs.append(np.linalg.norm(x_ - r_))
            pdops.append(math.sqrt(Q_[0, 0] + Q_[1, 1] + Q_[2, 2]))
    errs = np.array(errs)
    st = {"t0": t0, "n0": int(len(idx)), "nv_min": int(nv.min()), "nv_max": int(nv.max()), "nv_mean": float(nv.mean()),
          "err_median": float(np.median(errs)), "err_rms": float(np.sqrt(np.mean(errs ** 2))),
          "pdop_median": float(np.median(pdops)),
          "final_err_demo": float(np.linalg.norm(x - rec)), "pdop_demo": float(math.sqrt(Q[0, 0] + Q[1, 1] + Q[2, 2]))}
    json.dump(st, open(STATS, "w"), indent=1)
    return st


def clock_curve():
    rng = np.random.default_rng(2)
    nsl = [0.1, 1, 10, 100, 1000, 10000]
    out = []
    for ns in nsl:
        e = []
        for t in rng.uniform(0, 24 * 3600, 120):
            idx, _ = G.visible(t)
            rec, S, rho = G.make_obs(t, idx, sigma=0.0, extra_clock_ns=ns)
            x, b, _, _ = G.solve(S, rho)
            e.append(np.linalg.norm(x - rec))
        out.append(float(np.mean(e)))
    return nsl, out


def behind(P, c):
    s = P @ c
    perp = np.linalg.norm(P - s[:, None] * c[None, :], axis=1)
    return (s < 0) & (perp < 1.0)


def cam_dir(elev, azim):
    e, a = math.radians(elev), math.radians(azim)
    return np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])


def make_video(path, part):
    st = json.load(open(STATS)) if os.path.exists(STATS) else compute_stats()
    t0 = st["t0"]
    frames = []
    if part == "1":
        frames = [("S1", i) for i in range(170)]
    elif part == "2":
        frames = [("S2", i) for i in range(70 + 9 * 12 + 30)]
    elif part == "3":
        frames = [("S3", i) for i in range(150)]
    else:
        frames = [("S4", i) for i in range(80)]

    fig = plt.figure(figsize=(10, 7.2), dpi=100, facecolor=BG)
    # étoiles
    bgax = fig.add_axes([0, 0, 1, 1], zorder=-5)
    bgax.set_facecolor(BG)
    bgax.axis("off")
    rs = np.random.default_rng(3)
    bgax.scatter(rs.uniform(0, 1, 260), rs.uniform(0, 1, 260), s=rs.uniform(0.3, 3.0, 260), color="white",
                 alpha=0.65, linewidths=0)
    bgax.set_xlim(0, 1)
    bgax.set_ylim(0, 1)

    title_t = fig.text(0.5, 0.955, "", ha="center", va="center", fontsize=12, weight="bold", color="white")
    info_t = fig.text(0.045, 0.115, "", ha="left", va="top", fontsize=10.5, color="#cfd8e8", linespacing=1.6,
                      bbox=dict(facecolor=BG, alpha=0.78, edgecolor="none", pad=5))

    # --- axes 2D (scène 3 et 4) ---
    def style2d(a):
        a.set_facecolor("#0b1020")
        for sp in a.spines.values():
            sp.set_color("#6b7a99")
        a.tick_params(colors="#cfd8e8", labelsize=8)
        a.xaxis.label.set_color("#cfd8e8")
        a.yaxis.label.set_color("#cfd8e8")
        a.title.set_color("#e8eefc")

    axl = fig.add_axes([0.08, 0.30, 0.36, 0.55])
    axr = fig.add_axes([0.56, 0.30, 0.38, 0.55])
    axo = fig.add_axes([0, 0, 1, 1])
    axo.axis("off")
    axo.set_xlim(0, 1)
    axo.set_ylim(0, 1)
    axin = fig.add_axes([0.69, 0.20, 0.27, 0.19], zorder=30)
    style2d(axl)
    style2d(axr)
    style2d(axin)

    # --- scène 3D (scènes 1 et 2) ---
    ax3 = fig.add_axes([0.0, 0.12, 1.0, 0.80], projection="3d", facecolor=BG)
    ax3.computed_zorder = False
    ax3.patch.set_alpha(0.0)
    ax3.set_axis_off()
    lim = 4.5
    ax3.set_xlim(-lim, lim)
    ax3.set_ylim(-lim, lim)
    ax3.set_zlim(-lim, lim)
    ax3.set_box_aspect((1, 1, 1), zoom=1.68)
    if part in ("1", "2"):
        nu, nv = 121, 61
        u = np.linspace(-math.pi, math.pi, nu)   # longitude -180..180 (repère terrestre : la carte est fixe)
        v = np.linspace(0, math.pi, nv)          # colatitude
        X = np.outer(np.cos(u), np.sin(v))
        Y = np.outer(np.sin(u), np.sin(v))
        Z = np.outer(np.ones_like(u), np.cos(v))
        lon_c = np.degrees((u[:-1] + u[1:]) / 2)[:, None] * np.ones((1, nv - 1))
        lat_c = 90 - np.degrees((v[:-1] + v[1:]) / 2)[None, :] * np.ones((nu - 1, 1))
        polys_land, polys_water = coast.load_polygons(COAST_PATH)
        land = coast.land_mask(lon_c, lat_c, polys_land, polys_water)
        ice = land & ((lat_c < -66) | ((lat_c > 60) & (lon_c > -75) & (lon_c < -10)))
        Xc, Yc, Zc = [(A[:-1, :-1] + A[1:, 1:]) / 2 for A in (X, Y, Z)]
        Lg = np.array([0.75, 0.30, 0.55])
        Lg /= np.linalg.norm(Lg)
        lam = np.clip(Xc * Lg[0] + Yc * Lg[1] + Zc * Lg[2], 0, 1)
        shade = 0.38 + 0.62 * lam
        col = np.empty(lon_c.shape + (3,))
        col[:] = (0.07, 0.27, 0.62)
        col[land] = (0.28, 0.56, 0.27)
        col[ice] = (0.93, 0.96, 1.0)
        fc = np.ones((nu, nv, 4))
        fc[:-1, :-1, :3] = col * shade[..., None]
        ax3.plot_surface(X, Y, Z, facecolors=fc, shade=False, linewidth=0, antialiased=False, rstride=1, cstride=1, zorder=1)
        # lignes de côte (repère terrestre), densifiées pour suivre la sphère
        def dense(poly, step=1.5):
            a = np.array(poly + [poly[0]], float)
            out = [a[0]]
            for p0, p1 in zip(a[:-1], a[1:]):
                n = max(1, int(np.ceil(np.max(np.abs(p1 - p0)) / step)))
                for k in range(1, n + 1):
                    out.append(p0 + (p1 - p0) * k / n)
            out = np.array(out)
            lo, la = np.radians(out[:, 0]), np.radians(out[:, 1])
            return 1.004 * np.c_[np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)]
        coast_pts = [dense(pl[:-2] if len(pl) > 0 and pl[-1] == (-180, -90) else pl) for pl in polys_land + polys_water]
        coast_lines = [ax3.plot([], [], [], "-", color="#eaf6ff", lw=0.7, alpha=0.85, zorder=3)[0] for _ in coast_pts]
        # parallèles et méridiens
        lat_p = [-60, -30, 0, 30, 60]
        par_pts = []
        for la in lat_p:
            th = np.linspace(0, 2 * math.pi, 120)
            par_pts.append(np.c_[np.cos(math.radians(la)) * np.cos(th), np.cos(math.radians(la)) * np.sin(th),
                                 np.full_like(th, math.sin(math.radians(la)))])
        par_lines = [ax3.plot([], [], [], "-", color="#a9c4ff", lw=0.6, alpha=0.55, zorder=3)[0] for _ in lat_p]
        lon_m = list(range(0, 360, 30))
        la_arr = np.radians(np.linspace(-90, 90, 90))
        mer_lines = [ax3.plot([], [], [], "-", color="#a9c4ff", lw=0.6, alpha=0.55, zorder=3)[0] for _ in lon_m]
        rings = [G.orbit_ring(p) / G.RE for p in range(6)]
        ring_lines = [ax3.plot([], [], [], "-", color=PAL[p], lw=1.1, alpha=0.55, zorder=4)[0] for p in range(6)]
        sat_lines = [ax3.plot([], [], [], "o", ms=6, color=PAL[p], mec="white", mew=0.5, ls="none", zorder=8)[0] for p in range(6)]
        sat_hi = ax3.plot([], [], [], "o", ms=11, mfc="none", mec="#ffd54d", mew=2, ls="none", zorder=9)[0]
        rec_pt = ax3.plot([], [], [], "o", ms=8, color="#ff4d4d", mec="white", mew=1, ls="none", zorder=12)[0]
        rec_txt = ax3.text(0, 0, 0, "Alger", color="white", fontsize=10, weight="bold", zorder=13)
        beams = [ax3.plot([], [], [], "-", color="#ffd54d", lw=1.3, alpha=0.9, zorder=7)[0] for _ in range(24)]
        est_pt = ax3.plot([], [], [], "X", ms=12, color="#00e5ff", mec="white", mew=1, ls="none", zorder=14)[0]
        sat_plane = G.sat_positions(0)[1]
        for _ln in ring_lines + sat_lines + beams + coast_lines + par_lines + mer_lines + [sat_hi, rec_pt, est_pt]:
            _ln.set_clip_on(False)

    def to_ecef(P, t):
        th = G.OMEGA_E * t
        ct, st_ = math.cos(th), math.sin(th)
        return P @ np.array([[ct, st_, 0], [-st_, ct, 0], [0, 0, 1]]).T

    def draw_scene(t, elev, azim, theta_rot=None):
        ax3.view_init(elev=elev, azim=azim)
        c = cam_dir(elev, azim)
        th = 0.0
        for ln, pts in zip(coast_lines, coast_pts):
            P = pts.copy()
            P[(P @ c) < 0] = np.nan
            ln.set_data_3d(P[:, 0], P[:, 1], P[:, 2])
        for la, ln, pts in zip(lat_p, par_lines, par_pts):
            P = pts.copy()
            m = behind(P, c) | ((P @ c) < 0)
            P[m] = np.nan
            ln.set_data_3d(P[:, 0], P[:, 1], P[:, 2])
        for ln, lon in zip(mer_lines, lon_m):
            a = math.radians(lon) + th
            P = np.c_[np.cos(la_arr) * math.cos(a), np.cos(la_arr) * math.sin(a), np.sin(la_arr)]
            P[(P @ c) < 0] = np.nan
            ln.set_data_3d(P[:, 0], P[:, 1], P[:, 2])
        for p in range(6):
            R_ = to_ecef(rings[p], t)
            R_[behind(R_, c)] = np.nan
            ring_lines[p].set_data_3d(R_[:, 0], R_[:, 1], R_[:, 2])
        S, _ = G.sat_positions(t)
        S = to_ecef(S, t) / G.RE
        occl = behind(S, c)
        for p in range(6):
            m = (sat_plane == p) & ~occl
            sat_lines[p].set_data_3d(S[m, 0], S[m, 1], S[m, 2])
        rec = G.receiver_eci(0.0) / G.RE   # repère terrestre : le récepteur est fixe
        vis_rec = (rec @ c) > 0
        if vis_rec:
            rec_pt.set_data_3d([rec[0]], [rec[1]], [rec[2]])
            rec_txt.set_position_3d((rec[0] * 1.12, rec[1] * 1.12, rec[2] * 1.12))
            rec_txt.set_visible(True)
        else:
            rec_pt.set_data_3d([], [], [])
            rec_txt.set_visible(False)
        return S, rec, occl, vis_rec

    # ------------------------------------------------------------------ données scène 2
    if part == "2":
        idx2, _ = G.visible(t0)
        rng = np.random.default_rng(11)
        rec_true, S2, rho2 = G.make_obs(t0, idx2, sigma=5.0, rng=rng)
        x_fin, b_fin, hist, Qd = G.solve(S2, rho2)
        errs_it = [float(np.linalg.norm(h[0] - rec_true)) for h in hist]
        az0 = math.degrees(G.LON)

    def vis(kind):
        ax3.set_visible(kind in ("S1", "S2"))
        axin.set_visible(kind == "S2")
        axl.set_visible(kind == "S3")
        axr.set_visible(kind == "S3")
        axo.set_visible(kind == "S4")
        info_t.set_visible(kind in ("S1", "S2", "S3"))

    nsl, ncurve = clock_curve() if part == "3" else ([], [])
    gr_, sr_, net_, km_ = G.relativity()

    def update(f):
        kind, i = frames[f]
        vis(kind)
        title, info = "", ""
        info_t.set_position((0.045, 0.17 if kind == "S3" else 0.115))
        if kind == "S1":
            t = i / (len([1 for k_, _ in frames]) - 1) * 43200
            S, rec, occl, vr = draw_scene(t, 22, -48 + 0.72 * i)
            for b_ in beams:
                b_.set_data_3d([], [], [])
            sat_hi.set_data_3d([], [], [])
            est_pt.set_data_3d([], [], [])
            idx, _ = G.visible(t)
            h, m = int(t // 3600), int((t % 3600) // 60)
            title = f"Constellation GPS : 24 satellites sur 6 plans à 55°, 20 189 km d'altitude  |  t = {h:02d} h {m:02d}"
            info = ("Chaque satellite fait le tour de la Terre en 11 h 58 min ; la Terre tourne dessous.\n"
                    f"Satellites au-dessus de l'horizon d'Alger (élévation ≥ 10°) : {len(idx)}   "
                    f"(entre {st['nv_min']} et {st['nv_max']} sur 24 h dans cette simulation).\n"
                    "Constellation idéalisée (orbites circulaires). Contours des continents simplifiés, dessinés à la main.")
        elif kind == "S2":
            elev = 26
            azim = az0 - 28 + 0.12 * i
            q = min(1.0, max(0.0, (i - 25) / 55))
            ax3.set_box_aspect((1, 1, 1), zoom=1.68 + (2.9 - 1.68) * q * q * (3 - 2 * q))
            S, rec, occl, vr = draw_scene(t0, elev, azim)
            c = cam_dir(elev, azim)
            n = len(idx2)
            beam_n = 0
            if i < 30:
                phase = 0
            elif i < 70:
                phase = 1
                beam_n = min(n, 1 + (i - 30) // 4)
            else:
                phase = 2
                beam_n = n
            hi = [j for j in idx2 if not occl[j]]
            if phase >= 0:
                P = S[idx2]
                P = P[~occl[idx2]]
                sat_hi.set_data_3d(P[:, 0], P[:, 1], P[:, 2])
            for k, b_ in enumerate(beams):
                if k < beam_n and vr:
                    s_ = S[idx2[k]]
                    b_.set_data_3d([rec[0], s_[0]], [rec[1], s_[1]], [rec[2], s_[2]])
                else:
                    b_.set_data_3d([], [], [])
            axin.clear()
            style2d(axin)
            est_pt.set_data_3d([], [], [])
            if phase < 2:
                title = f"Trilatération depuis Alger  |  {n} satellites au-dessus de l'horizon"
                if phase == 0:
                    info = (f"{n} satellites sont visibles depuis Alger à cet instant (cercles jaunes).\n"
                            "Chacun diffuse sa position et l'heure d'émission de son signal.")
                else:
                    info = ("Le récepteur mesure le temps de vol de chaque signal : distance = c × temps (pseudodistance).\n"
                            "Il y a 4 inconnues : x, y, z et le biais de l'horloge du récepteur. Il faut donc au moins 4 satellites.")
            else:
                k = min(8, (i - 70) // 12)
                xk, bk = hist[k]
                pe = to_ecef(xk, t0) / G.RE
                est_pt.set_data_3d([pe[0]], [pe[1]], [pe[2]])
                axin.semilogy(range(k + 1), [max(e, 1e-1) for e in errs_it[:k + 1]], "o-", color="#00e5ff", lw=2, ms=5)
                axin.axhline(5.0, color="#ffd54d", ls="--", lw=1)
                axin.text(7.9, 6.0, "bruit : 5 m", color="#ffd54d", fontsize=8, ha="right")
                axin.set_xlim(-0.2, 8.2)
                axin.set_ylim(1, 1e7)
                axin.set_xlabel("itération (Gauss-Newton)", fontsize=8)
                axin.set_ylabel("erreur de position (m)", fontsize=8)
                axin.grid(alpha=0.2, which="both", color="#6b7a99")
                title = (f"Trilatération  |  itération {k}  |  erreur de position = {fmt_dist(errs_it[k])}")
                info = (f"Départ de l'algorithme au centre de la Terre (erreur 6 371 km). Chaque itération linéarise les {n} distances.\n"
                        f"Biais d'horloge estimé : {fr(bk / G.C * 1e6, 1)} µs (valeur simulée : 100 µs = 30 km de distance).\n"
                        + (f"Résultat : erreur {fmt_dist(errs_it[8])}, PDOP = {fr(st['pdop_demo'], 2)} (bruit simulé 5 m par distance)." if k >= 8 else
                           "Croix cyan : position estimée."))
        elif kind == "S3":
            axl.clear()
            style2d(axl)
            axr.clear()
            style2d(axr)
            s = min(1.0, i / 40)
            vals = [gr_ * 1e6, sr_ * 1e6, net_ * 1e6]
            cols = ["#4cc9f0", "#ff6b6b", "#ffd166"]
            axl.bar(range(3), [v * s for v in vals], color=cols, width=0.62)
            axl.axhline(0, color="#cfd8e8", lw=0.8)
            axl.set_ylim(-15, 56)
            axl.set_xticks(range(3))
            axl.set_xticklabels(["gravité\n(relativité\ngénérale)", "vitesse\n(relativité\nrestreinte)", "total"], fontsize=8)
            axl.set_ylabel("dérive de l'horloge satellite (µs/jour)", fontsize=8)
            axl.set_title("L'horloge du satellite avance", fontsize=10)
            if i >= 40:
                for j, v in enumerate(vals):
                    axl.text(j, v + (2 if v > 0 else -5), f"{v:+.1f}".replace(".", ","), ha="center", color="white",
                             fontsize=10, weight="bold")
            if i >= 50:
                k = min(len(nsl), 1 + int((i - 50) / 70 * len(nsl)))
                axr.loglog(nsl[:k], ncurve[:k], "o-", color="#06d6a0", lw=2, ms=6, label="erreur de position (simulée)")
                xs = np.array(nsl)
                axr.loglog(xs, G.C * xs * 1e-9, "--", color="#ffd54d", lw=1.2, label="distance = c × erreur d'horloge")
                axr.legend(fontsize=8, facecolor="#0b1020", edgecolor="#6b7a99", labelcolor="#e8eefc", loc="upper left")
            axr.set_xlim(0.07, 15000)
            axr.set_ylim(0.01, 8000)
            axr.set_xlabel("erreur d'horloge d'un seul satellite (ns)", fontsize=8)
            axr.set_ylabel("erreur (m)", fontsize=8)
            axr.grid(alpha=0.2, which="both", color="#6b7a99")
            axr.set_title("1 ns d'erreur ≈ 30 cm de distance", fontsize=10)
            title = "Les horloges font la mesure : relativité et erreur d'horloge"
            if i >= 100:
                info = (f"{fr(net_ * 1e6, 1)} µs/jour × c = {fr(km_ / 1e3, 1)} km de distance par jour si la relativité n'était pas corrigée.\n"
                        "La fréquence des horloges est réglée avant le lancement (10,23 MHz → 10,22999999543 MHz).\n"
                        "Une erreur de 100 ns sur un seul satellite donne environ 24 m d'erreur de position (simulation).\n"
                        "Un décalage commun à tous les satellites est absorbé par le biais d'horloge du récepteur.")
            else:
                info = ("Comparée à une horloge au sol, l'horloge d'un satellite GPS gagne du temps : la gravité y est plus faible (+),\n"
                        "mais la vitesse la ralentit (−). Le bilan est de quelques dizaines de microsecondes par jour.")
        else:  # S4
            axo.clear()
            axo.axis("off")
            axo.set_xlim(0, 1)
            axo.set_ylim(0, 1)
            axo.text(0.5, 0.92, "Le GPS : géométrie et horloges", ha="center", fontsize=19, weight="bold", color="white")
            cols = [
                (0.19, "Géométrie", "#4cc9f0",
                 ["4 inconnues : x, y, z et le biais d'horloge", "au moins 4 satellites en vue", "départ au centre de la Terre, 8 itérations",
                  f"erreur finale de la démo : {fmt_dist(st['final_err_demo'])}"],
                 "d_i = |s_i − x| + c·b", 0),
                (0.50, "Horloges", "#ffd166",
                 ["1 ns d'erreur = 30 cm de distance", f"relativité : {fr(net_ * 1e6, 1)} µs/jour", "corrigée avant le lancement",
                  "écarts entre satellites : ce qui compte"],
                 f"{fr(km_ / 1e3, 1)} km/jour si ignorée", 12),
                (0.81, "Résultats simulés", "#06d6a0",
                 [f"{st['nv_min']} à {st['nv_max']} satellites visibles (24 h)", f"erreur 3D médiane : {fr(st['err_median'], 1)} m",
                  f"erreur RMS : {fr(st['err_rms'], 1)} m", f"PDOP médian : {fr(st['pdop_median'], 2)}"],
                 "bruit de 5 m par distance", 24),
            ]
            for cx, head, col, items, res, start in cols:
                if i < start:
                    continue
                a_ = min(1.0, (i - start + 1) / 6)
                axo.text(cx, 0.80, head, ha="center", fontsize=17, color=col, weight="bold", alpha=a_)
                for j, it in enumerate(items):
                    axo.text(cx, 0.70 - 0.08 * j, "• " + it, ha="center", fontsize=9.5, color="#e8eefc", alpha=a_)
                axo.text(cx, 0.38, res, ha="center", va="top", fontsize=11.5, color=col, alpha=a_,
                         bbox=dict(boxstyle="round,pad=0.5", fc="#0b1020", ec=col, lw=1.3))
            if i >= 40:
                a_ = min(1.0, (i - 39) / 8)
                axo.text(0.5, 0.14, "Simplifications : orbites circulaires, Terre sphérique, bruit gaussien de 5 m, ni ionosphère, ni troposphère, ni multitrajets.\n"
                                    "La vraie constellation compte plus de 24 satellites sur des orbites légèrement elliptiques. Modèle pédagogique, pas un récepteur.",
                         ha="center", fontsize=9.5, color="#cfd8e8", alpha=a_)
        title_t.set_text(title)
        info_t.set_text(info)

    anim = FuncAnimation(fig, update, frames=len(frames), interval=50)
    writer = FFMpegWriter(fps=20, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "20"])
    anim.save(path, writer=writer, savefig_kwargs=dict(facecolor=BG))
    plt.close(fig)


PARTS = ["1", "2", "3", "4"]


def concat_parts():
    lst = os.path.join(OUT, "parts.txt")
    with open(lst, "w") as f:
        for p in PARTS:
            f.write(f"file 'part_{p}.mp4'\n")
    os.system(f"ffmpeg -v error -y -f concat -safe 0 -i {lst} -c copy {os.path.join(OUT, 'gps_espace.mp4')}")
    for p in PARTS:
        os.remove(os.path.join(OUT, f"part_{p}.mp4"))
    os.remove(lst)


def report():
    lines = G.selftest()
    with open(os.path.join(OUT, "resultats.md"), "w", encoding="utf-8") as f:
        f.write("# Auto-tests (python gps_core.py)\n\n" + "\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "stats":
        print(compute_stats())
    elif len(sys.argv) >= 3 and sys.argv[1] == "part":
        make_video(os.path.join(OUT, f"part_{sys.argv[2]}.mp4"), sys.argv[2])
    elif len(sys.argv) >= 2 and sys.argv[1] == "finish":
        concat_parts()
        report()
    else:
        compute_stats()
        for p in PARTS:
            print("Rendu de la partie", p)
            make_video(os.path.join(OUT, f"part_{p}.mp4"), p)
        concat_parts()
        report()
    print("Terminé :", OUT)
