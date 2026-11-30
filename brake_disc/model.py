"""
brake_disc/model.py — Physikalischer Kern der Bremsscheiben-Thermoanalyse
=====================================================================
Reines Python/NumPy-Modul ohne Streamlit-Abhängigkeit (testbar, skriptfähig,
Kommandozeile: ``python -m brake_disc.model --scenario mountain``).

Modellübersicht
---------------
Fahrdynamik (Längsdynamik, je Zeitschritt)
    m_eff·dv/dt = −F_B − F_L − F_R − m·g·sinθ
    ⇒ Bremskraft F_B = m_eff·a − F_L(v) − F_R − m·g·sinθ   (≥ 0)
    F_L = ½·ρ_L·c_W·A·v²,  F_R = f_R·m·g·cosθ,  m_eff = m + 4·J/r²
    Auch zwischen den Bremsungen wird gebremst, wenn das Gefälle dies zum
    Halten der Geschwindigkeit erfordert (Dauerbremsung, ohne Motorbremse).
Bremskraftverteilung / Kraftschluss
    z = F_B/(m·g);  ideale Vorderachs-Verteilung Φ_id = ψ + χ·z, χ = h_S/l
    mit EBD: Φ = max(Φ_inst, Φ_id); Kraftschlussbeanspruchung
    f_V = Φ·z/(ψ+χz),  f_H = (1−Φ)·z/(1−ψ−χz)
Reibleistung je Vorderscheibe
    P = F_B·v·Φ/2·(1−η)
Wärmeaufteilung Scheibe/Belag (Partitionierung nach Charron/Newcomb)
    β = e_B/(e_S+e_B),  e = √(λ·ρ·c)   (Wärmeeindringzahl)
Scheibe: instationäre 1D-Wärmeleitung über die halbe Dicke (symmetrisch,
beidseitig beheizt), implizites Euler-Verfahren, temperaturabhängige λ(T), c(T):
    ρ·c(T)·∂T/∂t = ∂/∂x(λ(T)·∂T/∂x)
    Oberfläche: q = (1−β)·P/(2A) − h·(T_s−T_∞) − h_rad·(T_s−T_∞) − Q̇_Belag/(2A)
    Wärmeabfluss zur Nabe volumenanteilig über R_th
Belag, Nabe: konzentrierte Wärmekapazitäten.
Spannungen (Thermoelastizität, Timoshenko & Goodier)
    σ_ax  = E(T)·α·(T_s − T_m)/(1−ν)    Platte mit Temperaturverlauf über die Dicke,
                                         biegefrei (symmetrisch) — exakt für das 1D-Feld
    σ_rad ≈ E(T)·α·(T_m − T_N)/3        Ringscheibe mit radialem Temperaturabfall
                                         (Abschätzung; T_N als kalte Randtemperatur)
    Vergleich mit R_p0,2(T) (duktil) bzw. R_m(T) (spröde).

Grenzen: keine Hot-Spots/Blitztemperatur der Reibkontakte, keine radiale
Auflösung, konstanter Reibwert μ, keine Schädigungsakkumulation (thermische
Ermüdung), Werkstoffdaten sind Richtwerte. Für Vergleiche und Vorauslegung
geeignet — ersetzt keine FEM-Analyse und keine Prüfstandsmessung.
"""

from __future__ import annotations

import io
import math
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

# ═════════════════════════════════════════════════════════════════════════════
# KONSTANTEN
# ═════════════════════════════════════════════════════════════════════════════
SIGMA_SB = 5.670374419e-8  # Stefan-Boltzmann-Konstante [W/(m²K⁴)]
G = 9.80665  # Normfallbeschleunigung [m/s²]
T_NUM_MAX = 3000.0  # rein numerische Obergrenze [°C]
N_NODES = 10  # Knoten über die halbe Scheibendicke

# ═════════════════════════════════════════════════════════════════════════════
# TEMPERATURABHÄNGIGE KENNWERTE
# ═════════════════════════════════════════════════════════════════════════════
# Abminderungsfaktoren (T [°C], Faktor) — linear interpoliert, außerhalb konstant.
# Baustahl: EN 1993-1-2, Tab. 3.1 (k_E,θ) und Anhang E (k_p0,2,θ)
K_E_STEEL = [
    (20, 1.0),
    (100, 1.0),
    (200, 0.9),
    (300, 0.8),
    (400, 0.7),
    (500, 0.6),
    (600, 0.31),
    (700, 0.13),
    (800, 0.09),
]
K_S_STEEL = [
    (20, 1.0),
    (100, 1.0),
    (200, 0.89),
    (300, 0.78),
    (400, 0.65),
    (500, 0.53),
    (600, 0.30),
    (700, 0.13),
    (800, 0.07),
]
# Aluminium EN AW-6061-T6: EN 1999-1-2, Tab. 1 (k_0,2) und Tab. für E_al,θ
K_E_AL = [(20, 1.0), (100, 0.97), (150, 0.93), (200, 0.86), (250, 0.78), (300, 0.68), (350, 0.54), (400, 0.40)]
K_S_AL6061 = [(20, 1.0), (100, 0.95), (150, 0.91), (200, 0.79), (250, 0.55), (300, 0.31), (350, 0.10), (400, 0.05)]
# Al-MMC (Näherung, Matrix A359-T6 ähnlich 6xxx, Partikel stützen leicht)
K_S_ALMMC = [(20, 1.0), (100, 0.95), (200, 0.82), (300, 0.55), (400, 0.30), (500, 0.10)]
# Grauguss (Näherung nach ASM Handbook Vol. 1, Gray Iron — Festigkeit bis ≈400 °C
# nahezu konstant, darüber deutlicher Abfall)
K_E_GJL = [(20, 1.0), (200, 0.95), (400, 0.85), (500, 0.78), (600, 0.65), (700, 0.50)]
K_S_GJL = [(20, 1.0), (400, 0.95), (500, 0.80), (600, 0.55), (700, 0.30)]
# Ti-6Al-4V geglüht (Näherung an MMPDS-Kurven F_ty/E über T)
K_E_TI = [(20, 1.0), (200, 0.90), (400, 0.80), (500, 0.75)]
K_S_TI = [(20, 1.0), (100, 0.86), (200, 0.73), (300, 0.65), (400, 0.59), (500, 0.54)]
# Faserkeramiken: Festigkeit bis zur Einsatzgrenze nahezu konstant
K_ONE = [(20, 1.0), (2000, 1.0)]


def _interp(table, T):
    xs, ys = zip(*table, strict=True)
    return np.interp(T, xs, ys)


def cp_steel_ec3(T):
    """Spezifische Wärmekapazität von Baustahl nach EN 1993-1-2, Gl. (3.2)
    [J/(kg·K)] — enthält den Umwandlungspeak bei ≈ 735 °C (α→γ)."""
    T = np.asarray(T, dtype=float)
    c = np.where(
        T < 600,
        425 + 0.773 * T - 1.69e-3 * T**2 + 2.22e-6 * T**3,
        np.where(
            T < 735,
            666 + 13002 / np.maximum(738 - T, 1e-3),
            np.where(T < 900, 545 + 17820 / np.maximum(T - 731, 1e-3), 650.0),
        ),
    )
    return c


def lam_steel_ec3(T):
    """Wärmeleitfähigkeit von Baustahl nach EN 1993-1-2, Gl. (3.4) [W/(m·K)]."""
    T = np.asarray(T, dtype=float)
    return np.where(T < 800, 54 - 3.33e-2 * T, 27.3)


# ═════════════════════════════════════════════════════════════════════════════
# WERKSTOFFDATENBANK
# Kennwerte bei 20 °C. strength = R_p0,2 (duktil) bzw. R_m (spröde, brittle=True).
# T_max = empfohlene maximale Einsatztemperatur der Reibfläche (Richtwert).
# λ(T) = λ0 + λ1·T bzw. EN-1993-1-2-Funktion ("ec3"); c(T) analog.
# ═════════════════════════════════════════════════════════════════════════════
MATERIALS: Dict[int, Dict] = {
    1: dict(
        name="Chrome-Moly Steel (AISI 4130, normalized)",
        rho=7850,
        lam="ec3",
        cp="ec3",
        E=205e3,
        nu=0.29,
        alpha=12.2e-6,
        strength=435.0,
        brittle=False,
        T_max=550.0,
        eps=0.70,
        kE=K_E_STEEL,
        kS=K_S_STEEL,
        src="ASM Vol. 1; EN 1993-1-2 (λ, c, k_E, k_p0,2); T_max: Anlassbeständigkeit",
    ),
    2: dict(
        name="Stainless Steel (AISI 410)",
        rho=7740,
        lam=(24.9, 0.0),
        cp=(460.0, 0.20),
        E=200e3,
        nu=0.28,
        alpha=9.9e-6,
        strength=275.0,
        brittle=False,
        T_max=550.0,
        eps=0.60,
        kE=K_E_STEEL,
        kS=K_S_STEEL,
        src="ASM Vol. 1 (geglüht); Abminderung wie Baustahl (Näherung)",
    ),
    3: dict(
        name="Aluminum Alloy (EN AW-6061-T6)",
        rho=2700,
        lam=(167.0, 0.0),
        cp=(896.0, 0.45),
        E=68.9e3,
        nu=0.33,
        alpha=23.6e-6,
        strength=276.0,
        brittle=False,
        T_max=200.0,
        eps=0.30,
        kE=K_E_AL,
        kS=K_S_AL6061,
        src="ASM Vol. 2; EN 1999-1-2 (k_0,2, E); T_max: Überalterung > 200 °C",
    ),
    4: dict(
        name="Titanium Alloy (Ti-6Al-4V)",
        rho=4430,
        lam=(6.7, 0.011),
        cp=(526.0, 0.21),
        E=114e3,
        nu=0.34,
        alpha=8.6e-6,
        strength=880.0,
        brittle=False,
        T_max=400.0,
        eps=0.45,
        kE=K_E_TI,
        kS=K_S_TI,
        src="ASM/MMPDS-Näherung; T_max ≈ 400 °C Dauereinsatzgrenze",
    ),
    5: dict(
        name="Carbon Steel (AISI 1060, hot rolled)",
        rho=7850,
        lam="ec3",
        cp="ec3",
        E=200e3,
        nu=0.29,
        alpha=11.7e-6,
        strength=370.0,
        brittle=False,
        T_max=600.0,
        eps=0.80,
        kE=K_E_STEEL,
        kS=K_S_STEEL,
        src="ASM Vol. 1; EN 1993-1-2; T_max unter Ac1 ≈ 727 °C mit Abstand",
    ),
    6: dict(
        name="Grey Cast Iron (ASTM A48 Cl.40 ≈ EN-GJL-250)",
        rho=7250,
        lam=(50.0, -0.020),
        cp=(460.0, 0.28),
        E=110e3,
        nu=0.26,
        alpha=11.0e-6,
        strength=276.0,
        brittle=True,
        strength_c=840.0,  # Druckfestigkeit GJL-250 (EN 1561, informativer Anhang — Tabelle offen)
        T_max=700.0,
        eps=0.75,
        kE=K_E_GJL,
        kS=K_S_GJL,
        src="ASTM A48; ASM Vol. 1 Gray Iron; spröde → R_m",
    ),
    7: dict(
        name="Steel Q&T (AISI 4140)",
        rho=7850,
        lam="ec3",
        cp="ec3",
        E=205e3,
        nu=0.29,
        alpha=12.3e-6,
        strength=655.0,
        brittle=False,
        T_max=550.0,
        eps=0.75,
        kE=K_E_STEEL,
        kS=K_S_STEEL,
        src="ASM Vol. 1; EN 1993-1-2; T_max: Anlassbeständigkeit",
    ),
    8: dict(
        name="Carbon-Carbon Composite (C/C)",
        rho=1800,
        lam=(40.0, -0.010),
        cp=(710.0, 1.20),
        E=50e3,
        nu=0.10,
        alpha=1.5e-6,
        strength=100.0,
        brittle=True,
        T_max=1000.0,
        eps=0.85,
        kE=K_ONE,
        kS=K_ONE,
        src="Literaturrichtwerte; λ quer zur Faserebene; T_max: Oxidation an Luft",
    ),
    9: dict(
        name="Carbon Ceramic (C/SiC)",
        rho=2400,
        lam=(35.0, -0.010),
        cp=(750.0, 0.50),
        E=60e3,
        nu=0.15,
        alpha=2.5e-6,
        strength=100.0,
        brittle=True,
        T_max=1000.0,
        eps=0.85,
        kE=K_ONE,
        kS=K_ONE,
        src="λ 30–45 W/mK (Patentangabe); übrige Werte konservative Literaturrichtwerte",
    ),
    10: dict(
        name="High-Carbon Grey Iron (EN-GJL-150 HC)",
        rho=7100,
        lam=(55.0, -0.025),
        cp=(460.0, 0.28),
        E=90e3,
        nu=0.26,
        alpha=11.0e-6,
        strength=150.0,
        brittle=True,
        strength_c=600.0,  # Druckfestigkeit GJL-150 (EN 1561, informativer Anhang — Tabelle offen)
        T_max=700.0,
        eps=0.75,
        kE=K_E_GJL,
        kS=K_S_GJL,
        src="EN 1561 (R_m ≥ 150 MPa); hoher C-Gehalt → höhere λ, niedrigeres E (Serienwerkstoff)",
    ),
    11: dict(
        name="Aluminium MMC (A359 + 20 % SiC)",
        rho=2770,
        lam=(150.0, 0.0),
        cp=(840.0, 0.40),
        E=100e3,
        nu=0.30,
        alpha=17.5e-6,
        strength=300.0,
        brittle=False,
        T_max=400.0,
        eps=0.40,
        kE=K_E_AL,
        kS=K_S_ALMMC,
        src="Literaturrichtwerte; λ ≥ 2× Grauguss belegt; T_max konservativ",
    ),
}

# Thermische Ermüdung — Dauerfestigkeitsfaktor f_W,σ = σ_W/R_m bzw. σ_W/Festigkeit
# nach FKM-Richtlinie (Stahl 0.45, GJL 0.30, Al-Knet 0.30); Ti, C/C, C/SiC: Literaturnäherung.
FATIGUE_FW = {1: 0.45, 2: 0.45, 3: 0.30, 4: 0.50, 5: 0.45, 6: 0.30, 7: 0.45, 8: 0.50, 9: 0.50, 10: 0.30, 11: 0.30}
FKM_K = 5.0  # Neigung der Wöhlerlinie (FKM, Normalspannung) — je Werkstoffgruppe offen
FKM_ND = 1.0e6  # Ecklastspielzahl — je Werkstoffgruppe offen
MEAN_SENS = 0.3  # Mittelspannungsempfindlichkeit M (Näherung; FKM: M = a_M·10⁻³·R_m + b_M, offen)

# Zugfestigkeit R_m [MPa] bei 20 °C (Bezugsgröße der FKM-Dauerfestigkeit σ_W = f_W·R_m).
# Richtwerte ASM Handbook / ASTM A48 / EN 1561 (Tabellennummern offen).
RM_MPA = {
    1: 670.0,
    2: 485.0,
    3: 310.0,
    4: 950.0,
    5: 676.0,
    6: 276.0,
    7: 1020.0,
    8: 100.0,
    9: 100.0,
    10: 150.0,
    11: 350.0,
}
# Uniform Material Law (Bäumel/Seeger 1990) für LCF nach Coffin-Manson — nur metallische
# Knetwerkstoffe; Grauguss, Al-MMC und Faserkeramiken: keine UML-Parameter (offen).
UML_GROUP = {1: "steel", 2: "steel", 5: "steel", 7: "steel", 3: "al_ti", 4: "al_ti"}


def reversals(x) -> np.ndarray:
    """Umkehrpunkte einer Folge (Plateaus zusammengefasst, Start- und Endpunkt erhalten)."""
    x = np.asarray(x, dtype=float)
    if x.size < 3:
        return x.copy()
    keep = np.concatenate(([True], np.diff(x) != 0))
    x = x[keep]
    if x.size < 3:
        return x
    d = np.diff(x)
    turn = np.sign(d[1:]) != np.sign(d[:-1])
    return np.concatenate(([x[0]], x[1:-1][turn], [x[-1]]))


def rainflow(x) -> List[tuple]:
    """Rainflow-Zählung nach ASTM E1049-85, Abschn. 5.4.4 (Drei-Punkt-Verfahren).

    Rückgabe: Liste (Schwingbreite, Mittelwert, Anzahl) mit Anzahl 1.0 (voller Zyklus)
    oder 0.5 (halber Zyklus, auch Residuum).
    """
    out: List[tuple] = []
    stack: List[float] = []
    for p in reversals(x):
        stack.append(float(p))
        while len(stack) >= 3:
            X = abs(stack[-1] - stack[-2])
            Y = abs(stack[-2] - stack[-3])
            if X < Y:
                break
            if len(stack) == 3:
                out.append((Y, 0.5 * (stack[-2] + stack[-3]), 0.5))
                stack.pop(0)
            else:
                out.append((Y, 0.5 * (stack[-2] + stack[-3]), 1.0))
                last = stack.pop()
                stack.pop()
                stack.pop()
                stack.append(last)
    for a, b in zip(stack[:-1], stack[1:], strict=True):
        out.append((abs(b - a), 0.5 * (a + b), 0.5))
    return out


def coffin_manson_life(eps_a: float, E: float, Rm: float, group: str) -> float:
    """Anrisslebensdauer N aus ε_a = σ'_f/E·(2N)^b + ε'_f·(2N)^c (Coffin-Manson-Basquin).

    Kennwerte nach Uniform Material Law (Bäumel/Seeger 1990):
      Stahl:   σ'_f = 1.50·R_m, b = −0.087, ε'_f = 0.59·ψ, c = −0.58,
               ψ = 1 für R_m/E ≤ 0.003, sonst 1.375 − 125·R_m/E
      Al, Ti:  σ'_f = 1.67·R_m, b = −0.095, ε'_f = 0.35,   c = −0.69
    """
    if group == "steel":
        sf, b, c = 1.50 * Rm, -0.087, -0.58
        psi = 1.0 if Rm / E <= 0.003 else max(0.0, 1.375 - 125.0 * Rm / E)
        ef = 0.59 * psi
    else:
        sf, b, ef, c = 1.67 * Rm, -0.095, 0.35, -0.69

    def eps(n2):
        return sf / E * n2**b + ef * n2**c

    if eps_a <= eps(1e14):
        return math.inf
    if eps_a >= eps(1.0):
        return 0.5
    lo, hi = 0.0, 14.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if eps(10**mid) > eps_a:
            lo = mid
        else:
            hi = mid
    return 10 ** (0.5 * (lo + hi)) / 2.0


def fatigue_assessment(mids, sig_ax, sig_rad, eps_ax, eps_rad, T_ref_ax, T_ref_rad) -> Dict:
    """Schädigung je Werkstoff aus Rainflow-Zyklen (ASTM E1049).

    HCF (FKM, spannungsbasiert): σ_a,eq = σ_a + M·max(σ_m, 0), σ_W = f_W·R_m(T),
        D = Σ n·(σ_a,eq/σ_W)^k / N_D (Miner elementar)
    LCF (Coffin-Manson/UML, dehnungsbasiert, nur Stahl/Al/Ti): D = Σ n/N_f(ε_a)
    Festigkeit und E bei der höchsten Temperatur der Komponente (konservativ).
    """
    n = len(mids)
    D_h = np.zeros(n)
    D_l = np.full(n, np.nan)
    n_above = np.zeros(n)
    for j, m in enumerate(mids):
        mat = MATERIALS[m]
        Rm0 = RM_MPA[m]
        for ser_s, ser_e, Tref in ((sig_ax[j], eps_ax[j], T_ref_ax[j]), (sig_rad[j], eps_rad[j], T_ref_rad[j])):
            kS = float(_interp(mat["kS"], Tref))
            kE = float(_interp(mat["kE"], Tref))
            sW = FATIGUE_FW[m] * Rm0 * kS
            for rng, mean, cnt in rainflow(ser_s):
                if rng < 1e-3:
                    continue
                s_eq = 0.5 * rng + MEAN_SENS * max(mean, 0.0)
                D_h[j] += cnt * (s_eq / sW) ** FKM_K / FKM_ND
                n_above[j] += cnt * (s_eq >= sW)
            grp = UML_GROUP.get(m)
            if grp:
                if np.isnan(D_l[j]):
                    D_l[j] = 0.0
                E = mat["E"] * kE
                for rng, _mean, cnt in rainflow(ser_e):
                    if rng < 1e-7:
                        continue
                    Nf = coffin_manson_life(0.5 * rng, E, Rm0 * kS, grp)
                    D_l[j] += cnt / Nf if Nf > 0 else math.inf
    D = np.fmax(D_h, np.nan_to_num(D_l, nan=0.0))
    return dict(
        damage=D,
        damage_hcf=D_h,
        damage_lcf=D_l,
        n_cycles_above=n_above,
        repeats=np.where(D > 0, 1.0 / np.maximum(D, 1e-300), np.inf),
    )


# Belag (organisch/NAO, Richtwerte) für die Wärmeaufteilung nach Newcomb
PAD_LAMBDA = 1.0  # W/(m·K)
PAD_RHO = 2000.0  # kg/m³


def lam_of(mid: int, T):
    m = MATERIALS[mid]
    if m["lam"] == "ec3":
        return lam_steel_ec3(T)
    return np.maximum(1.0, m["lam"][0] + m["lam"][1] * np.asarray(T, dtype=float))


def cp_of(mid: int, T):
    m = MATERIALS[mid]
    if m["cp"] == "ec3":
        return cp_steel_ec3(T)
    return np.clip(m["cp"][0] + m["cp"][1] * np.asarray(T, dtype=float), 200.0, 2500.0)


def mat_props(mid: int, T_c: float) -> tuple:
    """Kennwerte bei T [°C]: (ρ, λ, c, E[MPa], ν, α, Festigkeit[MPa], ε, T_max)."""
    m = MATERIALS[mid]
    return (
        float(m["rho"]),
        float(lam_of(mid, T_c)),
        float(cp_of(mid, T_c)),
        float(m["E"] * _interp(m["kE"], T_c)),
        float(m["nu"]),
        float(m["alpha"]),
        float(m["strength"] * _interp(m["kS"], T_c)),
        float(m["eps"]),
        float(m["T_max"]),
    )


def effusivity(mid: int, T_c: float = 20.0) -> float:
    """Wärmeeindringzahl e = √(λ·ρ·c) [W·s^0.5/(m²K)]."""
    return math.sqrt(float(lam_of(mid, T_c)) * MATERIALS[mid]["rho"] * float(cp_of(mid, T_c)))


def heat_partition(mid: int, pad_cp: float, area_ratio: float = 1.0, T_c: float = 20.0) -> float:
    """Anteil der Reibwärme in den Belag.

    Gleiche mittlere Kontakttemperatur beider Körper (halbunendliche Körper, gleiche Heizdauer)
    ⇒ q''_B/e_B = q''_S/e_S. Mit den Flächen A_B (Belag) und A_S (überstrichene Reibfläche):
        β = e_B·A_B / (e_B·A_B + e_S·A_S),   e = √(λ·ρ·c),   area_ratio = A_B/A_S
    Herleitung im Prüfbericht (B1); Form bei Limpert (Wärmeaufteilung) — Gleichungsnummer offen.
    """
    e_p = math.sqrt(PAD_LAMBDA * PAD_RHO * pad_cp) * area_ratio
    return e_p / (effusivity(mid, T_c) + e_p)


# ═════════════════════════════════════════════════════════════════════════════
# DATENKLASSEN
# ═════════════════════════════════════════════════════════════════════════════
@dataclass
class BrakeRotor:
    material_id: int
    mass: float  # kg  (Reibring)
    area: float  # m²  Reibfläche beider Seiten = 2·π·(r_a² − r_i²)
    thickness: float  # m
    r_outer: float  # m
    r_inner: float  # m
    name: str = ""
    axle: str = "front"  # "front" (Vorderachse) oder "rear" (Hinterachse)
    # Belüftete Scheibe: zwei Reibringe (cheek) mit n radialen Stegen dazwischen
    vented: bool = False
    n_vanes: int = 0
    cheek: float = 0.0  # m Dicke eines Reibrings
    vane_width: float = 0.0  # m Stegbreite in Umfangsrichtung

    @property
    def channel_height(self) -> float:
        return self.thickness - 2.0 * self.cheek

    @property
    def channel_width(self) -> float:
        """Kanalbreite am Flächenschwerpunktradius."""
        r_m = math.sqrt((self.r_outer**2 + self.r_inner**2) / 2)
        return 2 * math.pi * r_m / max(self.n_vanes, 1) - self.vane_width

    @property
    def channel_dh(self) -> float:
        w, h = self.channel_width, self.channel_height
        return 2 * w * h / (w + h)

    @property
    def channel_area(self) -> float:
        """Benetzte Kanalfläche gesamt [m²] = n·2·(w+h)·(r_a − r_i)."""
        return self.n_vanes * 2 * (self.channel_width + self.channel_height) * (self.r_outer - self.r_inner)

    def __post_init__(self):
        if self.material_id not in MATERIALS:
            raise ValueError(f"Unbekannte Werkstoff-ID {self.material_id}")
        if self.axle not in ("front", "rear"):
            raise ValueError("axle muss 'front' oder 'rear' sein")
        if self.mass <= 0 or self.area <= 0 or self.thickness <= 0:
            raise ValueError("Masse, Fläche und Dicke müssen > 0 sein")
        if not (0 < self.r_inner < self.r_outer):
            raise ValueError("Es muss gelten 0 < r_inner < r_outer")
        if not self.name:
            self.name = MATERIALS[self.material_id]["name"]

    @property
    def eps(self) -> float:
        return MATERIALS[self.material_id]["eps"]

    @property
    def r_eff(self) -> float:
        """Mittlerer Reibradius [m] (Näherung gleichmäßiger Verschleiß)."""
        return (self.r_outer + self.r_inner) / 2.0

    @property
    def face_area(self) -> float:
        return self.area / 2.0

    @property
    def rho_eff(self) -> float:
        """Effektive Dichte = Masse / Ringvolumen. < ρ bei belüfteten Scheiben."""
        return self.mass / (self.face_area * self.thickness)

    @property
    def short_name(self) -> str:
        base = self.name.split("(")[0].strip()
        return base + (" [HA]" if self.axle == "rear" else "")


MAX_SLOPE_DEG = math.degrees(math.atan(0.30))  # 30 % Steigung ≈ 16.7°

REAR_GEOMETRY = dict(r_outer=0.140, r_inner=0.085, thickness=0.012)  # Ø 280 × 12 mm, unbelüftet


def make_rotor(
    material_id: int,
    r_outer: float = 0.155,
    r_inner: float = 0.080,
    thickness: float = 0.022,
    mass: Optional[float] = None,
    max_mass: float = 25.0,
    axle: str = "front",
) -> BrakeRotor:
    """Rotor (Standard vorn Ø 310 × 22 mm). mass=None ⇒ ρ·V (Vollscheibe)."""
    A_face = math.pi * (r_outer**2 - r_inner**2)
    if mass is None:
        mass = min(MATERIALS[material_id]["rho"] * A_face * thickness, max_mass)
    name = MATERIALS[material_id]["name"] + (" — Hinterachse" if axle == "rear" else "")
    return BrakeRotor(
        material_id=material_id,
        mass=round(float(mass), 4),
        area=round(2.0 * A_face, 6),
        thickness=thickness,
        r_outer=r_outer,
        r_inner=r_inner,
        name=name,
        axle=axle,
    )


def make_vented_rotor(
    material_id: int,
    r_outer: float = 0.155,
    r_inner: float = 0.080,
    thickness: float = 0.028,
    cheek: float = 0.007,
    n_vanes: int = 37,
    vane_width: float = 0.005,
    mass: Optional[float] = None,
) -> BrakeRotor:
    """Belüftete Scheibe (Standard Ø 310 × 28 mm, Reibringe 2 × 7 mm, 37 Stege à 5 mm —
    typische Werte, keine Norm). mass=None ⇒ ρ·(2 Reibringe + Stege)."""
    if not (0 < 2 * cheek < thickness):
        raise ValueError("Reibringdicke: 0 < 2·cheek < Dicke")
    A_face = math.pi * (r_outer**2 - r_inner**2)
    h_ch = thickness - 2 * cheek
    if mass is None:
        V = 2 * cheek * A_face + n_vanes * vane_width * h_ch * (r_outer - r_inner)
        mass = MATERIALS[material_id]["rho"] * V
    rot = BrakeRotor(
        material_id=material_id,
        mass=round(float(mass), 4),
        area=round(2.0 * A_face, 6),
        thickness=thickness,
        r_outer=r_outer,
        r_inner=r_inner,
        name=MATERIALS[material_id]["name"] + " — belüftet",
        vented=True,
        n_vanes=n_vanes,
        cheek=cheek,
        vane_width=vane_width,
    )
    if rot.channel_width <= 0:
        raise ValueError("Stege zu breit: Kanalbreite ≤ 0")
    return rot


VENT_LOSS_K = 3.0  # Verlustbeiwert Kanal (Ein-/Austritt, Reibung) — Annahme, offen


def channel_htc(v, rotor: BrakeRotor, r_wheel: float, T_wall, T_inf: float):
    """Wärmeübergang in den Kühlkanälen einer belüfteten Scheibe [W/(m²K)].

    Strömungsgeschwindigkeit aus der Druckerhöhung im rotierenden Kanal (Bernoulli im
    rotierenden System): Δp = ½·ρ·ω²·(r_a² − r_i²) = K·½·ρ·w² ⇒ w = ω·√((r_a² − r_i²)/K),
    K = VENT_LOSS_K (Annahme). Nu nach Incropera (Rohrströmung, d_h):
      Re < 2300: Nu = 3.66 (ausgebildet laminar, T_w = konst.)
      Re > 3000: Gnielinski, f = (0.790·ln Re − 1.64)⁻² (Petukhov)
      dazwischen linear interpoliert.
    """
    omega = max(float(v), 0.0) / r_wheel
    w = omega * math.sqrt((rotor.r_outer**2 - rotor.r_inner**2) / VENT_LOSS_K)
    Tf = 0.5 * (np.asarray(T_wall, dtype=float) + T_inf)
    rho, mu, k, cp, Pr = air_properties(Tf)
    d = rotor.channel_dh
    Re = np.maximum(w * d * rho / mu, 1e-9)
    f = (0.790 * np.log(np.maximum(Re, 3000.0)) - 1.64) ** -2
    Re_t = np.maximum(Re, 3000.0)
    Nu_t = (f / 8) * (Re_t - 1000) * Pr / (1 + 12.7 * (f / 8) ** 0.5 * (Pr ** (2 / 3) - 1))
    Nu_l = 3.66
    Nu_3000 = (f / 8) * 2000 * Pr / (1 + 12.7 * (f / 8) ** 0.5 * (Pr ** (2 / 3) - 1))
    Nu = np.where(Re < 2300, Nu_l, np.where(Re > 3000, Nu_t, Nu_l + (Nu_3000 - Nu_l) * (Re - 2300) / 700))
    return Nu * k / d


def make_rear_rotor(material_id: int, mass: Optional[float] = None, **geom) -> BrakeRotor:
    """Hinterachsscheibe (Standard Ø 280 × 12 mm, Masse aus Dichte)."""
    g = dict(REAR_GEOMETRY)
    g.update(geom)
    return make_rotor(material_id, mass=mass, axle="rear", **g)


def default_rotors() -> List[BrakeRotor]:
    """Alle Werkstoffe, gleiche Geometrie, Masse aus Dichte (geometriegleicher Vergleich)."""
    return [make_rotor(mid) for mid in MATERIALS]


@dataclass
class BrakeEvent:
    v_init: float  # m/s
    v_final: float  # m/s
    t_brake: float  # s
    t_cool: float  # s (Fahrt mit v_final, ggf. Dauerbremsung im Gefälle)
    scenario: str = ""
    slope_deg: float = 0.0  # + bergauf, − bergab

    def __post_init__(self):
        if self.v_init < 0 or self.v_final < 0:
            raise ValueError("Geschwindigkeiten müssen ≥ 0 sein")
        if self.v_final > self.v_init:
            raise ValueError("v_final darf nicht größer als v_init sein (Bremsvorgang)")
        if self.t_brake <= 0 or self.t_cool < 0:
            raise ValueError("t_brake muss > 0 und t_cool ≥ 0 sein")
        if abs(self.slope_deg) > MAX_SLOPE_DEG:
            raise ValueError(f"Steigung außerhalb ±{MAX_SLOPE_DEG:.1f}° (±30 %)")

    @property
    def decel(self) -> float:
        return (self.v_init - self.v_final) / self.t_brake


@dataclass
class VehicleParams:
    # Fahrzeug
    vehicle_mass: float = 1500.0  # kg
    wheel_radius: float = 0.32  # m  dynamischer Rollradius
    wheel_inertia: float = 1.2  # kg·m² je Rad (Rad + Reifen + Scheibe)
    ambient_temp: float = 25.0  # °C
    # Fahrwiderstände
    cw: float = 0.30  # Luftwiderstandsbeiwert
    frontal_area: float = 2.2  # m²
    f_roll: float = 0.012  # Rollwiderstandsbeiwert
    rho_air: float = 1.20  # kg/m³
    # Achslast / Bremskraftverteilung
    wheelbase: float = 2.70  # m
    h_cg: float = 0.55  # m  Schwerpunkthöhe
    psi_front: float = 0.58  # statischer Vorderachslastanteil
    front_axle_ratio: float = 0.70  # installierte Bremskraftverteilung vorn Φ
    ebd: bool = True  # elektronische Bremskraftverteilung
    mu_road: float = 1.0  # Kraftschlussbeiwert Reifen/Straße (trocken)
    regen_eff: float = 0.0  # max. Rekuperationsanteil an der Bremskraft der Antriebsachse (0…<1)
    regen_power_max: float = 60e3  # W  max. Generatorleistung (Annahme, fahrzeugspezifisch)
    regen_v_min: float = 2.0  # m/s unterhalb keine Rekuperation, bis 2·v_min linear eingeblendet
    engine_brake_force: float = 0.0  # N an den Rädern bei geschlossener Drosselklappe (0 = Worst Case)
    accel: float = 1.5  # m/s² Beschleunigung zwischen den Bremsungen
    drive_axle: str = "front"  # Antriebsachse: "front", "rear" oder "awd" (50/50)
    # Bremse
    mu_pad: float = 0.38  # Reibwert Belag/Scheibe (kalt)
    # Fading μ(T): μ = μ₀ bis T₁, linear auf μ₀·(1 − Δ) bei T₂, darüber konstant.
    # Standard Δ = 0 (kein Fading) — Kennlinie muss vom Belaghersteller kommen (offen).
    mu_fade_T1: float = 350.0  # °C
    mu_fade_T2: float = 650.0  # °C
    mu_fade_drop: float = 0.0  # Δ (0…<1)
    pad_area: float = 0.0050  # m² je Belag
    pad_height: float = 0.050  # m radiale Belaghöhe (Annahme)
    pad_edge: float = 0.005  # m Abstand Belag-Außenkante zum Scheibenrand (Annahme)
    pad_mass: float = 0.50  # kg je Rad (beide Beläge)
    pad_cp: float = 900.0  # J/(kg·K)
    R_rotor_pad: float = 0.10  # K/W Kontakt Scheibe↔Belag (außerhalb der Reibung)
    hA_pad: float = 1.0  # W/K Belag→Sattel/Luft
    R_hub: float = 0.50  # K/W Reibring→Topf→Nabe
    C_hub: float = 3700.0  # J/K Nabe + Lager + Radträgeranteil (≈ 8 kg Stahl)
    hA_hub: float = 5.0  # W/K Nabe→Radträger/Felge/Luft
    h_conv_factor: float = 1.0  # Skalierung der Flächenkonvektion (Modellunsicherheit, Sensitivität)

    def validate(self) -> None:
        checks = [
            (self.vehicle_mass > 0, "Fahrzeugmasse > 0"),
            (0.15 <= self.wheel_radius <= 0.6, "Radradius 0.15–0.6 m"),
            (self.wheel_inertia >= 0, "Radträgheit ≥ 0"),
            (self.cw >= 0 and self.frontal_area >= 0 and self.f_roll >= 0, "Fahrwiderstände ≥ 0"),
            (self.wheelbase > 0 and 0 < self.h_cg < self.wheelbase, "Radstand > Schwerpunkthöhe > 0"),
            (0.3 <= self.psi_front <= 0.8, "Vorderachslastanteil 0.3–0.8"),
            (0.3 <= self.front_axle_ratio <= 0.95, "Bremskraftverteilung vorn 0.3–0.95"),
            (0.1 <= self.mu_road <= 1.5, "Kraftschlussbeiwert 0.1–1.5"),
            (0.0 <= self.regen_eff < 1.0, "0 ≤ Rekuperation < 100 %"),
            (0.1 <= self.mu_pad <= 1.0, "Reibwert Belag 0.1–1.0"),
            (self.pad_area > 0 and self.pad_mass > 0 and self.pad_cp > 0, "Belagdaten > 0"),
            (self.pad_height > 0 and self.pad_edge >= 0, "Belaggeometrie > 0"),
            (0.0 <= self.mu_fade_drop < 1.0 and self.mu_fade_T2 > self.mu_fade_T1, "Fading: 0 ≤ Δ < 1, T₂ > T₁"),
            (self.R_hub > 0 and self.R_rotor_pad > 0, "Wärmewiderstände > 0"),
            (self.C_hub > 0 and self.hA_hub >= 0 and self.hA_pad >= 0, "Nabe/Belag-Kühlung ≥ 0"),
            (self.engine_brake_force >= 0, "Motorbremskraft ≥ 0"),
            (0.1 <= self.accel <= 6.0, "Beschleunigung 0.1–6 m/s²"),
            (self.drive_axle in ("front", "rear", "awd"), "Antriebsachse front/rear/awd"),
            (self.regen_power_max >= 0 and self.regen_v_min >= 0, "Rekuperationsgrenzen ≥ 0"),
        ]
        bad = [msg for ok, msg in checks if not ok]
        if bad:
            raise ValueError("Ungültige Fahrzeugparameter: " + "; ".join(bad))

    @property
    def m_eff(self) -> float:
        """Reduzierte Masse inkl. Drehträgheit der 4 Räder: m + 4·J/r²."""
        return self.vehicle_mass + 4.0 * self.wheel_inertia / self.wheel_radius**2

    @property
    def chi(self) -> float:
        return self.h_cg / self.wheelbase

    def F_aero(self, v):
        return 0.5 * self.rho_air * self.cw * self.frontal_area * np.asarray(v, dtype=float) ** 2

    def F_roll(self, slope_deg: float) -> float:
        return self.f_roll * self.vehicle_mass * G * math.cos(math.radians(slope_deg))

    @property
    def drive_front_share(self) -> float:
        """Anteil der Antriebs-/Motorbremskraft an der Vorderachse."""
        return {"front": 1.0, "rear": 0.0, "awd": 0.5}[self.drive_axle]

    def longitudinal(self, v, a, slope_deg: float, engine: bool = True):
        """Längskräfte am Boden → (F_req, F_Motor, z).

        F_req = m_eff·a − F_L − F_R − m·g·sinθ ≥ 0 ist die gesamte verzögernde Radkraft.
        Die Motorbremse übernimmt davon höchstens F_Motor (nur bei geschlossener
        Drosselklappe, engine=True). z = F_req/(m·g) bestimmt die Achslastverlagerung.
        """
        F_req = np.maximum(
            self.m_eff * np.asarray(a, dtype=float)
            - self.F_aero(v)
            - self.F_roll(slope_deg)
            - self.vehicle_mass * G * math.sin(math.radians(slope_deg)),
            0.0,
        )
        F_eng = np.minimum(self.engine_brake_force, F_req) if engine else np.zeros_like(F_req)
        return F_req, F_eng, F_req / (self.vehicle_mass * G)

    def brake_force(self, v, a, slope_deg: float, engine: bool = True):
        """Bremskraft an den Rädern ohne Motorbremsanteil [N] (Reibbremse + ggf. Rekuperation)."""
        F_req, F_eng, _ = self.longitudinal(v, a, slope_deg, engine)
        return F_req - F_eng

    def front_share(self, z):
        """Bremskraftanteil Vorderachse Φ(z) — mit EBD nie unter der idealen Verteilung."""
        z = np.asarray(z, dtype=float)
        ideal = self.psi_front + self.chi * z
        return (
            np.minimum(np.maximum(self.front_axle_ratio, ideal), 0.95)
            if self.ebd
            else np.full_like(z, self.front_axle_ratio)
        )

    def adhesion(self, z, F_eng=0.0):
        """Kraftschlussbeanspruchung (f_V, f_H) bei Gesamtabbremsung z.

        Die Bremskraft (z·m·g − F_Motor) wird mit Φ(z) verteilt, die Motorbremskraft
        wirkt zusätzlich an der Antriebsachse (Breuer/Bill, Kraftschlussbeanspruchung).
        """
        z = np.asarray(z, dtype=float)
        mg = self.vehicle_mass * G
        F_b = z * mg - np.asarray(F_eng, dtype=float)
        phi = self.front_share(z)
        w = self.drive_front_share
        nf = self.psi_front + self.chi * z
        nr = np.maximum(1.0 - nf, 1e-6)
        F_f = phi * F_b + w * F_eng
        F_r = (1 - phi) * F_b + (1 - w) * F_eng
        return F_f / (mg * nf), F_r / (mg * nr)

    def axle_friction_forces(self, v, a, slope_deg: float, engine: bool = True):
        """Reibbremskräfte je Achse [N] → (F_vorn, F_hinten, F_Rekuperation, z, Φ, F_Motor).

        Rekuperation nur an der Antriebsachse: F_rek,Achse = min(η·F_Achse, w_Achse·P_max/v)·k(v),
        k(v) = 0 für v ≤ v_min, linear bis 1 bei 2·v_min. Die Achskräfte (Reibung + Generator)
        und damit der Kraftschluss bleiben unverändert; die Rekuperation ersetzt Reibung.
        """
        v = np.asarray(v, dtype=float)
        F_req, F_eng, z = self.longitudinal(v, a, slope_deg, engine)
        F = F_req - F_eng
        phi = self.front_share(z)
        F_ax_f, F_ax_r = phi * F, (1 - phi) * F
        w = self.drive_front_share
        vm = self.regen_v_min
        ramp = np.clip((v - vm) / max(vm, 1e-9), 0.0, 1.0) if vm > 0 else np.ones_like(v)
        P_cap = self.regen_power_max / np.maximum(v, 1e-6)
        R_f = np.minimum(self.regen_eff * F_ax_f, w * P_cap) * ramp if w > 0 else np.zeros_like(F)
        R_r = np.minimum(self.regen_eff * F_ax_r, (1 - w) * P_cap) * ramp if w < 1 else np.zeros_like(F)
        return F_ax_f - R_f, F_ax_r - R_r, R_f + R_r, z, phi, F_eng

    def axle_powers(self, v, a, slope_deg: float, engine: bool = True):
        """Reibleistung an EINER Scheibe der Vorder- bzw. Hinterachse [W] → (P_vorn, P_hinten)."""
        Ff, Fr, _, _, _, _ = self.axle_friction_forces(v, a, slope_deg, engine)
        v = np.asarray(v, dtype=float)
        return Ff * v / 2.0, Fr * v / 2.0

    def rotor_power(self, v, a, slope_deg: float, axle: str = "front", engine: bool = True):
        """Reibleistung an EINER Scheibe (Scheibe + Belag) der gewählten Achse [W]."""
        pf, pr = self.axle_powers(v, a, slope_deg, engine)
        return pf if axle == "front" else pr

    def mu_at(self, T_c):
        """Belagreibwert μ(T) [–] (vektorfähig)."""
        x = np.clip((np.asarray(T_c, dtype=float) - self.mu_fade_T1) / (self.mu_fade_T2 - self.mu_fade_T1), 0.0, 1.0)
        return self.mu_pad * (1.0 - self.mu_fade_drop * x)

    def ref_energy_kJ(
        self,
        v0: float = 50 / 3.6,
        v1: float = 0.0,
        slope_deg: float = 0.0,
        t_brake: Optional[float] = None,
        axle: str = "front",
    ) -> float:
        """Reibenergie je Scheibe einer Bremsung [kJ] (Standard: 50→0 km/h, 4 m/s², vorn)."""
        if t_brake is None:
            t_brake = max((v0 - v1) / 4.0, 0.1)
        return brake_energy_per_rotor(self, v0, v1, slope_deg, t_brake, axle=axle) / 1e3


@dataclass
class ThermalLimits:
    warning: float = 400.0
    critical: float = 600.0
    extreme: float = 800.0
    pad_warning: float = 450.0
    pad_critical: float = 650.0
    hub_warning: float = 150.0  # Radlager/Fett — Annahme ohne Normquelle (offen)
    hub_critical: float = 200.0  # Annahme ohne Normquelle (offen)
    # pad_warning/pad_critical: Annahmen für organische Beläge (Fading), Quelle offen

    def validate(self):
        if not (self.warning < self.critical < self.extreme):
            raise ValueError("Es muss gelten: Warnung < Kritisch < Extrem")


# ═════════════════════════════════════════════════════════════════════════════
# TEILMODELLE
# ═════════════════════════════════════════════════════════════════════════════
P_AIR = 101325.0  # Pa
R_AIR = 287.05  # J/(kg·K)
CP_AIR = 1007.0  # J/(kg·K) bei 300 K (Incropera, Tab. A.4 — Tabellennummer je Auflage prüfen)


def air_properties(T_c):
    """Stoffwerte trockener Luft bei p = 101 325 Pa als Funktion von T [°C] (vektorfähig).

    μ: Sutherland-Gleichung, k: Gleichung der U.S. Standard Atmosphere 1976
    (NOAA-S/T 76-1562, Gl. 51 und 53), ρ: ideales Gas. Rückgabe (ρ, μ, k, c_p, Pr).
    """
    T = np.asarray(T_c, dtype=float) + 273.15
    mu = 1.458e-6 * T**1.5 / (T + 110.4)
    k = 2.64638e-3 * T**1.5 / (T + 245.4 * 10.0 ** (-12.0 / T))
    rho = P_AIR / (R_AIR * T)
    return rho, mu, k, CP_AIR, mu * CP_AIR / k


def h_conv(v, T_s, T_inf: float, L):
    """Konvektiver Wärmeübergangskoeffizient der Scheibenflächen [W/(m²K)] (vektorfähig).

    Modell: überströmte ebene Platte der Länge L = Scheibendurchmesser, Stoffwerte bei
    Filmtemperatur (T_s + T_∞)/2 (Incropera, Fundamentals of Heat and Mass Transfer):
      erzwungen, laminar (Re ≤ 5·10⁵):   Nu_F = 0.664·Re^0.5·Pr^(1/3)
      erzwungen, gemischt (Re > 5·10⁵):  Nu_F = (0.037·Re^0.8 − 871)·Pr^(1/3)
      frei (senkrechte Platte, Churchill-Chu):
          Nu_N = {0.825 + 0.387·Ra^(1/6) / [1 + (0.492/Pr)^(9/16)]^(8/27)}²
      Mischkonvektion: Nu = (Nu_F³ + Nu_N³)^(1/3)
    (Gleichungsnummern je Auflage prüfen.) Rotation der Scheibe, Radhaus und
    Belüftungskanäle sind NICHT enthalten (bremsscheibenspezifische Korrelation offen) —
    gegenüber der Realität eher zu geringe Kühlung, d. h. konservativ.
    """
    Ts = np.asarray(T_s, dtype=float)
    L = np.asarray(L, dtype=float)
    Tf = 0.5 * (Ts + T_inf)
    rho, mu, k, cp, Pr = air_properties(Tf)
    nu = mu / rho
    Re = np.maximum(float(v), 1e-6) * L / nu
    Nu_F = np.where(Re <= 5e5, 0.664 * Re**0.5, 0.037 * Re**0.8 - 871.0) * Pr ** (1 / 3)
    a_th = k / (rho * cp)
    beta_th = 1.0 / (Tf + 273.15)
    Ra = G * beta_th * np.abs(Ts - T_inf) * L**3 / (nu * a_th)
    Nu_N = (0.825 + 0.387 * Ra ** (1 / 6) / (1 + (0.492 / Pr) ** (9 / 16)) ** (8 / 27)) ** 2
    Nu = (np.maximum(Nu_F, 0.0) ** 3 + Nu_N**3) ** (1 / 3)
    return Nu * k / L


def h_rad(T_s, T_a, eps):
    """Linearisierter Strahlungs-Wärmeübergangskoeffizient [W/(m²K)]:
    ε·σ·(T_s²+T_a²)·(T_s+T_a), T in Kelvin ⇒ Q̇ = h_rad·A·(T_s − T_a) exakt."""
    Ts = np.asarray(T_s) + 273.15
    Ta = T_a + 273.15
    return eps * SIGMA_SB * (Ts**2 + Ta**2) * (Ts + Ta)


def brake_energy_per_rotor(
    vp: VehicleParams, v0: float, v1: float, slope_deg: float, t_b: float, n: int = 400, axle: str = "front"
) -> float:
    """Reibenergie einer Scheibe während einer Bremsung [J] (numerisch integriert)."""
    a = (v0 - v1) / t_b
    dt = t_b / n
    v = v0 - a * (np.arange(n) + 0.5) * dt
    return float(np.sum(vp.rotor_power(v, a, slope_deg, axle=axle)) * dt)


def pad_friction_radius(rotor: BrakeRotor, vp: VehicleParams) -> float:
    """Mittlerer Reibradius des Belags bei gleichmäßigem Verschleiß:
    r_m = (r_a,B + r_i,B)/2 mit r_a,B = r_a − Randabstand, r_i,B = r_a,B − Belaghöhe."""
    r_ao = rotor.r_outer - vp.pad_edge
    r_ai = max(r_ao - vp.pad_height, rotor.r_inner)
    return 0.5 * (r_ao + r_ai)


def event_mechanics(vp: VehicleParams, ev: BrakeEvent, r_eff: float) -> Dict[str, float]:
    """Mechanische Kenngrößen eines Ereignisses (Maximum über die Bremsung, eine Vorderscheibe)."""
    a = ev.decel
    v = np.linspace(ev.v_init, ev.v_final, 50)
    Ff, _, _, z, phi, F_eng = vp.axle_friction_forces(v, a, ev.slope_deg)
    F = vp.longitudinal(v, a, ev.slope_deg)[0] - F_eng
    M = Ff * vp.wheel_radius / 2.0  # Reibmoment je Vorderrad
    F_n = M / (2.0 * vp.mu_pad * max(r_eff, 0.01))  # 2 Reibflächen
    f_f, f_r = vp.adhesion(z, F_eng)
    i = int(np.argmax(M))
    return dict(
        E=brake_energy_per_rotor(vp, ev.v_init, ev.v_final, ev.slope_deg, ev.t_brake),
        a=a,
        z=float(z.max()),
        F_veh=float(F.max()),
        M=float(M[i]),
        F_clamp=float(F_n[i]),
        p_contact=float(F_n[i] / vp.pad_area),
        phi=float(phi[i]),
        f_front=float(f_f.max()),
        f_rear=float(f_r.max()),
    )


def sigma_thermal(E_MPa, alpha, nu, dT):
    """σ = E·α·ΔT/(1−ν) [MPa] — vollständig behinderte biaxiale Dehnung."""
    return E_MPa * alpha * dT / (1.0 - nu)


def safety_margin(allow: float, actual: float) -> float:
    if allow <= 0:
        return -100.0
    return max(-100.0, (allow - actual) / allow * 100.0)


# ═════════════════════════════════════════════════════════════════════════════
# SZENARIEN
# ═════════════════════════════════════════════════════════════════════════════
DEFAULT_SCENARIOS: Dict[str, Dict] = {
    "city": dict(dur=600, vi=(8.0, 15.0), dv=(3.0, 8.0), tb=(1.5, 4.0), tc=(8.0, 25.0), sl=0.0),
    "highway": dict(dur=1200, vi=(22.0, 35.0), dv=(5.0, 15.0), tb=(2.0, 6.0), tc=(45.0, 120.0), sl=0.0),
    "mountain": dict(dur=1800, vi=(12.0, 20.0), dv=(2.0, 8.0), tb=(3.0, 8.0), tc=(2.0, 8.0), sl=-5.0),
    "emergency": dict(v0=30.0, v1=0.0, tb=3.5, tc=60.0, sl=0.0),
    # Rennstrecke: a ≤ 20/2.5 = 8 m/s² (0.82 g) — mit Straßenreifen (μ ≈ 1) fahrbar
    "race": dict(dur=1800, vi=(25.0, 40.0), dv=(10.0, 20.0), tb=(2.5, 5.0), tc=(8.0, 20.0), sl=0.0),
    "jam": dict(dur=2400, vi=(2.0, 8.0), dv=(1.0, 5.0), tb=(1.0, 3.0), tc=(5.0, 45.0), sl=0.0),
}


def generate_events(params: Dict, label: str, seed: int = 42) -> List[BrakeEvent]:
    """Erzeugt Bremsereignisse (gleichverteilt in den Bereichen, reproduzierbar über seed)."""
    if "v0" in params:
        return [
            BrakeEvent(
                float(params["v0"]),
                float(params["v1"]),
                float(params["tb"]),
                float(params["tc"]),
                label,
                float(params.get("sl", 0.0)),
            )
        ]
    for k in ("vi", "dv", "tb", "tc"):
        lo, hi = params[k]
        if lo > hi:
            raise ValueError(f"{label}: {k}_min > {k}_max")
        if lo < 0:
            raise ValueError(f"{label}: {k} darf nicht negativ sein")
    if params["tb"][0] <= 0:
        raise ValueError(f"{label}: t_brake_min muss > 0 sein")
    dur = float(params["dur"])
    if dur <= 0:
        raise ValueError(f"{label}: Dauer muss > 0 sein")
    rng = np.random.default_rng(seed)
    sl = float(params.get("sl", 0.0))
    events, elapsed = [], 0.0
    while elapsed < dur:
        v0 = float(rng.uniform(*params["vi"]))
        v1 = max(0.0, v0 - float(rng.uniform(*params["dv"])))
        t_b = float(rng.uniform(*params["tb"]))
        t_c = float(rng.uniform(*params["tc"]))
        events.append(BrakeEvent(v0, v1, t_b, t_c, label, sl))
        elapsed += t_b + t_c
    return events


# ═════════════════════════════════════════════════════════════════════════════
# NORMZYKLEN (Quelle: UN R13-H, Anhang 3; UN R13, Anhang 4 — Absatznummern im Docstring)
# ═════════════════════════════════════════════════════════════════════════════
R13H_TYPE0_V = 100.0  # km/h, Anh. 3 Abs. 2.1.1 (A), Motor ausgekuppelt
R13H_TYPE0_DM = 6.43  # m/s², mittlere Vollverzögerung, Anh. 3 Abs. 2.1.1 (A)
R13H_TYPE0_T_START = 100.0  # °C, obere Grenze 65–100 °C, Anh. 3 Abs. 1.4.1.1
R13H_TYPE1_DECEL = 3.0  # m/s², Anh. 3 Abs. 1.5.1.3
R13H_TYPE1_CYCLE = 45.0  # s,   Anh. 3 Abs. 1.5.1.1
R13H_TYPE1_N = 15  # Anh. 3 Abs. 1.5.1.1
R13H_HOT_MIN_PRESCRIBED = 0.75  # ≥ 75 % des Vorgabewerts (= 4,82 m/s²), Anh. 3 Abs. 1.5.2.2
R13H_HOT_MIN_TYPE0 = 0.60  # ≥ 60 % des Typ-0-Messwerts, Anh. 3 Abs. 1.5.2.2
R13_TYPE2_GRADE = 0.06  # 6 % Gefälle, UN R13 Anh. 4 Abs. 1.6.1
R13_TYPE2_DIST = 6000.0  # m
R13_TYPE2_V = 30.0  # km/h


def r13h_type0_events(v_kmh: float = R13H_TYPE0_V, dm: float = R13H_TYPE0_DM) -> List[BrakeEvent]:
    """UN R13-H Typ-0 (Motor ausgekuppelt): Vollbremsung aus 100 km/h mit d_m = 6,43 m/s²
    (Mindestwert). Anfangstemperatur 65–100 °C (Abs. 1.4.1.1) → simulate(..., T_init=100)."""
    v = v_kmh / 3.6
    return [BrakeEvent(v, 0.0, v / dm, 60.0, "R13-H Typ-0", 0.0)]


def r13h_type1_events(v_max_kmh: float, with_hot_stop: bool = True) -> List[BrakeEvent]:
    """UN R13-H Typ-I (Anh. 3 Abs. 1.5.1.1–1.5.1.3): v₁ = 80 % v_max ≤ 120 km/h, v₂ = 0,5·v₁,
    a = 3 m/s², Δt = 45 s, n = 15. Anschließend Heißbremsung wie Typ-0 (Abs. 1.5.2.1),
    hier mit d_m = 6,43 m/s² (Wärmeeintrag ohne Fading, konservativ).
    Reicht die Beschleunigung für 45 s nicht, verlängert sich der Zyklus (zulässig, Abs. 1.5.1.2)."""
    v1 = min(0.8 * v_max_kmh, 120.0) / 3.6
    v2 = 0.5 * v1
    t_b = (v1 - v2) / R13H_TYPE1_DECEL
    ev = [BrakeEvent(v1, v2, t_b, R13H_TYPE1_CYCLE - t_b, "R13-H Typ-I", 0.0) for _ in range(R13H_TYPE1_N)]
    if with_hot_stop:
        ev += r13h_type0_events()
        ev[-1] = BrakeEvent(ev[-1].v_init, 0.0, ev[-1].t_brake, 60.0, "R13-H Typ-I Heißbremsung", 0.0)
    return ev


def r13_type2_like_events() -> List[BrakeEvent]:
    """Bergab in Anlehnung an UN R13 Typ-II (Anh. 4 Abs. 1.6.1): 6 km mit 30 km/h auf 6 % Gefälle.
    Hinweis: Typ-II gilt nach UN R13 für Fahrzeuge der Klassen M2, M3, N (Bewertungsgrenzen
    nur M3/N3, Abs. 1.6.3); PKW (M1) fallen unter R13-H, das keinen Typ-II-Test enthält.
    Für PKW daher nur „in Anlehnung“; beladen rechnen (vehicle_mass = zul. Gesamtmasse)."""
    v = R13_TYPE2_V / 3.6
    theta = -math.degrees(math.atan(R13_TYPE2_GRADE))
    t_total = R13_TYPE2_DIST / v
    return [BrakeEvent(v, v, 1.0, t_total - 1.0, "Bergab (in Anlehnung an R13 Typ-II)", theta)]


NORM_CYCLES = {
    "r13h_type0": "UN R13-H Typ-0",
    "r13h_type1": "UN R13-H Typ-I (Fading)",
    "r13_type2": "Bergab in Anlehnung an UN R13 Typ-II",
}


def norm_cycle_events(key: str, v_max_kmh: float = 200.0) -> List[BrakeEvent]:
    if key == "r13h_type0":
        return r13h_type0_events()
    if key == "r13h_type1":
        return r13h_type1_events(v_max_kmh)
    if key == "r13_type2":
        return r13_type2_like_events()
    raise ValueError(f"Unbekannter Normzyklus {key}")


def norm_cycle_T_init(key: str) -> Optional[float]:
    """Anfangstemperatur nach Norm (Typ-0: 65–100 °C, obere Grenze; Typ-I: Ausgangszustand
    wie Typ-0 angenommen) — None = Umgebungstemperatur."""
    return R13H_TYPE0_T_START if key in ("r13h_type0", "r13h_type1") else None


CSV_COLUMNS = [
    "duration",
    "v_init_min",
    "v_init_max",
    "dv_min",
    "dv_max",
    "t_brake_min",
    "t_brake_max",
    "t_cool_min",
    "t_cool_max",
    "scenario",
    "slope_deg",
]

CSV_TEMPLATE = (
    ",".join(CSV_COLUMNS) + "\n"
    "600,8.0,15.0,3.0,8.0,1.5,4.0,8.0,25.0,Stadtfahrt,0.0\n"
    "1200,22.0,35.0,5.0,15.0,2.0,6.0,45.0,120.0,Autobahn,0.0\n"
    "900,12.0,20.0,2.0,8.0,3.0,8.0,2.0,8.0,Bergab,-5.0\n"
)


def read_cycle_csv(source) -> pd.DataFrame:
    """Liest eine Fahrzyklus-CSV (',' oder ';' mit Dezimalkomma)."""
    if hasattr(source, "read"):
        raw = source.read()
    else:
        with open(source, "rb") as fh:
            raw = fh.read()
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8-sig")
    first = raw.splitlines()[0] if raw.strip() else ""
    if ";" in first:
        df = pd.read_csv(io.StringIO(raw), sep=";", decimal=",")
    else:
        df = pd.read_csv(io.StringIO(raw))
    df.columns = [str(c).strip() for c in df.columns]
    return df


def events_from_cycle_df(df: pd.DataFrame, seed: int = 42) -> List[BrakeEvent]:
    """Validiert eine Zyklus-Tabelle und erzeugt die Ereignisfolge (ValueError mit Zeilennummer)."""
    missing = [c for c in CSV_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Fehlende Spalten: {', '.join(missing)}")
    if df.empty:
        raise ValueError("Die CSV enthält keine Datenzeilen")
    num_cols = [c for c in CSV_COLUMNS if c != "scenario"]
    events: List[BrakeEvent] = []
    for i, row in df.reset_index(drop=True).iterrows():
        line = i + 2
        try:
            vals = {c: float(row[c]) for c in num_cols}
        except (TypeError, ValueError):
            raise ValueError(f"Zeile {line}: nicht-numerischer Wert") from None
        if any(math.isnan(v) for v in vals.values()):
            raise ValueError(f"Zeile {line}: leere Zelle")
        p = dict(
            dur=vals["duration"],
            vi=(vals["v_init_min"], vals["v_init_max"]),
            dv=(vals["dv_min"], vals["dv_max"]),
            tb=(vals["t_brake_min"], vals["t_brake_max"]),
            tc=(vals["t_cool_min"], vals["t_cool_max"]),
            sl=vals["slope_deg"],
        )
        try:
            events.extend(generate_events(p, str(row["scenario"]), seed=seed + i))
        except ValueError as e:
            raise ValueError(f"Zeile {line}: {e}") from None
    return events


# ═════════════════════════════════════════════════════════════════════════════
# THERMISCHE SIMULATION
# ═════════════════════════════════════════════════════════════════════════════
LEVELS = ["OK", "WARNING", "CRITICAL", "EXTREME", "MAT_EXCEED"]


def build_phases(events, dt_nom: float, accel: float) -> List[List[tuple]]:
    """Fahrprofil je Ereignis als Liste von Phasen (dt, v[n], a[n], Motor geschleppt?).

    1. Bremsung: v linear v_init → v_final, a = Verzögerung, Δt ≤ 0.25 s (≥ 10 Schritte)
    2. Konstantfahrt mit v_final
    3. Übergang auf v_init des nächsten Ereignisses mit |a| = accel (Beschleunigung mit
       Antrieb, d. h. ohne Motorbremse; Verzögern ohne Bremsereignis mit Motorbremse).
       Reicht t_cool nicht aus, wird die Fahrphase verlängert (|a| bleibt ≤ accel) →
       kein Geschwindigkeitssprung, Zyklusdauer kann die Summe der t_cool überschreiten.
    """
    plan = []
    for i, ev in enumerate(events):
        ph = []
        dt_b = min(dt_nom, 0.25, ev.t_brake / 10.0)
        n_b = max(1, int(math.ceil(ev.t_brake / dt_b)))
        v_b = ev.v_init + (ev.v_final - ev.v_init) * (np.arange(n_b) + 0.5) / n_b
        ph.append((ev.t_brake / n_b, v_b, np.full(n_b, ev.decel), True))
        if ev.t_cool > 0:
            v_next = events[i + 1].v_init if i + 1 < len(events) else ev.v_final
            dv = v_next - ev.v_final
            # |a| ≤ accel: reicht t_cool nicht aus, verlängert sich die Übergangsphase
            t_tr = abs(dv) / accel if abs(dv) > 1e-9 else 0.0
            t_cr = max(ev.t_cool - t_tr, 0.0)
            if t_cr > 1e-9:
                n = max(1, int(math.ceil(t_cr / dt_nom)))
                ph.append((t_cr / n, np.full(n, ev.v_final), np.zeros(n), True))
            if t_tr > 1e-9:
                n = max(1, int(math.ceil(t_tr / min(dt_nom, 1.0))))
                v_tr = ev.v_final + dv * (np.arange(n) + 0.5) / n
                ph.append((t_tr / n, v_tr, np.full(n, -dv / t_tr), dv <= 0))
        plan.append(ph)
    return plan


def simulate(
    rotors: Sequence[BrakeRotor],
    events: Sequence[BrakeEvent],
    vp: VehicleParams,
    limits: Optional[ThermalLimits] = None,
    dt_nom: float = 1.0,
    progress: Optional[Callable[[float, str], object]] = None,
    T_init: Optional[float] = None,
) -> Dict:
    """Transiente Simulation aller Werkstoffvarianten (jede als eigenständige Bremse).

    Rückgabe (Auszug): time, speed, brake_flag, power [W je Vorderscheibe],
    T_surf/T_mean/T_pad/T_hub [n_rot, n_t], balance (J), mech, warnings, …
    """
    if not rotors:
        raise ValueError("Keine Rotoren konfiguriert")
    if not events:
        raise ValueError("Keine Bremsereignisse")
    if not (0.01 <= dt_nom <= 10.0):
        raise ValueError("Zeitschritt muss zwischen 0.01 und 10 s liegen")
    vp.validate()
    limits = limits or ThermalLimits()
    limits.validate()

    t_start = time.perf_counter()
    n_rot, N = len(rotors), N_NODES
    Ta = vp.ambient_temp
    mids = [r.material_id for r in rotors]
    eps = np.array([MATERIALS[m]["eps"] for m in mids])
    T_lim = np.array([MATERIALS[m]["T_max"] for m in mids])
    # Wärmeaufteilung β(T) = e_B·A_B/(e_B·A_B + e_S(T_s)·A_S), je Zeitschritt mit T_s
    eB_AB = math.sqrt(PAD_LAMBDA * PAD_RHO * vp.pad_cp) * vp.pad_area
    beta = np.array(
        [heat_partition(m, vp.pad_cp, vp.pad_area / r.face_area) for m, r in zip(mids, rotors, strict=True)]
    )
    beta_E = np.zeros(n_rot)  # Σ β·P·dt (energiegewichtetes Mittel)
    L_disc = np.array([2.0 * r.r_outer for r in rotors])  # charakteristische Länge Konvektion
    A_face = np.array([r.face_area for r in rotors])  # je Seite
    vent_idx = [j for j, r in enumerate(rotors) if r.vented]
    # Kanalwand liegt in Tiefe 'cheek' unter der Reibfläche → Knoten j_c; Fläche je Seite A_ch/2
    vent_node = {j: int(round(rotors[j].cheek / (rotors[j].thickness / 2) * (N_NODES - 1))) for j in vent_idx}
    vent_frac = {j: rotors[j].channel_area / (2.0 * rotors[j].face_area) for j in vent_idx}
    half = np.array([r.thickness / 2 for r in rotors])
    rho_eff = np.array([r.rho_eff for r in rotors])
    dx = half / (N - 1)
    w = np.full(N, 1.0)
    w[0] = w[-1] = 0.5
    vol = w[None, :] * dx[:, None]  # Zellbreite je Fläche [m]
    vfrac = vol / half[:, None]  # Volumenanteile (Σ = 1)
    C_pad = vp.pad_mass * vp.pad_cp
    g_pad = 1.0 / (vp.R_rotor_pad * 2.0 * A_face)  # W/(m²K) je Seitenfläche
    # Radiale Wärmeleitung im Reibring vom Flächenschwerpunktradius r_c zum Innenrand r_i:
    # R_Ring = ln(r_c/r_i)/(2π·λ·t); danach Topf/Nabe mit R_hub (Reihenschaltung)
    r_c = np.array([math.sqrt((r.r_outer**2 + r.r_inner**2) / 2.0) for r in rotors])
    geo_ring = np.array(
        [math.log(rc / r.r_inner) / (2 * math.pi * r.thickness) for rc, r in zip(r_c, rotors, strict=True)]
    )
    is_front = np.array([r.axle == "front" for r in rotors])
    fronts = [r for r in rotors if r.axle == "front"] or list(rotors)
    r_eff = float(np.mean([pad_friction_radius(r, vp) for r in fronts]))
    mech = [event_mechanics(vp, ev, r_eff) for ev in events]

    plan = build_phases(events, dt_nom, vp.accel)
    n_t = 1 + sum(len(p[1]) for ph in plan for p in ph)
    time_a = np.zeros(n_t)
    speed = np.zeros(n_t)
    power = np.zeros(n_t)
    power_r = np.zeros(n_t)
    speed[0] = events[0].v_init * 3.6
    flag = np.zeros(n_t, dtype=np.int8)
    T_s_a = np.empty((n_rot, n_t))
    T_m_a = np.empty((n_rot, n_t))
    T_p_a = np.empty((n_rot, n_t))
    T_h_a = np.empty((n_rot, n_t))
    T0 = Ta if T_init is None else float(T_init)  # Anfangstemperatur Scheibe/Belag/Nabe
    for arr in (T_s_a, T_m_a, T_p_a, T_h_a):
        arr[:, 0] = T0

    T = np.full((n_rot, N), T0, float)
    Tp = np.full(n_rot, T0, float)
    Th = np.full(n_rot, T0, float)
    keys = (
        "E_fric",
        "E_rotor_in",
        "E_pad_in",
        "Q_conv",
        "Q_rad",
        "Q_hub",
        "Q_rotor_pad",
        "Q_pad_amb",
        "Q_hub_amb",
        "E_stored_rotor",
        "E_stored_pad",
        "E_stored_hub",
    )
    bal = {k: np.zeros(n_rot) for k in keys}
    sig_ax = np.zeros(n_rot)
    sig_rad = np.zeros(n_rot)
    sig_ax_t = np.zeros(n_rot)
    sig_ax_c = np.zeros(n_rot)  # max. Zug / max. Druck (negativ)
    T_in_max = np.full(n_rot, Ta)  # max. Temperatur Innenrand Reibring
    sig_ax_ser = np.zeros((n_rot, n_t))
    sig_rad_ser = np.zeros((n_rot, n_t))  # σ(t) für Rainflow
    eps_ax_ser = np.zeros((n_rot, n_t))
    eps_rad_ser = np.zeros((n_rot, n_t))  # ε(t) für LCF
    marg_min = np.full(n_rot, 100.0)
    sig_at = {"ax_T": np.full(n_rot, Ta), "rad_T": np.full(n_rot, Ta)}
    time_above = {k: np.zeros(n_rot) for k in ("warning", "critical", "extreme", "material")}
    level_now: Dict[str, int] = {}
    warnings: List[Dict] = []

    # Werkstoffkennwerte als 1-K-Tabellen (vektorisierter Zugriff je Zeitschritt)
    E0 = np.array([MATERIALS[m]["E"] for m in mids])
    S0 = np.array([MATERIALS[m]["strength"] for m in mids])
    SC0 = np.array([MATERIALS[m].get("strength_c", MATERIALS[m]["strength"]) for m in mids])
    alpha = np.array([MATERIALS[m]["alpha"] for m in mids])
    nu = np.array([MATERIALS[m]["nu"] for m in mids])
    grid = np.arange(0, int(T_NUM_MAX) + 1, dtype=float)
    tab = {
        "lam": np.vstack([lam_of(m, grid) for m in mids]),
        "cp": np.vstack([cp_of(m, grid) for m in mids]),
        "kE": np.vstack([_interp(MATERIALS[m]["kE"], grid) for m in mids]),
        "kS": np.vstack([_interp(MATERIALS[m]["kS"], grid) for m in mids]),
    }
    tab["eff"] = np.sqrt(tab["lam"] * tab["cp"] * np.array([MATERIALS[m]["rho"] for m in mids])[:, None])
    rows = np.arange(n_rot)

    def look(name, Tv):
        idx = np.clip(np.rint(Tv), 0, T_NUM_MAX).astype(int)
        return tab[name][rows[:, None], idx] if idx.ndim == 2 else tab[name][rows, idx]

    def kE(Tv):
        return look("kE", Tv)

    def kS(Tv):
        return look("kS", Tv)

    def lam_nodes(Tm):
        return look("lam", Tm)

    def cp_nodes(Tm):
        return look("cp", Tm)

    def log_levels(t_now, Ts):
        for j in range(n_rot):
            comps = []
            lv = (
                4
                if Ts[j] > T_lim[j]
                else 3
                if Ts[j] > limits.extreme
                else 2
                if Ts[j] > limits.critical
                else 1
                if Ts[j] > limits.warning
                else 0
            )
            comps.append((f"Rotor {j + 1}", lv, Ts[j], f"R{j + 1} {rotors[j].short_name} (Oberfläche)"))
            plv = 2 if Tp[j] > limits.pad_critical else 1 if Tp[j] > limits.pad_warning else 0
            comps.append((f"Belag {j + 1}", plv, Tp[j], f"Belag R{j + 1}"))
            hlv = 2 if Th[j] > limits.hub_critical else 1 if Th[j] > limits.hub_warning else 0
            comps.append((f"Nabe {j + 1}", hlv, Th[j], f"Nabe/Radlager R{j + 1}"))
            for comp, lvl, val, txt in comps:
                if lvl > level_now.get(comp, 0):
                    warnings.append(
                        dict(
                            time=t_now,
                            comp=comp,
                            material=rotors[j].short_name,
                            T=float(val),
                            level=LEVELS[lvl],
                            msg=f"{txt}: {val:.1f} °C → {LEVELS[lvl]}",
                        )
                    )
                level_now[comp] = lvl

    k = 0
    t_now = 0.0
    report_every = max(1, (n_t - 1) // 100)
    for ei, (ev, phases) in enumerate(zip(events, plan, strict=True)):
        for dt, v_arr, a_arr, engine in phases:
            Pf_arr, Pr_arr = vp.axle_powers(v_arr, a_arr, ev.slope_deg, engine)
            for v, Pf, Pr in zip(v_arr, Pf_arr, Pr_arr, strict=True):
                P = np.where(is_front, Pf, Pr)  # Reibleistung je Scheibe [W]
                # Kontakt Scheibe↔Belag nur außerhalb der Reibung (sonst über β erfasst)
                g_pc = np.where(P > 1.0, 0.0, g_pad)
                h_c = vp.h_conv_factor * h_conv(v, T[:, 0], Ta, L_disc)
                Ts_old = T[:, 0].copy()
                hr = h_rad(Ts_old, Ta, eps)
                h_s = h_c + hr
                lam = lam_nodes(T)
                cap = rho_eff[:, None] * cp_nodes(T) * vol  # J/(m²K)
                K = 0.5 * (lam[:, :-1] + lam[:, 1:]) / dx[:, None]  # W/(m²K)
                beta = eB_AB / (eB_AB + look("eff", Ts_old) * A_face)
                beta_E += beta * P * dt
                q_in = (1.0 - beta) * P / (2.0 * A_face)  # W/m² je Seite
                # Tridiagonales System (implizit): a_j T_{j-1} + b_j T_j + c_j T_{j+1} = d_j
                R_ring = geo_ring / look("lam", np.sum(T * vfrac, axis=1))
                g_hub = 1.0 / ((vp.R_hub + R_ring) * 2.0 * A_face)
                diag = cap / dt + g_hub[:, None] * vfrac
                lo = np.zeros((n_rot, N))
                up = np.zeros((n_rot, N))
                diag[:, :-1] += K
                diag[:, 1:] += K
                up[:, :-1] = -K
                lo[:, 1:] = -K
                rhs = cap / dt * T + g_hub[:, None] * vfrac * Th[:, None]
                diag[:, 0] += h_s + g_pc
                rhs[:, 0] += q_in + h_s * Ta + g_pc * Tp
                h_vent = np.zeros(n_rot)
                for j in vent_idx:  # Kanalkonvektion am Knoten der Kanalwand
                    jc = vent_node[j]
                    h_vent[j] = float(channel_htc(v, rotors[j], vp.wheel_radius, T[j, jc], Ta)) * vent_frac[j]
                    diag[j, jc] += h_vent[j]
                    rhs[j, jc] += h_vent[j] * Ta
                # Thomas-Algorithmus (vektorisiert über Werkstoffe)
                cp_ = np.zeros((n_rot, N))
                dp_ = np.zeros((n_rot, N))
                cp_[:, 0] = up[:, 0] / diag[:, 0]
                dp_[:, 0] = rhs[:, 0] / diag[:, 0]
                for i in range(1, N):
                    den = diag[:, i] - lo[:, i] * cp_[:, i - 1]
                    cp_[:, i] = up[:, i] / den
                    dp_[:, i] = (rhs[:, i] - lo[:, i] * dp_[:, i - 1]) / den
                Tn = np.empty_like(T)
                Tn[:, -1] = dp_[:, -1]
                for i in range(N - 2, -1, -1):
                    Tn[:, i] = dp_[:, i] - cp_[:, i] * Tn[:, i + 1]

                Ts = Tn[:, 0]
                Tm = np.sum(Tn * vfrac, axis=1)
                two_A = 2.0 * A_face
                Qc = h_c * (Ts - Ta) * two_A
                for j in vent_idx:
                    Qc[j] += h_vent[j] * (Tn[j, vent_node[j]] - Ta) * two_A[j]
                Qr = hr * (Ts - Ta) * two_A
                Qp = g_pc * (Ts - Tp) * two_A
                Qk = g_hub * np.sum(vfrac * (Tn - Th[:, None]), axis=1) * two_A
                Qpa = vp.hA_pad * (Tp - Ta)
                Qha = vp.hA_hub * (Th - Ta)
                P_p = beta * P
                dE_rot = np.sum(cap * (Tn - T), axis=1) * two_A
                Tp_new = Tp + (P_p + Qp - Qpa) / C_pad * dt
                Th_new = Th + (Qk - Qha) / vp.C_hub * dt

                bal["E_fric"] += P * dt
                bal["E_rotor_in"] += (1 - beta) * P * dt
                bal["E_pad_in"] += P_p * dt
                bal["Q_conv"] += Qc * dt
                bal["Q_rad"] += Qr * dt
                bal["Q_hub"] += Qk * dt
                bal["Q_rotor_pad"] += Qp * dt
                bal["Q_pad_amb"] += Qpa * dt
                bal["Q_hub_amb"] += Qha * dt
                bal["E_stored_rotor"] += dE_rot
                bal["E_stored_pad"] += C_pad * (Tp_new - Tp)
                bal["E_stored_hub"] += vp.C_hub * (Th_new - Th)

                T = np.minimum(Tn, T_NUM_MAX)
                Tp = Tp_new
                Th = Th_new
                if not np.all(np.isfinite(T)):
                    raise FloatingPointError("Numerische Instabilität — Zeitschritt verkleinern")

                # Spannungen (Vorzeichen: + Zug, − Druck)
                # Dickenrichtung, biegefreie Platte: σ_s = −E·α·(T_s − T_m)/(1−ν)
                #   Aufheizen (T_s > T_m) → Druck an der Oberfläche, Abkühlen (T_s < T_m) → Zug
                s_ax = -E0 * kE(Ts) * alpha * (Ts - Tm) / (1 - nu)
                # Umfangsspannung am Innenrand des Reibrings (freie dünne Ringscheibe,
                # Timoshenko/Goodier): σ_θ(r_i) = α·E·(T̄ − T_i), T_i = T_m − Q̇_Nabe·R_Ring
                T_i = Tm - Qk * R_ring
                s_rad = E0 * kE(T_i) * alpha * (Tm - T_i)
                allow_ax = np.where(s_ax >= 0, S0, SC0) * kS(Ts)  # Zug: R_m/R_p0,2, Druck: Druckfestigkeit
                allow_rad = np.where(s_rad >= 0, S0, SC0) * kS(T_i)
                s_rad_abs = np.abs(s_rad)
                sig_rad_ser[:, k + 1] = s_rad
                T_in_max = np.maximum(T_in_max, T_i)
                marg = np.minimum((allow_ax - np.abs(s_ax)) / allow_ax, (allow_rad - s_rad_abs) / allow_rad) * 100
                sig_ax_t = np.maximum(sig_ax_t, s_ax)
                sig_ax_c = np.minimum(sig_ax_c, s_ax)
                upd = np.abs(s_ax) > sig_ax
                sig_ax = np.where(upd, np.abs(s_ax), sig_ax)
                sig_at["ax_T"] = np.where(upd, Ts, sig_at["ax_T"])
                sig_ax_ser[:, k + 1] = s_ax
                upd = s_rad_abs > np.abs(sig_rad)
                sig_rad = np.where(upd, s_rad, sig_rad)
                sig_at["rad_T"] = np.where(upd, T_i, sig_at["rad_T"])
                marg_min = np.minimum(marg_min, np.maximum(marg, -100.0))
                # mechanische Dehnung (dehnungsgesteuert, für LCF): ε = −α(T_s−T_m) bzw. α(T_m−T_i)
                eps_ax_ser[:, k + 1] = -alpha * (Ts - Tm)
                eps_rad_ser[:, k + 1] = alpha * (Tm - T_i)

                k += 1
                t_now += dt
                time_a[k] = t_now
                speed[k] = v * 3.6
                power[k] = Pf
                power_r[k] = Pr
                flag[k] = 1 if Pf > 1.0 else 0
                T_s_a[:, k] = Ts
                T_m_a[:, k] = Tm
                T_p_a[:, k] = Tp
                T_h_a[:, k] = Th
                time_above["warning"] += dt * (Ts > limits.warning)
                time_above["critical"] += dt * (Ts > limits.critical)
                time_above["extreme"] += dt * (Ts > limits.extreme)
                time_above["material"] += dt * (Ts > T_lim)
                log_levels(t_now, Ts)
                if progress and (k % report_every == 0 or k == n_t - 1):
                    progress(k / (n_t - 1), f"Ereignis {ei + 1}/{len(events)}")

    bal["residual"] = (
        bal["E_fric"]
        - bal["Q_conv"]
        - bal["Q_rad"]
        - bal["Q_pad_amb"]
        - bal["Q_hub_amb"]
        - bal["E_stored_rotor"]
        - bal["E_stored_pad"]
        - bal["E_stored_hub"]
    )
    dt_arr = np.diff(time_a, prepend=0.0)
    return dict(
        time=time_a,
        speed=speed,
        brake_flag=flag,
        power=power,
        power_rear=power_r,
        T_surf=T_s_a,
        T_mean=T_m_a,
        temps=T_s_a,
        T_pad=T_p_a,
        T_hub=T_h_a,
        rotors=list(rotors),
        events=list(events),
        mech=mech,
        beta=np.where(bal["E_fric"] > 0, beta_E / np.maximum(bal["E_fric"], 1e-30), beta),
        balance=bal,
        warnings=warnings,
        time_above=time_above,
        stress=dict(
            ax=sig_ax,
            rad=sig_rad,
            ax_T=sig_at["ax_T"],
            rad_T=sig_at["rad_T"],
            ax_t=sig_ax_t,
            ax_c=sig_ax_c,
            margin=marg_min,
            T_inner_max=T_in_max,
            ax_series=sig_ax_ser,
            rad_series=sig_rad_ser,
        ),
        fatigue=fatigue_assessment(mids, sig_ax_ser, sig_rad_ser, eps_ax_ser, eps_rad_ser, T_s_a.max(axis=1), T_in_max),
        energy_per_rotor_kJ=float(np.sum(power * dt_arr) / 1e3),
        energy_rear_kJ=float(np.sum(power_r * dt_arr) / 1e3),
        peak_power_kW=float(np.max(power) / 1e3),
        T_max=T_s_a.max(axis=1),
        T_mean_max=T_m_a.max(axis=1),
        T_final=T_m_a[:, -1],
        T_pad_max=T_p_a.max(axis=1),
        T_hub_max=T_h_a.max(axis=1),
        scenario=events[0].scenario,
        dt=dt_nom,
        vehicle=asdict(vp),
        limits=asdict(limits),
        timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        cpu_time=time.perf_counter() - t_start,
    )


# ═════════════════════════════════════════════════════════════════════════════
# AUSWERTUNG
# ═════════════════════════════════════════════════════════════════════════════
RESULT_COLUMNS = [
    "material",
    "axle",
    "T_max",
    "T_mean_max",
    "T_final",
    "T_lim",
    "util",
    "t_above_warn",
    "T_pad_max",
    "T_hub_max",
    "beta",
    "sigma_ax_t",
    "sigma_ax_c",
    "sigma_rad",
    "strength_kind",
    "margin",
    "fatigue_D_hcf",
    "fatigue_D_lcf",
    "fatigue_D",
    "repeats",
    "mu_min",
    "F_clamp_max_kN",
    "verdict",
]
FATIGUE_MIN_REPEATS = 100  # < 100 zulässige Wiederholungen des Zyklus ⇒ MARGINAL


def analyse(res: Dict) -> tuple:
    """KPIs und Ergebnistabelle (Spalten = RESULT_COLUMNS, sprachneutral)."""
    t = res["time"]
    Ts = res["T_surf"]
    rotors = res["rotors"]
    Ta = res["vehicle"]["ambient_temp"]
    mech = res["mech"]
    bf = res["brake_flag"]
    dt_arr = np.diff(t, prepend=0.0)
    kpi = dict(
        duration=round(float(t[-1]), 1),
        brake_ev=len(res["events"]),
        energy_rotor=round(res["energy_per_rotor_kJ"], 1),
        energy_rear=round(res["energy_rear_kJ"], 1),
        peak_P=round(res["peak_power_kW"], 1),
        T_rot_max=round(float(Ts.max()), 1),
        T_mean_max=round(float(res["T_mean"].max()), 1),
        T_pad_max=round(float(res["T_pad"].max()), 1),
        T_hub_max=round(float(res["T_hub"].max()), 1),
        n_warn=len(res["warnings"]),
        cpu=round(res["cpu_time"], 3),
        M_max=round(max(m["M"] for m in mech), 1),
        F_clamp_max=round(max(m["F_clamp"] for m in mech), 0),
        p_max=round(max(m["p_contact"] for m in mech) / 1e6, 2),
        a_max=round(max(m["a"] for m in mech), 2),
        z_max=round(max(m["z"] for m in mech), 3),
        f_front_max=round(max(m["f_front"] for m in mech), 3),
        f_rear_max=round(max(m["f_rear"] for m in mech), 3),
        brake_time_share=round(float(np.sum(dt_arr * (bf > 0)) / max(t[-1], 1e-9)) * 100, 1),
    )
    st = res["stress"]
    fat = res["fatigue"]
    fade = fade_assessment(res)
    rows = []
    for i, rot in enumerate(rotors):
        m = MATERIALS[rot.material_id]
        T_mx = float(Ts[i].max())
        util = min(200.0, max(0.0, (T_mx - Ta) / max(1.0, m["T_max"] - Ta) * 100.0))
        marg = float(st["margin"][i])
        D = float(fat["damage"][i])
        rep = float(fat["repeats"][i])
        Tp_mx = float(res["T_pad"][i].max())
        Th_mx = float(res["T_hub"][i].max())
        lim = res["limits"]
        mu_ratio = fade["mu_ratio_min"][i]
        if (
            T_mx > m["T_max"]
            or marg < 0
            or D >= 1.0
            or Tp_mx > lim["pad_critical"]
            or Th_mx > lim["hub_critical"]
            or mu_ratio < R13H_HOT_MIN_TYPE0
        ):
            verdict = "FAIL"
        elif (
            util >= 80
            or marg < 20
            or rep < FATIGUE_MIN_REPEATS
            or Tp_mx > lim["pad_warning"]
            or Th_mx > lim["hub_warning"]
            or mu_ratio < R13H_HOT_MIN_PRESCRIBED
        ):
            verdict = "MARGINAL"
        else:
            verdict = "OK"
        rows.append(
            dict(
                mu_min=round(float(fade["mu_min"][i]), 3),
                F_clamp_max_kN=round(float(fade["F_clamp_max"][i]) / 1e3, 2),
                material=rot.name,
                axle="VA" if rot.axle == "front" else "HA",
                fatigue_D=float(f"{D:.3g}"),
                repeats=float(f"{min(rep, 1e12):.3g}"),
                fatigue_D_hcf=float(f"{float(fat['damage_hcf'][i]):.3g}"),
                fatigue_D_lcf=(
                    float(f"{float(fat['damage_lcf'][i]):.3g}") if not np.isnan(fat["damage_lcf"][i]) else float("nan")
                ),
                T_max=round(T_mx, 1),
                T_mean_max=round(float(res["T_mean"][i].max()), 1),
                T_final=round(float(res["T_final"][i]), 1),
                T_lim=int(m["T_max"]),
                util=round(util, 1),
                t_above_warn=round(float(res["time_above"]["warning"][i]), 1),
                T_pad_max=round(float(res["T_pad"][i].max()), 1),
                T_hub_max=round(float(res["T_hub"][i].max()), 1),
                beta=round(float(res["beta"][i]), 4),
                sigma_ax_t=round(float(st["ax_t"][i]), 1),
                sigma_ax_c=round(float(st["ax_c"][i]), 1),
                sigma_rad=round(float(st["rad"][i]), 1),
                strength_kind="R_m" if m["brittle"] else "R_p0.2",
                margin=round(marg, 1),
                verdict=verdict,
            )
        )
    return kpi, pd.DataFrame(rows)[RESULT_COLUMNS]


def fade_assessment(res: Dict) -> Dict[str, np.ndarray]:
    """Fading-Auswertung je Scheibe mit μ(T_Oberfläche) während der Reibphasen.

    Reibmoment je Scheibe M = P·r_Rad/v, Spannkraft F_N = M/(2·μ(T)·r_m).
    mu_ratio_min = min μ(T)/μ₀ — bei gleicher Pedalkraft entspricht das dem Verhältnis
    Heiß-/Kaltverzögerung (Kriterien R13-H Anh. 3 Abs. 1.5.2.2: ≥ 60 % des Typ-0-Werts,
    ≥ 75 % des Vorgabewerts; Letzteres hier mit d_Typ0 = 6,43 m/s² angenommen).
    """
    vp = VehicleParams(**res["vehicle"])
    v = res["speed"] / 3.6
    n = len(res["rotors"])
    mu_min = np.full(n, vp.mu_pad)
    F_max = np.zeros(n)
    ratio = np.ones(n)
    for i, rot in enumerate(res["rotors"]):
        P = res["power"] if rot.axle == "front" else res["power_rear"]
        act = (P > 1.0) & (v > 0.05)
        if not act.any():
            continue
        mu = vp.mu_at(res["T_surf"][i][act])
        M = P[act] * vp.wheel_radius / v[act]
        F_N = M / (2.0 * mu * pad_friction_radius(rot, vp))
        mu_min[i] = float(mu.min())
        F_max[i] = float(F_N.max())
        ratio[i] = mu_min[i] / vp.mu_pad
    return dict(mu_min=mu_min, F_clamp_max=F_max, mu_ratio_min=ratio)


def r13h_hot_performance(res: Dict) -> pd.DataFrame:
    """Heißwirkung nach R13-H Typ-I: Verhältnis μ bei Beginn der letzten Bremsung (Heißbremsung)
    zu μ bei Beginn der ersten Bremsung (kalt). Anforderungen Anh. 3 Abs. 1.5.2.2."""
    vp = VehicleParams(**res["vehicle"])
    bf = res["brake_flag"]
    starts = np.where(np.diff(np.concatenate(([0], bf))) == 1)[0]
    if len(starts) < 2:
        raise ValueError("Mindestens zwei Bremsungen nötig (Heizzyklen + Heißbremsung)")
    k_cold, k_hot = starts[0], starts[-1]
    rows = []
    for i, rot in enumerate(res["rotors"]):
        r = float(vp.mu_at(res["T_surf"][i][k_hot]) / vp.mu_at(res["T_surf"][i][k_cold]))
        rows.append(
            dict(
                material=rot.name,
                T_hot_start=round(float(res["T_surf"][i][k_hot]), 1),
                mu_ratio=round(r, 3),
                dm_hot_if_cold_6_43=round(R13H_TYPE0_DM * r, 2),
                pass_60pct_type0=r >= R13H_HOT_MIN_TYPE0,
                pass_75pct_prescribed=r >= R13H_HOT_MIN_PRESCRIBED,
            )
        )
    return pd.DataFrame(rows)


def balance_table(res: Dict) -> pd.DataFrame:
    """Energiebilanz je Variante in kJ (Summe der Pfade = Reibenergie)."""
    b = res["balance"]
    rows = []
    for i, rot in enumerate(res["rotors"]):
        E = b["E_fric"][i]
        rows.append(
            dict(
                material=rot.short_name,
                E_fric=E / 1e3,
                Q_conv=b["Q_conv"][i] / 1e3,
                Q_rad=b["Q_rad"][i] / 1e3,
                Q_hub_amb=b["Q_hub_amb"][i] / 1e3,
                Q_pad_amb=b["Q_pad_amb"][i] / 1e3,
                E_stored=(b["E_stored_rotor"][i] + b["E_stored_pad"][i] + b["E_stored_hub"][i]) / 1e3,
                residual_pct=(b["residual"][i] / E * 100) if E > 0 else 0.0,
            )
        )
    return pd.DataFrame(rows).round(3)


def timeseries_df(res: Dict, max_points: Optional[int] = None) -> pd.DataFrame:
    n = len(res["time"])
    idx = (
        np.arange(n)
        if not max_points or n <= max_points
        else np.unique(np.round(np.linspace(0, n - 1, max_points)).astype(int))
    )
    d = {
        "t_s": res["time"][idx].round(3),
        "v_kmh": res["speed"][idx].round(2),
        "brake": res["brake_flag"][idx],
        "P_rotor_kW": (res["power"][idx] / 1e3).round(3),
    }
    for key, lbl in (("T_surf", "Tsurf"), ("T_mean", "Tmean"), ("T_pad", "Tpad"), ("T_hub", "Thub")):
        for i in range(len(res["rotors"])):
            d[f"{lbl}_R{i + 1}_C"] = res[key][i][idx].round(2)
    return pd.DataFrame(d)


# ═════════════════════════════════════════════════════════════════════════════
# KOMMANDOZEILE
# ═════════════════════════════════════════════════════════════════════════════
def _cli(argv=None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="Bremsscheiben-Thermoanalyse (ohne GUI)")
    ap.add_argument("csv", nargs="?", help="Fahrzyklus-CSV (ohne Angabe: --scenario)")
    ap.add_argument("--scenario", default="city", choices=list(DEFAULT_SCENARIOS))
    ap.add_argument("--dt", type=float, default=1.0, help="Zeitschritt [s]")
    ap.add_argument("--out", help="Ergebnis-CSV schreiben")
    a = ap.parse_args(argv)
    import logging
    import sys

    log = logging.getLogger("brake_disc.model")
    if not log.handlers:
        h = logging.StreamHandler(sys.stdout)
        h.setFormatter(logging.Formatter("%(message)s"))
        log.addHandler(h)
    log.setLevel(logging.INFO)
    events = (
        events_from_cycle_df(read_cycle_csv(a.csv))
        if a.csv
        else generate_events(DEFAULT_SCENARIOS[a.scenario], a.scenario)
    )
    res = simulate(default_rotors(), events, VehicleParams(), dt_nom=a.dt)
    kpi, df = analyse(res)
    pd.set_option("display.width", 250)
    log.info(
        "Ereignisse: %s  Dauer: %s s  E/Rotor: %s kJ  P_peak: %s kW  z_max: %s  Rechenzeit: %s s",
        kpi["brake_ev"],
        kpi["duration"],
        kpi["energy_rotor"],
        kpi["peak_P"],
        kpi["z_max"],
        kpi["cpu"],
    )
    log.info("%s", df.to_string(index=False))
    if a.out:
        df.to_csv(a.out, index=False, encoding="utf-8-sig")
        log.info("→ %s", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
