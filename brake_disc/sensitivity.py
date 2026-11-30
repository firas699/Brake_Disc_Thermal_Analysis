"""Sensitivitätsanalyse für brake_disc.model: One-at-a-time ±Δ und Streuung über Zufalls-Seeds.

Beispiel:
    from brake_disc import model as bm, sensitivity as sa
    df = sa.one_at_a_time(lambda: [bm.make_rotor(10)],
                          bm.generate_events(bm.DEFAULT_SCENARIOS["mountain"], "m"),
                          bm.VehicleParams())
    fig = sa.tornado(df, "T_max")
"""

from __future__ import annotations

from dataclasses import replace
from typing import Callable, Dict, List, Sequence

import numpy as np
import pandas as pd

from brake_disc import model as bm

# Wichtigste Eingaben (VehicleParams-Felder); "disc_mass" skaliert die Scheibenmasse
DEFAULT_PARAMS: Sequence[str] = (
    "vehicle_mass",
    "front_axle_ratio",
    "wheel_radius",
    "wheel_inertia",
    "cw",
    "f_roll",
    "h_conv_factor",
    "R_hub",
    "C_hub",
    "hA_hub",
    "pad_cp",
    "R_rotor_pad",
    "accel",
    "disc_mass",
)

METRICS = {
    "T_max": lambda res, kpi, df: float(df["T_max"].iloc[0]),
    "T_hub_max": lambda res, kpi, df: float(df["T_hub_max"].iloc[0]),
    "margin": lambda res, kpi, df: float(df["margin"].iloc[0]),
}


def _run(rotors: List[bm.BrakeRotor], events, vp: bm.VehicleParams, dt: float):
    res = bm.simulate(rotors, events, vp, dt_nom=dt)
    kpi, df = bm.analyse(res)
    return res, kpi, df


def one_at_a_time(
    rotor_factory: Callable[[], List[bm.BrakeRotor]],
    events,
    vp: bm.VehicleParams,
    params: Sequence[str] = DEFAULT_PARAMS,
    rel: float = 0.10,
    dt: float = 1.0,
    metrics: Sequence[str] = ("T_max", "T_hub_max", "margin"),
) -> pd.DataFrame:
    """Jeder Parameter einzeln um −rel und +rel verändert; alle anderen auf Basiswert.

    Rückgabe: eine Zeile je (Parameter, Kennzahl) mit Basiswert, Wert bei −rel/+rel und Spanne.
    """
    base = _run(rotor_factory(), events, vp, dt)
    base_val = {m: METRICS[m](*base) for m in metrics}
    rows = []
    for p in params:
        out = {}
        for sign in (-1, +1):
            f = 1.0 + sign * rel
            rotors = rotor_factory()
            vpx = vp
            if p == "disc_mass":
                rotors = [replace(r, mass=r.mass * f) for r in rotors]
                x0 = rotors[0].mass / f
            else:
                x0 = getattr(vp, p)
                vpx = replace(vp, **{p: x0 * f})
            out[sign] = _run(rotors, events, vpx, dt)
        for m in metrics:
            lo, hi = METRICS[m](*out[-1]), METRICS[m](*out[+1])
            rows.append(dict(param=p, metric=m, base_input=x0, base=base_val[m], low=lo, high=hi, span=abs(hi - lo)))
    return pd.DataFrame(rows)


def seed_spread(
    params: Dict,
    rotor_factory: Callable[[], List[bm.BrakeRotor]],
    vp: bm.VehicleParams,
    seeds: Sequence[int] = tuple(range(10)),
    dt: float = 1.0,
) -> pd.DataFrame:
    """Kennzahlen für mehrere Zufalls-Seeds desselben Szenarios."""
    rows = []
    for s in seeds:
        res, kpi, df = _run(rotor_factory(), bm.generate_events(params, "seed", seed=int(s)), vp, dt)
        rows.append(
            dict(
                seed=int(s),
                n_events=kpi["brake_ev"],
                energy_MJ=kpi["energy_rotor"] / 1e3,
                T_max=float(df["T_max"].iloc[0]),
                T_hub_max=float(df["T_hub_max"].iloc[0]),
                margin=float(df["margin"].iloc[0]),
                verdict=df["verdict"].iloc[0],
            )
        )
    return pd.DataFrame(rows)


def tornado(df: pd.DataFrame, metric: str = "T_max", title: str = ""):
    """Tornado-Diagramm: Balken von Wert(−Δ) bis Wert(+Δ) um den Basiswert, sortiert nach Spanne."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = df[df["metric"] == metric].sort_values("span")
    base = float(d["base"].iloc[0])
    fig, ax = plt.subplots(figsize=(9, 0.45 * len(d) + 1.5))
    y = np.arange(len(d))
    ax.barh(y, d["low"] - base, left=base, color="#2f81f7", label="−10 %")
    ax.barh(y, d["high"] - base, left=base, color="#f85149", alpha=0.8, label="+10 %")
    ax.axvline(base, color="black", lw=1)
    ax.set_yticks(y)
    ax.set_yticklabels(d["param"])
    ax.set_xlabel(metric)
    ax.set_title(title or f"Sensitivität {metric} (Basis {base:.1f})")
    ax.legend(loc="lower right")
    fig.tight_layout()
    return fig
