"""Tabellen für Werkstoffe und Fahrzeugparameter."""

import pandas as pd

from brake_disc import model as bm
from brake_disc.model import MATERIALS
from brake_disc.ui.i18n import T, is_de


def _fmt_prop(p, unit_T="·T"):
    return "EN 1993-1-2" if p == "ec3" else f"{p[0]:g} {p[1]:+g}{unit_T}"


def materials_df(ids) -> pd.DataFrame:
    rows = []
    for mid in ids:
        m_ = MATERIALS[mid]
        rows.append(
            {
                "Werkstoff / Material": m_["name"],
                "ρ [kg/m³]": m_["rho"],
                "λ(T) [W/mK]": _fmt_prop(m_["lam"]),
                "c(T) [J/kgK]": _fmt_prop(m_["cp"]),
                "λ₂₀ [W/mK]": round(float(bm.lam_of(mid, 20.0)), 1),
                "E [GPa]": m_["E"] / 1e3,
                "ν": m_["nu"],
                "α [10⁻⁶/K]": round(m_["alpha"] * 1e6, 1),
                "Festigkeit [MPa]": f"{m_['strength']:.0f} ({'R_m' if m_['brittle'] else 'R_p0,2'})",
                "ε": m_["eps"],
                "T_max [°C]": int(m_["T_max"]),
                "Quelle / Source": m_["src"],
            }
        )
    return pd.DataFrame(rows).set_index("Werkstoff / Material")


def vehicle_table(vp: bm.VehicleParams) -> pd.DataFrame:
    de = is_de()
    rows = [
        (T("vm"), f"{vp.vehicle_mass:.0f} kg"),
        ("m_eff", f"{vp.m_eff:.0f} kg"),
        (T("wr"), f"{vp.wheel_radius:.3f} m"),
        (T("Iw"), f"{vp.wheel_inertia:.2f} kg·m²"),
        (T("Ta"), f"{vp.ambient_temp:.1f} °C"),
        (T("cw"), f"{vp.cw:.2f}"),
        (T("fA"), f"{vp.frontal_area:.2f} m²"),
        (T("fr"), f"{vp.f_roll:.3f}"),
        (T("wb"), f"{vp.wheelbase:.2f} m"),
        (T("hcg"), f"{vp.h_cg:.2f} m"),
        (T("psi"), f"{vp.psi_front:.2f}"),
        (T("fa"), f"{vp.front_axle_ratio:.2f}"),
        (T("ebd"), ("ja" if de else "yes") if vp.ebd else ("nein" if de else "no")),
        (T("muR"), f"{vp.mu_road:.2f}"),
        (T("regen"), f"{vp.regen_eff * 100:.0f} %"),
        (T("Preg"), f"{vp.regen_power_max / 1e3:.0f} kW"),
        (T("vreg"), f"{vp.regen_v_min:.1f} m/s"),
        (T("drv"), vp.drive_axle),
        (T("mu"), f"{vp.mu_pad:.2f}"),
        (T("pa"), f"{vp.pad_area * 1e4:.0f} cm²"),
        (T("pm"), f"{vp.pad_mass:.2f} kg"),
        (T("pcp"), f"{vp.pad_cp:.0f} J/(kg·K)"),
        (T("Rth"), f"{vp.R_hub:.3f} K/W"),
        (T("Feng"), f"{vp.engine_brake_force:.0f} N"),
        (T("acc"), f"{vp.accel:.1f} m/s²"),
    ]
    return pd.DataFrame(rows, columns=["Parameter", "Wert" if de else "Value"])
