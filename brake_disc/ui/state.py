"""Sitzungszustand: Standardwerte, Fahrzeug- und Grenzwertparameter aus dem Session-State,
Speichern/Laden als JSON (über params_io)."""

from dataclasses import asdict, fields
from typing import Any, Dict, List

import streamlit as st

from brake_disc import model as bm
from brake_disc import params_io as pio
from brake_disc.model import BrakeEvent
from brake_disc.ui.i18n import SCEN_KEYS, T

_VP_DEFAULT = bm.VehicleParams()

# In der Oberfläche einstellbare Fahrzeugparameter (übrige Felder: Standard bzw. aus geladener Datei)
VP_KEYS = [
    "vehicle_mass",
    "wheel_radius",
    "wheel_inertia",
    "ambient_temp",
    "cw",
    "frontal_area",
    "f_roll",
    "wheelbase",
    "h_cg",
    "psi_front",
    "front_axle_ratio",
    "ebd",
    "mu_road",
    "engine_brake_force",
    "accel",
    "drive_axle",
    "regen_power_max",
    "regen_v_min",
    "mu_fade_T1",
    "mu_fade_T2",
    "mu_fade_drop",
    "h_conv_factor",
    "regen_eff",
    "mu_pad",
    "pad_area",
    "pad_mass",
    "pad_cp",
    "R_hub",
]
_LIMIT_KEYS = [f.name for f in fields(bm.ThermalLimits)]


def init_session():
    defs = dict(
        lang="de",
        active_page="home",
        rotors=bm.default_rotors(),
        time_step=1.0,
        seed=42,
        rotor_mass=8.8,
        rotor_thickness_mm=22.0,
        r_outer=0.155,
        r_inner=0.080,
        calc_from_density=True,
        THERMAL_LIMITS=asdict(bm.ThermalLimits()),
        SCEN_PARAMS={k: dict(v) for k, v in bm.DEFAULT_SCENARIOS.items()},
        last_result=None,
        vp_extra={},  # Fahrzeugfelder ohne Eingabefeld (z. B. aus einer geladenen Datei)
    )
    defs.update({k: getattr(_VP_DEFAULT, k) for k in VP_KEYS})
    for k, v in defs.items():
        if k not in st.session_state:
            st.session_state[k] = v


def vp_from_session() -> bm.VehicleParams:
    ss = st.session_state
    vals: Dict[str, Any] = {
        k: (bool(ss[k]) if k == "ebd" else str(ss[k]) if k == "drive_axle" else float(ss[k])) for k in VP_KEYS
    }
    vals.update(ss.get("vp_extra", {}))
    return bm.VehicleParams(**vals)


def limits_from_session() -> bm.ThermalLimits:
    L = st.session_state["THERMAL_LIMITS"]
    return bm.ThermalLimits(**{k: float(L[k]) for k in _LIMIT_KEYS if k in L})


def scenario_events(key: str) -> List[BrakeEvent]:
    return bm.generate_events(
        st.session_state["SCEN_PARAMS"][key], T(SCEN_KEYS[key]), seed=int(st.session_state["seed"])
    )


def params_json() -> bytes:
    """Aktuelle Parameter als JSON (Schema params_io.PARAM_SCHEMA)."""
    import json

    d = pio.to_dict(vp_from_session(), limits_from_session(), st.session_state["rotors"])
    return json.dumps(d, ensure_ascii=False, indent=2).encode("utf-8")


def apply_params(data: bytes) -> None:
    """Lädt eine Parameterdatei (validiert) in den Session-State. Wirft ValueError."""
    vp, limits, rotors = pio.load_params(data)
    ss = st.session_state
    vd = asdict(vp)
    for k in VP_KEYS:
        ss[k] = vd[k]
    ss["vp_extra"] = {k: v for k, v in vd.items() if k not in VP_KEYS}
    ss["THERMAL_LIMITS"] = asdict(limits)
    if rotors:
        ss["rotors"] = rotors
    ss["last_result"] = None
