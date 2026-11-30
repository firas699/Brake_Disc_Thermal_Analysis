"""Parameter (Fahrzeug, Grenzwerte, Scheiben) als JSON speichern und laden — mit Schema-Validierung.

Format (schema_version 1):
    {"schema_version": 1,
     "vehicle":  {Feldname: Wert, ...}            # Felder von brake_disc.model.VehicleParams
     "limits":   {Feldname: Wert, ...}            # Felder von brake_disc.model.ThermalLimits
     "rotors":   [{"material_id": 10, "axle": "front", "vented": false, ...}, ...]}

Validierung in zwei Stufen: (1) JSON Schema (Typen, Wertebereiche, keine unbekannten Felder),
(2) die fachlichen Prüfungen VehicleParams.validate() / ThermalLimits.validate().
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, fields
from pathlib import Path
from typing import Any, Dict, List, Tuple, Union

import jsonschema

from brake_disc import model as bm

log = logging.getLogger(__name__)
SCHEMA_VERSION = 1

# Wertebereiche (wo fachlich sinnvoll); übrige Zahlenfelder nur ≥ 0
_RANGES: Dict[str, Tuple[float, float]] = {
    "vehicle_mass": (100.0, 60000.0),
    "wheel_radius": (0.15, 0.6),
    "ambient_temp": (-40.0, 60.0),
    "front_axle_ratio": (0.3, 0.95),
    "psi_front": (0.3, 0.8),
    "mu_road": (0.1, 1.5),
    "regen_eff": (0.0, 0.999),
    "mu_pad": (0.1, 1.0),
    "mu_fade_drop": (0.0, 0.999),
    "accel": (0.1, 6.0),
    "h_conv_factor": (0.05, 10.0),
}


def _vehicle_schema() -> Dict[str, Any]:
    props: Dict[str, Any] = {}
    for f in fields(bm.VehicleParams):
        if f.name == "ebd":
            props[f.name] = {"type": "boolean"}
        elif f.name == "drive_axle":
            props[f.name] = {"type": "string", "enum": ["front", "rear", "awd"]}
        else:
            lo, hi = _RANGES.get(f.name, (0.0, None))
            p: Dict[str, Any] = {"type": "number", "minimum": lo}
            if hi is not None:
                p["maximum"] = hi
            props[f.name] = p
    return {"type": "object", "properties": props, "additionalProperties": False}


def _limits_schema() -> Dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {f.name: {"type": "number", "minimum": 0, "maximum": 3000} for f in fields(bm.ThermalLimits)},
    }


ROTOR_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["material_id", "mass", "thickness", "r_outer", "r_inner"],
    "properties": {
        "material_id": {"type": "integer", "enum": sorted(bm.MATERIALS)},
        "mass": {"type": "number", "exclusiveMinimum": 0, "maximum": 50},
        "thickness": {"type": "number", "exclusiveMinimum": 0, "maximum": 0.1},
        "r_outer": {"type": "number", "exclusiveMinimum": 0, "maximum": 0.5},
        "r_inner": {"type": "number", "exclusiveMinimum": 0, "maximum": 0.5},
        "axle": {"type": "string", "enum": ["front", "rear"]},
        "vented": {"type": "boolean"},
        "n_vanes": {"type": "integer", "minimum": 0, "maximum": 200},
        "cheek": {"type": "number", "minimum": 0, "maximum": 0.05},
        "vane_width": {"type": "number", "minimum": 0, "maximum": 0.05},
    },
}

PARAM_SCHEMA: Dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "Bremsscheiben-Thermoanalyse – Parameterdatei",
    "type": "object",
    "additionalProperties": False,
    "required": ["schema_version", "vehicle"],
    "properties": {
        "schema_version": {"const": SCHEMA_VERSION},
        "vehicle": _vehicle_schema(),
        "limits": _limits_schema(),
        "rotors": {"type": "array", "items": ROTOR_SCHEMA, "minItems": 1},
    },
}

_ROTOR_KEYS = (
    "material_id",
    "mass",
    "thickness",
    "r_outer",
    "r_inner",
    "axle",
    "vented",
    "n_vanes",
    "cheek",
    "vane_width",
)


def to_dict(
    vp: bm.VehicleParams, limits: bm.ThermalLimits | None = None, rotors: List[bm.BrakeRotor] | None = None
) -> Dict[str, Any]:
    d: Dict[str, Any] = {"schema_version": SCHEMA_VERSION, "vehicle": asdict(vp)}
    if limits is not None:
        d["limits"] = asdict(limits)
    if rotors:
        d["rotors"] = [{k: getattr(r, k) for k in _ROTOR_KEYS} for r in rotors]
    return d


def from_dict(d: Dict[str, Any]) -> Tuple[bm.VehicleParams, bm.ThermalLimits, List[bm.BrakeRotor]]:
    """Validiert (Schema + fachlich) und erzeugt die Objekte. Wirft ValueError mit Klartext."""
    try:
        jsonschema.validate(d, PARAM_SCHEMA)
    except jsonschema.ValidationError as e:
        where = "/".join(str(p) for p in e.absolute_path) or "(Wurzel)"
        raise ValueError(f"Parameterdatei ungültig bei '{where}': {e.message}") from None
    vp = bm.VehicleParams(**d["vehicle"])
    vp.validate()
    limits = bm.ThermalLimits(**d.get("limits", {}))
    limits.validate()
    rotors: List[bm.BrakeRotor] = []
    for r in d.get("rotors", []):
        mid = r["material_id"]
        A_face = 3.141592653589793 * (r["r_outer"] ** 2 - r["r_inner"] ** 2)
        suffix = " — belüftet" if r.get("vented") else (" — Hinterachse" if r.get("axle") == "rear" else "")
        rotors.append(
            bm.BrakeRotor(area=2.0 * A_face, name=bm.MATERIALS[mid]["name"] + suffix, **{k: v for k, v in r.items()})
        )
    log.info("Parameter geladen: %d Felder Fahrzeug, %d Scheiben", len(d["vehicle"]), len(rotors))
    return vp, limits, rotors


def save_params(
    path: Union[str, Path],
    vp: bm.VehicleParams,
    limits: bm.ThermalLimits | None = None,
    rotors: List[bm.BrakeRotor] | None = None,
) -> None:
    d = to_dict(vp, limits, rotors)
    jsonschema.validate(d, PARAM_SCHEMA)
    Path(path).write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    log.info("Parameter gespeichert: %s", path)


def load_params(source: Union[str, Path, bytes]) -> Tuple[bm.VehicleParams, bm.ThermalLimits, List[bm.BrakeRotor]]:
    """Lädt aus Dateipfad oder JSON-Bytes/-Text."""
    if isinstance(source, bytes):
        text = source.decode("utf-8-sig")
    elif isinstance(source, Path) or (isinstance(source, str) and not source.lstrip().startswith("{")):
        text = Path(source).read_text(encoding="utf-8-sig")
    else:
        text = source
    try:
        d = json.loads(text)
    except json.JSONDecodeError as e:
        raise ValueError(f"Keine gültige JSON-Datei: {e}") from None
    return from_dict(d)
