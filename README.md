# Brake Disc Thermal Analysis

A Streamlit application and Python library for the thermal and thermo-mechanical assessment of automotive brake
discs over complete drive cycles. It couples longitudinal vehicle dynamics with transient 1D heat conduction,
thermoelastic stresses and a fatigue estimate, and compares eleven disc materials side by side.

![Python](https://img.shields.io/badge/python-3.10%E2%80%933.13-blue)
![Streamlit](https://img.shields.io/badge/streamlit-%E2%89%A51.50-red)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

![Application screenshot](docs/img/app.png)

## Features

- **Vehicle dynamics:** driving resistances, gradients, rotating inertia, engine braking, brake force distribution
  with optional EBD, adhesion check, power-limited regeneration on the drive axle
- **Heat transfer:** transient 1D conduction through the disc thickness with λ(T), c(T); heat partition disc/pad;
  convection, radiation, pad and hub nodes; solid, vented and rear discs
- **Mechanics:** signed thermoelastic stresses, hoop stress at the inner edge, rainflow-based HCF/LCF fatigue estimate,
  pad fade μ(T)
- **Cycles:** six driving scenarios, UN R13-H Type-0 / Type-I, a downhill cycle by analogy with UN R13 Type-II,
  custom CSV drive cycles and an interactive cycle editor
- **Assessment:** `OK` / `MARGINAL` / `FAIL` per disc, closed energy balance, one-at-a-time sensitivity analysis
- **I/O:** JSON parameter files with schema validation; CSV, PNG and HTML report export; German/English UI

## Quick Start

Requires Python 3.10–3.13 (tested with 3.12). Dependency ranges are defined in `pyproject.toml`.

**Windows PowerShell (standard virtual environment)**

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The browser opens at <http://localhost:8501>. On Windows you can also double-click `start.bat`.
For development tools (ruff, mypy, type stubs) install with `python -m pip install -e ".[dev]"`.

**Git Bash with [uv](https://docs.astral.sh/uv/)**

```bash
UV="$(cygpath "$USERPROFILE")/.local/bin/uv.exe"
export UV_PYTHON_INSTALL_DIR="$(cygpath -m "$USERPROFILE")/.uv-python"
"$UV" python install 3.12
PY="$("$UV" python find 3.12)"
"$UV" pip install --python "$PY" --break-system-packages -r requirements.txt
"$PY" -m streamlit run app.py
```

For later starts, repeat the `UV=`, `export` and `PY=` lines, then run the last command. If installation fails,
see [Troubleshooting](#troubleshooting).

## Usage

The sidebar provides navigation, a language switch, a configuration summary, JSON save/load of all parameters
and a reset function. Work through the pages in order:

| Page | Purpose |
|---|---|
| **Material Selection** | Disc materials, geometry, solid or vented discs, optional rear-axle discs |
| **Vehicle Parameters** | Vehicle, resistances, axle loads, brake force distribution, regeneration, pad, hub, fade curve |
| **Thermal Limits** | Warning / critical / extreme thresholds for the disc surface |
| **Scenario** | Predefined scenarios or regulation cycles, CSV drive cycle or interactive cycle; time step and seed |
| **Results** | KPI tiles, charts, results table, energy balance, report and export |

**Drive cycle CSV:** one row per segment with the columns `duration`, `v_init_min`, `v_init_max`, `dv_min`,
`dv_max`, `t_brake_min`, `t_brake_max`, `t_cool_min`, `t_cool_max`, `scenario`, `slope_deg` (SI units; separator
`,` or `;`). A template can be downloaded in the app; see also [examples/drive_cycle.csv](examples/drive_cycle.csv).

## Command Line and Python API

```powershell
python -m brake_disc.model --scenario mountain
python -m brake_disc.model examples/drive_cycle.csv --dt 1 --out results.csv
```

```python
from brake_disc import model as bm
from brake_disc import params_io as pio

rotors = [bm.make_rotor(10), bm.make_vented_rotor(10), bm.make_rear_rotor(10)]  # EN-GJL-150 HC
vehicle = bm.VehicleParams(vehicle_mass=2100, regen_eff=0.5, regen_power_max=80e3, drive_axle="rear")

events = bm.generate_events(bm.DEFAULT_SCENARIOS["mountain"], "Descent", seed=42)
res = bm.simulate(rotors, events, vehicle, bm.ThermalLimits(), dt_nom=1.0)
kpi, table = bm.analyse(res)
print(table[["material", "axle", "T_max", "T_hub_max", "margin", "fatigue_D", "verdict"]])

pio.save_params("my_vehicle.json", vehicle, bm.ThermalLimits(), rotors)  # validated JSON
```

Static checks: `python -m ruff check .`, `python -m ruff format --check .` and `python -m mypy`.

## Scope and Limitations

- A 1D model for **comparing** materials, parameters and drive cycles in pre-design; it does not replace FEM,
  dynamometer or vehicle tests.
- No radial or circumferential resolution: no hot spots, hot bands or flash temperatures.
- Flat-plate convection without disc rotation and wheel-house flow, so cooling is likely underestimated (conservative).
- Fade only through a user-supplied μ(T) curve; fatigue is an estimate, not a life prediction.
- Several parameters are assumptions or not verified against the original source; see the open items in the notebook.

## Project Structure

```
brake-disc-thermo-mechanical-drive-cycle-simulator/
├── app.py                    Streamlit entry point
├── brake_disc/               Python package
│   ├── model.py              Physics core: dynamics, heat transfer, materials, fatigue, cycles, analysis, CLI
│   ├── params_io.py          JSON parameter files with schema validation
│   ├── sensitivity.py        One-at-a-time sensitivity, seed spread, tornado chart
│   └── ui/                   Streamlit UI: pages, results, plots, tables, report, state, translations
├── notebooks/
│   └── research.ipynb        Research notebook (German): theory, checks, results, validation, open items
├── docs/
│   └── presentation.html     Technical presentation (German)
├── examples/
│   └── drive_cycle.csv       Example drive cycle for the CSV import
├── .streamlit/config.toml    Theme and server settings
├── pyproject.toml            Package metadata, dependency ranges, ruff and mypy configuration
├── requirements.txt          Runtime dependencies
├── start.bat                 Windows start script
├── LICENSE
└── README.md
```

## Troubleshooting

| Symptom | Cause and solution |
|---|---|
| *An application control policy has blocked this file* | Windows Smart App Control blocks unsigned executables (including `.venv\Scripts\python.exe`, `pip.exe`, `streamlit.exe`). Install the signed Python from [python.org](https://www.python.org/downloads/) or with `winget install Python.Python.3.12` in PowerShell, start tools with `python -m …`, and if the virtual environment is still blocked, install with `python -m pip install --user -r requirements.txt`. |
| `bash: python: Permission denied` (Git Bash) | Blocked or unsuitable interpreter. Use the uv route from the Quick Start. |
| `error: externally-managed-environment` | The MSYS2 Python (`C:\msys64\mingw64\bin\python.exe`) is active; it rejects `pip install` and does not run Streamlit reliably. Use the uv-managed Python; `$PY` must point to `.uv-python`, not to `msys64`. |
| `winget` / `py: command not found` (Git Bash) | Not available in Git Bash. Use PowerShell or the uv route. In MSYS2, `~` is `/home/<user>`, not the Windows user folder, which is why the uv route uses `cygpath`. |
| `No module named streamlit` / `jsonschema` | Packages were installed for a different interpreter. Install and run with the same interpreter. |
| `module 'numpy' has no attribute 'trapz'` | An outdated `app.py` is being used. Use the current version. |
| "Parameter file invalid at '…'" | The JSON file violates the schema; the message names the field. |
| Warning "adhesion demand > μ_R" | The scenario requests a deceleration the tyres cannot transmit. Reduce Δv or increase the braking time. |
| Simulation is slow | Increase the time step; braking phases are always resolved finely. |

Tested with Python 3.12.13, streamlit 1.67.0, numpy 2.5.5, pandas 3.1.1, matplotlib 3.11.2 and jsonschema 4.x.

## Documentation

- [Research notebook](notebooks/research.ipynb) (German): physical model and equations, default parameters,
  material database, reference results, verification and partial validation, open items and references.
  The open items formerly listed in README Section 15 are in notebook Section 9.6.
- [Technical presentation](docs/presentation.html) (German): overview of model, materials and results.

## Version History

**Version 4 (November 2026)**
- Physics review (review report in the git history) and fixes, one commit each: heat partition with contact areas and β(T); flat-plate convection with air properties
  instead of an unsourced correlation; signed stresses with compressive strength; hoop stress at the inner ring edge;
  rainflow, HCF on R_m and Coffin–Manson LCF; engine braking in load transfer and drive-axle adhesion; power- and
  speed-limited regeneration on the drive axle; pad and hub temperature in the verdict; pad friction radius;
  acceleration limit; plausible example drive cycle
- Additions: UN R13-H Type-0/Type-I, R13 Type-II analogy, vented discs, μ(T) fade, partial validation,
  sensitivity analysis
- Software: UI split into modules, package layout `brake_disc/`, JSON parameter files with schema, logging,
  `pyproject.toml`, MIT license, static checks (ruff, mypy)
- Reference values changed substantially; see the research notebook

**Version 3 (April 2026)** – Engine braking, rear axle, speed profile, fatigue estimate; driving resistances,
EBD/adhesion, 1D heat conduction, standards-based steel properties, corrected material limits.

**Version 2 (September 2025)** – Crash fixes for NumPy 2 / pandas 3 / Streamlit, closed energy balance,
independent material variants, first tests.

**Version 1 (July 2025)** – Initial Streamlit application.

## License

[MIT](LICENSE)
