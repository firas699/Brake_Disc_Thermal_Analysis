"""HTML-Bericht und Gleichungstabelle."""

import base64
import html
import time
from typing import Dict

import pandas as pd

from brake_disc import model as bm
from brake_disc.ui.i18n import T, is_de
from brake_disc.ui.plots import _CRIT, _OK, _WARN
from brake_disc.ui.tables import materials_df, vehicle_table


def localized(df: pd.DataFrame) -> pd.DataFrame:
    return df.rename(columns={c: T(f"col_{c}") for c in df.columns})


def gen_report(res: Dict, df: pd.DataFrame, kpi: Dict, title: str, png_main: bytes) -> str:
    de = is_de()
    esc = html.escape
    lims = res["limits"]
    vp = res["vehicle"]
    T_mx = kpi["T_rot_max"]
    badge = _CRIT if T_mx >= lims["extreme"] else _WARN if T_mx >= lims["critical"] else _OK

    def table(d: pd.DataFrame) -> str:
        head = "".join(f"<th>{esc(str(c))}</th>" for c in d.columns)
        body = "".join(
            "<tr>" + "".join(f"<td>{esc(str(v))}</td>" for v in row) + "</tr>" for row in d.itertuples(index=False)
        )
        return f"<table><tr>{head}</tr>{body}</table>"

    mat_df = materials_df([r.material_id for r in res["rotors"]]).reset_index()
    mat_df.insert(1, "m [kg]", [r.mass for r in res["rotors"]])
    vp_df = vehicle_table(bm.VehicleParams(**vp))
    vp_df.loc[len(vp_df)] = [T("dt_lbl"), f"{res['dt']:.2f} s"]
    w_df = pd.DataFrame(
        [
            {
                "t [s]": f"{w['time']:.1f}",
                "Komp.": w["comp"],
                "T [°C]": f"{w['T']:.1f}",
                "Level": w["level"],
                "Meldung": w["msg"],
            }
            for w in res["warnings"][:100]
        ]
    )
    bal = bm.balance_table(res)
    img = base64.b64encode(png_main).decode("ascii")
    now = time.strftime("%d.%m.%Y %H:%M:%S")
    kpis = [
        (f"{kpi['duration']:.0f} s", T("kpi_dur")),
        (kpi["brake_ev"], T("kpi_ev")),
        (f"{kpi['energy_rotor']:.1f} kJ", T("kpi_e")),
        (f"{kpi['energy_rear']:.1f} kJ", T("kpi_er")),
        (f"{kpi['peak_P']:.1f} kW", T("kpi_pk")),
        (f"{T_mx:.1f} °C", T("kpi_tmax")),
        (f"{kpi['T_pad_max']:.1f} °C", T("kpi_tpad")),
        (f"{kpi['T_hub_max']:.1f} °C", T("kpi_thub")),
        (f"{kpi['M_max']:.0f} N·m", T("kpi_M")),
        (f"{kpi['p_max']:.2f} MPa", T("kpi_p")),
        (f"{kpi['f_front_max']:.2f} / {kpi['f_rear_max']:.2f}", "f_V / f_H"),
        (kpi["n_warn"], T("kpi_w")),
    ]
    kpi_html = "".join(
        f'<div class="kpi"><span class="v">{v}</span><span class="l">{esc(lbl)}</span></div>' for v, lbl in kpis
    )
    no_w = "Keine Warnungen." if de else "No warnings."
    return f"""<!DOCTYPE html>
<html lang="{'de' if de else 'en'}"><head><meta charset="UTF-8"/>
<title>{esc(T('app_title'))} — {esc(title)}</title>
<style>
*{{box-sizing:border-box;margin:0;padding:0}}
body{{font-family:'Segoe UI',Arial,sans-serif;background:#f0f2f5;color:#1c2128;font-size:13px;line-height:1.55}}
.page{{max-width:1180px;margin:24px auto;background:#fff;border-radius:12px;box-shadow:0 4px 24px rgba(0,0,0,.13);overflow:hidden}}
header{{background:#0d1117;color:#e6edf3;padding:26px 40px;display:flex;justify-content:space-between;align-items:center}}
header h1{{font-size:1.6rem;margin-bottom:4px}} header p{{opacity:.75;font-size:.88rem}}
.badge{{background:{badge};border-radius:10px;padding:10px 20px;text-align:center;color:#fff}}
.badge b{{font-size:1.8rem;display:block}}
section{{padding:18px 40px 4px}}
h2{{font-size:.8rem;font-weight:700;text-transform:uppercase;letter-spacing:.07em;color:#2f81f7;border-bottom:2px solid #e1e8f0;padding-bottom:6px;margin:20px 0 10px}}
.kpis{{display:grid;grid-template-columns:repeat(auto-fill,minmax(150px,1fr));gap:10px}}
.kpi{{background:#f6f8fa;border:1px solid #d0d7de;border-radius:8px;padding:11px 13px;border-top:3px solid #2f81f7}}
.kpi .v{{font-size:1.2rem;font-weight:700;display:block}} .kpi .l{{font-size:.68rem;color:#57606a;text-transform:uppercase}}
table{{width:100%;border-collapse:collapse;margin-bottom:12px;font-size:12px}}
th{{background:#161b22;color:#e6edf3;padding:7px 8px;text-align:left}} td{{padding:6px 8px;border-bottom:1px solid #e8edf2}}
tr:nth-child(even){{background:#f6f8fa}} img{{width:100%;border-radius:8px}}
footer{{background:#0d1117;color:#8b949e;text-align:center;padding:12px;font-size:.76rem;margin-top:24px}}
</style></head><body><div class="page">
<header><div><h1>{esc(T('app_title'))}</h1>
<p>{'Szenario' if de else 'Scenario'}: <b>{esc(title)}</b> | {now} | {len(res['rotors'])} {'Rotoren' if de else 'rotors'}</p></div>
<div class="badge"><b>{T_mx:.0f} °C</b>T_max Rotor</div></header>
<section>
<h2>{'Zusammenfassung' if de else 'Summary'}</h2><div class="kpis">{kpi_html}</div>
<h2>{'Rotor-Ergebnisse' if de else 'Rotor results'}</h2>{table(localized(df))}
<h2>{'Diagramme' if de else 'Charts'}</h2><img alt="plot" src="data:image/png;base64,{img}"/>
<h2>{'Energiebilanz je Rotor [kJ]' if de else 'Energy balance per rotor [kJ]'}</h2>{table(bal)}
<h2>{'Fahrzeugparameter' if de else 'Vehicle parameters'}</h2>{table(vp_df)}
<h2>{'Werkstoffe' if de else 'Materials'}</h2>{table(mat_df)}
<h2>{'Warnmeldungen' if de else 'Warnings'} ({len(res['warnings'])})</h2>
{table(w_df) if len(w_df) else f'<p>{no_w}</p>'}
<h2>{T('phys_head')}</h2>{PHYS_HTML}
</section><footer>{esc(T('rep_foot'))} | {now}</footer></div></body></html>"""


PHYS_ROWS = [
    (
        "Bremskraft (Längsdynamik)",
        "F_B = m_eff·a − ½ρ_L·c_W·A·v² − f_R·m·g·cosθ − m·g·sinθ − F_Motor ≥ 0,  m_eff = m + 4J/r²",
        "N",
    ),
    ("Dauerbremsung im Gefälle", "a = 0:  F_B = m·g·sin|θ| − F_L − F_R − F_Motor", "N"),
    (
        "Fahrprofil",
        "Bremsen → Konstantfahrt → Beschleunigen (a_acc, ohne Motorbremse) auf v_init des nächsten Ereignisses",
        "–",
    ),
    ("Bremskraftverteilung", "z = F_B/(m·g),  Φ_ideal = ψ + (h_S/l)·z,  EBD: Φ = max(Φ_inst, Φ_ideal)", "–"),
    ("Kraftschluss", "f_V = Φ·z/(ψ+χz),  f_H = (1−Φ)·z/(1−ψ−χz),  χ = h_S/l", "–"),
    ("Reibleistung je Scheibe", "P_VA = F_B·v·Φ/2·(1−η),  P_HA = F_B·v·(1−Φ)/2·(1−η)", "W"),
    ("Wärmeaufteilung", "β = e_B·A_B/(e_B·A_B + e_S(T)·A_S),  e = √(λ·ρ·c)", "–"),
    ("Scheibe (1D, halbe Dicke)", "ρ·c(T)·∂T/∂t = ∂/∂x(λ(T)·∂T/∂x), implizit", "W/m³"),
    ("Oberfläche", "q = (1−β)P/(2A) − (h + h_rad)(T_s − T_∞) − [P = 0] (T_s − T_B)/(R_c·2A)", "W/m²"),
    ("Belag / Nabe", "C·dT/dt = Σ Q̇_zu − hA·(T − T_∞)", "W"),
    (
        "Konvektion (Incropera, ebene Platte)",
        "laminar 0.664·Re^0.5·Pr^1/3, gemischt (0.037·Re^0.8 − 871)·Pr^1/3, frei Churchill-Chu, Nu = (Nu_F³+Nu_N³)^1/3, L = Ø",
        "W/(m²K)",
    ),
    ("Strahlung", "h_rad = ε·σ·(T_s²+T_∞²)(T_s+T_∞)  (Kelvin)", "W/(m²K)"),
    ("Moment / Spannkraft", "M = F_B·r·Φ/2·(1−η),  F_N = M/(2μ·r_eff),  p = F_N/A_Belag", "N·m, N, MPa"),
    ("Spannung axial", "σ_s = −E(T)·α·(T_s − T_m)/(1−ν)  (+ Zug, − Druck)", "MPa"),
    ("Umfangsspannung Innenrand", "σ_θ(r_i) = α·E·(T̄ − T_i),  T_i = T_m − Q̇_Nabe·ln(r_c/r_i)/(2π·λ·t)", "MPa"),
    ("Festigkeit", "R_p0,2(T) bzw. R_m(T) (spröde) — EN 1993-1-2 / EN 1999-1-2 / Literatur", "MPa"),
    (
        "Ermüdung HCF",
        "Rainflow (ASTM E1049) auf σ(t),  σ_a,eq = σ_a + M·σ_m⁺,  σ_W = f_W·R_m(T),  D = Σ n(σ_a,eq/σ_W)^k/N_D",
        "–",
    ),
    (
        "Ermüdung LCF",
        "Rainflow auf ε(t),  ε_a = σ′_f/E·(2N)^b + ε′_f·(2N)^c  (Uniform Material Law, nur Stahl/Al/Ti),  D = Σ n/N",
        "–",
    ),
    ("Auslastung", "u = (T_s,max − T_∞)/(T_lim − T_∞)·100 %", "%"),
]
PHYS_HTML = (
    "<table><tr><th>Größe</th><th>Gleichung</th><th>Einheit</th></tr>"
    + "".join(
        f"<tr><td>{html.escape(a)}</td><td>{html.escape(b)}</td><td>{html.escape(c)}</td></tr>" for a, b, c in PHYS_ROWS
    )
    + "</table>"
)
