"""Seiten der Anwendung und Hauptfunktion."""

import pandas as pd
import streamlit as st

from brake_disc import model as bm
from brake_disc.model import MATERIALS
from brake_disc.ui.i18n import SCEN_KEYS, T, is_de
from brake_disc.ui.plots import _CRIT, _EXTR, _TM, _WARN
from brake_disc.ui.report import PHYS_ROWS
from brake_disc.ui.results import dt_and_seed_inputs, run_simulation, show_results
from brake_disc.ui.state import apply_params, init_session, params_json, scenario_events, vp_from_session
from brake_disc.ui.tables import materials_df, vehicle_table


def page_home():
    de = is_de()
    ss = st.session_state
    st.markdown(f"## 🔥 {T('app_title')}")
    st.markdown(f"*{T('app_sub')}*")
    st.markdown(
        "**Zweck:** Abschätzung der Temperaturen von Bremsscheibe, Belag und Radnabe über einen Fahrzyklus "
        "und Vergleich von Scheibenwerkstoffen — z. B. für Vorauslegung, Werkstoffauswahl, Plausibilisierung "
        "von Prüfstandsergebnissen (Bergabfahrt, Fading-Zyklen) oder zur Bewertung des Einflusses von "
        "Rekuperation bei E-Fahrzeugen."
        if de
        else "**Purpose:** Estimate disc, pad and hub temperatures over a drive cycle and compare disc materials — "
        "e.g. for pre-design, material selection, plausibility checks of dyno tests (descent, fade cycles) "
        "or assessing the effect of regenerative braking in EVs."
    )
    st.markdown("---")
    vp = vp_from_session()
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Rotoren" if de else "Rotors", str(len(ss["rotors"])))
    c2.metric(T("vm"), f"{vp.vehicle_mass:.0f} kg")
    c3.metric(T("wr"), f"{vp.wheel_radius:.3f} m")
    c4.metric("T_Warnung" if de else "T_warning", f"{ss['THERMAL_LIMITS']['warning']:.0f} °C")
    c5.metric("E(50→0 km/h)/Rotor", f"{vp.ref_energy_kJ():.1f} kJ")
    st.markdown("---")
    st.markdown(f"### {'Ablauf' if de else 'Workflow'}")
    steps = [
        ("1. " + T("mats"), "Werkstoffe, Geometrie, Masse" if de else "Materials, geometry, mass"),
        (
            "2. " + T("veh"),
            "Masse, Rad, Achslast, Rekuperation, Belag" if de else "Mass, wheel, axle split, regen, pad",
        ),
        (
            "3. " + ("Szenario" if de else "Scenario"),
            "Vordefiniert, CSV oder interaktiv" if de else "Predefined, CSV or interactive",
        ),
        (
            "4. " + ("Ergebnisse" if de else "Results"),
            "Diagramme, Tabelle, Energiebilanz, Bericht" if de else "Charts, table, energy balance, report",
        ),
    ]
    for col_, (ttl, desc) in zip(st.columns(4), steps, strict=True):
        col_.markdown(f"**{ttl}**  \n{desc}")
    st.markdown("---")
    st.markdown(f"### {T('phys_head')}")
    st.markdown(
        "| Größe | Gleichung | Einheit |\n|---|---|---|\n"
        + "\n".join(f"| {a} | {b.replace('|', '/')} | {c} |" for a, b, c in PHYS_ROWS)
    )
    st.caption(
        "Numerik: Scheibe 1D implizit (10 Knoten über die halbe Dicke), Bremsphasen mit ≤ 0.25 s, "
        "Fahrphasen mit dem gewählten Zeitschritt · Belag/Nabe konzentriert · "
        "Grenzen: keine Hot-Spots/Blitztemperatur, keine radiale Auflösung, konstanter Reibwert, "
        "keine thermische Ermüdung. Für Vergleich und Vorauslegung — ersetzt keine FEM-Analyse "
        "oder Prüfstandsmessung."
        if de
        else "Numerics: disc 1D implicit (10 nodes across half thickness), braking phases ≤ 0.25 s, "
        "driving phases with the chosen time step · pad/hub lumped · "
        "Limits: no hot spots/flash temperature, no radial resolution, constant friction coefficient, "
        "no thermal fatigue. For comparison and pre-design — does not replace FEM or dyno testing."
    )
    st.markdown("---")
    st.markdown(f"### {'Verfügbare Werkstoffe' if de else 'Available materials'}")
    st.dataframe(materials_df(MATERIALS.keys()), width="stretch")


def page_predefined():
    de = is_de()
    ss = st.session_state
    st.markdown(f"## {T('pred')}")
    info = {
        "city": ("🏙️", "29–54 km/h, Stop-and-Go"),
        "highway": ("🛣️", "79–126 km/h, selten" if de else "79–126 km/h, rare"),
        "mountain": (
            "⛰️",
            "−5° Gefälle, Bremsungen + Dauerbremsung (ohne Motorbremse)"
            if de
            else "−5° grade, stops + drag braking (no engine braking)",
        ),
        "emergency": ("🚨", "108 km/h → 0 in 3.5 s"),
        "race": ("🏁", "90–144 km/h, harte Bremsungen bis 0.82 g" if de else "90–144 km/h, hard stops up to 0.82 g"),
        "jam": ("🚗", "7–29 km/h, viele kurze Bremsungen" if de else "7–29 km/h, many short stops"),
    }
    mode = st.radio(
        "Art" if de else "Type",
        [
            "Fahrszenario" if de else "Driving scenario",
            "Normzyklus (UN R13-H / R13)" if de else "Regulation cycle (UN R13-H / R13)",
        ],
        horizontal=True,
        key="pred_mode",
    )
    if mode.startswith("Norm") or mode.startswith("Reg"):
        nkey = st.selectbox(
            "Normzyklus" if de else "Cycle",
            list(bm.NORM_CYCLES),
            format_func=lambda k: bm.NORM_CYCLES[k],
            key="pred_norm",
        )
        vmax = st.number_input(
            "v_max Fahrzeug [km/h]" if de else "Vehicle v_max [km/h]",
            100.0,
            300.0,
            200.0,
            5.0,
            key="pred_vmax",
            disabled=nkey != "r13h_type1",
        )
        st.info(
            {
                "r13h_type0": "UN R13-H Anh. 3 Abs. 2.1.1 (A): 100 km/h → 0, d_m ≥ 6,43 m/s²; Ausgangstemperatur "
                "65–100 °C (Abs. 1.4.1.1), hier 100 °C.",
                "r13h_type1": "UN R13-H Anh. 3 Abs. 1.5.1: 15 Bremsungen v₁ = 80 % v_max ≤ 120 km/h → 0,5·v₁, "
                "3 m/s², Zyklus 45 s; danach Heißbremsung wie Typ-0. Heißwirkung ≥ 60 % Typ-0 und "
                "≥ 75 % Vorgabe (Abs. 1.5.2.2) — Bewertung über μ(T), Kennlinie im Fahrzeugmenü.",
                "r13_type2": "UN R13 Anh. 4 Abs. 1.6.1: 6 km mit 30 km/h auf 6 % Gefälle. Gilt nach R13 für M2/M3/N, "
                "nicht für PKW (M1, R13-H) — hier nur in Anlehnung; Fahrzeugmasse beladen eingeben.",
            }[nkey]
        )
        dt, _ = dt_and_seed_inputs("pred", with_seed=False)
        if st.button(T("run"), type="primary", width="stretch", key="pred_run_norm"):
            ss["time_step"] = dt
            run_simulation(
                bm.norm_cycle_events(nkey, vmax), bm.NORM_CYCLES[nkey], T_init=bm.norm_cycle_T_init(nkey), norm_key=nkey
            )
        show_results()
        return
    labels = {T(v): k for k, v in SCEN_KEYS.items()}
    choice = st.selectbox(T("sel_sc"), list(labels.keys()), key="pred_choice")
    key = labels[choice]
    icon, desc = info[key]
    sp = ss["SCEN_PARAMS"][key]
    vp = vp_from_session()
    v_hi = sp["v0"] if "v0" in sp else sp["vi"][1]
    c1, c2, c3 = st.columns(3)
    c1.markdown(f"**{icon} {choice}**  \n{desc}")
    c2.metric("Dauer" if de else "Duration", f"{(sp['tb'] + sp['tc']) if 'v0' in sp else sp['dur']:.0f} s")
    c3.metric("E_max/Rotor (v_max → 0)", f"{vp.ref_energy_kJ(v_hi, 0.0):.1f} kJ")
    st.markdown("---")
    dt, seed = dt_and_seed_inputs("pred")
    if st.button(T("run"), type="primary", width="stretch", key="pred_run"):
        ss["time_step"] = dt
        ss["seed"] = int(seed)
        run_simulation(scenario_events(key), choice)
    show_results()


def page_csv():
    de = is_de()
    ss = st.session_state
    st.markdown(f"## {T('csv_p')}")
    st.download_button(T("dl_tmpl"), bm.CSV_TEMPLATE, "brake_template.csv", "text/csv", on_click="ignore")
    st.markdown(
        "**Spalten (alle Pflicht):** `duration` [s] · `v_init_min/max` [m/s] · `dv_min/max` [m/s] · "
        "`t_brake_min/max` [s] · `t_cool_min/max` [s] · `scenario` · `slope_deg` [°, − = bergab]  \n"
        "Jede Zeile ist ein Abschnitt; die Abschnitte werden nacheinander gefahren. "
        "Trennzeichen `,` oder `;` (Dezimalkomma bei `;` erlaubt)."
        if de
        else "**Columns (all required):** `duration` [s] · `v_init_min/max` [m/s] · `dv_min/max` [m/s] · "
        "`t_brake_min/max` [s] · `t_cool_min/max` [s] · `scenario` · `slope_deg` [°, − = downhill]  \n"
        "Each row is a segment; segments are driven in sequence. Separator `,` or `;`."
    )
    st.markdown("---")
    up = st.file_uploader(T("upload"), type=["csv"])
    dt, seed = dt_and_seed_inputs("csv")
    if st.button(T("load_sim"), type="primary", width="stretch", key="csv_run"):
        if up is None:
            st.error("Bitte zuerst eine CSV-Datei hochladen." if de else "Please upload a CSV first.")
        else:
            try:
                cyc = bm.read_cycle_csv(up)
                events = bm.events_from_cycle_df(cyc, seed=int(seed))
            except Exception as e:  # Datei vom Nutzer — jede Lesefehlermeldung anzeigen
                st.error(f"CSV-Fehler: {e}")
            else:
                st.success(
                    f"✓ {len(cyc)} {'Abschnitte' if de else 'segments'}, {len(events)} "
                    f"{'Bremsereignisse' if de else 'brake events'}"
                )
                ss["time_step"] = dt
                ss["seed"] = int(seed)
                run_simulation(events, f"CSV: {up.name}")
    show_results()


def page_interactive():
    de = is_de()
    ss = st.session_state
    st.markdown(f"## {T('inter')}")
    st.caption("Geschwindigkeiten in m/s · 50 km/h = 13.9 m/s · 100 km/h = 27.8 m/s")
    with st.form("form_inter"):
        c1, c2 = st.columns(2)
        dur = c1.number_input(T("dur"), 60.0, 14400.0, 600.0, 60.0)
        sn = c2.text_input(T("sn"), "Interaktiv")
        vi_lo = c1.number_input(T("vilo"), 0.1, 80.0, 8.0, 0.5, format="%.1f", key="inter_vilo")
        vi_hi = c2.number_input(T("vihi"), 0.1, 80.0, 15.0, 0.5, format="%.1f")
        dv_lo = c1.number_input(T("vrlo"), 0.0, 80.0, 3.0, 0.5, format="%.1f")
        dv_hi = c2.number_input(T("vrhi"), 0.0, 80.0, 8.0, 0.5, format="%.1f")
        tb_lo = c1.number_input(T("tblo"), 0.1, 60.0, 1.5, 0.1, format="%.1f")
        tb_hi = c2.number_input(T("tbhi"), 0.1, 60.0, 4.0, 0.1, format="%.1f")
        tc_lo = c1.number_input(T("tclo"), 0.0, 600.0, 8.0, 1.0, format="%.0f")
        tc_hi = c2.number_input(T("tchi"), 0.0, 600.0, 25.0, 1.0, format="%.0f")
        sl = c1.number_input(
            T("sl"), -16.7, 16.7, 0.0, 0.5, help="+ = bergauf (weniger Bremsenergie), − = bergab (mehr)"
        )
        dt = c2.slider(T("dt_lbl"), 0.1, 5.0, float(ss["time_step"]), 0.1)
        sub = st.form_submit_button(T("run"), width="stretch", key="inter_submit")
    if sub:
        errs = [
            m
            for ok, m in [
                (vi_lo <= vi_hi, "v_init_min ≤ v_init_max"),
                (dv_lo <= dv_hi, "Δv_min ≤ Δv_max"),
                (tb_lo <= tb_hi, "t_brake_min ≤ t_brake_max"),
                (tc_lo <= tc_hi, "t_cool_min ≤ t_cool_max"),
            ]
            if not ok
        ]
        if errs:
            st.error(("Bedingung verletzt: " if de else "Condition violated: ") + " · ".join(errs))
        else:
            p = dict(dur=dur, vi=(vi_lo, vi_hi), dv=(dv_lo, dv_hi), tb=(tb_lo, tb_hi), tc=(tc_lo, tc_hi), sl=sl)
            ss["time_step"] = dt
            try:
                events = bm.generate_events(p, sn or "Interaktiv", seed=int(ss["seed"]))
            except ValueError as e:
                st.error(str(e))
            else:
                run_simulation(events, sn or "Interaktiv")
    show_results()


def page_limits():
    de = is_de()
    ss = st.session_state
    st.markdown(f"## {T('limits')}")
    st.info(
        "**Richtwerte für Grauguss-Scheiben:**\n"
        "- **400 °C** — beginnendes Fading organischer Beläge, thermoelastische Effekte\n"
        "- **600 °C** — deutlicher Reibwertabfall, Gefügeänderungen/Oxidation\n"
        "- **800 °C** — Gefahr von Rissbildung und bleibendem Verzug\n\n"
        "Die werkstoffspezifische Grenze T_lim (Materialtabelle) wird zusätzlich geprüft."
        if de
        else "**Guide values for cast-iron discs:**\n"
        "- **400 °C** — onset of fade for organic pads, thermoelastic effects\n"
        "- **600 °C** — marked friction drop, microstructure changes/oxidation\n"
        "- **800 °C** — risk of cracking and permanent distortion\n\n"
        "The material-specific limit T_lim is checked additionally."
    )
    with st.form("form_limits"):
        c1, c2, c3 = st.columns(3)
        L = ss["THERMAL_LIMITS"]
        w = c1.number_input(T("wt"), 100.0, 1500.0, float(L["warning"]), 25.0, key="lim_w")
        c = c2.number_input(T("ct"), 100.0, 2000.0, float(L["critical"]), 25.0)
        e = c3.number_input(T("et"), 100.0, 2500.0, float(L["extreme"]), 25.0)
        if st.form_submit_button(T("update"), width="stretch", key="lim_submit"):
            if w < c < e:
                ss["THERMAL_LIMITS"] = dict(ss["THERMAL_LIMITS"], warning=w, critical=c, extreme=e)
                st.success("✓ Grenzwerte aktualisiert" if de else "✓ Limits updated")
            else:
                st.error(
                    "Warnung < Kritisch < Extrem erforderlich!" if de else "Warning < Critical < Extreme required!"
                )
    L = ss["THERMAL_LIMITS"]
    tiles = [
        ("Warnung" if de else "Warning", L["warning"], _WARN),
        ("Kritisch" if de else "Critical", L["critical"], _CRIT),
        ("Extrem" if de else "Extreme", L["extreme"], _EXTR),
    ]
    for col_, (lbl, v, tc) in zip(st.columns(3), tiles, strict=True):
        col_.markdown(
            f'<div style="border-left:4px solid {tc};padding:12px;border-radius:6px;text-align:center;'
            f'background:rgba(127,127,127,.08)"><div style="font-size:1.5rem;font-weight:700;color:{tc}">'
            f'{v:.0f} °C</div><div style="font-size:.8rem;color:{_TM}">{lbl}</div></div>',
            unsafe_allow_html=True,
        )


def page_materials():
    de = is_de()
    ss = st.session_state
    st.markdown(f"## {T('mats')}")
    names = {m["name"]: mid for mid, m in MATERIALS.items()}
    current = [r.name for r in ss["rotors"] if r.name in names and r.axle == "front"]
    selected = st.multiselect(T("sel_mat"), list(names), default=current)
    if selected:
        st.dataframe(materials_df([names[n] for n in selected]), width="stretch")

    st.markdown(f"**{'Rotor-Geometrie' if de else 'Rotor geometry'}**")
    c1, c2, c3, c4 = st.columns(4)
    thickness_mm = c1.slider(T("thick"), 8.0, 36.0, float(ss["rotor_thickness_mm"]), 0.5)
    r_outer = c2.number_input("r_außen / r_outer [m]", 0.08, 0.30, float(ss["r_outer"]), 0.005, format="%.3f")
    r_inner = c3.number_input("r_innen / r_inner [m]", 0.04, 0.20, float(ss["r_inner"]), 0.005, format="%.3f")
    calc = st.checkbox(
        T("calc_m"), value=bool(ss["calc_from_density"]), help="Masse = ρ·π·(r_a²−r_i²)·d (Vollscheibe, max. 25 kg)"
    )
    mass = c4.number_input(
        T("rm"),
        0.5,
        25.0,
        float(ss["rotor_mass"]),
        0.1,
        format="%.2f",
        disabled=calc,
        help="Gleiche Masse für alle Werkstoffe (Leichtbauvergleich)",
    )
    rear = st.checkbox(
        T("rear"),
        value=any(r.axle == "rear" for r in ss["rotors"]),
        key="mats_rear",
        help="Je gewähltem Werkstoff wird zusätzlich eine Hinterachsscheibe gerechnet; "
        "sie erhält den Anteil (1−Φ)/2 der Reibleistung.",
    )
    vented = st.checkbox(
        "Belüftete Scheiben (Ø nach Eingabe, Reibringe 2 × 7 mm, 37 Stege à 5 mm, Dicke ≥ 20 mm)"
        if is_de()
        else "Vented discs (2 × 7 mm cheeks, 37 vanes × 5 mm, thickness ≥ 20 mm)",
        value=any(r.vented for r in ss["rotors"]),
        key="mats_vented",
        help="Kanalkonvektion nach Incropera (Rohrströmung); Pumpgeschwindigkeit mit Verlustbeiwert "
        "K = 3 (Annahme). Masse aus Dichte von Reibringen und Stegen bzw. Vorgabewert.",
    )

    if st.button(T("apply"), type="primary", width="stretch", key="mats_apply"):
        if not selected:
            st.error("Mindestens ein Werkstoff erforderlich!" if de else "At least one material required!")
        elif r_inner >= r_outer:
            st.error("r_innen muss kleiner als r_außen sein!" if de else "r_inner must be smaller than r_outer!")
        else:
            if vented and thickness_mm >= 20.0:
                ss["rotors"] = [
                    bm.make_vented_rotor(names[n], r_outer, r_inner, thickness_mm / 1000.0, mass=None if calc else mass)
                    for n in selected
                ]
            else:
                if vented:
                    st.warning(
                        "Belüftet erst ab 20 mm Dicke — Vollscheibe verwendet."
                        if is_de()
                        else "Vented needs ≥ 20 mm thickness — solid disc used."
                    )
                ss["rotors"] = [
                    bm.make_rotor(names[n], r_outer, r_inner, thickness_mm / 1000.0, mass=None if calc else mass)
                    for n in selected
                ]
            if rear:
                ss["rotors"] += [bm.make_rear_rotor(names[n]) for n in selected]
            ss.update(
                rotor_thickness_mm=thickness_mm,
                r_outer=r_outer,
                r_inner=r_inner,
                calc_from_density=calc,
                rotor_mass=mass,
                last_result=None,
            )
            st.success(f"✓ {len(ss['rotors'])} {'Rotoren konfiguriert' if de else 'rotors configured'}")

    st.markdown("---")
    st.markdown(f"**{'Konfigurierte Rotoren' if de else 'Configured rotors'}** ({len(ss['rotors'])})")
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "#": i + 1,
                    "Werkstoff": r.name,
                    "Achse": "VA" if r.axle == "front" else "HA",
                    "Masse [kg]": round(r.mass, 3),
                    "Kühlfläche [cm²]": round(r.area * 1e4, 1),
                    "r_eff [m]": round(r.r_eff, 4),
                    "ρ_eff [kg/m³]": round(r.rho_eff),
                    "β Belag (20 °C)": round(
                        bm.heat_partition(r.material_id, ss["pad_cp"], ss["pad_area"] / r.face_area), 4
                    ),
                    "ε": r.eps,
                    "T_lim [°C]": int(MATERIALS[r.material_id]["T_max"]),
                }
                for i, r in enumerate(ss["rotors"])
            ]
        ).set_index("#"),
        width="stretch",
    )


def page_vehicle():
    de = is_de()
    ss = st.session_state
    st.markdown(f"## {T('veh')}")
    st.info(
        "**Einfluss:** Masse → E_kin = ½·m·Δv² (dominant) · Radträgheit → m_eff = m + 4J/r² (+3–5 %) · "
        "Luft-/Rollwiderstand → entlasten die Bremse, v. a. bei hoher Geschwindigkeit · "
        "Bremskraftverteilung Φ, Schwerpunkt, Radstand → Energie je Vorderscheibe und Kraftschluss · "
        "Rekuperation → E_Reib = E·(1−η) · μ & Belagfläche → nur Spannkraft/Pressung"
        if de
        else "**Influence:** mass → E_kin = ½·m·Δv² (dominant) · wheel inertia → m_eff = m + 4J/r² (+3–5 %) · "
        "aero/rolling resistance → relieve the brake, mainly at high speed · "
        "brake distribution Φ, CoG, wheelbase → energy per front disc and adhesion · "
        "regen → E_fric = E·(1−η) · μ & pad area → clamp force/pressure only"
    )
    with st.form("form_vehicle"):
        st.markdown(f"##### {'Fahrzeug & Fahrwiderstände' if de else 'Vehicle & driving resistances'}")
        c1, c2, c3, c4 = st.columns(4)
        vm = c1.number_input(T("vm"), 300.0, 5000.0, float(ss["vehicle_mass"]), 50.0, format="%.0f", key="veh_vm")
        wr = c2.number_input(T("wr"), 0.15, 0.55, float(ss["wheel_radius"]), 0.005, format="%.3f")
        Iw = c3.number_input(
            T("Iw"), 0.0, 5.0, float(ss["wheel_inertia"]), 0.05, format="%.2f", help="PKW-Rad typisch 0.8–1.5 kg·m²"
        )
        Ta = c4.number_input(T("Ta"), -30.0, 50.0, float(ss["ambient_temp"]), 1.0, format="%.1f")
        c1, c2, c3, c4 = st.columns(4)
        cw = c1.number_input(T("cw"), 0.0, 1.5, float(ss["cw"]), 0.01, format="%.2f", help="PKW typ. 0.25–0.35")
        fA = c2.number_input(
            T("fA"), 0.0, 10.0, float(ss["frontal_area"]), 0.05, format="%.2f", help="PKW typ. 2.0–2.6 m²"
        )
        fr = c3.number_input(
            T("fr"), 0.0, 0.05, float(ss["f_roll"]), 0.001, format="%.3f", help="Asphalt typ. 0.010–0.015"
        )
        acc = c4.number_input(
            T("acc"), 0.1, 6.0, float(ss["accel"]), 0.1, format="%.1f", help="Gemäßigt 1–2 m/s², sportlich 3–4 m/s²"
        )
        Feng = st.number_input(
            T("Feng"),
            0.0,
            5000.0,
            float(ss["engine_brake_force"]),
            50.0,
            format="%.0f",
            key="veh_feng",
            help="0 = Worst Case (Leerlauf/Neutral). Schleppbetrieb im niedrigen Gang typ. "
            "500–1500 N am Rad; wirkt bei geschlossener Drosselklappe und entlastet die Reibbremse.",
        )
        st.markdown(f"##### {'Achslast & Bremskraftverteilung' if de else 'Axle load & brake force distribution'}")
        c1, c2, c3, c4 = st.columns(4)
        wb = c1.number_input(T("wb"), 1.5, 6.0, float(ss["wheelbase"]), 0.05, format="%.2f")
        hcg = c2.number_input(T("hcg"), 0.2, 2.0, float(ss["h_cg"]), 0.01, format="%.2f", help="PKW typ. 0.5–0.6 m")
        psi = c3.number_input(
            T("psi"), 0.30, 0.80, float(ss["psi_front"]), 0.01, format="%.2f", help="PKW typ. 0.55–0.62"
        )
        muR = c4.number_input(
            T("muR"),
            0.1,
            1.5,
            float(ss["mu_road"]),
            0.05,
            format="%.2f",
            help="trocken ≈ 1.0, nass ≈ 0.6, Schnee ≈ 0.3",
        )
        c1, c2, c3 = st.columns(3)
        fa = c1.slider(
            T("fa"), 0.40, 0.90, float(ss["front_axle_ratio"]), 0.01, help="Installierte Verteilung; PKW typ. 0.65–0.75"
        )
        ebd = c2.checkbox(
            T("ebd"), value=bool(ss["ebd"]), help="EBD hebt Φ bei hoher Verzögerung auf die ideale Verteilung"
        )
        regen = c3.slider(
            T("regen"),
            0.0,
            95.0,
            float(ss["regen_eff"] * 100),
            1.0,
            help="Max. Anteil der Bremskraft der Antriebsachse, den der Generator übernimmt",
        )
        c1, c2, c3 = st.columns(3)
        drv = c1.selectbox(
            T("drv"), ["front", "rear", "awd"], index=["front", "rear", "awd"].index(ss["drive_axle"]), key="veh_drv"
        )
        preg = c2.number_input(
            T("Preg"),
            0.0,
            500.0,
            float(ss["regen_power_max"]) / 1e3,
            5.0,
            format="%.0f",
            help="Annahme, fahrzeugspezifisch",
        )
        vreg = c3.number_input(T("vreg"), 0.0, 10.0, float(ss["regen_v_min"]), 0.5, format="%.1f")
        st.markdown(f"##### {'Bremse' if de else 'Brake'}")
        c1, c2, c3, c4, c5 = st.columns(5)
        mu = c1.number_input(
            T("mu"), 0.10, 0.80, float(ss["mu_pad"]), 0.01, format="%.2f", help="PKW-Beläge typisch 0.35–0.45"
        )
        pa = c2.number_input(
            T("pa"),
            10.0,
            200.0,
            float(ss["pad_area"] * 1e4),
            1.0,
            format="%.0f",
            help="Reibfläche eines Belags, PKW vorn typisch 40–70 cm²",
        )
        pm = c3.number_input(T("pm"), 0.1, 5.0, float(ss["pad_mass"]), 0.05, format="%.2f")
        pcp = c4.number_input(T("pcp"), 200.0, 2000.0, float(ss["pad_cp"]), 10.0, format="%.0f")
        Rth = c5.number_input(T("Rth"), 0.01, 5.0, float(ss["R_hub"]), 0.01, format="%.3f")
        st.markdown(f"##### {'Fading μ(T) und Modellunsicherheit' if de else 'Fade μ(T) and model uncertainty'}")
        c1, c2, c3, c4 = st.columns(4)
        fT1 = c1.number_input(
            "μ-Abfall ab T₁ [°C]" if de else "μ drop from T₁ [°C]",
            0.0,
            1000.0,
            float(ss["mu_fade_T1"]),
            25.0,
            format="%.0f",
        )
        fT2 = c2.number_input(
            "bis T₂ [°C]" if de else "to T₂ [°C]", 50.0, 1200.0, float(ss["mu_fade_T2"]), 25.0, format="%.0f"
        )
        fD = c3.number_input(
            "Abfall Δ bei T₂ [%]" if de else "Drop Δ at T₂ [%]",
            0.0,
            90.0,
            float(ss["mu_fade_drop"]) * 100,
            5.0,
            format="%.0f",
            key="veh_fade",
            help="0 = kein Fading. Kennlinie vom Belaghersteller übernehmen (offen).",
        )
        hcf = c4.number_input(
            "Faktor Flächenkonvektion [–]" if de else "Surface convection factor [–]",
            0.2,
            5.0,
            float(ss["h_conv_factor"]),
            0.1,
            format="%.1f",
            help="1 = Plattenkorrelation (Incropera, ohne Rotation/Radhaus — eher konservativ)",
        )
        if st.form_submit_button(T("update"), width="stretch", key="veh_submit"):
            new = dict(
                vehicle_mass=vm,
                wheel_radius=wr,
                wheel_inertia=Iw,
                ambient_temp=Ta,
                cw=cw,
                frontal_area=fA,
                f_roll=fr,
                wheelbase=wb,
                h_cg=hcg,
                psi_front=psi,
                mu_road=muR,
                front_axle_ratio=fa,
                ebd=ebd,
                regen_eff=regen / 100.0,
                mu_pad=mu,
                pad_area=pa / 1e4,
                pad_mass=pm,
                pad_cp=pcp,
                R_hub=Rth,
                engine_brake_force=Feng,
                accel=acc,
                drive_axle=drv,
                regen_power_max=preg * 1e3,
                regen_v_min=vreg,
                mu_fade_T1=fT1,
                mu_fade_T2=fT2,
                mu_fade_drop=fD / 100.0,
                h_conv_factor=hcf,
            )
            try:
                bm.VehicleParams(**new).validate()
            except ValueError as e:
                st.error(str(e))
            else:
                ss.update(new, last_result=None)
                st.success(
                    f"✓ {'Parameter aktualisiert' if de else 'Parameters updated'} | "
                    f"E(50→0 km/h, 4 m/s²)/Rotor = {vp_from_session().ref_energy_kJ():.1f} kJ"
                )
    st.markdown("---")
    st.markdown(f"#### {T('cur_p')}")
    st.dataframe(vehicle_table(vp_from_session()), width="stretch", hide_index=True)


def page_edit_scenarios():
    de = is_de()
    sp = st.session_state["SCEN_PARAMS"]
    st.markdown(f"## {T('scen_ed')}")
    st.info(
        "Geschwindigkeiten in m/s · Zeiten in s · Steigung: + = bergauf, − = bergab"
        if de
        else "Speeds in m/s · times in s · slope: + = uphill, − = downhill"
    )
    labels = {T(v): k for k, v in SCEN_KEYS.items()}
    sel = st.selectbox(T("sc_lbl"), list(labels.keys()), key="ed_choice")
    key = labels[sel]
    p = sp[key]
    with st.form(f"form_scen_{key}"):
        if "v0" in p:
            c1, c2 = st.columns(2)
            v0 = c1.number_input(T("vi0"), 0.1, 100.0, float(p["v0"]), 0.5, format="%.1f")
            v1 = c2.number_input(T("vi1"), 0.0, 100.0, float(p["v1"]), 0.5, format="%.1f")
            tb = c1.number_input(T("tb"), 0.1, 60.0, float(p["tb"]), 0.1, format="%.1f")
            tc = c2.number_input(T("tc"), 0.0, 600.0, float(p["tc"]), 1.0, format="%.0f")
            sl = st.number_input(T("sl"), -16.7, 16.7, float(p.get("sl", 0.0)), 0.5)
            if st.form_submit_button(T("update"), width="stretch"):
                if v1 > v0:
                    st.error("v_final ≤ v_init erforderlich!")
                else:
                    sp[key] = dict(v0=v0, v1=v1, tb=tb, tc=tc, sl=sl)
                    st.success(f"✓ '{sel}' aktualisiert")
        else:
            dur = st.number_input(T("dur"), 60.0, 14400.0, float(p["dur"]), 60.0, format="%.0f")
            c1, c2 = st.columns(2)
            vi_lo = c1.number_input(T("vilo"), 0.0, 80.0, float(p["vi"][0]), 0.5, format="%.1f")
            vi_hi = c2.number_input(T("vihi"), 0.0, 80.0, float(p["vi"][1]), 0.5, format="%.1f")
            dv_lo = c1.number_input(T("vrlo"), 0.0, 60.0, float(p["dv"][0]), 0.5, format="%.1f")
            dv_hi = c2.number_input(T("vrhi"), 0.0, 60.0, float(p["dv"][1]), 0.5, format="%.1f")
            tb_lo = c1.number_input(T("tblo"), 0.1, 60.0, float(p["tb"][0]), 0.1, format="%.1f")
            tb_hi = c2.number_input(T("tbhi"), 0.1, 60.0, float(p["tb"][1]), 0.1, format="%.1f")
            tc_lo = c1.number_input(T("tclo"), 0.0, 600.0, float(p["tc"][0]), 1.0, format="%.0f")
            tc_hi = c2.number_input(T("tchi"), 0.0, 600.0, float(p["tc"][1]), 1.0, format="%.0f")
            sl = st.number_input(T("sl"), -16.7, 16.7, float(p.get("sl", 0.0)), 0.5)
            if st.form_submit_button(T("update"), width="stretch"):
                if not (vi_lo <= vi_hi and dv_lo <= dv_hi and tb_lo <= tb_hi and tc_lo <= tc_hi):
                    st.error("Min ≤ Max erforderlich!")
                else:
                    sp[key] = dict(
                        dur=dur, vi=(vi_lo, vi_hi), dv=(dv_lo, dv_hi), tb=(tb_lo, tb_hi), tc=(tc_lo, tc_hi), sl=sl
                    )
                    st.success(f"✓ '{sel}' aktualisiert")
    if st.button(
        "↺ " + ("Standardwerte dieses Szenarios" if de else "Restore defaults of this scenario"), key="ed_restore"
    ):
        sp[key] = dict(bm.DEFAULT_SCENARIOS[key])
        st.rerun()


# ═════════════════════════════════════════════════════════════════════════════
# MAIN
# ═════════════════════════════════════════════════════════════════════════════
PAGES = {
    "home": (page_home, "🏠", "home"),
    "pred": (page_predefined, "▶️", "pred"),
    "csv": (page_csv, "📂", "csv_p"),
    "inter": (page_interactive, "🎛️", "inter"),
    "mats": (page_materials, "🔬", "mats"),
    "veh": (page_vehicle, "🚗", "veh"),
    "limits": (page_limits, "🌡️", "limits"),
    "scen_ed": (page_edit_scenarios, "✏️", "scen_ed"),
}


def main():
    init_session()
    ss = st.session_state
    with st.sidebar:
        lang_sel = st.radio(
            T("lang"), ["Deutsch", "English"], index=0 if ss["lang"] == "de" else 1, horizontal=True, key="lang_radio"
        )
        ss["lang"] = "de" if lang_sel == "Deutsch" else "en"
        st.markdown(f"### {T('app_title')}")
        for pg, (_, icon, lbl) in PAGES.items():
            if st.button(
                f"{icon} {T(lbl)}",
                key=f"nav_{pg}",
                width="stretch",
                type="primary" if ss["active_page"] == pg else "secondary",
            ):
                ss["active_page"] = pg
                st.rerun()
        st.markdown("---")
        vp = vp_from_session()
        st.caption(
            f"🔩 {len(ss['rotors'])} Rotor(en) · 🚗 {vp.vehicle_mass:.0f} kg · r = {vp.wheel_radius:.2f} m  \n"
            f"🌡️ T_amb = {vp.ambient_temp:.0f} °C · η = {vp.regen_eff * 100:.0f} %  \n"
            f"⚡ E(50→0 km/h) = {vp.ref_energy_kJ():.1f} kJ/Rotor · dt = {ss['time_step']:.1f} s"
        )
        with st.expander("💾 " + ("Parameter speichern / laden" if is_de() else "Save / load parameters")):
            st.download_button(
                "⬇️ JSON",
                params_json(),
                "bremsscheibe_parameter.json",
                "application/json",
                width="stretch",
                on_click="ignore",
                key="params_dl",
            )
            up = st.file_uploader("JSON", type=["json"], key="params_ul", label_visibility="collapsed")
            if up is not None and st.button("Laden" if is_de() else "Load", width="stretch", key="params_load"):
                try:
                    apply_params(up.getvalue())
                except ValueError as e:
                    st.error(str(e))
                else:
                    st.success("✓ Parameter geladen" if is_de() else "✓ Parameters loaded")
        with st.expander("⚙️ " + T("reset")):
            if st.checkbox(T("reset_q"), key="reset_chk"):
                if st.button(T("reset"), width="stretch", key="reset_btn"):
                    for k in list(ss.keys()):
                        del ss[k]
                    st.rerun()
    PAGES.get(ss["active_page"], PAGES["home"])[0]()
