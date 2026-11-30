"""Simulation starten und Ergebnisse anzeigen."""

import html
from typing import List

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from brake_disc import model as bm
from brake_disc.model import BrakeEvent
from brake_disc.ui.i18n import T, is_de
from brake_disc.ui.plots import fig_to_png, plot_energy, plot_main
from brake_disc.ui.report import gen_report, localized
from brake_disc.ui.state import limits_from_session, vp_from_session


def run_simulation(events: List[BrakeEvent], title: str, T_init=None, norm_key=None):
    """Rechnet und legt das Ergebnis im Session-State ab (bleibt bei Reruns erhalten)."""
    ss = st.session_state
    if not events:
        st.error(T("no_ev"))
        return
    if not ss["rotors"]:
        st.error("Keine Rotoren konfiguriert." if is_de() else "No rotors configured.")
        return
    bar = st.progress(0.0, text=T("running"))
    try:
        res = bm.simulate(
            ss["rotors"],
            events,
            vp_from_session(),
            limits_from_session(),
            dt_nom=float(ss["time_step"]),
            progress=lambda f, msg: bar.progress(min(1.0, f), text=f"{T('running')} {msg}"),
            T_init=T_init,
        )
    except (ValueError, FloatingPointError) as e:
        bar.empty()
        st.error(str(e))
        return
    bar.empty()
    kpi, df = bm.analyse(res)
    hot = bm.r13h_hot_performance(res) if norm_key == "r13h_type1" else None
    ss["last_result"] = dict(res=res, kpi=kpi, df=df, title=title, page=ss["active_page"], hot=hot)


def show_results():
    lr = st.session_state.get("last_result")
    if not lr or lr["page"] != st.session_state["active_page"]:
        return
    res, kpi, df, title = lr["res"], lr["kpi"], lr["df"], lr["title"]
    lims = res["limits"]
    de = is_de()
    T_mx = kpi["T_rot_max"]
    st.markdown(f"## {T('results')} — {html.escape(title)}")
    if lr.get("hot") is not None:
        st.markdown(
            "#### "
            + (
                "Heißwirkung UN R13-H Typ-I (Anh. 3 Abs. 1.5.2.2)"
                if de
                else "Hot performance UN R13-H Type-I (Annex 3 para 1.5.2.2)"
            )
        )
        st.dataframe(lr["hot"], width="stretch", hide_index=True)
        st.caption(
            "μ_heiß/μ_kalt aus der Fading-Kennlinie μ(T) (Fahrzeugmenü). Ohne Kennlinie (Δ = 0) ist das "
            "Verhältnis 1 — die Aussage erfordert Belagdaten (offen). 75 %-Kriterium unter der Annahme "
            "d_Typ-0 = 6,43 m/s²."
            if de
            else "μ_hot/μ_cold from the fade curve μ(T) (vehicle page). Without a curve (Δ = 0) the ratio is 1 — "
            "pad data required (open). 75 % criterion assumes d_Type-0 = 6.43 m/s²."
        )

    cls = "danger" if T_mx >= lims["extreme"] else "warn" if T_mx >= lims["warning"] else "ok"
    n_fail = int((df["verdict"] == "FAIL").sum())
    st.markdown(
        f'<div class="abox {cls}">{T("done")} — {kpi["duration"]:.0f} s, {kpi["brake_ev"]} '
        f'{"Bremsvorgänge" if de else "brake events"}, T_max = {T_mx:.1f} °C · '
        f'{n_fail}/{len(df)} {"Werkstoffe ungeeignet (FAIL)" if de else "materials FAIL"}</div>',
        unsafe_allow_html=True,
    )
    mu_r = res["vehicle"]["mu_road"]
    if max(kpi["f_front_max"], kpi["f_rear_max"]) > mu_r:
        st.warning(
            (
                "Kraftschlussbeanspruchung f = %.2f > μ_R = %.2f — die geforderte Verzögerung ist auf "
                "dieser Fahrbahn nicht übertragbar (Rad blockiert/ABS-Regelung). Szenario prüfen."
                if de
                else "Adhesion demand f = %.2f > μ_R = %.2f — the requested deceleration cannot be transmitted "
                "(wheel lock/ABS). Check the scenario."
            )
            % (max(kpi["f_front_max"], kpi["f_rear_max"]), mu_r)
        )
    if kpi["T_hub_max"] > res["limits"]["hub_warning"]:
        st.info(
            (
                "Nabe/Radlager erreicht %.0f °C (> %.0f °C): Lagerfett und Dichtungen prüfen."
                if de
                else "Hub/wheel bearing reaches %.0f °C (> %.0f °C): check bearing grease and seals."
            )
            % (kpi["T_hub_max"], res["limits"]["hub_warning"])
        )

    cls_T = "danger" if T_mx >= lims["extreme"] else "warn" if T_mx >= lims["critical"] else "ok"
    f_mx = max(kpi["f_front_max"], kpi["f_rear_max"])
    tiles = [
        (f"{kpi['duration']:.0f}", "kpi_dur", ""),
        (kpi["brake_ev"], "kpi_ev", ""),
        (f"{kpi['energy_rotor']:.0f}", "kpi_e", ""),
        (f"{kpi['energy_rear']:.0f}", "kpi_er", ""),
        (f"{kpi['peak_P']:.1f}", "kpi_pk", ""),
        (f"{T_mx:.1f}", "kpi_tmax", cls_T),
        (f"{kpi['T_mean_max']:.1f}", "kpi_tmean", ""),
        (f"{kpi['T_pad_max']:.1f}", "kpi_tpad", "warn" if kpi["T_pad_max"] > 450 else ""),
        (f"{kpi['T_hub_max']:.1f}", "kpi_thub", "warn" if kpi["T_hub_max"] > 150 else ""),
        (f"{kpi['M_max']:.0f}", "kpi_M", ""),
        (f"{kpi['F_clamp_max'] / 1e3:.1f}", "kpi_F", ""),
        (f"{kpi['p_max']:.2f}", "kpi_p", ""),
        (f"{kpi['a_max']:.2f}", "kpi_a", ""),
        (f"{kpi['f_front_max']:.2f}", "kpi_fv", "danger" if kpi["f_front_max"] > mu_r else ""),
        (
            f"{kpi['f_rear_max']:.2f}",
            "kpi_fh",
            "danger"
            if kpi["f_rear_max"] > mu_r
            else "warn"
            if kpi["f_rear_max"] > kpi["f_front_max"] + 1e-3 and f_mx > 0.15
            else "",
        ),
        (kpi["n_warn"], "kpi_w", "warn" if kpi["n_warn"] else "ok"),
        (f"{kpi['cpu']:.2f}", "kpi_cpu", ""),
    ]
    st.markdown(
        '<div class="kpi-row">'
        + "".join(
            f'<div class="kpi {c}"><span class="v">{v}</span><span class="l">{T(k)}</span></div>' for v, k, c in tiles
        )
        + "</div>",
        unsafe_allow_html=True,
    )

    tabs = st.tabs(
        [
            "📊 " + ("Diagramme" if de else "Charts"),
            "📋 " + ("Ergebnistabelle" if de else "Results"),
            "⚡ " + ("Energiebilanz" if de else "Energy balance"),
            "📄 " + ("Bericht & Export" if de else "Report & export"),
        ]
    )

    fig1 = plot_main(res, title)
    png_main = fig_to_png(fig1)
    with tabs[0]:
        st.pyplot(fig1, width="stretch")
    plt.close(fig1)

    with tabs[1]:
        inv = {T(f"col_{c}"): c for c in df.columns}

        def _style(col: pd.Series):
            name = inv.get(col.name, col.name)
            out = []
            for v in col:
                s = ""
                if name == "util":
                    s = (
                        "background-color:#3a1010;color:#f85149"
                        if v >= 100
                        else "background-color:#2e2200;color:#e3b341"
                        if v >= 80
                        else "background-color:#0b2214;color:#3fb950"
                    )
                elif name == "margin":
                    s = (
                        "background-color:#3a1010;color:#f85149"
                        if v < 0
                        else "background-color:#2e2200;color:#e3b341"
                        if v < 20
                        else "background-color:#0b2214;color:#3fb950"
                    )
                elif name == "repeats":
                    s = (
                        "background-color:#3a1010;color:#f85149"
                        if v < 1
                        else "background-color:#2e2200;color:#e3b341"
                        if v < bm.FATIGUE_MIN_REPEATS
                        else "background-color:#0b2214;color:#3fb950"
                    )
                elif name == "verdict":
                    s = {
                        "FAIL": "color:#f85149;font-weight:bold",
                        "MARGINAL": "color:#e3b341;font-weight:bold",
                        "OK": "color:#3fb950;font-weight:bold",
                    }.get(v, "")
                out.append(s)
            return out

        ldf = localized(df)
        fmt = {
            T("col_fatigue_D"): "{:.2e}",
            T("col_fatigue_D_hcf"): "{:.2e}",
            T("col_fatigue_D_lcf"): "{:.2e}",
            T("col_repeats"): "{:,.0f}",
            T("col_beta"): "{:.4f}",
        }
        styled = ldf.style.apply(_style, axis=0).format(precision=1).format(fmt)
        st.dataframe(styled, width="stretch", hide_index=True)
        st.caption(
            "Bewertung: FAIL = Oberfläche > T_lim, Spannung > Festigkeit(T) (Zug: R_p0,2 duktil bzw. R_m spröde; "
            "Druck: Druckfestigkeit), Schädigung D ≥ 1, Belag > 650 °C oder Nabe > 200 °C; MARGINAL = Auslastung "
            f"≥ 80 %, Reserve < 20 %, < {bm.FATIGUE_MIN_REPEATS} zul. Wiederholungen, Belag > 450 °C oder Nabe > 150 °C. "
            "σ_axial: 1D-Temperaturfeld über die Dicke (+ Zug, − Druck); σ_θ: Umfangsspannung am Innenrand des "
            "Reibrings (freie Ringscheibe). Ermüdung: Rainflow (ASTM E1049); HCF nach FKM (σ_W = f_W·R_m, k = 5, "
            "N_D = 10⁶, M = 0,3, Miner elementar); LCF nach Coffin-Manson/UML nur für Stahl, Al, Ti. "
            "Abschätzung, keine Lebensdauerprognose. Grenzwerte Belag/Nabe und FKM-Konstanten: Quelle offen."
            if de
            else "Verdict: FAIL = surface > T_lim, stress > strength(T) (tension: R_p0.2 ductile / R_m brittle; "
            "compression: compressive strength), damage D ≥ 1, pad > 650 °C or hub > 200 °C; MARGINAL = "
            f"utilization ≥ 80 %, reserve < 20 %, < {bm.FATIGUE_MIN_REPEATS} allowable repeats, pad > 450 °C or "
            "hub > 150 °C. σ_axial: 1D through-thickness field (+ tension, − compression); σ_θ: hoop stress at the "
            "inner ring edge (free annular disc). Fatigue: rainflow (ASTM E1049); HCF per FKM (σ_W = f_W·R_m, "
            "k = 5, N_D = 10⁶, M = 0.3, elementary Miner); LCF per Coffin-Manson/UML for steel, Al, Ti only. "
            "Estimate, not a life prediction. Pad/hub limits and FKM constants: source open."
        )
        if res["warnings"]:
            st.markdown(
                f"#### ⚠️ {'Warnmeldungen (Pegelwechsel)' if de else 'Warnings (level changes)'} "
                f"({len(res['warnings'])})"
            )
            w_df = pd.DataFrame(
                [
                    {
                        "t [s]": round(w["time"], 1),
                        "Komponente": w["comp"],
                        "T [°C]": round(w["T"], 1),
                        "Level": w["level"],
                        "Meldung": w["msg"],
                    }
                    for w in res["warnings"]
                ]
            )
            st.dataframe(w_df, width="stretch", hide_index=True, height=min(400, 36 * (len(w_df) + 1) + 3))
        with st.expander(
            "🗃️ " + ("Zeitreihen-Vorschau (max. 400 Punkte)" if de else "Time series preview (≤400 points)")
        ):
            st.dataframe(bm.timeseries_df(res, 400), width="stretch", hide_index=True)

    with tabs[2]:
        fig2 = plot_energy(res)
        st.pyplot(fig2, width="stretch")
        plt.close(fig2)
        bal = bm.balance_table(res)
        st.dataframe(bal, width="stretch", hide_index=True)
        st.caption(
            (
                "Alle Werte in kJ je Rotor. residual_pct = Bilanzfehler der Buchführung "
                "(Reibenergie − Abfuhr − Speicherung) in % — Plausibilitätskontrolle, sollte ≈ 0 sein."
            )
            if de
            else (
                "All values in kJ per rotor. residual_pct = bookkeeping error "
                "(friction − dissipated − stored) in % — sanity check, should be ≈ 0."
            )
        )

    with tabs[3]:
        safe = "".join(ch if ch.isalnum() else "_" for ch in title)[:30]
        c1, c2, c3, c4 = st.columns(4)
        out_df = localized(df)
        c1.download_button(
            "⬇️ " + T("ex_csv"),
            out_df.to_csv(index=False).encode("utf-8-sig"),
            f"brake_results_{safe}.csv",
            "text/csv",
            width="stretch",
            on_click="ignore",
        )
        c2.download_button(
            "🖼️ " + T("ex_png"), png_main, f"brake_plot_{safe}.png", "image/png", width="stretch", on_click="ignore"
        )
        c3.download_button(
            "📄 " + T("ex_rep"),
            gen_report(res, df, kpi, title, png_main).encode("utf-8"),
            f"brake_report_{safe}.html",
            "text/html",
            width="stretch",
            on_click="ignore",
        )
        c4.download_button(
            "⬇️ " + T("ex_raw"),
            bm.timeseries_df(res).to_csv(index=False).encode("utf-8-sig"),
            f"brake_timeseries_{safe}.csv",
            "text/csv",
            width="stretch",
            on_click="ignore",
        )
        st.caption("Zeitreihen-CSV enthält alle Zeitschritte." if de else "Time series CSV contains all time steps.")


def dt_and_seed_inputs(prefix: str, with_seed: bool = True):
    ss = st.session_state
    c1, c2 = st.columns(2)
    dt = c1.slider(
        T("dt_lbl"),
        0.1,
        5.0,
        float(ss["time_step"]),
        0.1,
        key=f"{prefix}_dt",
        help="Kleiner = genauer, aber langsamer. 0.5–1 s ist für 0D-Modelle ausreichend.",
    )
    seed = (
        c2.number_input(
            T("seed"),
            0,
            99999,
            int(ss["seed"]),
            1,
            key=f"{prefix}_seed",
            help="Gleicher Seed ⇒ identische Ereignisfolge (reproduzierbar).",
        )
        if with_seed
        else ss["seed"]
    )
    return dt, seed
