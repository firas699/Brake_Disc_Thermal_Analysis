"""
Bremsscheiben-Thermoanalyse — Streamlit-Oberfläche
===================================================
Start:   streamlit run app.py

Einstiegspunkt: Seitenkonfiguration und CSS. Die Physik liegt in brake_disc/model.py,
die Oberfläche im Paket ui/ (i18n, state, plots, tables, report, results, pages).
"""

import streamlit as st

st.set_page_config(
    page_title="Bremsscheiben-Thermoanalyse", layout="wide", initial_sidebar_state="expanded", page_icon="🔥"
)

st.markdown(
    """
<style>
:root{
  --bg:#0d1117; --surf:#161b22; --surf2:#1c2128; --brd:#30363d;
  --acc:#2f81f7; --acc2:#79c0ff; --warn:#e3b341; --danger:#f85149;
  --ok:#3fb950; --text:#e6edf3; --muted:#8b949e;
}
[data-testid="stSidebar"]{border-right:1px solid var(--brd);}
[data-testid="stSidebar"] .stButton>button{justify-content:flex-start;text-align:left;}
.kpi-row{display:grid;grid-template-columns:repeat(auto-fill,minmax(140px,1fr));gap:8px;margin:12px 0;}
.kpi{background:var(--surf);border:1px solid var(--brd);border-radius:8px;padding:12px 14px;text-align:center;}
.kpi .v{font-family:ui-monospace,Consolas,monospace;font-size:1.3rem;font-weight:600;color:var(--acc2);display:block;line-height:1.15;}
.kpi .l{font-size:.65rem;text-transform:uppercase;letter-spacing:.06em;color:var(--muted);margin-top:3px;display:block;}
.kpi.warn .v{color:var(--warn);} .kpi.danger .v{color:var(--danger);} .kpi.ok .v{color:var(--ok);}
.abox{border-radius:0 6px 6px 0;padding:10px 16px;margin:8px 0;font-size:.9rem;color:inherit;}
.abox.warn{background:rgba(227,179,65,.12);border-left:3px solid var(--warn);}
.abox.danger{background:rgba(248,81,73,.12);border-left:3px solid var(--danger);}
.abox.ok{background:rgba(63,185,80,.12);border-left:3px solid var(--ok);}
</style>
""",
    unsafe_allow_html=True,
)

from brake_disc.ui.pages import main  # noqa: E402  (nach set_page_config importieren)

if __name__ == "__main__":
    main()
