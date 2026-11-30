"""Diagramme (Matplotlib, dunkles Design)."""

import io
from typing import Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from brake_disc import model as bm  # noqa: E402
from brake_disc.model import MATERIALS  # noqa: E402
from brake_disc.ui.i18n import T, is_de  # noqa: E402

_BG = "#0d1117"
_SURF = "#161b22"
_BRD = "#30363d"
_GRD = "#21262d"
_TH = "#e6edf3"
_TM = "#8b949e"
_ACC = "#2f81f7"
_WARN = "#e3b341"
_CRIT = "#f85149"
_EXTR = "#b62324"
_OK = "#3fb950"
_PAL = ["#2f81f7", "#f85149", "#3fb950", "#e3b341", "#bc8cff", "#39d353", "#ff7b54", "#79c0ff", "#ffa657", "#56d364"]


def _dark(fig, axes):
    fig.patch.set_facecolor(_BG)
    for ax in axes:
        ax.set_facecolor(_SURF)
        ax.tick_params(colors=_TM, labelsize=9)
        ax.xaxis.label.set_color(_TM)
        ax.yaxis.label.set_color(_TM)
        for sp in ax.spines.values():
            sp.set_color(_BRD)
        ax.grid(True, color=_GRD, lw=0.5, ls="--", alpha=0.8)


def _legend(ax, handles=None, labels=None, **kw):
    if handles is None:
        handles, labels = ax.get_legend_handles_labels()
    lg = ax.legend(handles, labels, framealpha=0.5, facecolor=_SURF, edgecolor=_BRD, **kw)
    for t_ in lg.get_texts():
        t_.set_color(_TM)
    return lg


def _twin(ax, color):
    axr = ax.twinx()
    axr.grid(False)
    for sp in axr.spines.values():
        sp.set_color(_BRD)
    axr.spines["right"].set_color(color)
    axr.tick_params(colors=color, labelsize=8)
    axr.yaxis.label.set_color(color)
    return axr


def plot_main(res: Dict, title: str) -> plt.Figure:
    """5 Panels: Rotortemperaturen · Geschwindigkeit/Bremsphasen ·
    Belag & Nabe (heißeste Variante) · Leistung & Energie · Auslastung."""
    rotors = res["rotors"]
    n_rot = len(rotors)
    lims = res["limits"]
    Ta = res["vehicle"]["ambient_temp"]
    de = is_de()
    t_min = res["time"] / 60.0
    temps = res["temps"]
    bf = res["brake_flag"].astype(bool)
    speed = res["speed"]
    p_kw = res["power"] / 1e3
    dt_arr = np.diff(res["time"], prepend=0.0)
    cum_e = np.cumsum(p_kw * dt_arr)

    t_dmax = float(temps.max())
    ypad = max((t_dmax - Ta) * 0.15, 15.0)
    ytop = t_dmax + ypad
    ybot = Ta - 5.0
    x_end = max(float(t_min[-1]), 1e-6)

    fig = plt.figure(figsize=(16, 21))
    gs = gridspec.GridSpec(
        5,
        1,
        figure=fig,
        height_ratios=[3.0, 1.3, 1.5, 1.5, 1.7],
        hspace=0.42,
        left=0.08,
        right=0.93,
        top=0.96,
        bottom=0.04,
    )
    ax0, ax1, ax2, ax3, ax4 = (fig.add_subplot(gs[i]) for i in range(5))
    _dark(fig, [ax0, ax1, ax2, ax3, ax4])
    xl = T("t_min")

    # ── Panel 0: Rotortemperaturen ────────────────────────────────────────
    ax0.fill_between(t_min, ybot, ytop, where=bf, alpha=0.07, color=_CRIT, lw=0, zorder=0)
    for col_, v_ in [(_WARN, lims["warning"]), (_CRIT, lims["critical"]), (_EXTR, lims["extreme"])]:
        if ybot < v_ < ytop:
            ax0.axhline(v_, color=col_, lw=1.2, ls="--", alpha=0.8, zorder=2)
            ax0.text(x_end * 0.005, v_, f" {v_:.0f} °C", color=col_, fontsize=8, va="bottom")
    for i, rot in enumerate(rotors):
        col = _PAL[i % len(_PAL)]
        ax0.plot(t_min, temps[i], color=col, lw=1.6, zorder=3, label=f"R{i + 1}: {rot.short_name}")
        lim = MATERIALS[rot.material_id]["T_max"]
        if ybot < lim < ytop:
            ax0.axhline(lim, color=col, lw=0.7, ls=":", alpha=0.5, zorder=2)
    for rank, i in enumerate(sorted(range(n_rot), key=lambda j: temps[j].max(), reverse=True)[:3]):
        idx = int(np.argmax(temps[i]))
        col = _PAL[i % len(_PAL)]
        ax0.plot(t_min[idx], temps[i][idx], "v", color=col, ms=6, zorder=5)
        ax0.annotate(
            f"R{i + 1}: {temps[i][idx]:.0f} °C",
            xy=(t_min[idx], temps[i][idx]),
            xytext=(6 + rank * 4, 3 + rank * 12),
            textcoords="offset points",
            color=col,
            fontsize=8,
            fontweight="bold",
            arrowprops=dict(arrowstyle="->", color=col, lw=0.7),
        )
    ax0.set_xlim(0, x_end)
    ax0.set_ylim(ybot, ytop)
    ax0.set_xlabel(xl)
    ax0.set_ylabel(T("T_c"))
    ax0.set_title(
        title + (" — Oberflächentemperatur der Scheibe" if is_de() else " — disc surface temperature"),
        color=_TH,
        fontsize=13,
        fontweight="bold",
        pad=10,
    )
    lg0 = _legend(
        ax0,
        loc="upper left",
        fontsize=8,
        ncol=max(1, (n_rot + 4) // 5),
        title="Rotoren" if de else "Rotors",
        title_fontsize=8,
    )
    lg0.get_title().set_color(_TH)

    # ── Panel 1: Geschwindigkeit + Bremsphasen ────────────────────────────
    vmax = max(float(speed.max()) * 1.15, 10.0)
    ax1.fill_between(t_min, 0, vmax, where=bf, alpha=0.18, color=_CRIT, lw=0, label="Bremsphase" if de else "Braking")
    ax1.plot(t_min, speed, color=_OK, lw=1.4, label=T("v_kmh"))
    ax1.set_xlim(0, x_end)
    ax1.set_ylim(0, vmax)
    ax1.set_xlabel(xl)
    ax1.set_ylabel(T("v_kmh"))
    ax1.set_title(
        f"{T('v_kmh')} · {len(res['events'])} {'Bremsvorgänge' if de else 'brake events'}",
        color=_TH,
        fontsize=11,
        fontweight="bold",
    )
    _legend(ax1, fontsize=8.5, loc="upper right")

    # ── Panel 2: Belag & Nabe (heißeste Variante) ─────────────────────────
    ih = int(np.argmax(res["T_max"]))
    Tp = res["T_pad"][ih]
    Th = res["T_hub"][ih]
    y2 = max(float(Tp.max()), float(Th.max())) * 1.15 + 10
    ax2.plot(t_min, Tp, color=_WARN, lw=1.6, label=("Bremsbelag" if de else "Brake pad"))
    ax2.plot(t_min, Th, color="#a29bfe", lw=1.4, ls="-.", label=("Radnabe" if de else "Wheel hub"))
    for lv, lc in [(450, _WARN), (700, _CRIT)]:
        if lv < y2:
            ax2.axhline(lv, color=lc, lw=0.9, ls=":", alpha=0.7)
    ax2.set_xlim(0, x_end)
    ax2.set_ylim(Ta - 2, y2)
    ax2.set_xlabel(xl)
    ax2.set_ylabel(T("T_c"))
    ax2.set_title(
        (
            f"Bremsbelag & Radnabe — heißeste Variante R{ih + 1} ({rotors[ih].short_name})"
            if de
            else f"Brake pad & wheel hub — hottest variant R{ih + 1} ({rotors[ih].short_name})"
        ),
        color=_TH,
        fontsize=11,
        fontweight="bold",
    )
    _legend(ax2, fontsize=8.5, loc="upper left")

    # ── Panel 3: Leistung + kumulierte Energie ────────────────────────────
    ax3r = _twin(ax3, _WARN)
    ax3.fill_between(t_min, 0, p_kw, alpha=0.15, color=_ACC, lw=0)
    ax3.plot(t_min, p_kw, color=_ACC, lw=1.2, label=T("P_kw"))
    ax3r.plot(t_min, cum_e, color=_WARN, lw=1.5, ls="--", label=T("cum_e"))
    p_max = float(p_kw.max())
    ax3.set_xlim(0, x_end)
    ax3.set_ylim(0, max(p_max * 1.25, 1))
    ax3r.set_ylim(0, max(float(cum_e[-1]) * 1.15, 1))
    ax3.set_xlabel(xl)
    ax3.set_ylabel(T("P_kw"), color=_ACC)
    ax3r.set_ylabel(T("cum_e"))
    ax3.set_title(f"{T('P_kw')} · Peak {p_max:.1f} kW", color=_TH, fontsize=11, fontweight="bold")
    h1, l1 = ax3.get_legend_handles_labels()
    h2, l2 = ax3r.get_legend_handles_labels()
    _legend(ax3, h1 + h2, l1 + l2, fontsize=8.5, loc="upper left")

    # ── Panel 4: Thermische Auslastung ────────────────────────────────────
    utils = [
        min(150.0, max(0.0, (float(temps[i].max()) - Ta) / max(1.0, MATERIALS[r.material_id]["T_max"] - Ta) * 100))
        for i, r in enumerate(rotors)
    ]
    order = sorted(range(n_rot), key=lambda i: utils[i])
    u_s = [utils[i] for i in order]
    lbl_s = [f"R{i + 1}: {rotors[i].short_name[:22]}" for i in order]
    c_s = [(_EXTR if u >= 100 else _CRIT if u >= 80 else _WARN if u >= 50 else _OK) for u in u_s]
    bars = ax4.barh(lbl_s, u_s, color=c_s, edgecolor=_BRD, height=0.6, zorder=3)
    for v in (50, 80, 100):
        ax4.axvline(v, color={50: _WARN, 80: _CRIT, 100: _EXTR}[v], lw=1.0, ls="--", alpha=0.7)
    ax4.set_xlim(0, max(110.0, max(u_s) + 10))
    ax4.set_xlabel(T("util"))
    ax4.set_title(T("util") + "  =  (T_max − T_amb)/(T_lim − T_amb)", color=_TH, fontsize=11, fontweight="bold")
    for bar, u in zip(bars, u_s, strict=True):
        ax4.text(
            u + 1.0, bar.get_y() + bar.get_height() / 2, f"{u:.1f} %", va="center", ha="left", color=_TH, fontsize=8.5
        )
    _legend(
        ax4,
        [Patch(fc=_OK), Patch(fc=_WARN), Patch(fc=_CRIT), Patch(fc=_EXTR)],
        ["< 50 %", "50–80 %", "80–100 %", "≥ 100 %"],
        fontsize=7.5,
        loc="lower right",
        ncol=2,
    )

    fig.text(
        0.5,
        0.008,
        f"{T('app_title')} | {res['timestamp']} | {n_rot} "
        f"{'Rotoren' if de else 'rotors'} | {res['time'][-1]:.0f} s | T_max {t_dmax:.1f} °C",
        ha="center",
        color=_TM,
        fontsize=8,
    )
    return fig


def plot_energy(res: Dict) -> plt.Figure:
    """Gestapelte Energiebilanz je Werkstoff (Summe = Reibenergie)."""
    de = is_de()
    bt = bm.balance_table(res)
    parts = [
        ("Q_conv", "Konvektion" if de else "Convection", _ACC),
        ("Q_rad", "Strahlung" if de else "Radiation", _WARN),
        ("Q_hub_amb", "Nabe → Luft" if de else "Hub → air", _OK),
        ("Q_pad_amb", "Belag → Luft" if de else "Pad → air", "#ff7b54"),
        ("E_stored", "Gespeichert (Ende)" if de else "Stored (end)", "#bc8cff"),
    ]
    fig, ax = plt.subplots(figsize=(14, 0.55 * len(bt) + 2.2))
    _dark(fig, [ax])
    y = np.arange(len(bt))
    left = np.zeros(len(bt))
    for key, lbl, col in parts:
        vals = bt[key].to_numpy()
        ax.barh(y, vals, left=left, color=col, label=lbl, height=0.6, zorder=3)
        left += vals
    ax.set_yticks(y)
    ax.set_yticklabels(bt["material"], color=_TM)
    ax.invert_yaxis()
    ax.set_xlabel("Energie je Rotor [kJ]" if de else "Energy per rotor [kJ]")
    ax.set_title(
        ("Energiebilanz: Verbleib der Reibenergie" if de else "Energy balance: where the friction energy goes"),
        color=_TH,
        fontsize=12,
        fontweight="bold",
    )
    _legend(ax, fontsize=8.5, loc="lower right", ncol=5)
    fig.tight_layout()
    return fig


def fig_to_png(fig, dpi=130) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", facecolor=_BG)
    return buf.getvalue()
