"""Single-column paper figure for the surrogate SHAP results (reads outputs/shap_*.csv; no refitting).

Run:  .venv\\Scripts\\python.exe src\\figures_shap_col.py
Writes only outputs\\figs_shap\\fig_shap_col.png and .pdf. The two full-width figures stay with the
original src\\figures_shap.py, so this script never rewrites fig_shap_median or fig_shap_width.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

OUT = Path("outputs")
FIG = OUT / "figs_shap"

LABELS = {
    "ST110_VARIBC_1_Ist_n_Calc": "Blower supply air, actual (%)",
    "ST110_VARIBC_3_Ist_n_Calc": "Blower air ring, actual (%)",
    "ST110_VARIBC_2_Ist_n_Calc": "Blower exhaust air, actual (%)",
    "ST110_VARIBC_3_Soll_n_Visu": "Blower air ring, set (%)",
    "ST110_VARIBC_2_Soll_n_Visu": "Blower exhaust air, set (%)",
    "ST110_VAREx_0_SDickeSoll": "Thickness setpoint (µm)",
    "ST110_VAREx_2_SDickeSoll": "Layer thickness setpoint, extruder B (µm)",
    "ST112_VARAbzug_1_IstEin": "Haul-off on",
    "ST112_VARAbzug_1_SollSpeed": "Haul-off speed setpoint (m/min)",
    "ST112_VARReversierungSollSpeed": "Reversal speed setpoint (%)",
    "ST112_VARReversierungZeit": "Haul-off reversal time (min)",
    "ST110_VAREx_0_SollLM": "Mass per meter setpoint (g/m)",
    "ST110_VAREx_3_SollLM": "Mass per meter setpoint, extruder C (g/m)",
    "ST110_VAREx_0_SollDS": "Output setpoint (kg/h)",
    "ST110_VAREx_2_GesamtDS": "Output setpoint, extruder B (kg/h)",
    "ST113_VARPnTensVis": "Winder 1 primary nip force (N)",
    "ST113_VARPnSpeedHMI": "Winder 1 nip speed (HMI)",
    "ST113_VARWdTensVis": "Winder 1 drum tension (N)",
    "ST113_VARWdSpeedHMI": "Winder 1 drum speed (m/min)",
    "ST113_VARRemainingTimeVis": "Winder 1 remaining roll time (h)",
    "ST113_VARPrevLen": "Winder 1 previous roll length (m)",
    "ST114_VARPrevLen": "Winder 2 previous roll length (m)",
    "ST114_VARCntStart": "Winder 2 meter counter start",
    "ST110_VARProfilCmdMessung": "Profile measurement command",
    "ST110_VARProfilCmdReglerEin": "Profile control start command",
    "ST110_VARUSBRegelungPosKlappe": "USB valve position (%)",
    "ST110_VARKorb_dIst_d": "Cage diameter, actual (mm)",
    "ST110_VARExtr_3_HeizungZone_2_ActEffectPower": "Extruder C zone 2 heater power (kW)",
    "ST110_VARExtr_1_HeizungZone_1_Regler_X": "Extruder A zone 1 temperature (°C)",
    "ST110_VARExtr_2_HeizungZone_5_Regler_Y": "Extruder B zone 5 regulation ratio (%)",
}

# Short labels for the single-column paper figure: same meaning as LABELS,
# abbreviated so they fit beside the bars at 3.5 in (one IEEE column).
COL_LABELS = {
    "ST110_VARIBC_1_Ist_n_Calc": "Supply-air blower, actual (%)",
    "ST110_VARIBC_3_Ist_n_Calc": "Air-ring blower, actual (%)",
    "ST110_VAREx_0_SDickeSoll": "Thickness setpoint (µm)",
    "ST112_VARAbzug_1_IstEin": "Haul-off on",
    "ST112_VARReversierungSollSpeed": "Reversal speed setpoint (%)",
    "ST110_VAREx_0_SollLM": "Mass/m setpoint (g/m)",
    "ST110_VAREx_3_SollLM": "Mass/m setpoint, extr. C (g/m)",
    "ST112_VARAbzug_1_SollSpeed": "Haul-off speed set. (m/min)",
    "ST110_VARProfilCmdMessung": "Profile measurement cmd.",
    "ST113_VARRemainingTimeVis": "Winder 1 roll time left (h)",
    "ST114_VARCntStart": "Winder 2 counter start",
    "ST110_VARUSBRegelungPosKlappe": "USB valve position (%)",
    "ST110_VARProfilCmdReglerEin": "Profile control start cmd.",
    "ST110_VARExtr_1_HeizungZone_1_Regler_X": "Extr. A zone 1 temp. (°C)",
    "ST113_VARWdTensVis": "Winder 1 drum tension (N)",
    "ST112_VARReversierungZeit": "Haul-off reversal time (min)",
}

COL_PANELS = [
    ("median_minus_setpoint", "(a) Median forecast minus setpoint (R$^2$ = 0.95)",
     "Mean |SHAP| (µm)"),
    ("log_width95", "(b) Log 95% interval width (R$^2$ = 0.76, exploratory)",
     "Mean |SHAP| (log units)"),
]


def column_figure(top=8):
    """One single-column figure (3.5 in wide) with both surrogates stacked.

    Bar labels give each input's share of the total mean |SHAP| (share_pct in the CSV).
    """
    rc = {"font.family": "serif",
          "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
          "mathtext.fontset": "stix", "font.size": 7, "axes.linewidth": 0.6,
          "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42}
    with plt.rc_context(rc):
        fig, axes = plt.subplots(2, 1, figsize=(3.5, 3.75))
        fig.subplots_adjust(left=0.445, right=0.975, top=0.945, bottom=0.095, hspace=0.62)
        for ax, (name, title, xlabel) in zip(axes, COL_PANELS):
            t = pd.read_csv(OUT / f"shap_{name}.csv").head(top).iloc[::-1]
            labels = [COL_LABELS.get(f, LABELS.get(f, f)) for f in t["feature"]]
            ax.barh(labels, t["mean_abs_shap"], color="#3b6ea5", height=0.72)
            for y, (v, s) in enumerate(zip(t["mean_abs_shap"], t["share_pct"])):
                ax.text(v, y, f" {s:.1f}%", va="center", ha="left", fontsize=6, color="#333333")
            ax.set_xlim(0, t["mean_abs_shap"].max() * 1.22)
            ax.set_xlabel(xlabel, fontsize=7, labelpad=2)
            ax.tick_params(axis="y", length=0, labelsize=6.6)
            ax.tick_params(axis="x", length=2.5, labelsize=6.6)
            fig.text(0.012, ax.get_position().y1 + 0.012, title, ha="left", va="bottom",
                     fontsize=7.4, fontweight="bold")
        fig.savefig(FIG / "fig_shap_col.png", dpi=400, facecolor="white")
        fig.savefig(FIG / "fig_shap_col.pdf", facecolor="white")
        plt.close(fig)
        print("wrote", FIG / "fig_shap_col.png")


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    column_figure()


if __name__ == "__main__":
    main()
