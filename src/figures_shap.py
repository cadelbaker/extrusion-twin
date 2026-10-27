"""Paper figures for the surrogate SHAP results (reads outputs/shap_*.csv; no refitting)."""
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

PANELS = [
    ("median_minus_setpoint", "fig_shap_median",
     "Surrogate of the median forecast minus setpoint (R$^2$ = 0.95)",
     "Mean |SHAP| (µm)"),
    ("log_width95", "fig_shap_width",
     "Surrogate of the log 95% interval width (R$^2$ = 0.76, exploratory)",
     "Mean |SHAP| (log units)"),
]


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    for name, stem, title, xlabel in PANELS:
        t = pd.read_csv(OUT / f"shap_{name}.csv").head(10).iloc[::-1]
        labels = [LABELS.get(f, f) for f in t["feature"]]
        fig, ax = plt.subplots(figsize=(7.0, 3.0))
        ax.barh(labels, t["mean_abs_shap"], color="#3b6ea5")
        ax.set_title(title, fontsize=8.5)
        ax.set_xlabel(xlabel)
        fig.tight_layout()
        fig.savefig(FIG / f"{stem}.png", dpi=300)
        fig.savefig(FIG / f"{stem}.pdf")
        plt.close(fig)
        print("wrote", FIG / f"{stem}.png")


if __name__ == "__main__":
    main()