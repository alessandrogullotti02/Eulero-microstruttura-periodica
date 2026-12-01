"""Rigenera i due pannelli di compensazione dai registri della campagna."""
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from profili.protocol import load_config, material

root = Path(__file__).resolve().parent
cfg = load_config(root / "profili/protocol.json")
m = np.linspace(cfg.entrance, cfg.entrance + cfg.modulation_length, 801)
a, period, _ = material(m, "CC", cfg)
contrast_ratio = a / cfg.contrast
period_ratio = period / cfg.delta0
data = pd.read_csv(root / "compensation.csv")

fig, (medium, error) = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained")
medium.plot(m, contrast_ratio, label=r"Contrasto $a/a_0$")
medium.plot(m, period_ratio, label=r"Periodo $\delta_m/\delta_{0,m}$")
medium.plot(m, contrast_ratio * period_ratio, "--", label="Prodotto")
medium.set(title="(a)", xlabel=r"Coordinata materiale $m$", ylabel="Valore normalizzato")
for case, n in [("AC", 200), ("PC", 200), ("CC", 200), ("CC", 100)]:
    sample = data[(data.case == case) & (data.solver == f"euler_n{n}") & (data.t >= 60)].sort_values("t")
    error.semilogy(sample.t, 100 * sample.pressure_difference_relative_L2,
                   label=f"{case}, n = {n}")
error.set(title="(b)", xlabel=r"Tempo $t$", ylabel=r"Scarto $\eta_p^C$ [%]")
for ax in (medium, error):
    ax.grid(alpha=0.2)
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)
out = Path("risultati")
out.mkdir(exist_ok=True)
fig.savefig(out / "03_compensazione.pdf")
