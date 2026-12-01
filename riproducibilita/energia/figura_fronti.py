"""Ricostruisce lo spostamento in eccesso rispetto alla velocità acustica."""
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parent
cmax = json.loads((root / "protocollo.json").read_text())["cmax"]
fig, panels = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
for ax, case, t0 in zip(panels, ("gradino", "gaussiana"), (10, 30)):
    for n, style in ((200, "--"), (400, "-")):
        data = pd.read_csv(root / f"{case}_n{n}_fronti.csv")
        t = data.t.to_numpy()
        mask = (t >= t0-1e-8) & (t <= t0+50+1e-8)
        for power, color in zip((10, 8, 6, 4), ("C0", "C1", "C2", "C3")):
            x = data[f"x_zeta_{10.**(-power):.0e}"].to_numpy()
            excess = x[mask] - np.interp(t0, t, x) - cmax * (t[mask] - t0)
            ax.plot(t[mask], excess, style, color=color,
                    label=rf"$\zeta=10^{{-{power}}}$" if n == 400 else None)
    ax.axhline(0, color="grey", lw=.65)
    ax.set(title=case.capitalize(), xlabel=r"$t$")
    ax.grid(alpha=.2)
panels[0].set_ylabel(r"$x_\zeta(t)-x_\zeta(t_0)-c_{\max,\mathrm{E}}(t-t_0)$")
panels[0].legend(fontsize=8)
fig.suptitle("Fronte energetico • n = 200 tratteggiato, n = 400 continuo", fontsize=11)
out = Path("risultati")
out.mkdir(exist_ok=True)
fig.savefig(out / "fronti_energetici.pdf")
