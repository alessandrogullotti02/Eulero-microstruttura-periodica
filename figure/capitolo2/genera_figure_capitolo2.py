import os

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp


# ==============================================================================
# CONFIGURAZIONE GRAFICA PER TESI LATEX
# ==============================================================================
plt.rcParams.update({
    "font.family": "serif",
    "mathtext.fontset": "cm",
    "axes.labelsize": 11,
    "axes.titlesize": 10.5,
    "font.size": 10,
    "legend.fontsize": 9,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "axes.grid": True,
    "grid.alpha": 0.28,
    "grid.linestyle": "--",
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight"
})

OUT_DIR = "risultati/capitolo2"
os.makedirs(OUT_DIR, exist_ok=True)

def save_fig(fig, name):
    pdf_path = os.path.join(OUT_DIR, f"{name}.pdf")
    png_path = os.path.join(OUT_DIR, f"{name}.png")
    fig.savefig(pdf_path)
    fig.savefig(png_path)
    print(f"[OK] Salvata: {pdf_path} e {png_path}")


# ==============================================================================
# 1. SEZIONE 2.1: VELOCITÀ DI FASE vs VELOCITÀ DI GRUPPO
# ==============================================================================
def esperimento_1_fase_gruppo():
    L = 80.0
    N = 4096
    x = np.linspace(-L/2, L/2, N, endpoint=False)
    k = 2 * np.pi * np.fft.fftfreq(N, d=L/N)

    c0 = 1.5
    beta = 0.06
    k0 = 2.5
    sigma = 3.2
    x0 = -12.0

    c_ph = c0 - beta * k0**2
    c_g = c0 - 3.0 * beta * k0**2

    env0 = np.exp(-((x - x0) / sigma)**2)
    q0 = env0 * np.cos(k0 * (x - x0))
    q0_hat = np.fft.fft(q0)

    omega = c0 * k - beta * k**3
    t2 = 16.0
    q_t2 = np.real(np.fft.ifft(q0_hat * np.exp(-1j * omega * t2)))

    # Inviluppo tramite trasformata di Hilbert spettrale
    h_filter = np.zeros(N)
    h_filter[0] = 1.0
    h_filter[1:N//2] = 2.0
    env_t2 = np.abs(np.fft.ifft(np.fft.fft(q_t2) * h_filter))

    x_env_t2 = x0 + c_g * t2
    x_crest_t2 = x0 + c_ph * t2
    env_at_crest = np.interp(x_crest_t2, x, env_t2)

    fig, ax = plt.subplots(figsize=(9.2, 3.6))

    ax.plot(x, q0, color="#1f4e78", lw=1.3, label=r"$q(x, t_1)$")
    ax.plot(x, env0, color="#1f4e78", ls="--", lw=1.0, alpha=0.7)
    ax.plot(x, -env0, color="#1f4e78", ls="--", lw=1.0, alpha=0.7)
    ax.plot(x0, 1.0, "o", color="#1f4e78", ms=5)

    ax.plot(x, q_t2, color="#b22222", lw=1.35, label=r"$q(x, t_2)$")
    ax.plot(x, env_t2, color="#b22222", ls="--", lw=1.1, alpha=0.75, label=r"$\pm|A(x,t)|$")
    ax.plot(x, -env_t2, color="#b22222", ls="--", lw=1.1, alpha=0.75)
    ax.plot(x_crest_t2, env_at_crest, "o", color="#800080", ms=5.5, label=r"Cresta ($c_{\mathrm{f}}$)")
    ax.axvline(x_env_t2, color="#006666", ls=":", lw=1.2, label=r"Centro inviluppo ($c_{\mathrm{g}}$)")

    ax.annotate("", xy=(x_env_t2, -1.18), xytext=(x0, -1.18),
                arrowprops=dict(arrowstyle="->", color="#006666", lw=1.5))
    ax.text(0.5*(x0 + x_env_t2), -1.36, r"$\Delta x_{\mathrm{env}} = c_{\mathrm{g}}\Delta t$",
            color="#006666", ha="center", fontsize=9.5)

    ax.annotate("", xy=(x_crest_t2, 1.18), xytext=(x0, 1.18),
                arrowprops=dict(arrowstyle="->", color="#800080", lw=1.5))
    ax.text(0.5*(x0 + x_crest_t2), 1.25, r"$\Delta x_{\mathrm{cresta}} = c_{\mathrm{f}}\Delta t$",
            color="#800080", ha="center", fontsize=9.5)

    ax.set_xlim(-22, 24)
    ax.set_ylim(-1.55, 1.55)
    ax.set_xlabel(r"$x$")
    ax.set_ylabel(r"$q(x,t)$")
    ax.legend(loc="upper right", ncol=2, framealpha=0.92)

    save_fig(fig, "fig_2_1_fase_gruppo")
    plt.close(fig)


# ==============================================================================
# 2. SEZIONE 2.2: EQUAZIONE DI BOUSSINESQ REGOLARIZZATA
# ==============================================================================
def esperimento_2_boussinesq():
    L = 120.0
    N = 2048
    x = np.linspace(-L/2, L/2, N, endpoint=False)
    k = 2 * np.pi * np.fft.fftfreq(N, d=L/N)

    c0 = 1.0
    a_B = 2.0
    ell = 1.0

    dealias = np.abs(k) < (2.0 / 3.0) * np.max(np.abs(k))
    inv_op = - (k**2) / (1.0 + (ell * k)**2)

    def rhs_boussinesq(t, y):
        q_hat = y[:N]
        v_hat = y[N:]
        q = np.real(np.fft.ifft(q_hat))
        q2_hat = np.fft.fft(q**2) * dealias
        dv_hat = inv_op * (c0**2 * q_hat + 0.5 * a_B * q2_hat)
        return np.concatenate([v_hat, dv_hat])

    q0 = 1.6 * (1.0 / np.cosh(x / 3.0))**2
    y0 = np.concatenate([np.fft.fft(q0), np.zeros(N, dtype=complex)])

    t_eval = [0.0, 12.0, 26.0]
    sol = solve_ivp(rhs_boussinesq, [0.0, t_eval[-1]], y0, t_eval=t_eval,
                    method="RK45", rtol=1e-7, atol=1e-9)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 3.8))

    colors = ["#1f4e78", "#d95f02", "#b22222"]
    styles = ["--", "-.", "-"]
    for i, t_val in enumerate(t_eval):
        q_num = np.real(np.fft.ifft(sol.y[:N, i]))
        ax1.plot(x, q_num, color=colors[i], ls=styles[i], lw=1.5, label=f"$t = {t_val:.0f}$")

    ax1.annotate("", xy=(31, 0.88), xytext=(18, 0.88),
                 arrowprops=dict(arrowstyle="->", color="#b22222", lw=1.4))
    ax1.text(24.5, 0.96, r"$+V$", color="#b22222", ha="center", fontsize=9.5)
    ax1.annotate("", xy=(-31, 0.88), xytext=(-18, 0.88),
                 arrowprops=dict(arrowstyle="->", color="#b22222", lw=1.4))
    ax1.text(-24.5, 0.96, r"$-V$", color="#b22222", ha="center", fontsize=9.5)

    ax1.set_xlim(-48, 48)
    ax1.set_ylim(-0.25, 1.75)
    ax1.set_xlabel(r"$x$")
    ax1.set_ylabel(r"$q(x,t)$")
    ax1.set_title("(a) Propagazione bidirezionale")
    ax1.legend(loc="upper right")

    xi = np.linspace(-18, 18, 600)
    velocities = [1.15, 1.35, 1.55]
    cols_v = ["#2b83ba", "#fdae61", "#d7191c"]
    for V, col in zip(velocities, cols_v):
        A = 3.0 * (V**2 - c0**2) / a_B
        W = 2.0 * ell * abs(V) / np.sqrt(V**2 - c0**2)
        Q_xi = A * (1.0 / np.cosh(xi / W))**2
        ax2.plot(xi, Q_xi, color=col, lw=1.7, label=f"$|V|/c_0 = {V:.2f}$")

    ax2.set_xlim(-16, 16)
    ax2.set_ylim(-0.05, 2.3)
    ax2.set_xlabel(r"$\xi = x - Vt$")
    ax2.set_ylabel(r"$Q(\xi)$")
    ax2.set_title("(b) Profili solitari")
    ax2.legend(loc="upper right")

    fig.tight_layout()
    save_fig(fig, "fig_2_2_boussinesq")
    plt.close(fig)


# ==============================================================================
def solve_kdv_pseudospectral(x, q0, t_max, dt, t_saves):
    N = len(x)
    L = x[-1] - x[0] + (x[1] - x[0])
    k = 2 * np.pi * np.fft.fftfreq(N, d=L/N)
    ik3 = 1j * k**3
    dealias = np.abs(k) < (2.0 / 3.0) * np.max(np.abs(k))

    E_half = np.exp(ik3 * (dt / 2.0))
    E_full = np.exp(ik3 * dt)

    def nonlin(q_hat):
        q = np.real(np.fft.ifft(q_hat))
        return -3.0j * k * (np.fft.fft(q**2) * dealias)

    q_hat = np.fft.fft(q0)
    results = {0.0: q0.copy()}
    n_steps = int(np.round(t_max / dt))

    for step in range(1, n_steps + 1):
        a = dt * nonlin(q_hat)
        b = dt * nonlin(E_half * (q_hat + 0.5 * a))
        c = dt * nonlin(E_half * q_hat + 0.5 * b)
        d = dt * nonlin(E_full * q_hat + E_half * c)
        q_hat = E_full * q_hat + (E_full * a + 2.0 * E_half * (b + c) + d) / 6.0
        t = step * dt

        for ts in t_saves:
            if abs(t - ts) < 0.5 * dt and ts not in results:
                results[ts] = np.real(np.fft.ifft(q_hat))
    return results

def esperimento_4_kdv_solitoni():
    L = 60.0
    N = 1024
    x = np.linspace(-L/2, L/2, N, endpoint=False)

    k1, x1_0 = 1.05, -12.0
    k2, x2_0 = 0.65, -3.5
    q0 = (2.0 * k1**2 / np.cosh(k1 * (x - x1_0))**2 +
          2.0 * k2**2 / np.cosh(k2 * (x - x2_0))**2)

    t_saves = [0.0, 3.1, 6.5]
    res = solve_kdv_pseudospectral(x, q0, t_max=6.5, dt=1e-3, t_saves=t_saves)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 3.8))

    kappas = [0.60, 0.85, 1.10]
    cols_k = ["#2b83ba", "#fdae61", "#d7191c"]
    t_shift = 2.0
    for kap, col in zip(kappas, cols_k):
        q_init = 2.0 * kap**2 / np.cosh(kap * (x + 8.0))**2
        q_later = 2.0 * kap**2 / np.cosh(kap * (x + 8.0 - 4.0 * kap**2 * t_shift))**2
        ax1.plot(x, q_init, color=col, ls="--", lw=1.2, alpha=0.7)
        ax1.plot(x, q_later, color=col, ls="-", lw=1.7, label=f"$\\kappa = {kap:.2f}$")

    ax1.set_xlim(-14, 10)
    ax1.set_ylim(-0.1, 2.75)
    ax1.set_xlabel(r"$x$")
    ax1.set_ylabel(r"$q(x,t)$")
    ax1.set_title("(a) Famiglia di solitoni di KdV")
    ax1.legend(loc="upper right")

    ax2.plot(x, res[0.0], color="#1f4e78", ls="--", lw=1.3, label=r"$t = 0.0$")
    ax2.plot(x, res[3.1], color="#d95f02", ls="-.", lw=1.5, label=r"$t = 3.1$")
    ax2.plot(x, res[6.5], color="#b22222", ls="-", lw=1.8, label=r"$t = 6.5$")

    q1_free = 2.0 * k1**2 / np.cosh(k1 * (x - (x1_0 + 4.0 * k1**2 * 6.5)))**2
    ax2.plot(x, q1_free, color="black", ls=":", lw=1.2, label=r"Moto isolato ($t=6.5$)")

    ax2.set_xlim(-18, 24)
    ax2.set_ylim(-0.1, 2.55)
    ax2.set_xlabel(r"$x$")
    ax2.set_ylabel(r"$q(x,t)$")
    ax2.set_title("(b) Interazione tra due solitoni")
    ax2.legend(loc="upper left")

    fig.tight_layout()
    save_fig(fig, "fig_2_4_kdv_solitoni")
    plt.close(fig)


# ==============================================================================
# 5. SEZIONE 2.4: CONFRONTO BBM E KURAMOTO-SIVASHINSKY
# ==============================================================================
def collisione_bbm():
    fig, ax1 = plt.subplots(figsize=(6, 4))
    L_bbm = 140.0
    N_bbm = 2048
    x_b = np.linspace(-L_bbm/2, L_bbm/2, N_bbm, endpoint=False)
    k_b = 2 * np.pi * np.fft.fftfreq(N_bbm, d=L_bbm/N_bbm)
    dealias_b = np.abs(k_b) < (2.0 / 3.0) * np.max(np.abs(k_b))

    c0, alpha, mu = 1.0, 6.0, 1.0
    mult_bbm = -1j * k_b / (1.0 + mu * k_b**2)

    def rhs_bbm(t, q_hat):
        q = np.real(np.fft.ifft(q_hat))
        q2_hat = np.fft.fft(q**2) * dealias_b
        return mult_bbm * (c0 * q_hat + 0.5 * alpha * q2_hat)

    A1, x1 = 1.8, -28.0
    V1 = c0 + alpha * A1 / 3.0
    W1 = np.sqrt(12.0 * mu * V1 / (alpha * A1))

    A2, x2 = 0.6, -10.0
    V2 = c0 + alpha * A2 / 3.0
    W2 = np.sqrt(12.0 * mu * V2 / (alpha * A2))

    q0_bbm = A1 / np.cosh((x_b - x1) / W1)**2 + A2 / np.cosh((x_b - x2) / W2)**2
    sol_bbm = solve_ivp(rhs_bbm, [0.0, 16.0], np.fft.fft(q0_bbm),
                        t_eval=[0.0, 16.0], method="RK45", rtol=1e-8, atol=1e-10)

    q_end_bbm = np.real(np.fft.ifft(sol_bbm.y[:, -1]))
    ax1.plot(x_b, q0_bbm, color="#1f4e78", ls="--", lw=1.2, label=r"$t = 0$")
    ax1.plot(x_b, q_end_bbm, color="#b22222", lw=1.6, label=r"$t = 16$")

    axins = ax1.inset_axes([0.08, 0.48, 0.44, 0.40])
    axins.plot(x_b, q_end_bbm, color="#b22222", lw=1.15)
    axins.set_xlim(-22, 2)
    axins.set_ylim(-0.022, 0.022)
    axins.set_title("Coda dispersiva", fontsize=8)
    axins.tick_params(labelsize=7)

    ax1.set_xlim(-40, 55)
    ax1.set_ylim(-0.1, 2.05)
    ax1.set_xlabel(r"$x$")
    ax1.set_ylabel(r"$q(x,t)$")
    ax1.legend(loc="upper right")

    save_fig(fig, "bbm_collisione")
    plt.close(fig)

if __name__ == "__main__":
    esperimento_1_fase_gruppo()
    esperimento_2_boussinesq()
    esperimento_4_kdv_solitoni()
    collisione_bbm()
