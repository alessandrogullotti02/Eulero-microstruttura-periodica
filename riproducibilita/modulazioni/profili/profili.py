"""Profili nativi di Eulero e ricostruzione microscopica nei mezzi modulati."""
import argparse
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from matplotlib import get_data_path, pyplot as plt
from matplotlib.font_manager import FontProperties, fontManager
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.interpolate import CubicSpline

from protocol import Phase, load_config, material, name, primitives
from reconstruction import corrected


HERE = Path(__file__).resolve().parent
CFG = load_config(HERE / 'protocol.json')
VIEW = (-40, 340)
TIMES = (0, 120, 240)
WINDOWS = ((-2, 2), (143, 147), (288, 292))
STAGES = ('Prima', 'Durante', 'Dopo')
EULER = {'color': '#1B4965', 'lw': 1.6}
MODEL = {'color': '#D95F02', 'lw': 1.4, 'ls': (0, (4, 2.2))}
ZONE = {'color': '#DCE6DC', 'alpha': .35}
MEDIUM = {'color': '#5C7457', 'lw': 1.2, 'ls': '-.'}
CASES = ('AM', 'PM')
CASE_TITLES = ('Contrasto modulato (AM)', 'Periodo modulato (PM)')
DURING = 120
WAVE_LABELS = (r'Eulero (SharpClaw, $n = 200$)', 'Modello ordine 2 (ricostruzione)')
RESIDUAL_LABELS = (r'Eulero ($p-\overline{p}$)', r'Correttore ordine 2 ($\varepsilon^2 p^2$)')
LABEL_P = r'$10^3(p-1)$'
N_EULER = 200


@dataclass(frozen=True)
class Profile:
    m: np.ndarray
    p: np.ndarray
    rho: np.ndarray

    def window(self, bounds):
        left, right = np.searchsorted(self.m, bounds)
        section = slice(max(0, left-1), right+1)
        return Profile(self.m[section], self.p[section], self.rho[section])


@dataclass(frozen=True)
class Snapshot:
    overview: tuple[Profile, Profile]
    detail: tuple[Profile, Profile]
    pressure_residuals: tuple[tuple[np.ndarray, np.ndarray], ...] = ()


def read_arrays(archive, path, *keys):
    with np.load(BytesIO(archive.read(path)), allow_pickle=False) as data:
        return tuple(data[key] for key in keys)


def model_interpolant(m, pressure_excess, velocity):
    """Deriva sulla griglia spettrale e interpola periodicamente i campi."""
    n = len(m)
    k = 2*np.pi*np.fft.rfftfreq(n, d=m[1]-m[0])
    k_odd = k.copy()
    k_odd[-1] = 0
    q_hat, u_hat = np.fft.rfft([pressure_excess, velocity], axis=1)
    derivatives = np.fft.irfft([1j*k_odd*u_hat, -k*k*q_hat, -k*k*u_hat], n=n, axis=1)
    fields = np.vstack((pressure_excess, velocity, derivatives))
    return CubicSpline(np.r_[m, CFG.mass_half_length],
                       np.column_stack((fields, fields[:, 0])), axis=1, bc_type='periodic')


def model_profile(grid, interpolate, phase, case):
    q, u, u_m, p_mm, u_mm = interpolate(grid)
    p, _, b = corrected(grid, 1+q, u, u_m, p_mm, u_mm, phase, case, CFG)
    return Profile(grid, p, p**(1/CFG.gamma)/b)


def read_snapshots(archive, case):
    x_edges, m_edges = read_arrays(archive, f'{case}/initial_finest.npz', 'xedges', 'm_edges')
    dx = np.diff(x_edges)
    if not np.allclose(dx, CFG.B*CFG.delta0/N_EULER, atol=1e-10, rtol=0):
        raise ValueError(f'{case}: la griglia euleriana non corrisponde a n={N_EULER}')
    overview_m = np.linspace(*VIEW, 7601)
    phase = Phase(case, CFG)
    snapshots = []
    for time, bounds in zip(TIMES, WINDOWS):
        (state,) = read_arrays(archive, f'{case}/euler_n{N_EULER}/{name(time)}', 'q')
        rho, _, p = primitives(state, CFG.gamma)
        edges = m_edges[0] + np.r_[0., np.cumsum(rho*dx)]
        euler = Profile(.5*(edges[1:]+edges[:-1]), p, rho)
        m, q, u = read_arrays(archive, f'{case}/model2_main/{name(time)}', 'm', 'q', 'u')
        interpolate = model_interpolant(m, q, u)
        detail_m = np.linspace(*bounds, 1201)
        detail = (euler.window(bounds), model_profile(detail_m, interpolate, phase, case))
        # La stessa media spettrale ricostruita per i due insiemi di punti.
        if time == DURING:
            residuals = tuple((p.m, p.p-(1+interpolate(p.m)[0])) for p in detail)
        else:
            residuals = ()
        snapshots.append(Snapshot(
            (euler.window(VIEW), model_profile(overview_m, interpolate, phase, case)),
            detail,
            residuals,
        ))
    return snapshots


def configure_style():
    computer_modern = Path(get_data_path()) / 'fonts' / 'ttf' / 'cmr10.ttf'
    fontManager.addfont(computer_modern)
    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': [FontProperties(fname=computer_modern).get_name(), 'DejaVu Serif'],
        'font.size': 9.5,
        'mathtext.fontset': 'cm',
        'axes.titlesize': 10.5,
        'axes.labelsize': 9.5,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.unicode_minus': False,
        'axes.formatter.use_mathtext': True,
        'xtick.labelsize': 8.5,
        'ytick.labelsize': 8.5,
        'legend.fontsize': 9,
        'lines.scale_dashes': False,
        'pdf.fonttype': 42,
    })


def style_axis(ax, grid_axis):
    ax.set_axisbelow(True)
    ax.grid(axis=grid_axis, alpha=.22, lw=.6, color='#84919b')
    ax.tick_params(length=3, width=.6, pad=3, color='#454e54')
    for spine in ('bottom', 'left'):
        ax.spines[spine].set(color='#454e54', linewidth=.65)


def plot_curves(ax, curves, scale=1, simplify=False):
    for (m, values), style in zip(curves, (EULER, MODEL)):
        line, = ax.plot(m, scale*values, **style, rasterized=False)
        line.get_path().should_simplify = simplify


def add_legend(fig, labels, extra=()):
    waves = [Line2D([], [], **style, label=label)
             for style, label in zip((EULER, MODEL), labels)]
    fig.legend(handles=[*waves, *extra], loc='upper center', bbox_to_anchor=(.5, .99),
               ncol=len(waves)+len(extra), frameon=False, handlelength=3.0, columnspacing=2.2)


def save(fig, output, stem):
    for extension in ('pdf', 'png'):
        fig.savefig(output / f'{stem}.{extension}', bbox_inches='tight',
                    pad_inches=.06, dpi=200)
    plt.close(fig)


def draw_overview(cases, output):
    fig, panels = plt.subplots(2, 1, figsize=(10, 5.4), sharex=True)
    fig.subplots_adjust(left=.085, right=.916, bottom=.105, top=.849, hspace=.42)
    m = np.linspace(*VIEW, 1601)
    for row, (ax, case, title) in enumerate(zip(panels, CASES, CASE_TITLES)):
        style_axis(ax, 'y')
        ax.set(ylim=(-2, 65), yticks=(0, 10, 20, 30, 40, 50, 60), ylabel=LABEL_P)
        ax.set_title(f'({chr(97+row)}) {title}', loc='left', pad=7)
        ax.axvspan(CFG.entrance, CFG.entrance+CFG.modulation_length, **ZONE, lw=0)

        for snapshot, time, stage, (lo, hi) in zip(cases[case], TIMES, STAGES, WINDOWS):
            plot_curves(ax, ((p.m, p.p-1) for p in snapshot.overview), scale=1000, simplify=True)
            peak = 1000*(snapshot.detail[0].p.max()-1)
            x_label = .5*(lo+hi)
            y_label = peak+(7.3 if time == 0 else 5.0)
            if time == DURING:
                # The coefficient falls through the original caption in AM
                # and rises through it in PM.
                x_label = 160
                y_label = 37 if case == 'AM' else 28.5
            ax.text(x_label, y_label, rf'{stage}, $t = {time}$',
                    ha='center', va='bottom', color='#263b44', fontsize=9.5)

        right = ax.twinx()
        a, delta, _ = material(m, case, CFG)
        if case == 'AM':
            right.plot(m, a, **MEDIUM)
            right.set(ylim=(.55, .85), yticks=(.6, .7, .8), ylabel=r'$a(m)$')
        else:
            right.plot(m, delta, **MEDIUM)
            right.set(ylim=(.95, 1.30), yticks=(1, 1.1, 1.2, 1.25), ylabel=r'$\delta_m(m)$')
        for side in ('left', 'top', 'bottom'):
            right.spines[side].set_visible(False)
        right.spines['right'].set_visible(True)
        right.spines['right'].set(color=MEDIUM['color'], linewidth=.65)
        right.tick_params(axis='y', colors=MEDIUM['color'], length=3, width=.6, pad=3)
        right.yaxis.label.set_color(MEDIUM['color'])
        right.yaxis.set_label_coords(1.055, .5)
        right.grid(False)

    panels[0].tick_params(labelbottom=False)
    panels[-1].set(xlim=VIEW, xticks=np.arange(-40, 321, 40), xlabel=r'Coordinata materiale $m$')
    add_legend(fig, WAVE_LABELS, (
        Line2D([], [], **MEDIUM, label='Coefficiente locale del mezzo'),
        Patch(**ZONE, linewidth=0, label=r'Zona modulata $m\in[80,240]$'),
    ))
    save(fig, output, 'modulati_macro_pressione')


def draw_density(cases, output):
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 5.3), sharex='col', sharey=True)
    fig.subplots_adjust(left=.083, right=.986, bottom=.105, top=.845, hspace=.2, wspace=.17)

    for row, (case, panels) in enumerate(zip(CASES, axes)):
        for col, (ax, snapshot, (lo, hi)) in enumerate(zip(panels, cases[case], WINDOWS)):
            style_axis(ax, 'both')
            plot_curves(ax, ((p.m, p.rho) for p in snapshot.detail))
            ax.set(xlim=(lo, hi), xticks=np.arange(lo, hi+1), ylim=(.2, 5.6),
                   yticks=(1, 2, 3, 4, 5))
            ax.tick_params(labelleft=col == 0, labelbottom=row == 1)
            if row == 0:
                ax.set_title(rf'{STAGES[col]} ($t = {TIMES[col]}$)', pad=8)
            else:
                ax.set_xlabel(r'$m$')
        panels[0].set_ylabel(rf'{case}   $\rho$')

    add_legend(fig, WAVE_LABELS)
    save(fig, output, 'modulati_zoom_densita')


def in_view(curve, bounds):
    m, residual = curve
    lo, hi = bounds
    return residual[(lo <= m) & (m <= hi)]


def draw_pressure_residuals(cases, output):
    during = TIMES.index(DURING)
    bounds = WINDOWS[during]
    curves = [cases[case][during].pressure_residuals for case in CASES]
    largest = max(np.abs(in_view(curve, bounds)).max() for pair in curves for curve in pair)
    exponent = -int(np.floor(np.log10(largest)))
    scale = 10.**exponent
    limit = 1.1*largest*scale

    fig, panels = plt.subplots(1, 2, figsize=(10, 3.4), sharex=True, sharey=True)
    fig.subplots_adjust(left=.09, right=.983, bottom=.17, top=.776, wspace=.20)
    for index, (case, ax, title, pair) in enumerate(zip(CASES, panels, CASE_TITLES, curves)):
        style_axis(ax, 'both')
        ax.axhline(0, color='#8c9295', lw=.7, zorder=1)
        plot_curves(ax, pair, scale=scale)
        ax.set(xlim=bounds, xticks=np.arange(bounds[0], bounds[1]+1), ylim=(-limit, limit),
               xlabel=r'$m$')
        ax.set_title(rf'({chr(97+index)}) {title}, $t = {DURING}$', loc='left', pad=8)
        for label, curve in zip(('Eulero', 'Modello'), pair):
            residual = in_view(curve, bounds)
            print(f'{case} {label}: min={residual.min():.10e}, max={residual.max():.10e}, '
                  f'max|residuo|={np.abs(residual).max():.10e}')
    panels[0].set_ylabel(rf'$10^{{{exponent}}}(p-\overline{{p}})$')
    add_legend(fig, RESIDUAL_LABELS)
    save(fig, output, 'modulati_oscillazione_pressione')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--output', type=Path, default=Path('risultati'))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    configure_style()
    with ZipFile(args.archive) as source:
        cases = {case: read_snapshots(source, case) for case in CASES}
    draw_overview(cases, args.output)
    draw_density(cases, args.output)
    draw_pressure_residuals(cases, args.output)


if __name__ == '__main__':
    main()
