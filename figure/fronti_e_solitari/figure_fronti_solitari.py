import io
import json
from pathlib import Path
from zipfile import ZipFile

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from scipy.interpolate import CubicSpline

BLU = '#24476b'
VERDE = '#087d74'
ARANCIO = '#b04b24'
VIOLA = '#745397'
GRIGIO = '#5b6773'
GRIGLIA = '#dbe3eb'
TRATTEGGIO = (0, (5, 3))
TRATTO_PUNTO = (0, (5, 2, 1.35, 2))

plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.labelsize': 10,
    'axes.titlesize': 10, 'axes.spines.top': False, 'axes.spines.right': False,
    'axes.edgecolor': '#9da9b5', 'axes.linewidth': 0.7,
    'axes.labelcolor': '#233044', 'text.color': '#233044',
    'xtick.color': '#233044', 'ytick.color': '#233044',
    'xtick.labelsize': 9, 'ytick.labelsize': 9,
    'legend.frameon': False, 'legend.fontsize': 9,
    'pdf.fonttype': 42, 'savefig.facecolor': 'white',
})


def indice_tempo(tempi, t):
    corrispondenze = np.flatnonzero(np.isclose(tempi, t, atol=1e-8, rtol=0))
    if corrispondenze.size != 1:
        raise ValueError(f'Atteso un solo fotogramma a t={t:g}, trovati {corrispondenze.size}.')
    return int(corrispondenze[0])


def griglia(ax):
    ax.grid(axis='y', color=GRIGLIA, linewidth=.65)
    ax.set_axisbelow(True)


def pannello(ax, lettera, titolo):
    ax.set_title(f'({lettera})  {titolo}', loc='left', fontweight='medium', pad=9)


ROOT = Path(__file__).resolve().parent

def leggi_npz_piccolo(archivio, nome):
    with np.load(io.BytesIO(archivio.read(nome))) as dati:
        return dict(dati)

def leggi_json(archivio, nome):
    return json.loads(archivio.read(nome))

def massimo_vicino(x, y, approssimazione, raggio=.03):
    picchi = find_peaks(y)[0]
    candidati = picchi[np.abs(x[picchi] - approssimazione) < raggio]
    if not candidati.size:
        raise ValueError(f'Nessun massimo locale vicino a x={approssimazione:g}')
    j = candidati[np.argmax(y[candidati])]
    a, b, c = y[j-1:j+2]
    return x[j] + (x[j+1] - x[j]) * (a-c) / (2*(a-2*b+c))


def istantanea(caso, dominio, tempo):
    registri = ROOT.parents[1] / "riproducibilita" / "creste" / "registri"
    n = 400
    with np.load(registri / caso / f"n{n}" / "profili_selezionati.npz") as dati:
        indice = indice_tempo(dati["frames"][:, 0], tempo)
        centro = dati["frames"][indice, 1]
        campi = []
        for fattore, campo in ((1, "pressure"), (2, "C_2")):
            limiti = dati[f"limits_{fattore}"]
            primo, numero = limiti[indice]
            inizio = limiti[:indice, 1].sum()
            x = -dominio / 2 + (primo + np.arange(numero)) / (n * fattore)
            campi.extend((x, dati[campo][inizio:inizio + numero]))
    return centro, *campi


def figura_fronte(gradino, output):

    if gradino:
        caso, dominio, tempo, lim = 'gradino_pL120', 1280, 25, (29.85, 33.78)
        approssimazioni = (32.157, 32.923)
        sottotitolo = r'Gradino, $p_L=1.20$ e $t=25$'
    else:
        caso, dominio, tempo, lim = 'gaussiana_A015', 512, 60, (75.3, 80.75)
        approssimazioni = (78.005, 78.917, 80.210)
        sottotitolo = r'Impulso gaussiano, $A=0.15$, $w=4$ e $t=60$'
    centro, x, p, xd, compressione = istantanea(caso, dominio, tempo)
    sovrapressione = 1e3 * (p - 1)
    posizioni = [centro] + [massimo_vicino(xd, compressione, a) for a in approssimazioni]
    nomi = [r'Fronte smussato $X_f$', 'Picco intermedio', 'Ramo anteriore', 'Ulteriore increspatura']
    colori = [BLU, ARANCIO, VERDE, VIOLA]
    simboli = ['o', 's', '^', 'D']

    fig, (a, b) = plt.subplots(2, 1, figsize=(8.8, 4.4), sharex=True,
                               gridspec_kw={'height_ratios': [1, 1.18]})
    fig.subplots_adjust(hspace=.13, top=.89, bottom=.20)
    fig.suptitle(sottotitolo, y=.99, fontsize=11)
    for ax, gr, valori in ((a, x, sovrapressione), (b, xd, compressione)):
        mostra = (gr >= lim[0] - .01) & (gr <= lim[1] + .01)
        ax.plot(gr[mostra], valori[mostra], color='#283544', lw=1.30)
        griglia(ax)
        for pos, colore, simbolo in zip(posizioni, colori, simboli):
            ax.axvline(pos, lw=.8, color=colore, alpha=.40, zorder=1)
            ax.plot(pos, np.interp(pos, gr, valori), marker=simbolo, color=colore,
                    ms=5.0, mec='white', mew=.55, zorder=4)
    a.set(ylabel=r'$10^3(p-1)$', ylim=(-4, 104))
    a.set_yticks([0, 25, 50, 75, 100])
    b.set_yscale('symlog', linthresh=1e-2)
    b.set(xlim=lim, ylim=(-.84, 1.36), ylabel=r'$-p_x$', xlabel=r'Posizione $x$')
    b.yaxis.set_major_locator(FixedLocator([-.1, -.01, 0, .01, .1, 1]))
    b.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
    b.xaxis.set_major_locator(MaxNLocator(11, steps=[1, 2, 2.5, 5, 10]))
    b.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
    legenda = [Line2D([], [], marker=s, ls='none', color=c, label=n, ms=5.4)
               for s, c, n in zip(simboli, colori, nomi[:len(posizioni)])]
    fig.legend(handles=legenda, loc='lower center', bbox_to_anchor=(.5, .015),
               ncol=len(legenda), columnspacing=1.35)
    nome = 'Strutture_frontali_gradino' if gradino else 'Strutture_frontali_gaussiana'
    fig.savefig(output / f'{nome}.pdf', bbox_inches='tight')
    plt.close(fig)


def nome_stato(t):
    return f'state_t{t:010.4f}.npz'


def pressione(q, gamma):
    rho, mom, energia = q
    return (gamma-1) * (energia - .5 * mom * (mom/rho))


def eulero_in_finestra(archivio, caso, t, gamma, m_sinistra, dx, m):
    dati = leggi_npz_piccolo(archivio, f'{caso}/euler_n200/{nome_stato(t)}')
    indice_tempo(np.atleast_1d(dati['t']), t)
    q = dati['q']
    bordi = m_sinistra + np.r_[0., np.cumsum(q[0]*dx)]
    centri = .5 * (bordi[:-1]+bordi[1:])
    if m[0] < centri[0] or m[-1] > centri[-1]:
        raise ValueError(f'La finestra materiale esce dai dati per {caso}, t={t:g}.')
    return np.interp(m, centri, pressione(q, gamma)) - 1


def profili_solitaria(archivio, caso, xi, sigma, passo, gamma, tempi_eulero):
    solitaria = leggi_json(archivio, f'{caso}/solitary.json')
    ini = leggi_npz_piccolo(archivio, f'{caso}/initial_finest.npz')
    m_sinistra = float(ini['m_edges'][0])
    dx = np.diff(ini['xedges'])
    V2, Vkdv = solitaria['speed_effective'], solitaria['speed_kdv']
    eulero = {}
    for t in tempi_eulero:
        p = eulero_in_finestra(archivio, caso, t, gamma, m_sinistra, dx, xi+V2*t)
        eulero[t] = gaussian_filter1d(p, sigma/passo, truncate=6.)
    kdv = leggi_npz_piccolo(archivio, f'{caso}/kdv_time/{nome_stato(240)}')
    indice_tempo(np.atleast_1d(kdv['t']), 240)
    q_kdv = CubicSpline(kdv['m'], kdv['q'], extrapolate=False)(xi+Vkdv*240)
    if not np.isfinite(q_kdv).all():
        raise ValueError(f'La finestra materiale esce dai dati KdV per {caso}.')
    return eulero, gaussian_filter1d(q_kdv, sigma/passo, truncate=6.)


def figura_solitarie(fonte, output):
    passo, sigma = .025, .5
    # Il margine oltre la finestra mostrata è più ampio del supporto del filtro.
    xi = passo*np.arange(-1200, 1201)
    ampiezze = (.0005, .001, .002)
    tin = (0, 120, 240)
    with ZipFile(fonte) as archivio:
        gamma = leggi_json(archivio, 'protocol.json')['gamma']
        profili = [profili_solitaria(archivio, f'A{A:g}', xi, sigma, passo, gamma,
                                    tin if A == ampiezze[-1] else (240,)) for A in ampiezze]

    fig, ((a, b), (c, d)) = plt.subplots(2, 2, figsize=(8.8, 5.2), sharex='col',
                                        layout='constrained',
                                        gridspec_kw={'height_ratios': [1.35, 1], 'wspace': .10})
    colori = (BLU, VERDE, ARANCIO)
    for A, (eulero, kdv), colore in zip(ampiezze, profili, colori):
        a.plot(xi, 1e3*eulero[240], color=colore, lw=1.9)
        a.plot(xi, 1e3*kdv, color=colore, lw=1.05, ls=TRATTEGGIO)
        c.plot(xi, 1e6*(eulero[240]-kdv), color=colore, lw=1.25, label=rf'$A={A:g}$')
    eulero = profili[-1][0]
    for t, colore, stile in zip(tin, colori, ('-', TRATTEGGIO, TRATTO_PUNTO)):
        b.plot(xi, 1e3*eulero[t], color=colore, ls=stile, lw=1.40, label=rf'$t={t}$')
    for t, colore, stile in zip(tin[1:], colori[1:], (TRATTEGGIO, TRATTO_PUNTO)):
        d.plot(xi, 1e6*(eulero[t]-eulero[0]), color=colore, ls=stile, lw=1.4)

    pannello(a, 'a', r'Eulero e KdV a $T=240$')
    pannello(b, 'b', r'Eulero, $A=0.002$')
    leg_stili = [Line2D([], [], color=GRIGIO, lw=1.5, label='Eulero'),
                 Line2D([], [], color=GRIGIO, lw=1.25, ls=TRATTEGGIO, label='KdV')]
    a.legend(handles=leg_stili, loc='upper right', fontsize=8.5)
    b.legend(loc='upper right', fontsize=8.5)
    c.legend(loc='upper center', ncol=3, fontsize=8.4, columnspacing=.75, handlelength=1.5)
    for ax in (a, b):
        ax.set_ylim(-.045, 2.16)
        ax.set_ylabel(r'$10^3(p_\sigma-1)$')
    for ax in (c, d):
        ax.axhline(0, color=GRIGIO, lw=.6, alpha=.65)
        ax.set_xlabel(r'Coordinata mobile $\xi$')
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.margins(y=.18)
    c.set(xlim=(-25, 25), ylabel=r'$10^6(p_\sigma^{\rm E}-p_\sigma^{\rm KdV})$')
    d.set(xlim=(-16, 16), ylabel=r'$10^6[p_\sigma^{\rm E}(t)-p_\sigma^{\rm E}(0)]$')
    for ax in (a, b, c, d):
        griglia(ax)
    fig.savefig(output / '02_famiglia_onde_solitarie_KdV.pdf', bbox_inches='tight')
    plt.close(fig)

if __name__ == '__main__':
    output = Path('risultati')
    output.mkdir(exist_ok=True)
    figura_fronte(True, output)
    figura_fronte(False, output)
    figura_solitarie(ROOT / 'stati_onde_solitarie.zip', output)
