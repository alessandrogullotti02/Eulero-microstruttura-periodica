# Onde solitarie nelle equazioni di Eulero con microstruttura periodica

Figure e dati numerici degli esperimenti dei Capitoli 2 e 5. Il Capitolo 2 illustra la dispersione, i modelli KdV e BBM e il ramo acustico di Bloch. Il Capitolo 5 confronta il ripidimento di impulsi e gradini, la propagazione dei fronti e le previsioni del modello dispersivo nei mezzi modulati.

## Dati e figure

| Cartella | Contenuto |
| --- | --- |
| `figure_tesi/` | I 19 PDF richiamati nella tesi |
| `figure/tikz/`, `figure/capitolo2/` | Sorgente dei 12 schemi e grafici dei modelli dispersivi |
| `figure/capitolo5/`, `figure/fronti_e_solitari/` | Serie di raffinamento, segnali alle sonde e stati delle onde solitarie |
| `dati/` | Mappe iniziali e stati di Eulero e del modello di ordine 2 nei mezzi AM e PM |
| `riproducibilita/` | Calcolo di Bloch, registri delle creste, diagnostiche di dominio e gradiente, fronti energetici e modulazioni |

## Esperimenti

| Esperimento | Parametri e risultato | Dati o calcolo | Figure |
| --- | --- | --- | --- |
| Dispersione e onde solitarie | Velocità di fase e di gruppo, dispersione di Boussinesq, orbite e collisioni KdV, collisione BBM a t = 16 | `figure/capitolo2/` | Fase e gruppo, Boussinesq, piano delle fasi, solitoni KdV, BBM |
| Onde di Bloch | Contrasto 0.65, 25 modi di Fourier e 161 numeri d’onda tra 0 e π | `riproducibilita/bloch/bloch.py` | Automodo e ramo acustico |
| Impulsi gaussiani | w = 4, L = 512, T = 80. Per A = 0.15 il massimo del gradiente cresce con la risoluzione e raggiunge 2.53 a n = 1600 | `figure/capitolo5/dati_figure/01_ampiezze.csv`, `riproducibilita/diagnostica/` | Raffinamento, coda spettrale e confronto su L = 1280 |
| Propagazione lunga | A = 0.10, w = 10, L = 1600. A T = 600 il precursore concentra la crescita della curvatura | `figure/capitolo5/dati_figure/03_tempo_lungo.npz` | Sonde isofase e precursore |
| Strutture frontali | Gradino con p_L = 1.20 a t = 25 e gaussiana con A = 0.15, w = 4 a t = 60. Il picco intermedio cade rispettivamente a x ≈ 32.16 e 78.01. Il confronto spettrale della tesi usa 250 ≤ k ≤ 500 | `04_marcatori_pL120.csv` in `figure/capitolo5/dati_figure/`, `riproducibilita/creste/registri/` | Marcatori e strutture frontali |
| Fronte energetico | SharpClaw, n = 200 e 400. Su finestre di 50 unità di tempo le velocità medie delle quattro soglie sono inferiori a 1.24384 | `riproducibilita/energia/*fronti.csv`, `velocita_medie.csv` nella stessa cartella | Spostamento del fronte energetico |
| Contrasto e periodo modulati | SharpClaw, n = 200, t = 0, 120 e 240. A T = 240 gli errori relativi di pressione del modello di ordine 2 sono 0.000160% (AM) e 0.000185% (PM) | `dati/stati_AM_PM.zip`, `riproducibilita/modulazioni/profili/summary_final.csv` | Sovrapressione, densità e oscillazioni di pressione |
| Onde solitarie e compensazione | A = 0.0005, 0.001 e 0.002 sul mezzo periodico. Nel mezzo compensato lo scarto di pressione dal controllo è 0.00022% a n = 200 e T = 240 | `figure/fronti_e_solitari/stati_onde_solitarie.zip`, `riproducibilita/modulazioni/compensation.csv` | Famiglia di onde solitarie e compensazione |

## Rigenerazione su CPU

Dalla radice del repository, con Python 3.12. I grafici sono scritti in `risultati/`. Per la coda spettrale a n = 1600 e per i profili gaussiani su L = 1280 sono disponibili i PDF finali. Le serie spettrali e i profili spaziali completi necessari a ridisegnarli sono assenti dai dati depositati.

```bash
python -m pip install -r requirements-figure.txt
export MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1
python figure/capitolo2/genera_figure_capitolo2.py
python figure/capitolo2/ritratto_kdv.py
python riproducibilita/bloch/bloch.py
python figure/capitolo5/crea_figure.py
python figure/fronti_e_solitari/figure_fronti_solitari.py
python riproducibilita/energia/figura_fronti.py
python riproducibilita/modulazioni/profili/profili.py dati/stati_AM_PM.zip --output risultati
python riproducibilita/modulazioni/figura_compensazione.py
```

Per gli schemi, con pdfLaTeX, TikZ e il supporto per l’italiano.

```bash
mkdir -p risultati
pdflatex -halt-on-error -output-directory=risultati figure/tikz/schemi.tex
```
