# Traccia A45: Identificazione di proteine atipiche (Dataset UCI Ecoli)

Analisi della relazione tra atipicità di sequenza (misurata come distanza dal centroide della classe reale) ed errori di classificazione nella localizzazione subcellulare delle proteine di *Escherichia coli*.

## Partecipanti

| Nome e Cognome | Matricola |
| --- | --- |
| Nicolò Amato | NF22500271 |
| Flavio de Simone | NF22500274 |
| Simone Fausto | NF22500299 |
| Niccolò Tancredi | NF22500261 |

## Obiettivo e sintesi dei risultati

Il progetto risponde alla domanda della traccia A45: *le proteine lontane dal centro della propria classe sono più difficili da classificare?*

Per evitare contaminazioni tra training e validazione, la procedura usa una cross-validation stratificata a 5 fold sull'intero dataset (`N = 336`, `random_state = 42`), affiancata da una verifica su 20 ripetizioni (100 fold totali). In ogni fold, standardizzazione, centroidi di classe e classificatore sono stimati solo sul training. Le etichette di validazione entrano solo dopo la predizione per calcolare la distanza dal centroide della classe vera e verificare l'esito.

* **Modello primario:** regressione logistica multinomiale con regolarizzazione L2 (`solver = lbfgs`, `max_iter = 1000`, `class_weight = None`, regolarizzazione unitaria), addestrata su tutte le 8 classi (`N = 336`) e valutata nella curva principale sulle 6 classi con almeno 5 esempi (`N = 332`).
* **Confronto geometrico e controlli:** classificatore *Nearest Centroid* euclideo (sia su fit a 8 classi sia sul fit pulito alle sole 6 classi valutabili, per isolare gli 11 falsi positivi verso `imS`), controllo con `class_weight = "balanced"`, varianti sulle sole 5 feature continue, senza `chg` e senza `omL`.
* **Risultati principali (6 classi valutabili, N = 332):**
  * Prestazioni out-of-fold della regressione logistica: Accuratezza **88.25%**, Balanced Accuracy **85.85%**, Macro-F1 **0.854** (39 errori).
  * Il tasso di errore cresce dal **6.0%** nel primo quintile (`Q1`) al **35.8%** nel quinto (`Q5`), che concentra **24 dei 39 errori (61.5%)**.
  * La distanza mediana è **1.15** per le predizioni corrette contro **1.87** per gli errori (Mann-Whitney $U = 8772$, $p = 5.62 \times 10^{-8}$; ROC-AUC = **0.768**).
  * L'effetto resta presente anche dentro le singole classi con almeno 10 proteine (Odds Ratio aggiustato sulle 5 classi con esiti misti, $N = 327$: **4.13**, IC 95% $[2.25, 7.59]$, $p = 4.68 \times 10^{-6}$).
  * Sulle 6 classi valutabili, il *Nearest Centroid* raggiunge Accuratezza **86.45%**, Balanced Accuracy **87.25%**, Macro-F1 **0.827** e un gradiente ancora più netto (`0.0%` in `Q1` fino a `46.3%` in `Q5`, ROC-AUC = **0.879**).
  * Le due classi con 2 soli esempi (`imS` e `imL`) registrano il 100% di errore e sono analizzate in un audit separato.

## Dataset

Viene utilizzato l'intero dataset **UCI Ecoli** (336 proteine di *E. coli*, 7 descrittori numerici, 8 compartimenti cellulari, nessun dato mancante e nessun duplicato per identificativo o vettore di feature). I file originali (`ecoli.data` ed `ecoli.names`) si trovano in `data/raw/` con controllo SHA-256, insieme a `data/download_data.py` per riscaricarli e verificarne l'integrità. I dettagli sulle variabili sono raccolti in [`data/README.md`](data/README.md).

## Struttura del repository

```text
assignment-A45-proteine-atipiche/
├── README.md                  # Descrizione del progetto e istruzioni
├── requirements.txt           # Dipendenze Python con versioni testate
├── pyproject.toml             # Configurazione pytest
├── run_pipeline.py            # Script unico per rigenerare tabelle e figure
├── build_report_pdf.py        # Compilazione di report.pdf da results/report.md
├── report.pdf                 # Relazione scientifica finale
├── data/
│   ├── README.md              # Provenienza, descrittori e checksum
│   ├── download_data.py       # Download e verifica SHA-256 da UCI
│   └── raw/
│       ├── ecoli.data         # Dataset originale (336 righe)
│       └── ecoli.names        # Documentazione UCI originale
├── notebooks/
│   └── analisi_proteine_atipiche_ecoli.ipynb  # Notebook eseguito con tabelle e grafici
├── src/
│   ├── data_loader.py         # Caricamento, checksum, correlazioni e profilazione
│   ├── cv_pipeline.py         # Scaling protetto, centroidi in-fold e CV
│   ├── models.py              # Registro dei classificatori
│   ├── analysis.py            # Quantili, test statistici e casi atipici
│   ├── visualization.py       # Grafici finali a 300 DPI
│   └── report_generator.py    # Riepilogo Markdown automatico opzionale
├── tests/
│   └── test_pipeline.py       # Test di integrità, anti-leakage e riproducibilità
└── results/
    ├── figures/               # Figure finali in PNG (300 DPI)
    ├── tables/                # Tabelle CSV dell'analisi
    └── report.md              # Testo sorgente della relazione
```

## Come riprodurre i risultati

Serve **Python >= 3.10** (testato su Python 3.12). Dalla cartella radice del repository:

```bash
# 1. Ambiente virtuale e dipendenze
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows (PowerShell): .venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. Controllo integrità dei dati (opzionale)
python data/download_data.py --verify-only

# 3. Esecuzione della pipeline completa (rigenera tabelle e figure in results/)
python run_pipeline.py

# 4. Esecuzione dei test automatici
pytest -v tests/test_pipeline.py

# 5. Rigenerazione del PDF della relazione da results/report.md
python build_report_pdf.py
```

Per consultare il notebook con i risultati già eseguiti:

```bash
jupyter notebook notebooks/analisi_proteine_atipiche_ecoli.ipynb
```

La relazione completa è disponibile in [`report.pdf`](report.pdf), con sorgente Markdown in [`results/report.md`](results/report.md).
