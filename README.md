# Traccia A45: Identificazione di proteine atipiche (Dataset UCI Ecoli)

Analisi della relazione tra atipicità di sequenza (distanza dal centroide della classe reale) e difficoltà di classificazione nella localizzazione subcellulare delle proteine di *Escherichia coli*.

## Partecipanti

| Nome e Cognome | Matricola |
| --- | --- |
| Nicolò Amato | NF22500271 |
| Flavio de Simone | NF22500274 |
| Simone Fausto | NF22500299 |
| Niccolò Tancredi | NF22500261 |

## Obiettivo e risultati principali

Il lavoro affronta la domanda della traccia A45: *le proteine lontane dal centro della propria classe sono più difficili da classificare?*

Per rispondere senza data leakage, in ogni fold di una cross-validation stratificata a 5 fold (`random_state = 42`, affiancata da 20 ripetizioni di controllo) standardizzazione, centroidi di classe e classificatore vengono stimati esclusivamente sul training. Le etichette di validazione entrano solo a posteriori per calcolare la distanza dal centroide della classe vera e verificare se la predizione è corretta.

* **Modello primario:** regressione logistica multinomiale con regolarizzazione L2 (`C=1.0`, `max_iter=1000`).
* **Confronto geometrico:** classificatore *Nearest Centroid* euclideo basato sugli stessi centroidi stimati in-fold.
* **Sintesi dei risultati (6 classi valutabili, N = 332):**
  * Prestazioni out-of-fold della regressione logistica: Accuratezza **88.25%**, Balanced Accuracy **85.85%**, Macro-F1 **0.854** (39 errori).
  * Il tasso di errore passa dal **6.0%** nel primo quintile di distanza (`Q1`) al **35.8%** nel quinto (`Q5`), che da solo raccoglie **24 dei 39 errori (61.5%)**.
  * La distanza mediana è **1.15** per le proteine classificate bene contro **1.87** per gli errori (Mann-Whitney U, $p = 5.62 \times 10^{-8}$; ROC-AUC = **0.768**).
  * L'effetto resta chiaro anche dentro le singole classi con almeno 10 esempi (Odds Ratio aggiustato per classe = **4.13**, IC 95% $[2.25, 7.59]$, $p = 4.68 \times 10^{-6}$).
  * Le due classi con soli 2 esempi (`imS` e `imL`) non sono stimabili in 5-fold CV (100% di errore) e sono discusse in un audit separato.

## Dataset

Il progetto utilizza l'intero dataset **UCI Ecoli** (336 proteine di *E. coli*, 7 descrittori di sequenza, 8 compartimenti cellulari, nessun dato mancante o duplicato). I file originali (`ecoli.data` ed `ecoli.names`) sono inclusi in `data/raw/` con controllo SHA-256, insieme allo script `data/download_data.py` per riscaricarli e verificarli. Per i dettagli sulle variabili vedi [`data/README.md`](data/README.md).

## Struttura del repository

```text
assignment-A45-proteine-atipiche/
├── README.md                  # Descrizione del progetto e istruzioni
├── requirements.txt           # Dipendenze Python
├── pyproject.toml             # Configurazione pytest
├── run_pipeline.py            # Script unico per rigenerare tabelle e figure
├── report.pdf                 # Relazione scientifica finale
├── data/
│   ├── README.md              # Provenienza, descrittori e checksum
│   ├── download_data.py       # Download e verifica SHA-256 da UCI
│   └── raw/
│       ├── ecoli.data         # Dataset originale (336 righe)
│       └── ecoli.names        # Documentazione UCI originale
├── notebooks/
│   └── analisi_proteine_atipiche_ecoli.ipynb  # Notebook eseguito con grafici e tabelle
├── src/
│   ├── data_loader.py         # Caricamento, verifica checksum e profilazione
│   ├── cv_pipeline.py         # Scaling protetto, centroidi in-fold e CV
│   ├── models.py              # Registro dei classificatori
│   ├── analysis.py            # Quantili, test statistici e casi atipici
│   ├── visualization.py       # Grafici finali a 300 DPI
│   └── report_generator.py    # Riepilogo Markdown automatico
├── tests/
│   └── test_pipeline.py       # Test su integrità, anti-leakage e riproducibilità
└── results/
    ├── figures/               # Figure finali in PNG (300 DPI)
    ├── tables/                # Tabelle CSV dell'analisi
    └── report.md              # Testo sorgente della relazione
```

## Come riprodurre i risultati

Serve **Python >= 3.10** (testato con Python 3.12). Dalla cartella radice del repository:

```bash
# 1. Ambiente virtuale e dipendenze
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Controllo integrità dei dati (opzionale)
python data/download_data.py --verify-only

# 3. Esecuzione della pipeline completa (rigenera tabelle e figure in results/)
python run_pipeline.py

# 4. Esecuzione dei test automatici
pytest -v tests/test_pipeline.py
```

Per aprire il notebook con i risultati già calcolati:

```bash
jupyter notebook notebooks/analisi_proteine_atipiche_ecoli.ipynb
```

La relazione completa è in [`report.pdf`](report.pdf) (versione Markdown in [`results/report.md`](results/report.md)).
