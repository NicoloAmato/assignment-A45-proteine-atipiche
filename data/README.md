# Dataset UCI Ecoli

## Provenienza

* **Nome:** Ecoli Data Set (Protein Localization Sites)
* **Archivio:** UCI Machine Learning Repository (ID 39): <https://archive.ics.uci.edu/dataset/39/ecoli>
* **Autori e rilascio:** Kenta Nakai e Paul Horton, settembre 1996.
* **Annotazioni biologiche:** gli identificativi `seq_name` e le classi di localizzazione derivano dal database SWISS-PROT (oggi parte di UniProtKB/Swiss-Prot).
* **Dimensione:** 336 proteine, 7 descrittori numerici, 1 identificativo univoco di sequenza, 8 classi di localizzazione (`cp`, `im`, `pp`, `imU`, `om`, `omL`, `imS`, `imL`). Non sono presenti valori mancanti, identificativi duplicati né profili numerici identici tra proteine diverse.

## File inclusi in `data/raw/`

* `ecoli.data`: dataset originale separato da spazi (336 righe senza intestazione).
  * **SHA-256 atteso:** `008bd8fbb1d8b34040c3c8c4e987cac2a7ebf116e008b140cc6441be5261ba1d`
* `ecoli.names`: note descrittive originali rilasciate su UCI.

## Scaricamento e verifica

I dati pesano circa 22 KB e sono già presenti nel repository. Lo script `download_data.py` permette di verificarne il checksum o riscaricarli da UCI:

```bash
# Solo verifica locale del checksum
python data/download_data.py --verify-only

# Riscaricamento da UCI e verifica SHA-256
python data/download_data.py --force
```

## Descrizione delle variabili

| Colonna | Tipo | Significato |
| --- | --- | --- |
| `seq_name` | testo | Identificativo della proteina in SWISS-PROT |
| `mcg` | continua | Punteggio per il riconoscimento della sequenza segnale (metodo McGeoch) |
| `gvh` | continua | Punteggio per il riconoscimento della sequenza segnale (metodo von Heijne) |
| `lip` | binaria (`0.48`, `1.00`) | Presenza del motivo consenso per lipoproteine (Signal Peptidase II) |
| `chg` | binaria (`0.50`, `1.00`) | Carica all'N-terminale nelle lipoproteine predette (quasi-costante: un solo `1.00`) |
| `aac` | continua | Punteggio sulla composizione amminoacidica (membrana esterna vs periplasma) |
| `alm1` | continua | Punteggio ALOM per regioni transmembrana |
| `alm2` | continua | Punteggio ALOM dopo l'esclusione di potenziali sequenze segnale scindibili |
| `target_class` | categorica (8 classi) | Compartimento di localizzazione cellulare |
