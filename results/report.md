# Identificazione di proteine atipiche nel dataset UCI Ecoli

**Codice traccia:** A45 (Identificazione di proteine atipiche)  
**Repository GitHub:** <https://github.com/NicoloAmato/assignment-A45-proteine-atipiche>

| Partecipante | Matricola |
| --- | --- |
| Nicolò Amato | NF22500271 |
| Flavio de Simone | NF22500274 |
| Simone Fausto | NF22500299 |
| Niccolò Tancredi | NF22500261 |

---

## 1. Introduzione

### Contesto biologico
In *Escherichia coli*, batterio Gram-negativo dotato di doppia membrana, le proteine sintetizzate nel citoplasma raggiungono compartimenti diversi (citoplasma, membrana interna, spazio periplasmico e membrana esterna, comprese le lipoproteine ancorate alle membrane) grazie a segnali presenti nella sequenza amminoacidica. Tra i segnali più informativi ci sono le sequenze segnale all'estremità N-terminale (scindibili o non scindibili), i tratti idrofobici transmembrana, i motivi caratteristici delle lipoproteine e la composizione amminoacidica complessiva.

La predizione automatica della localizzazione cellulare in *E. coli* è un problema noto fin dai primi lavori su sistemi a regole e modelli probabilistici (Nakai & Kanehisa, 1991; Horton & Nakai, 1996). Questi studi mostrano che sette descrittori numerici estratti dalla sequenza bastano per superare l'80% di accuratezza, ma lasciano comunque una quota di errori legati a proteine con valori poco comuni rispetto al resto del loro compartimento.

### Domanda di ricerca e ipotesi
Questo lavoro risponde alla domanda della traccia A45: ***le proteine lontane dal centro della propria classe sono più difficili da classificare?***

* **Unità di analisi:** la singola proteina di *E. coli*, identificata in modo univoco dal codice `seq_name` di SWISS-PROT.
* **Ipotesi di lavoro ($H_1$):** nello spazio standardizzato dei descrittori, la probabilità di errore di un classificatore aumenta con la distanza euclidea dal centroide della classe vera stimato sul training, e il fenomeno rimane visibile anche dentro le singole classi.
* **Ipotesi nulla ($H_0$):** l'errore di classificazione non dipende dalla distanza dal centroide, oppure la relazione globale scompare quando si controlla per la classe di appartenenza.
* **Criteri definiti in anticipo:** riterremo i dati coerenti con $H_1$ se il tasso di errore cresce dal primo al quinto quintile di distanza (`Q1-Q5`), se gli errori hanno distanza mediana significativamente maggiore delle predizioni corrette (ROC-AUC $> 0.5$) e se l'effetto persiste a parità di classe (Odds Ratio aggiustato $> 1$ con IC 95% sopra 1). Al contrario, una curva piatta, una ROC-AUC vicina a 0.5 o la scomparsa dell'associazione dentro le classi indebolirebbero l'ipotesi, indicando un semplice confondimento tra gruppi diversi.

---

## 2. Dataset ed Analisi Esplorativa (EDA)

### Provenienza, qualità dei dati e variabili
L'analisi usa il dataset completo **UCI Ecoli** (UCI Machine Learning Repository, ID 39; Horton & Nakai, 1996; rilascio settembre 1996; verificato il 29 dicembre 2026 con SHA-256 `008bd8fbb1d8b34040c3c8c4e987cac2a7ebf116e008b140cc6441be5261ba1d`). Il file `ecoli.data` contiene **336 proteine**, **nessun valore mancante** e **nessun duplicato**, descritte da 7 variabili numeriche e suddivise in 8 classi di localizzazione. I nomi `seq_name` e le annotazioni derivano dal database SWISS-PROT (oggi UniProtKB/Swiss-Prot) e vengono mantenuti in tutte le tabelle dei risultati per poter esaminare i singoli casi e individuare eventuali proteine appartenenti alla stessa famiglia o complesso.

**Tabella 1.** *Descrizione e statistiche di base dei 7 descrittori nel dataset UCI Ecoli (N = 336).*

| Variabile | Tipo | Significato | Min-Max | Media ± DS | Mediana (IQR) | Note esplorative |
| --- | --- | --- | --- | --- | --- | --- |
| `mcg` | Continua | Riconoscimento sequenza segnale (McGeoch) | 0.00-0.89 | 0.50 ± 0.19 | 0.50 (0.32) | 78 valori distinti |
| `gvh` | Continua | Riconoscimento sequenza segnale (von Heijne) | 0.16-1.00 | 0.50 ± 0.15 | 0.47 (0.17) | 63 valori distinti |
| `lip` | Binaria | Motivo consenso per lipoproteine | 0.48-1.00 | 0.50 ± 0.09 | 0.48 (0.00) | `1.00` solo in 10/336 proteine |
| `chg` | Binaria | Carica N-terminale in lipoproteine predette | 0.50-1.00 | 0.50 ± 0.03 | 0.50 (0.00) | Quasi-costante (`1.00` solo in `NLPA_ECOLI`) |
| `aac` | Continua | Composizione amminoacidica (om vs pp) | 0.00-0.88 | 0.50 ± 0.12 | 0.50 (0.15) | 59 valori distinti |
| `alm1` | Continua | Punteggio ALOM per tratti transmembrana | 0.03-1.00 | 0.50 ± 0.22 | 0.46 (0.38) | 82 valori distinti |
| `alm2` | Continua | ALOM esclusi peptidi segnale scindibili | 0.00-0.99 | 0.50 ± 0.21 | 0.43 (0.36) | 77 valori distinti, correlata ad `alm1` |

### Distribuzione delle classi e criteri di selezione
Le 8 classi sono molto sbilanciate (Tabella 2 e Figura 1). Cinque compartimenti (`cp`, `im`, `pp`, `imU`, `om`) hanno almeno 20 esempi, uno (`omL`) ne ha 5 e gli ultimi due (`imS` e `imL`) appena 2 ciascuno.

**Tabella 2.** *Frequenza delle 8 classi di localizzazione (N = 336) e criteri di inclusione nella 5-fold CV.*

| Classe | Localizzazione cellulare | n | Quota | Stato (5-fold CV) | Uso nell'analisi |
| --- | --- | ---: | ---: | --- | --- |
| `cp` | Citoplasma | 143 | 42.6% | Sufficiente ($n \ge 10$) | Curva principale + analisi intra-classe |
| `im` | Membrana interna senza sequenza segnale | 77 | 22.9% | Sufficiente ($n \ge 10$) | Curva principale + analisi intra-classe |
| `pp` | Periplasma | 52 | 15.5% | Sufficiente ($n \ge 10$) | Curva principale + analisi intra-classe |
| `imU` | Membrana interna, segnale non scindibile | 35 | 10.4% | Sufficiente ($n \ge 10$) | Curva principale + analisi intra-classe |
| `om` | Membrana esterna | 20 | 6.0% | Sufficiente ($n \ge 10$) | Curva principale + analisi intra-classe |
| `omL` | Lipoproteina di membrana esterna | 5 | 1.5% | Al limite ($5 \le n < 10$) | Curva principale ($N=332$) + controllo senza `omL` |
| `imS` | Membrana interna, segnale scindibile | 2 | 0.6% | Insufficiente ($n < 5$) | Audit separato |
| `imL` | Lipoproteina di membrana interna | 2 | 0.6% | Insufficiente ($n < 5$) | Audit separato |

![Distribuzione delle classi nel dataset UCI Ecoli](figures/fig1_class_distribution.png)  
*Figura 1. Numero di proteine per classe nel dataset completo (N = 336), con le soglie n = 5 per la 5-fold CV e n = 10 per l'analisi stratificata intra-classe.*

Dall'esplorazione emergono tre aspetti pratici che guidano il metodo:
1. **`chg` è quasi costante:** vale `1.00` solo su `NLPA_ECOLI`. Nel fold in cui questa proteina finisce in validazione, la varianza di `chg` sul training è zero, quindi lo scaling deve gestire questo caso senza produrre errori numerici.
2. **Effetto delle binarie rare sulle distanze:** dopo standardizzazione, un valore `lip = 1.00` genera uno scostamento intorno a $+6$ su una sola coordinata. Per questo conviene verificare i risultati anche usando solo le 5 variabili continue.
3. **Classi con 2 soli esempi (`imS`, `imL`):** in una 5-fold CV queste classi compaiono in validazione solo in 2 fold su 5 e il loro centroide di training coincide con una singola proteina ($n_{\text{train}} = 1$). Per non distorcere i quantili, la curva principale usa le **332 proteine** delle 6 classi con $n \ge 5$, affiancata da controlli senza `omL` ($N = 327$), sul dataset intero ($N = 336$) e da un audit individuale delle classi rare.

---

## 3. Materiali e Metodi

### Preprocessing e validazione senza data leakage
La procedura è eseguita sull'intero dataset ($N = 336$) tramite **cross-validation stratificata a 5 fold** (`StratifiedKFold`, `n_splits=5`, `shuffle=True`, `random_state=42`). Tutte le trasformazioni sono apprese solo sul training fold, senza usare informazioni del set di validazione:
1. **Standardizzazione (`SafeStandardScaler`):** media e deviazione standard sono stimate su `X_train`. Se una colonna ha deviazione standard nulla nel training (come accade a `chg` nel fold 2), la scala viene impostata a `1.0`.
2. **Stima dei centroidi:** il baricentro $\mu_c^{(\text{train})}$ di ogni classe viene calcolato solo su `(Z_train, y_train)`.
3. **Addestramento:** il classificatore viene addestrato esclusivamente su `(Z_train, y_train)`.
4. **Predizione cieca:** il modello predice classe e probabilità su `Z_val` senza alcun accesso a `y_val`.
5. **Analisi a posteriori:** solo dopo la predizione si usa `y_val` per misurare la distanza euclidea dal centroide della classe vera $d_i = \|z_i - \mu_{y_i}^{(\text{train})}\|_2$ (in unità di deviazione standard $z$-score) e registrare se la predizione è errata o corretta.

La separazione tra training e validazione è verificata anche da test automatici dedicati in `tests/test_pipeline.py`.

### Disegno sperimentale e controlli di sensibilità
Per evitare che il risultato dipenda dal fatto di usare un classificatore basato esplicitamente sulla stessa distanza che stiamo valutando, il confronto principale affianca due modelli semplici e controlla una variazione alla volta sugli stessi fold e seed:
* **Modello primario (`logreg`):** regressione logistica multinomiale con regolarizzazione L2 (`C=1.0`, solver `lbfgs`, `max_iter=1000`, `class_weight=None`, `random_state=42`) sulle 7 feature e le 6 classi valutabili ($N = 332$). È lineare, interpretabile e ha una regola decisionale diversa dalla distanza euclidea dal centroide.
* **Benchmark geometrico (`nearest_centroid`):** classificatore *Nearest Centroid* euclideo sugli stessi fold e centroidi, utile come termine di paragone diretto.
* **Varianti controllate (un fattore alla volta):** esclusione della sola `chg` (6 feature); uso delle sole 5 feature continue (`mcg`, `gvh`, `aac`, `alm1`, `alm2`); esclusione della classe al limite `omL` ($N = 327$); inclusione di tutte le 8 classi ($N = 336$); ripetizione su **20 diverse partizioni** 5-fold (100 fold totali, `seed = 42..61`) per verificare la stabilità.

### Metriche e test statistici
Dato lo sbilanciamento delle classi, la qualità della classificazione viene valutata con **Balanced Accuracy** e **Macro-F1**, oltre all'accuratezza out-of-fold. La relazione tra distanza ed errore viene analizzata tramite:
* tassi di errore per quintili (`Q1-Q5`) e decili (`D1-D10`) con **intervalli di confidenza di Wilson al 95%**;
* **test U di Mann-Whitney** bilaterale tra le distanze delle predizioni corrette ed errate (con dimensione dell'effetto *rank-biserial* $r$), **ROC-AUC** della distanza come indicatore dell'errore e correlazione di **Spearman $\rho$**;
* **regressione logistica** univariata e **aggiustata per la classe vera** (Odds Ratio per aumento unitario di distanza con IC 95%);
* correzione per confronti multipli di **Holm-Bonferroni** ($\alpha = 0.05$) applicata ai 5 test di Mann-Whitney U eseguiti all'interno delle singole classi sufficienti.

---

## 4. Risultati

### 4.1 Prestazioni complessive e curva errore/distanza (N = 332)
Sulle 6 classi valutabili ($N = 332$), la regressione logistica raggiunge un'**accuratezza out-of-fold dell'88.25%** (293 predizioni corrette, 39 errori), una **Balanced Accuracy dell'85.85%** e una **Macro-F1 di 0.854**. Includendo tutte le 8 classi ($N = 336$), l'accuratezza resta all'87.20% (43 errori), ma Balanced Accuracy (64.38%) e Macro-F1 (0.628) calano sensibilmente perché le classi da 2 esempi (`imS` e `imL`) non vengono mai riconosciute (F1 = 0.000). Sulle 332 proteine valutabili il *Nearest Centroid* ottiene un'accuratezza dell'84.34% (52 errori).

Ordinando le 332 osservazioni per distanza crescente dal centroide della propria classe vera, gli errori si concentrano in modo evidente nella fascia più esterna (Figura 2 e Tabella 3).

![Curva errore/distanza sul dataset UCI Ecoli](figures/fig2_error_distance_curve.png)  
*Figura 2. Curva errore/distanza out-of-fold (5-fold CV, N = 332): (a) tasso di errore per quintili di distanza (unità z) per regressione logistica e nearest centroid con IC Wilson al 95%; (b) andamento per decili con curva logistica stimata; (c) confronto delle distanze tra predizioni corrette ed errate.*

**Tabella 3.** *Tasso di errore per quintili di distanza dal centroide della classe vera (N = 332; distanza d in unità z-score).*

| Quintile | Intervallo d (unità z) | Mediana d | n | Errori LogReg | Tasso LogReg | IC 95% Wilson | Nearest Centroid |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: |
| Q1 (più tipiche) | [0.21, 0.87] | 0.73 | 67 | 4 | 6.0% | [2.3%, 14.4%] | 1.5% |
| Q2 | (0.87, 1.07] | 0.97 | 66 | 2 | 3.0% | [0.8%, 10.4%] | 3.0% |
| Q3 | (1.07, 1.34] | 1.21 | 66 | 2 | 3.0% | [0.8%, 10.4%] | 6.1% |
| Q4 | (1.34, 1.71] | 1.48 | 66 | 7 | 10.6% | [5.2%, 20.3%] | 16.7% |
| Q5 (più atipiche) | [1.72, 6.42] | 2.11 | 67 | 24 | 35.8% | [25.4%, 47.8%] | 50.7% |

Nei primi tre quintili (il 60% delle proteine più vicine al proprio centroide) l'errore della regressione logistica resta basso, tra il 3.0% e il 6.0%. In Q4 sale al 10.6% e in Q5 arriva al **35.8%**: il solo quinto quintile raccoglie **24 dei 39 errori totali (61.5%)**. Dividendo i dati in 10 decili (`D1-D10`) si vede lo stesso salto nella coda destra: l'errore resta tra 0.0% (`D4`, `D5`) e 6.1% fino a `D7`, poi sale al 15.2% in `D8`, al 30.3% in `D9` e al **41.2% in D10** (14 errori su 34 proteine, $d \in [2.11, 6.42]$).

La distanza mediana è **1.15** (IQR 0.58) per le proteine classificate bene contro **1.87** (IQR 0.78) per quelle errate (Mann-Whitney $U = 8772$, $p = 5.62 \times 10^{-8}$; *rank-biserial* $r = 0.535$; Spearman $\rho = 0.299$, $p = 2.92 \times 10^{-8}$). Usata da sola per distinguere gli errori dalle predizioni corrette, la distanza raggiunge una **ROC-AUC di 0.768** (OR univariato = 3.20, IC 95% $[2.00, 5.09]$, $p = 1.03 \times 10^{-6}$). Come atteso, sul *Nearest Centroid* la salita è ancora più marcata: dall'1.5% in Q1 al 50.7% in Q5 (ROC-AUC = 0.853, $r = 0.706$, $p = 6.43 \times 10^{-16}$).

### 4.2 Controllo dentro le singole classi e verifiche di stabilità
Un dubbio ragionevole è che la curva dipenda solo da differenze tra classi: alcune classi potrebbero essere insieme più disperse e più difficili da separare. Per verificarlo, ciascuna delle 5 classi sufficienti ($n \ge 10$) è stata divisa a metà rispetto alla propria mediana interna di distanza (Figura 3a e Tabella 4).

![Controllo intra-classe e verifiche di sensibilità](figures/fig3_class_stratified_and_sensitivity.png)  
*Figura 3. (a) Errore nella metà tipica rispetto a quella atipica dentro ciascuna delle 5 classi con n >= 10; (b) confronto della curva per quintili tra pipeline principale (7 feature), sole 5 feature continue e media su 20 ripetizioni di 5-fold CV.*

**Tabella 4.** *Analisi per singola classe (regressione logistica, 5-fold CV) con test U di Mann-Whitney e correzione di Holm-Bonferroni (m = 5).*

| Classe | n | F1 classe | Errore tot. | Med. d (OK / Err) | Metà tipica | Metà atipica | AUC | p grezzo | p (Holm) |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| `cp` | 143 | 0.962 | 2.8% (4) | 1.10 / 2.08 | 0.0% | 5.6% | 0.94 | $3.65 \times 10^{-4}$ | 0.0015 |
| `im` | 77 | 0.828 | 15.6% (12) | 1.29 / 1.99 | 5.1% | 26.3% | 0.76 | $4.46 \times 10^{-3}$ | 0.0105 |
| `pp` | 52 | 0.885 | 11.5% (6) | 1.12 / 2.38 | 0.0% | 23.1% | 0.92 | $2.64 \times 10^{-4}$ | 0.0013 |
| `imU` | 35 | 0.646 | 40.0% (14) | 1.00 / 1.39 | 33.3% | 47.1% | 0.60 | 0.321 | 0.321 |
| `om` | 20 | 0.895 | 15.0% (3) | 1.24 / 2.18 | 0.0% | 30.0% | 0.98 | $3.51 \times 10^{-3}$ | 0.0105 |

In tutte e cinque le classi la metà più lontana dal centroide sbaglia di più. Anche dopo la correzione di Holm-Bonferroni ($m = 5$), la differenza rimane significativa in 4 classi su 5 (`pp`, `cp`, `om`, `im`, tutte con $p_{\text{Holm}} \le 0.0105$). Solo in `imU` ($p_{\text{Holm}} = 0.321$) non raggiunge la significatività statistica, perché questa classe ha già un errore di fondo molto alto nella metà tipica (33.3%). Controllando per la classe reale con una regressione logistica aggiustata, ogni unità in più di distanza corrisponde a un **Odds Ratio di 4.13** (IC 95% $[2.25, 7.59]$, $p = 4.68 \times 10^{-6}$); anche normalizzando la distanza sulla mediana interna di classe la ROC-AUC resta 0.763 ($p = 9.96 \times 10^{-8}$).

Le prove di sensibilità (Tabella 5 e Figura 3b) confermano che il risultato è stabile rimuovendo `chg`, usando solo le 5 feature continue, escludendo `omL` o ripetendo lo split 20 volte.

**Tabella 5.** *Confronto tra condizione primaria, benchmark e varianti di sensibilità.*

| Scenario sperimentale | N | Accuratezza (Err.) | Errore Q1 -> Q5 | ROC-AUC (d) | OR aggiustato [IC 95%] |
| --- | ---: | --- | --- | ---: | --- |
| Primario (`logreg`, 7 feat., $n \ge 5$) | 332 | 88.25% (39) | 6.0% -> 35.8% | 0.768 | 4.13 [2.25, 7.59] |
| Benchmark (`nearest_centroid`, 7 feat.) | 332 | 84.34% (52) | 1.5% -> 50.7% | 0.853 | 8.65 [4.24, 17.68] |
| Solo 5 feature continue (senza `lip`, `chg`) | 332 | 87.95% (40) | 4.5% -> 32.8% | 0.762 | 4.72 [2.53, 8.80] |
| Senza `chg` (6 feature, $n \ge 5$) | 332 | 88.25% (39) | 6.0% -> 35.8% | 0.768 | 4.13 [2.25, 7.59] |
| Stretto senza `omL` ($n \ge 10$) | 327 | 88.07% (39) | 6.1% -> 36.4% | 0.768 | 4.13 [2.25, 7.59] |
| Dataset completo (incluse `imS`, `imL`) | 336 | 87.20% (43) | 5.9% -> 38.8% | 0.788 | 4.13 [2.25, 7.59] |
| Media 20 ripetizioni (100 fold, `logreg`) | 332 | n.a.* | 4.6% -> 35.4% | $\rho = 0.348$* | $p < 10^{-9}$* |

*\*Nota: sulle 20 ripetizioni della 5-fold CV il tasso di errore medio per proteina è una variabile continua in $[0, 1]$ anziché binaria; l'associazione con la distanza media è quindi valutata tramite correlazione di Spearman ($\rho = 0.348$, $p < 10^{-9}$) invece di ROC-AUC e Odds Ratio logistico binario.*

### 4.3 Audit delle classi con numerosità insufficiente (`imS`, `imL`) e al limite (`omL`)
La Tabella 6 riporta le 9 proteine appartenenti alle classi con meno di 10 osservazioni. Tutte e 4 le proteine di `imS` e `imL` vengono sbagliate (100% di errore anche su 20 ripetizioni), perché in training rimane un solo esempio ($n_{\text{train}} = 1$). Su `CYOA_ECOLI` (`imL`) l'unico riferimento di training è `NLPA_ECOLI` (che ha `chg = 1.00`), generando una distanza estrema e distorta di $d = 16.78$. Al contrario, le 5 proteine `omL` formano un gruppo compatto con `lip = 1.00` e vengono classificate tutte correttamente (5 su 5).

**Tabella 6.** *Dettaglio delle classi al limite (`omL`) e con numerosità insufficiente (`imL`, `imS`) in 5-fold CV e su 20 ripetizioni.*

| Classe | Stato | Proteina (`seq_name`) | n_train | Predetta | Esito | d(vera) | lip | chg | Err. (20x5) |
| --- | --- | --- | ---: | --- | --- | ---: | ---: | ---: | ---: |
| `omL` | Al limite | `MULI_ECOLI` | 4 | `omL` | Corretta | 2.26 | 1.00 | 0.50 | 0% |
| `omL` | Al limite | `NLPB_ECOLI` | 4 | `omL` | Corretta | 0.87 | 1.00 | 0.50 | 0% |
| `omL` | Al limite | `NLPE_ECOLI` | 4 | `omL` | Corretta | 0.70 | 1.00 | 0.50 | 0% |
| `omL` | Al limite | `PAL_ECOLI` | 4 | `omL` | Corretta | 1.39 | 1.00 | 0.50 | 0% |
| `omL` | Al limite | `SLP_ECOLI` | 4 | `omL` | Corretta | 0.87 | 1.00 | 0.50 | 0% |
| `imL` | Insufficiente | `CYOA_ECOLI` | 1 | `imU` | Errata | 16.78 | 1.00 | 0.50 | 100% |
| `imL` | Insufficiente | `NLPA_ECOLI` | 1 | `omL` | Errata | 3.41 | 1.00 | 1.00 | 100% |
| `imS` | Insufficiente | `ATKC_ECOLI` | 1 | `pp` | Errata | 2.61 | 0.48 | 0.50 | 100% |
| `imS` | Insufficiente | `NFRB_ECOLI` | 1 | `im` | Errata | 2.67 | 0.48 | 0.50 | 100% |

### 4.4 Analisi dei 12 casi più atipici
Guardando le 12 proteine più lontane dal proprio centroide (Figura 4 e Tabella 7) si capisce bene perché essere "lontani" aumenti la probabilità di errore senza causarlo sempre.

![Profilo degli scostamenti per le 12 proteine più atipiche](figures/fig4_atypical_cases_profile.png)  
*Figura 4. Scostamenti standardizzati rispetto al centroide della classe vera per le 12 proteine più atipiche (N = 332). L'asterisco indica gli errori nella 5-fold CV primaria.*

**Tabella 7.** *Le 12 proteine più lontane dal proprio centroide (N = 332), con distanza dalla classe vera e predetta, frequenza d'errore su 20 ripetizioni e scostamenti principali.*

| Proteina | Vera | Pred. | Esito | d(vera) | d(pred) | Err. (20x5) | Scostamenti principali (Δz) |
| --- | --- | --- | --- | ---: | ---: | ---: | --- |
| `FHUE_ECOLI` | `om` | `omL` | Errata | 6.42 | 2.90 | 80% | `lip`: +6.27 (1.00); `alm2`: +1.11 |
| `MCP3_ECOLI` | `im` | `imU` | Errata | 6.32 | 6.09 | 90% | `lip`: +6.27 (1.00); `mcg`: +0.66 |
| `RHAT_ECOLI` | `imU` | `im` | Errata | 6.10 | 5.85 | 100% | `lip`: +5.89 (1.00); `mcg`: -1.24 |
| `TONB_ECOLI` | `imU` | `cp` | Errata | 5.10 | 3.71 | 100% | `aac`: -4.42 (0.06); `alm2`: -2.02 |
| `TOLA_ECOLI` | `im` | `im` | Corretta | 4.92 | 4.92 | 55% | `aac`: -4.44 (0.00); `alm2`: -1.96 |
| `FTSQ_ECOLI` | `im` | `im` | Corretta | 3.41 | 3.41 | 0% | `alm2`: -2.51 (0.21); `mcg`: -2.03 |
| `FTSN_ECOLI` | `im` | `im` | Corretta | 3.37 | 3.37 | 0% | `mcg`: -2.51 (0.00); `aac`: -1.68 |
| `MSBB_ECOLI` | `im` | `cp` | Errata | 3.19 | 1.75 | 100% | `mcg`: -1.71; `alm1`: -1.71; `aac`: -1.68 |
| `CSPA_ECOLI` | `cp` | `cp` | Corretta | 3.12 | 3.12 | 0% | `aac`: +2.30; `alm1`: -1.22; `alm2`: -1.21 |
| `SPEA_ECOLI` | `pp` | `cp` | Errata | 3.04 | 0.89 | 100% | `gvh`: -2.16 (0.39); `mcg`: -1.91 (0.29) |
| `FTSL_ECOLI` | `im` | `im` | Corretta | 3.02 | 3.02 | 0% | `alm2`: -2.67 (0.17); `aac`: -1.21 |
| `EXBD_ECOLI` | `im` | `im` | Corretta | 2.99 | 2.99 | 10% | `alm2`: -2.44 (0.23); `aac`: -1.59 |

I 12 casi si dividono in tre comportamenti chiari:
1. **Falso segnale lipoproteico (`lip = 1.00`, 80-100% errori):** `FHUE_ECOLI`, `MCP3_ECOLI` e `RHAT_ECOLI` hanno `lip = 1.00` pur appartenendo a compartimenti non lipoproteici. `FHUE_ECOLI` finisce molto più vicina al centroide `omL` ($d_{\text{pred}} = 2.90$ contro $6.42$), mentre le altre due vengono scambiate tra `im` e `imU`.
2. **Spostamento sui descrittori continui verso un altro gruppo (55-100% errori):** `TONB_ECOLI`, `TOLA_ECOLI` (proprio sul confine decisionale), `MSBB_ECOLI` e `SPEA_ECOLI` hanno valori insolitamente bassi di `aac`, `mcg`/`gvh` o `alm1`/`alm2` e finiscono vicino al centroide del citoplasma `cp` ($d_{\text{pred}} = 1.75$ e $0.89$).
3. **Atipiche ma in direzione libera (0-10% errori):** `CSPA_ECOLI` (`cp`, $d = 3.12$) ha un `aac` alto (+2.30) ma `alm1` e `alm2` molto bassi (-1.22), quindi si allontana ancora di più dalle classi di membrana. Lo stesso vale per `FTSQ_ECOLI`, `FTSN_ECOLI`, `FTSL_ECOLI` ed `EXBD_ECOLI` (`im`): pur essendo lontane dal centroide, non invadono il territorio di altre classi e vengono quasi sempre riconosciute bene.

All'estremo opposto, nel primo quintile (`Q1`, $d \in [0.21, 0.87]$) restano comunque **4 errori su 67 proteine (6.0%)** per la regressione logistica (contro 1.5% nel *Nearest Centroid*). Questi casi nascono dalla forte sovrapposizione tra i due compartimenti di membrana interna `im` ($n = 77$) e `imU` ($n = 35$), rafforzata dal fatto che la regressione logistica tende a favorire la classe più frequente nei casi dubbi.

---

## 5. Discussione

### Risposta alla domanda e interpretazione
La risposta alla domanda di ricerca è positiva: nel dataset UCI Ecoli le proteine lontane dal centroide della propria classe sono effettivamente più difficili da classificare, sia sull'intero campione (errore dal 6.0% in Q1 al 35.8% in Q5, ROC-AUC = 0.768) sia dentro le singole classi ben rappresentate (OR aggiustato = 4.13, 4 classi su 5 significative dopo Holm-Bonferroni).

È però importante non confondere **associazione statistica e capacità predittiva** con un **nesso causale** diretto. Essere lontani dal centroide non provoca automaticamente un errore: aumenta piuttosto la probabilità di entrare in zone di confine dove si sovrappongono più compartimenti. A parità di distanza, è la direzione dello scostamento a decidere se la proteina resta distinguibile o si confonde con un'altra classe.

### Limiti e possibili spiegazioni alternative
* **Dipendenze tra proteine correlate:** dagli identificativi SWISS-PROT si nota la presenza di proteine che fanno parte degli stessi complessi o famiglie (per esempio `FTSQ`/`FTSN`/`FTSL`, `TONB`/`EXBD`/`TOLA` e `NLPA`/`NLPB`/`NLPE`). Il dataset UCI non fornisce le sequenze complete né cluster di omologia, quindi una 5-fold CV stratificata standard non separa le sequenze omologhe tra training e validazione e può risultare leggermente ottimistica.
* **Metrica di distanza euclidea:** trattare tutte le 7 variabili standardizzate come indipendenti non tiene conto della correlazione tra descrittori affini, come `alm1` e `alm2` oppure `mcg` e `gvh`. Sulle classi più grandi, una distanza di Mahalanobis regolarizzata descriverebbe meglio la forma reale dei gruppi.
* **Dimensione campionaria e natura storica del dataset:** con 336 proteine totali, le classi da 2 osservazioni (`imS`, `imL`) non sono valutabili in 5-fold CV. Inoltre il dataset risale al 1996 e usa punteggi calcolati da predittori dell'epoca: alcuni falsi segnali (`lip = 1.00`) o errori a bassa distanza possono riflettere imperfezioni di quei descrittori o cambiamenti successivi nelle annotazioni, per cui questi risultati non vanno letti come conclusioni biologiche definitive.
* **Scelta dei modelli:** il confronto riguarda classificatori lineari e geometrici semplici, coerenti con la traccia. Modelli non lineari potrebbero gestire diversamente il confine tra `im` e `imU`, pur restando limitati all'informazione presente nei 7 descrittori.

### Sviluppi futuri
Il codice nel repository è già predisposto per estendere il lavoro in tre direzioni: confrontare modelli non lineari già presenti in `src/models.py` (SVM con kernel RBF, Random Forest, k-NN, LDA); provare la distanza di Mahalanobis regolarizzata sulle classi con almeno 20 esempi; recuperare le sequenze aggiornate su UniProtKB per verificare le annotazioni attuali dei casi atipici e impostare una cross-validation raggruppata per omologia di sequenza.

---

## 6. Riferimenti

1. **Horton, P., & Nakai, K. (1996).** *A Probabilistic Classification System for Predicting the Cellular Localization Sites of Proteins.* Proceedings of the 4th International Conference on Intelligent Systems for Molecular Biology (ISMB), pp. 109-115.
2. **Nakai, K. (1996).** *Ecoli* [Dataset]. UCI Machine Learning Repository (ID 39). <https://archive.ics.uci.edu/dataset/39/ecoli> (verificato il 29 dicembre 2026).
3. **Nakai, K., & Kanehisa, M. (1991).** *Expert system for predicting protein localization sites in Gram-negative bacteria.* Proteins: Structure, Function, and Genetics, 11(2), 95-110.
4. **The UniProt Consortium (SWISS-PROT).** *UniProt: the Universal Protein Knowledgebase* (fonte degli identificativi `seq_name` e delle annotazioni di localizzazione documentate in `data/raw/ecoli.names`). <https://www.uniprot.org/>
5. **Pedregosa, F., et al. (2011).** *Scikit-learn: Machine Learning in Python.* Journal of Machine Learning Research, 12, 2825-2830.
6. **Virtanen, P., et al. (2020).** *SciPy 1.0: fundamental algorithms for scientific computing in Python.* Nature Methods, 17, 261-272.
7. **Holm, S. (1979).** *A simple sequentially rejective multiple test procedure.* Scandinavian Journal of Statistics, 6(2), 65-70.
