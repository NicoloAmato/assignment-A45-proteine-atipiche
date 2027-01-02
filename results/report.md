# Identificazione di proteine atipiche nel dataset UCI Ecoli
*Relazione tra distanza dal centroide, direzione dello scostamento ed errori di classificazione nella localizzazione subcellulare di Escherichia coli.*

**Codice traccia:** A45 (Identificazione di proteine atipiche) | **Dataset:** UCI Ecoli (N = 336, SHA-256 verificato il 29/12/2026)  
**Repository GitHub:** <https://github.com/NicoloAmato/assignment-A45-proteine-atipiche>

| Partecipante | Matricola | Partecipante | Matricola |
| --- | --- | --- | --- |
| Nicolò Amato | NF22500271 | Simone Fausto | NF22500299 |
| Flavio de Simone | NF22500274 | Niccolò Tancredi | NF22500261 |

---

## 1. Introduzione

In *Escherichia coli*, batterio Gram-negativo dotato di doppia membrana, le proteine vengono sintetizzate nel citoplasma e poi indirizzate verso diversi compartimenti (citoplasma, membrana interna, spazio periplasmico, membrana esterna e lipoproteine di membrana) grazie a segnali specifici presenti nella sequenza amminoacidica. Tra i segnali più informativi ci sono i peptidi segnale all'estremità N-terminale (scindibili o non scindibili), i segmenti idrofobici transmembrana, i motivi consenso delle lipoproteine e la composizione amminoacidica complessiva.

La predizione automatica del compartimento cellulare in *E. coli* è un problema classico della bioinformatica, affrontato già negli anni Novanta con sistemi esperti a regole e modelli probabilistici (Nakai & Kanehisa, 1991; Horton & Nakai, 1996). Questi studi mostrano che sette descrittori ricavati dalla sequenza permettono di superare l'80% di accuratezza, ma lasciano comunque una quota di errori su proteine con profilo distante da quello tipico del proprio compartimento.

> **Domanda di ricerca, unità di analisi e ipotesi (Traccia A45)**  
> **Domanda:** *Le proteine lontane dal centro della propria classe sono più difficili da classificare?*  
> **Unità di analisi:** singola proteina di *E. coli*, identificata in modo univoco dal codice `seq_name` di SWISS-PROT.  
> **Ipotesi di lavoro ($H_1$):** nello spazio standardizzato dei descrittori, la probabilità di errore di un classificatore cresce all'aumentare della distanza euclidea dal centroide della classe vera stimato sul training, e questo andamento resta visibile anche all'interno delle singole classi.  
> **Ipotesi nulla ($H_0$):** il tasso di errore non dipende dalla distanza dal centroide, oppure il trend globale scompare quando si controlla per la classe di appartenenza.  
> **Criteri stabiliti a priori:** riterremo i dati coerenti con $H_1$ se il tasso di errore cresce dal primo al quinto quintile di distanza (`Q1-Q5`), se le proteine classificate in modo errato hanno distanza mediana superiore alle corrette (ROC-AUC $> 0.5$) e se l'associazione resta positiva a parità di classe (Odds Ratio aggiustato $> 1$ con IC 95% interamente sopra 1). Una curva piatta, una ROC-AUC vicina a 0.5 o la scomparsa dell'effetto dentro le singole classi indebolirebbero l'ipotesi, indicando un semplice confondimento tra compartimenti.

---

## 2. Dataset ed Analisi Esplorativa (EDA)

L'analisi usa il dataset completo **UCI Ecoli** (UCI Machine Learning Repository, ID 39; Horton & Nakai, 1996; rilascio settembre 1996; integrità verificata il 29 dicembre 2026 tramite SHA-256 `008bd8fb...ba1d`). Il file `ecoli.data` contiene **336 proteine**, senza valori mancanti, senza identificativi `seq_name` duplicati e senza vettori numerici identici tra proteine distinte (controlli automatici in `src/data_loader.py`). Le annotazioni di localizzazione e i codici `seq_name` provengono da SWISS-PROT (oggi UniProtKB/Swiss-Prot) e vengono mantenuti in tutte le tabelle per poter ispezionare i singoli casi e riconoscere eventuali famiglie o complessi proteici.

**Tabella 1.** *Statistiche descrittive dei 7 descrittori nel dataset UCI Ecoli (N = 336).*

| Var. | Tipo | Significato | Min-Max | Media ± DS | Mediana (IQR) | Note esplorative |
| --- | --- | --- | --- | --- | --- | --- |
| `mcg` | Cont. | Riconoscimento sequenza segnale (McGeoch) | 0.00-0.89 | 0.50 ± 0.19 | 0.50 (0.32) | 78 valori distinti |
| `gvh` | Cont. | Riconoscimento sequenza segnale (von Heijne) | 0.16-1.00 | 0.50 ± 0.15 | 0.47 (0.17) | 63 valori distinti |
| `lip` | Bin. | Motivo consenso per lipoproteine | 0.48-1.00 | 0.50 ± 0.09 | 0.48 (0.00) | `1.00` solo in 10/336 proteine |
| `chg` | Bin. | Carica N-terminale in lipoproteine predette | 0.50-1.00 | 0.50 ± 0.03 | 0.50 (0.00) | `1.00` solo su `NLPA_ECOLI` |
| `aac` | Cont. | Composizione amminoacidica (`om` vs `pp`) | 0.00-0.88 | 0.50 ± 0.12 | 0.50 (0.15) | 59 valori distinti |
| `alm1` | Cont. | Punteggio ALOM per tratti transmembrana | 0.03-1.00 | 0.50 ± 0.22 | 0.46 (0.38) | 82 valori distinti |
| `alm2` | Cont. | ALOM esclusi peptidi segnale scindibili | 0.00-0.99 | 0.50 ± 0.21 | 0.43 (0.36) | 77 valori distinti, correlata ad `alm1` |

Le 8 classi di localizzazione sono molto sbilanciate (Tabella 2 e Figura 1). Cinque compartimenti (`cp`, `im`, `pp`, `imU`, `om`) hanno almeno 20 proteine, uno (`omL`) ne conta 5 e gli ultimi due (`imS` e `imL`) soltanto 2 ciascuno.

**Tabella 2.** *Distribuzione delle 8 classi nel dataset completo (N = 336) e criteri di inclusione nella 5-fold CV.*

| Classe | Localizzazione cellulare | n | Quota | Stato (5-fold CV) | Ruolo nell'analisi |
| --- | --- | ---: | ---: | --- | --- |
| `cp` | Citoplasma | 143 | 42.6% | Sufficiente ($n \ge 10$) | Curva principale + intra-classe |
| `im` | Membrana interna senza sequenza segnale | 77 | 22.9% | Sufficiente ($n \ge 10$) | Curva principale + intra-classe |
| `pp` | Periplasma | 52 | 15.5% | Sufficiente ($n \ge 10$) | Curva principale + intra-classe |
| `imU` | Membrana interna, segnale non scindibile | 35 | 10.4% | Sufficiente ($n \ge 10$) | Curva principale + intra-classe |
| `om` | Membrana esterna | 20 | 6.0% | Sufficiente ($n \ge 10$) | Curva principale + intra-classe |
| `omL` | Lipoproteina di membrana esterna | 5 | 1.5% | Al limite ($5 \le n < 10$) | Curva principale ($N=332$) + controllo |
| `imS` | Membrana interna, segnale scindibile | 2 | 0.6% | Insufficiente ($n < 5$) | Audit separato |
| `imL` | Lipoproteina di membrana interna | 2 | 0.6% | Insufficiente ($n < 5$) | Audit separato |

![Distribuzione delle classi nel dataset UCI Ecoli](figures/fig1_class_distribution.png)  
*Figura 1. Frequenza delle 8 classi nel dataset completo (N = 336), con le soglie n = 5 (minimo per una 5-fold CV) e n = 10 (analisi stratificata intra-classe).*

Per impostare il protocollo sperimentale abbiamo analizzato anche le correlazioni tra descrittori e i profili medi nei cinque compartimenti principali (Figura 2). La matrice di correlazione di Pearson (Figura 2a) mostra una forte correlazione tra `alm1` e `alm2` ($r = 0.809$) e correlazioni moderate tra `mcg` e `gvh` ($r = 0.455$), `mcg` e `alm1` ($r = 0.397$) e tra le due variabili binarie `lip` e `chg` ($r = 0.312$). Dai profili standardizzati per classe (Figura 2b) emerge chiaramente perché alcuni compartimenti siano facili da separare (`cp` resta sotto la media su tutte le variabili continue; `om` si stacca su `aac`), mentre `im` e `imU` sono quasi sovrapposti su `gvh`, `aac`, `alm1` e `alm2` e si differenziano quasi soltanto su `mcg`.

![Analisi esplorativa dei descrittori: correlazioni e profili per compartimento](figures/fig2_eda_features.png)  
*Figura 2. Esplorazione dei descrittori: (a) correlazione di Pearson tra le 7 variabili (N = 336); (b) profili medi standardizzati (z-score) delle 5 variabili continue nei 5 compartimenti con n >= 10.*

Dall'analisi esplorativa derivano quattro accorgimenti operativi per gli esperimenti:

1. **`chg` quasi costante:** vale `1.00` solo su `NLPA_ECOLI`. Nel fold in cui questa proteina finisce in validazione la varianza sul training è zero, quindi lo scaling deve gestire le colonne costanti senza produrre divisioni per zero.
2. **Peso delle binarie rare nella distanza euclidea:** dopo standardizzazione, `lip = 1.00` genera uno scostamento vicino a $+6$ su una sola coordinata. Serve un controllo sulle sole 5 variabili continue per verificare che il risultato non dipenda soltanto da `lip` e `chg`.
3. **Classi con 2 esempi (`imS`, `imL`):** in una 5-fold CV il centroide di training coincide con una singola proteina ($n_{\text{train}} = 1$). Per rispettare il campione completo richiesto dalla traccia senza distorcere i quantili di distanza, il fit primario utilizza tutte le 336 proteine, mentre la curva principale valuta le **332 proteine** delle 6 classi con $n \ge 5$, affiancata da controlli fittati direttamente sulle 6 classi valutabili, senza `omL` ($N = 327$), e sul dataset completo ($N = 336$).
4. **Sovrapposizione tra `im` e `imU`:** data la vicinanza dei profili medi e lo sbilanciamento tra le due classi (77 contro 35), è utile aggiungere un controllo diagnostico con `class_weight="balanced"` per valutare quanto i prior di classe pesino sugli errori in prossimità del centroide.

---

## 3. Materiali e Metodi

### 3.1 Preprocessing e validazione senza data leakage
L'esperimento principale impiega una **cross-validation stratificata a 5 fold** (`StratifiedKFold`, `n_splits=5`, `shuffle=True`, `random_state=42`) sull'intero dataset ($N = 336$). Ogni trasformazione viene stimata solo sul training di ciascun fold, senza accedere né alle feature né alle etichette di validazione (proprietà verificata dai test automatici in `tests/test_pipeline.py`):

1. **Standardizzazione (`SafeStandardScaler`):** media e deviazione standard sono stimate solo su `X_train`. Quando una colonna ha deviazione standard nulla nel training (come `chg` nel fold 2), la scala viene fissata a `1.0`.
2. **Centroidi di classe:** il baricentro $\mu_c^{(\text{train})}$ di ogni classe viene calcolato esclusivamente su `(Z_train, y_train)`.
3. **Addestramento:** il classificatore viene addestrato su `(Z_train, y_train)`.
4. **Predizione cieca:** il modello produce classi predette e probabilità su `Z_val` senza ricevere `y_val`.
5. **Analisi a posteriori:** solo dopo la predizione entra `y_val` per calcolare la distanza euclidea dal centroide della classe vera $d_i = \|z_i - \mu_{y_i}^{(\text{train})}\|_2$ (in unità $z$-score) e registrare l'esito binario (corretta o errata).

### 3.2 Disegno sperimentale e varianti di controllo
Per escludere che il gradiente errore/distanza sia un artefatto di un classificatore basato direttamente sulla stessa distanza euclidea, confrontiamo un classificatore lineare semplice con il *Nearest Centroid* e variamo un fattore alla volta:

* **Condizione primaria (`logreg`):** regressione logistica multinomiale con regolarizzazione L2 unitaria (`solver=lbfgs`, `max_iter=1000`, `class_weight=None`, `random_state=42`), addestrata su tutte le 8 classi ($N = 336$) e valutata nella curva principale sulle 6 classi con $n \ge 5$ ($N = 332$). La regolarizzazione L2 viene mantenuta al valore standard unitario senza tuning interno per evitare adattamento su un campione ridotto e rimanere aderenti alla richiesta di un classificatore semplice.
* **Confronto 8 classi vs 6 classi e benchmark geometrico (`nearest_centroid`):** quando il *Nearest Centroid* euclideo o una regressione logistica bilanciata vengono addestrati su tutte le 8 classi, i pochissimi esempi di `imS` e `imL` (1 o 2 in training) generano regioni instabili che catturano falsi positivi dalle altre classi. Per mantenere trasparente il confronto a singolo fattore riportiamo in Tabella 5 sia il fit su tutte le 8 classi ($N = 336$, valutato su $N = 332$) sia il fit diretto sulle 6 classi valutabili ($N = 332$) per `logreg`, `logreg_balanced` e `nearest_centroid`.
* **Altre varianti controllate:** rimozione della sola `chg` (6 feature); uso delle sole 5 feature continue (`mcg`, `gvh`, `aac`, `alm1`, `alm2`); esclusione della classe al limite `omL` ($N = 327$); valutazione sull'intero dataset incluse `imS` e `imL` ($N = 336$); ripetizione su **20 partizioni 5-fold** (`RepeatedStratifiedKFold`, 100 fold totali, `random_state=42`) per stimare media e deviazione standard delle metriche al variare dello split.

### 3.3 Metriche e test statistici
In presenza di forte sbilanciamento tra classi, le prestazioni predittive vengono valutate tramite **Balanced Accuracy** e **Macro-F1**, insieme all'accuratezza out-of-fold. La F1 per singola classe in Tabella 4 è calcolata sulle predizioni complete a 8 classi ($N = 336$), così da includere nel denominatore della precisione anche eventuali falsi positivi provenienti da `imS` e `imL`.

L'associazione tra distanza dal centroide ed errore viene misurata con:

* tassi di errore per quintili (`Q1-Q5`) e decili (`D1-D10`) di distanza con **intervalli di confidenza di Wilson al 95%** (Wilson, 1927);
* **test U di Mann-Whitney** bilaterale tra le distanze degli errori e delle predizioni corrette (Mann & Whitney, 1947), affiancato dalla **ROC-AUC** della distanza come indicatore di errore (si ricorda che Mann-Whitney $U$, *rank-biserial* $r$ e ROC-AUC sono trasformazioni esatte della stessa statistica d'ordine, con $\text{AUC} = (r + 1)/2$) e dalla correlazione di **Spearman $\rho$**;
* **regressione logistica** univariata e **aggiustata per la classe vera** (Odds Ratio per incremento di 1 unità $z$ di distanza, con IC 95%). Per evitare separazione completa nelle dummy di classe, il modello aggiustato include solo le classi con esiti misti (`cp`, `im`, `imU`, `om`, `pp`; $N = 327$, tranne sulle 5 feature continue dove anche `omL` registra un errore e porta il campione a $N = 332$);
* correzione per confronti multipli di **Holm-Bonferroni** ($\alpha = 0.05$; Holm, 1979) sui 5 test di Mann-Whitney U eseguiti dentro le classi sufficienti ($n \ge 10$).

I p-value e gli intervalli di confidenza calcolati sulle predizioni out-of-fold assumono osservazioni indipendenti. Poiché i fold condividono la maggior parte del training e il dataset include proteine appartenenti agli stessi complessi, questi p-value vanno letti come indicativi e lievemente ottimistici; per quantificare la variabilità allo split affianchiamo quindi le stime media ± DS sulle 20 ripetizioni.

---

## 4. Risultati

### 4.1 Prestazioni complessive e curva errore/distanza (N = 332)
Nel protocollo primario (fit su 8 classi, valutazione sulle 6 classi con $n \ge 5$, $N = 332$), la regressione logistica raggiunge un'**accuratezza out-of-fold dell'88.25%** (293 corrette, 39 errori), una **Balanced Accuracy dell'85.85%** e una **Macro-F1 di 0.854**, senza mai predire `imS` o `imL` sulle 332 proteine valutabili. Sull'intero dataset ($N = 336$), l'accuratezza resta all'87.20% (43 errori), mentre Balanced Accuracy (64.38%) e Macro-F1 (0.628) calano nettamente perché `imS` e `imL` hanno F1 pari a 0.000.

Il confronto tra fit a 8 classi e fit a 6 classi chiarisce bene l'effetto delle classi da 2 esemplari. Quando il *Nearest Centroid* viene addestrato su tutte le 8 classi, commette 52 errori sulle 332 proteine valutabili (Accuratezza 84.34%, Balanced Accuracy 84.29%, Macro-F1 0.813), ma **11 di questi 52 errori (21.2%) sono falsi positivi assegnati alla classe esclusa `imS`** (6 `im`, 2 `imU`, 2 `pp`, 1 `om`), il cui centroide di training dipende da 1 o 2 proteine. Un comportamento analogo compare in `logreg_balanced` fittata su 8 classi, che produce 14 predizioni fuori dominio verso `imS`/`imL` (Accuratezza 85.84%, 47 errori) perché il ribilanciamento amplifica di circa 40 volte il peso del singolo esempio di training. Rimuovendo le due classi non stimabili anche dal fit ($N = 332$, 6 classi), il *Nearest Centroid* sale all'86.45% di accuratezza (45 errori, 0 predizioni fuori dominio), arriva all'**87.25%** di Balanced Accuracy (Macro-F1 0.827) e mantiene un gradiente errore/distanza ancora più ripido.

Ordinando le 332 osservazioni per distanza crescente dal centroide della classe vera, gli errori si concentrano nella coda destra (Figura 3 e Tabella 3).

![Curva errore/distanza sul dataset UCI Ecoli](figures/fig3_error_distance_curve.png)  
*Figura 3. Curva errore/distanza out-of-fold (5-fold CV, N = 332): (a) tasso di errore per quintili di distanza (unità z) per la regressione logistica primaria (fit su 8 classi) e per il nearest centroid fittato sulle 6 classi valutabili, con IC Wilson al 95%; (b) risoluzione per decili e curva logistica stimata con banda IC 95%; (c) distribuzione delle distanze tra predizioni corrette ed errate.*

**Tabella 3.** *Tasso di errore per quintili di distanza dal centroide vero (N = 332; intervalli in unità z-score). Il benchmark Nearest Centroid è riportato sul fit a 6 classi valutabili per evitare falsi positivi verso `imS`/`imL` (il confronto sullo stesso split a 6 classi è in Tabella 5).*

| Quintile | Intervallo d (z) | Mediana d | n | Errori LogReg | Tasso LogReg | IC 95% Wilson | Nearest Centroid (6 cl.) |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: |
| Q1 (tipiche) | [0.21, 0.87] | 0.73 | 67 | 4 | 6.0% | [2.3%, 14.4%] | 0.0% |
| Q2 | [0.87, 1.07] | 0.97 | 66 | 2 | 3.0% | [0.8%, 10.4%] | 1.5% |
| Q3 | [1.07, 1.34] | 1.21 | 66 | 2 | 3.0% | [0.8%, 10.4%] | 6.1% |
| Q4 | [1.34, 1.71] | 1.48 | 66 | 7 | 10.6% | [5.2%, 20.3%] | 13.6% |
| Q5 (atipiche) | [1.72, 6.42] | 2.11 | 67 | 24 | 35.8% | [25.4%, 47.8%] | 46.3% |

Nei primi tre quintili (60% delle proteine più vicine al centroide) il tasso di errore della regressione logistica resta tra il 3.0% e il 6.0%. In Q4 sale al 10.6% e in Q5 raggiunge il **35.8%**, raccogliendo **24 dei 39 errori complessivi (61.5%)**. Sui decili (`D1-D10`) il cambio di pendenza è ancora più visibile: l'errore oscilla tra 0.0% (`D4`, `D5`) e 6.1% fino a `D7`, poi sale al 15.2% in `D8`, al 30.3% in `D9` e al **41.2% in D10** (14 errori su 34 proteine, $d \in [2.11, 6.42]$). In Figura 3b si nota anche che oltre $d \approx 3$ la banda di confidenza si allarga molto e la curva logistica lineare in $d$ tende a sovrastimare il rischio reale nella coda estrema (dove tra i 12 casi più distanti l'errore osservato è 50%, perché conta la direzione dello scostamento e non solo la sua ampiezza).

La distanza mediana è **1.15** (IQR 0.58) per le predizioni corrette contro **1.87** (IQR 0.78) per gli errori (Mann-Whitney $U = 8772$, $p = 5.62 \times 10^{-8}$; ROC-AUC = **0.768**, pari a *rank-biserial* $r = 0.535$; Spearman $\rho = 0.299$, $p = 2.92 \times 10^{-8}$). Nella regressione logistica univariata, ogni unità in più di distanza corrisponde a un Odds Ratio di 3.20 (IC 95% $[2.00, 5.09]$, $p = 1.03 \times 10^{-6}$). Sul *Nearest Centroid* a 6 classi la progressione va dallo 0.0% in Q1 al 46.3% in Q5 (ROC-AUC = 0.879, $p = 3.09 \times 10^{-16}$).

### 4.2 Controllo intra-classe e verifiche di sensibilità
Per verificare che la curva non rifletta solo differenze medie tra compartimenti (classi insieme più disperse e più difficili), abbiamo diviso ciascuna delle 5 classi sufficienti ($n \ge 10$) rispetto alla propria mediana interna di distanza (Figura 4a e Tabella 4).

![Controllo intra-classe e verifiche di sensibilità](figures/fig4_class_stratified_and_sensitivity.png)  
*Figura 4. (a) Tasso di errore nella metà tipica rispetto a quella atipica dentro ciascuna classe con n >= 10; (b) stabilità della curva per quintili tra pipeline primaria (7 feature), sole 5 feature continue e media su 20 ripetizioni di 5-fold CV.*

**Tabella 4.** *Analisi per singola classe (regressione logistica, 5-fold CV). La F1 di classe è calcolata su tutte le 336 predizioni OOF; i p-value sono corretti con Holm-Bonferroni (m = 5).*

| Classe | n | F1 (N=336) | Errore tot. | Med. d (OK / Err) | Metà tipica | Metà atipica | AUC | p grezzo | p (Holm) |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| `cp` | 143 | 0.962 | 2.8% (4) | 1.10 / 2.08 | 0.0% | 5.6% | 0.94 | $3.65 \times 10^{-4}$ | 0.0015 |
| `im` | 77 | 0.823 | 15.6% (12) | 1.29 / 1.99 | 5.1% | 26.3% | 0.76 | $4.46 \times 10^{-3}$ | 0.0105 |
| `pp` | 52 | 0.876 | 11.5% (6) | 1.12 / 2.38 | 0.0% | 23.1% | 0.92 | $2.64 \times 10^{-4}$ | 0.0013 |
| `imU` | 35 | 0.636 | 40.0% (14) | 1.00 / 1.39 | 33.3% | 47.1% | 0.60 | 0.321 | 0.321 |
| `om` | 20 | 0.895 | 15.0% (3) | 1.24 / 2.18 | 0.0% | 30.0% | 0.98 | $3.51 \times 10^{-3}$ | 0.0105 |

In tutti e cinque i compartimenti la metà più lontana dal centroide registra più errori. Dopo correzione di Holm-Bonferroni ($m = 5$), la differenza rimane significativa in 4 classi su 5 (`pp`, `cp`, `om`, `im`, tutte con $p_{\text{Holm}} \le 0.0105$). Solo in `imU` ($p_{\text{Holm}} = 0.321$) il test non raggiunge la significatività, perché la forte sovrapposizione con `im` (Figura 2b) produce un errore di fondo del 33.3% già nella metà tipica.

Controllando per la classe reale nella regressione logistica aggiustata (stimata sulle 5 classi con esiti misti, $N = 327$), ogni unità di distanza in più corrisponde a un **Odds Ratio di 4.13** (IC 95% $[2.25, 7.59]$, $p = 4.68 \times 10^{-6}$). Normalizzando la distanza rispetto alla mediana interna della propria classe la ROC-AUC resta 0.763 ($p = 9.96 \times 10^{-8}$).

La Tabella 5 e la Figura 4b confrontano la condizione primaria con tutte le varianti di controllo, riportando Balanced Accuracy, Macro-F1 e la variabilità (media ± DS) sulle 20 ripetizioni.

**Tabella 5.** *Confronto tra modello primario, benchmark geometrico e varianti di sensibilità (con Balanced Accuracy, Macro-F1 e variabilità su 20 ripetizioni).*

| Scenario sperimentale | N | Acc. (Err.) | Bal. Acc. | Macro-F1 | Q1 -> Q5 | ROC-AUC (d) | OR agg. [IC 95%] (a) |
| --- | ---: | --- | ---: | ---: | --- | ---: | --- |
| Primario (`logreg`, fit 8 cl., eval $n \ge 5$) | 332 | 88.25% (39) | 85.85% | 0.854 | 6.0% -> 35.8% | 0.768 | 4.13 [2.25, 7.59] |
| Primario fit 6 classi (`logreg`, $n \ge 5$) | 332 | 87.65% (41) | 84.44% | 0.843 | 4.5% -> 34.3% | 0.779 | 5.65 [2.90, 11.01] |
| Benchmark (`nearest_centroid`, fit 8 cl.) | 332 | 84.34% (52) | 84.29% | 0.813 | 1.5% -> 50.7% | 0.853 | 8.65 [4.24, 17.68] |
| Benchmark fit 6 classi (`nearest_centroid`) | 332 | 86.45% (45) | 87.25% | 0.827 | 0.0% -> 46.3% | 0.879 | 10.03 [4.67, 21.57] |
| `logreg` bilanciata (fit 8 cl., `balanced`) | 332 | 85.84% (47) | 84.74% | 0.847 | 3.0% -> 41.8% | 0.817 | 3.72 [2.15, 6.43] |
| `logreg` bilanciata (fit 6 cl., `balanced`) | 332 | 87.35% (42) | 87.01% | 0.846 | 1.5% -> 40.3% | 0.838 | 4.82 [2.65, 8.78] |
| Solo 5 feature continue (senza `lip`, `chg`) | 332 | 87.95% (40) | 76.54% | 0.786 | 4.5% -> 32.8% | 0.762 | 4.72 [2.53, 8.80] |
| Senza `chg` (6 feature, eval $n \ge 5$) | 332 | 88.25% (39) | 85.85% | 0.854 | 6.0% -> 35.8% | 0.768 | 4.13 [2.25, 7.59] |
| Stretto senza `omL` (eval $n \ge 10$) (b) | 327 | 88.07% (39) | 83.02% | 0.843 | 6.1% -> 36.4% | 0.768 | 4.13 [2.25, 7.59] |
| Dataset completo (incluse `imS`, `imL`) | 336 | 87.20% (43) | 64.38% | 0.628 | 5.9% -> 38.8% | 0.788 | 4.13 [2.25, 7.59] |
| 20 ripetizioni (100 fold, `logreg`) (c) | 332 | 88.48% ± 0.50% | 86.14% ± 0.63% | 0.860 ± 0.011 | 4.6% -> 35.4% | 0.795 ± 0.016 | $\rho = 0.348$ ($p < 10^{-10}$) |

*Nota (a): l'OR aggiustato per classe è stimato sulle classi con esiti misti per evitare separazione completa: `cp`, `im`, `imU`, `om`, `pp` ($N = 327$) in tutti gli scenari del fit primario, tranne sulle 5 feature continue dove anche `omL` commette un errore ($N = 332$). Nota (b): nello scenario stretto senza `omL` ($N = 327$) resta 1 predizione fuori dominio (`FHUE_ECOLI`, vera `om`, predetta `omL`). Nota (c): sulle 20 ripetizioni le metriche sono media ± DS calcolate per singola ripetizione ($N = 332$, errori medi 38.3 ± 1.7); il gradiente Q1 -> Q5 e Spearman $\rho$ ($p = 7.20 \times 10^{-11}$) sono calcolati sul tasso di errore medio per proteina.*

Tre indicazioni emergono dalla Tabella 5. Primo: sulle 20 ripetizioni la variabilità tra split è molto contenuta (Accuratezza 88.48% ± 0.50%, Balanced Accuracy 86.14% ± 0.63%, ROC-AUC 0.795 ± 0.016) e mostra che la partizione singola con `random_state = 42` (ROC-AUC 0.768) è persino leggermente conservativa. Secondo: rimuovere `lip` e `chg` (5 feature continue) lascia quasi invariate accuratezza (87.95%) e associazione errore/distanza (AUC = 0.762, OR = 4.72), ma fa scendere Balanced Accuracy (da 85.85% a 76.54%) e Macro-F1 (da 0.854 a 0.786) perché `omL` perde il suo marcatore principale. Terzo: l'uso di `class_weight="balanced"` sulle 6 classi valutabili riduce gli errori in Q1 dal 6.0% all'1.5% (1 solo errore su 67 proteine), alza la Balanced Accuracy all'87.01% e porta la ROC-AUC della distanza a 0.838.

### 4.3 Audit delle classi con numerosità insufficiente (`imS`, `imL`) e al limite (`omL`)
La Tabella 6 raccoglie le 9 proteine delle classi con meno di 10 osservazioni. Tutte e 4 le proteine di `imS` e `imL` vengono classificate in modo errato (100% di errore anche su 20 ripetizioni), poiché nel training resta un solo esemplare ($n_{\text{train}} = 1$). Su `CYOA_ECOLI` (`imL`) l'unico riferimento nel training è `NLPA_ECOLI`, cioè l'unica proteina del dataset con `chg = 1.00`: questo gonfia artificialmente la distanza ($d = 16.78$). Le 5 proteine `omL` formano invece un gruppo compatto con `lip = 1.00` e vengono classificate tutte correttamente (5 su 5; F1 = 0.833 su $N = 336$ perché `NLPA_ECOLI` viene assegnata a `omL`).

**Tabella 6.** *Dettaglio delle classi al limite (`omL`) e con numerosità insufficiente (`imL`, `imS`) in 5-fold CV e su 20 ripetizioni.*

| Classe | Stato | Proteina (`seq_name`) | n_train | Pred. | Esito | d(vera) | lip | chg | Err. 20x5 |
| --- | --- | --- | ---: | --- | --- | ---: | ---: | ---: | ---: |
| `omL` | Al limite | `MULI_ECOLI` | 4 | `omL` | Corretta | 2.26 | 1.00 | 0.50 | 0% |
| `omL` | Al limite | `NLPB_ECOLI` | 4 | `omL` | Corretta | 0.87 | 1.00 | 0.50 | 0% |
| `omL` | Al limite | `NLPE_ECOLI` | 4 | `omL` | Corretta | 0.70 | 1.00 | 0.50 | 0% |
| `omL` | Al limite | `PAL_ECOLI` | 4 | `omL` | Corretta | 1.39 | 1.00 | 0.50 | 0% |
| `omL` | Al limite | `SLP_ECOLI` | 4 | `omL` | Corretta | 0.87 | 1.00 | 0.50 | 0% |
| `imL` | Insuff. | `CYOA_ECOLI` | 1 | `imU` | Errata | 16.78 | 1.00 | 0.50 | 100% |
| `imL` | Insuff. | `NLPA_ECOLI` | 1 | `omL` | Errata | 3.41 | 1.00 | 1.00 | 100% |
| `imS` | Insuff. | `ATKC_ECOLI` | 1 | `pp` | Errata | 2.61 | 0.48 | 0.50 | 100% |
| `imS` | Insuff. | `NFRB_ECOLI` | 1 | `im` | Errata | 2.67 | 0.48 | 0.50 | 100% |

### 4.4 Analisi dei 12 casi più atipici e degli errori a bassa distanza
L'ispezione delle 12 proteine più lontane dal proprio centroide (Figura 5 e Tabella 7) chiarisce perché una grande distanza aumenti il rischio di errore senza renderlo automatico.

![Profilo degli scostamenti per le 12 proteine più atipiche](figures/fig5_atypical_cases_profile.png)  
*Figura 5. Scostamenti standardizzati rispetto al centroide della classe vera per le 12 proteine più atipiche (N = 332). L'asterisco indica le proteine classificate in modo errato nella 5-fold CV primaria.*

**Tabella 7.** *Le 12 proteine più lontane dal proprio centroide (N = 332), con distanza dalla classe vera e predetta, tasso d'errore su 20 ripetizioni e scostamenti principali (con valore grezzo tra parentesi).*

| Proteina | Vera | Pred. | Esito | d(vera) | d(pred) | Err. 20x5 | Scostamenti principali (Δz) |
| --- | --- | --- | --- | ---: | ---: | ---: | --- |
| `FHUE_ECOLI` | `om` | `omL` | Errata | 6.42 | 2.90 | 80% | `lip`: +6.27 (1.00); `alm2`: +1.11 (0.52) |
| `MCP3_ECOLI` | `im` | `imU` | Errata | 6.32 | 6.09 | 90% | `lip`: +6.27 (1.00); `mcg`: +0.66 (0.60) |
| `RHAT_ECOLI` | `imU` | `im` | Errata | 6.10 | 5.85 | 100% | `lip`: +5.89 (1.00); `mcg`: -1.24 (0.49) |
| `TONB_ECOLI` | `imU` | `cp` | Errata | 5.10 | 3.71 | 100% | `aac`: -4.42 (0.06); `alm2`: -2.02 (0.33) |
| `TOLA_ECOLI` | `im` | `im` | Corretta | 4.92 | 4.92 | 55% | `aac`: -4.44 (0.00); `alm2`: -1.96 (0.32) |
| `FTSQ_ECOLI` | `im` | `im` | Corretta | 3.41 | 3.41 | 0% | `alm2`: -2.51 (0.21); `mcg`: -2.03 (0.10) |
| `FTSN_ECOLI` | `im` | `im` | Corretta | 3.37 | 3.37 | 0% | `mcg`: -2.51 (0.00); `aac`: -1.68 (0.35) |
| `MSBB_ECOLI` | `im` | `cp` | Errata | 3.19 | 1.75 | 100% | `mcg`: -1.71 (0.16); `alm1`: -1.71 (0.39); `aac`: -1.68 (0.33) |
| `CSPA_ECOLI` | `cp` | `cp` | Corretta | 3.12 | 3.12 | 0% | `aac`: +2.30 (0.73); `alm1`: -1.22 (0.05); `alm2`: -1.21 (0.14) |
| `SPEA_ECOLI` | `pp` | `cp` | Errata | 3.04 | 0.89 | 100% | `gvh`: -2.16 (0.39); `mcg`: -1.91 (0.29) |
| `FTSL_ECOLI` | `im` | `im` | Corretta | 3.02 | 3.02 | 0% | `alm2`: -2.67 (0.17); `aac`: -1.21 (0.38) |
| `EXBD_ECOLI` | `im` | `im` | Corretta | 2.99 | 2.99 | 10% | `alm2`: -2.44 (0.23); `aac`: -1.59 (0.36) |

I 12 profili si distribuiscono in tre situazioni chiare, leggibili anche in chiave biologica tramite le annotazioni UniProtKB/Swiss-Prot:

* **Falso segnale lipoproteico (`lip = 1.00`, 80-100% errori):** `FHUE_ECOLI` (recettore di membrana esterna per siderofori), `MCP3_ECOLI` e `RHAT_ECOLI` presentano `lip = 1.00` pur non essendo lipoproteine. `FHUE_ECOLI` finisce così molto più vicina al centroide `omL` ($d_{\text{pred}} = 2.90$ contro $6.42$), mentre le altre due vengono confuse tra `im` e `imU`.
* **Scostamento continuo verso un altro compartimento (55-100% errori):** `TONB_ECOLI` e `TOLA_ECOLI` (proteine dei sistemi TonB-ExbB-ExbD e Tol-Pal) sono ancorate alla membrana interna tramite un solo tratto N-terminale, ma possiedono estesi domini periplasmici ricchi di prolina e residui polari; ciò abbatte `aac` (0.06 e 0.00) e `alm2`, spostandole verso `cp` o sul confine decisionale (`TOLA_ECOLI` ha il 55% di errore sulle 20 ripetizioni). In modo analogo, `MSBB_ECOLI` (`im`) e `SPEA_ECOLI` (arginina decarbossilasi biosintetica, annotata in `pp` nel 1996 ma priva di un peptide segnale canonico) mostrano punteggi di segnale o transmembrana bassi e cadono vicino al centroide citoplasmatico `cp` ($d_{\text{pred}} = 1.75$ e $0.89$).
* **Atipicità in direzione non contesa (0-10% errori):** `CSPA_ECOLI` (*Cold Shock Protein A*, piccola proteina citoplasmatica di risposta allo shock termico) ha un `aac` molto alto (+2.30), ma `alm1` e `alm2` bassissimi (-1.22), quindi si allontana ancora di più dai compartimenti di membrana. Analogamente, `FTSQ_ECOLI`, `FTSN_ECOLI` e `FTSL_ECOLI` sono proteine di membrana interna **bitopiche** del divisoma (una singola elica transmembrana e un ampio dominio periplasmico), così come `EXBD_ECOLI`: il loro `alm2` risulta molto più basso della media delle proteine `im` politopiche, ma il profilo complessivo non invade le regioni degli altri compartimenti e il modello le riconosce quasi sempre correttamente.

All'estremo opposto, in Q1 ($d \in [0.21, 0.87]$) la regressione logistica commette 4 errori su 67 proteine (6.0%): `CAIT_ECOLI`, `DMSC_ECOLI`, `DPPB_ECOLI` e `KUP_ECOLI`, tutte di classe `imU` ma predette come `im`. In tutti e quattro i casi la distanza dal centroide `imU` è inferiore a quella dal centroide `im` (margine geometrico positivo), ma la maggiore frequenza di `im` (77 contro 35) sposta il confine della regressione logistica non pesata verso `im`. Lo confermano sia il controllo `class_weight="balanced"` su 6 classi (errori in Q1 da 4 a 1, 1.5%), sia il *Nearest Centroid* su 6 classi (0 errori in Q1).

---

## 5. Discussione

**Risposta alla domanda e interpretazione.** I dati confermano l'ipotesi $H_1$: nel dataset UCI Ecoli le proteine distanti dal centroide della propria classe sono effettivamente più difficili da classificare. Il gradiente compare sia sull'intero campione valutabile (errore dal 6.0% in Q1 al 35.8% in Q5, ROC-AUC = 0.768; su 20 ripetizioni ROC-AUC = 0.795 ± 0.016) sia all'interno delle singole classi ben rappresentate (OR aggiustato = 4.13, 4 classi su 5 significative dopo Holm-Bonferroni), e resta stabile rimuovendo `lip`/`chg`, escludendo `omL` o bilanciando i pesi di classe.

Occorre però tenere distinta l'**associazione statistica** (e la sua utilità come segnale di rischio d'errore) da un **nesso causale**. Essere lontani dal centroide non causa automaticamente un errore: aumenta piuttosto la probabilità di cadere in regioni di confine contese tra compartimenti. Come mostrano `CSPA_ECOLI` e le proteine bitopiche `FTSQ`/`FTSN`/`FTSL`, a parità di distanza è la direzione dello scostamento rispetto alle classi vicine a decidere se la proteina resta ben separabile o viene confusa.

**Limiti e spiegazioni alternative.** Vanno tenuti presenti quattro limiti principali:

1. **Proteine biologicamente correlate:** dagli identificativi SWISS-PROT si riconoscono membri degli stessi complessi o famiglie (`FTSQ`/`FTSN`/`FTSL`, `TONB`/`EXBD`/`TOLA`, `NLPA`/`NLPB`/`NLPE`). Poiché il dataset UCI non include le sequenze amminoacidiche né i cluster di omologia, una 5-fold CV stratificata standard può separare proteine correlate tra training e validazione, rendendo prestazioni e p-value OOF lievemente ottimistici.
2. **Distanza euclidea su feature correlate:** la Figura 2a mostra correlazioni marcate (`alm1`-`alm2` $r = 0.809$, `mcg`-`gvh` $r = 0.455$). La distanza euclidea pesa ugualmente tutte le coordinate standardizzate e di fatto attribuisce peso doppio all'informazione ALOM; sulle classi più numerose una distanza di Mahalanobis regolarizzata rappresenterebbe meglio la forma ellissoidale delle classi.
3. **Dimensione del campione e origine storica del dataset:** con 336 proteine complessive, le classi da 2 esemplari (`imS`, `imL`) non sono stimabili in 5-fold CV e, se incluse nel fit di classificatori basati sulla distanza o con pesi bilanciati, introducono falsi positivi anche sulle altre classi (11 nel *Nearest Centroid* e 14 in `logreg_balanced` su 8 classi). Inoltre i descrittori risalgono al 1996: alcuni falsi segnali (`lip = 1.00`) o casi come `SPEA_ECOLI` possono riflettere limiti dei predittori dell'epoca o annotazioni poi aggiornate, e non vanno presi come conclusioni biologiche definitive.
4. **Famiglia di modelli:** come richiesto dalla traccia ci siamo concentrati su modelli semplici (lineari e geometrici). Classificatori non lineari potrebbero tracciare un confine diverso tra `im` e `imU`, pur restando legati all'informazione contenuta nei 7 descrittori.

**Sviluppi futuri.** Il codice nel repository (`src/models.py`) è già predisposto per estendere il confronto ad altri modelli (SVM con kernel RBF, Random Forest, k-NN, LDA). Due passi successivi utili sarebbero l'uso di una distanza di Mahalanobis regolarizzata sulle classi con $n \ge 20$ e il recupero delle sequenze aggiornate su UniProtKB per controllare le annotazioni correnti dei casi atipici e impostare una cross-validation raggruppata per omologia di sequenza.

---

## 6. Riferimenti

1. **Horton, P., & Nakai, K. (1996).** *A Probabilistic Classification System for Predicting the Cellular Localization Sites of Proteins.* Proceedings of the 4th International Conference on Intelligent Systems for Molecular Biology (ISMB), pp. 109-115.
2. **Nakai, K. (1996).** *Ecoli* [Dataset]. UCI Machine Learning Repository (ID 39). <https://archive.ics.uci.edu/dataset/39/ecoli> (verificato il 29 dicembre 2026).
3. **Nakai, K., & Kanehisa, M. (1991).** *Expert system for predicting protein localization sites in Gram-negative bacteria.* Proteins: Structure, Function, and Genetics, 11(2), 95-110.
4. **The UniProt Consortium (SWISS-PROT).** *UniProt: the Universal Protein Knowledgebase* (fonte degli identificativi `seq_name` e delle annotazioni biologiche di localizzazione e topologia proteica). <https://www.uniprot.org/>
5. **Pedregosa, F., et al. (2011).** *Scikit-learn: Machine Learning in Python.* Journal of Machine Learning Research, 12, 2825-2830.
6. **Virtanen, P., et al. (2020).** *SciPy 1.0: fundamental algorithms for scientific computing in Python.* Nature Methods, 17, 261-272.
7. **Holm, S. (1979).** *A simple sequentially rejective multiple test procedure.* Scandinavian Journal of Statistics, 6(2), 65-70.
8. **Mann, H. B., & Whitney, D. R. (1947).** *On a test of whether one of two random variables is stochastically larger than the other.* Annals of Mathematical Statistics, 18(1), 50-60.
9. **Wilson, E. B. (1927).** *Probable inference, the law of succession, and statistical inference.* Journal of the American Statistical Association, 22(158), 209-212.
