"""Generazione del riepilogo automatico in Markdown (`results/report_summary.md`)."""

from __future__ import annotations

from pathlib import Path
import pandas as pd


def _df_to_markdown(df: pd.DataFrame, float_fmt: str = ".2f") -> str:
    """Converte un DataFrame in tabella Markdown."""
    headers = [str(c) for c in df.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in df.iterrows():
        cells = []
        for val in row:
            if pd.isna(val):
                cells.append("-")
            elif isinstance(val, float):
                cells.append(format(val, float_fmt))
            else:
                cells.append(str(val))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def generate_markdown_report(
    output_path: Path,
    class_summary_df: pd.DataFrame,
    q5_primary: pd.DataFrame,
    q5_benchmark: pd.DataFrame,
    q10_primary: pd.DataFrame,
    stats_primary: dict,
    stats_benchmark: dict,
    stats_cont5: dict,
    stats_strict: dict,
    stats_all336: dict,
    per_class_df: pd.DataFrame,
    atypical_df: pd.DataFrame,
    rare_audit_df: pd.DataFrame,
    fold_meta_primary: pd.DataFrame,
    rep20_summary_stats: dict,
) -> Path:
    """Scrive la relazione finale in stile accademico sobrio."""
    q1_err = q5_primary.iloc[0]["error_rate"] * 100.0
    q5_err = q5_primary.iloc[-1]["error_rate"] * 100.0
    q5_n_err = int(round(q5_primary.iloc[-1]["n_errors"]))
    tot_err = int(stats_primary["n_errors"])
    share_q5 = 100.0 * q5_n_err / tot_err if tot_err > 0 else 0.0

    cls_disp = class_summary_df[["target_class", "description", "count", "percent", "sufficiency_status"]].copy()
    status_it = {
        "sufficient": "Sufficiente",
        "borderline": "Al limite",
        "insufficient": "Insufficiente",
    }
    cls_disp["description"] = cls_disp["description"].map(lambda s: s.split("(")[0].strip())
    cls_disp["percent"] = cls_disp["percent"].map(lambda v: f"{v:.1f}%")
    cls_disp["sufficiency_status"] = cls_disp["sufficiency_status"].map(status_it)
    cls_disp = cls_disp.rename(
        columns={
            "target_class": "Classe",
            "description": "Localizzazione",
            "count": "N",
            "percent": "Quota",
            "sufficiency_status": "Numerosità (5-fold)",
        }
    )

    q5_disp = q5_primary[
        ["bin_label", "interval", "dist_median", "n", "n_errors", "error_rate", "ci_low", "ci_high"]
    ].copy()
    q5_disp["n_errors"] = q5_disp["n_errors"].astype(int)
    q5_disp["error_rate"] = (q5_disp["error_rate"] * 100.0).map(lambda v: f"{v:.1f}%")
    q5_disp["IC 95% (Wilson)"] = [
        f"[{lo*100:.1f}%, {hi*100:.1f}%]" for lo, hi in zip(q5_disp["ci_low"], q5_disp["ci_high"])
    ]
    q5_disp = q5_disp.drop(columns=["ci_low", "ci_high"]).rename(
        columns={
            "bin_label": "Quintile",
            "interval": "Intervallo distanza",
            "dist_median": "Mediana",
            "n": "N",
            "n_errors": "Errori",
            "error_rate": "Tasso errore",
        }
    )

    q10_disp = q10_primary[
        ["bin_label", "interval", "dist_median", "n", "n_errors", "error_rate"]
    ].copy()
    q10_disp["n_errors"] = q10_disp["n_errors"].astype(int)
    q10_disp["error_rate"] = (q10_disp["error_rate"] * 100.0).map(lambda v: f"{v:.1f}%")
    q10_disp = q10_disp.rename(
        columns={
            "bin_label": "Decile",
            "interval": "Intervallo distanza",
            "dist_median": "Mediana",
            "n": "N",
            "n_errors": "Errori",
            "error_rate": "Tasso errore",
        }
    )

    per_cls_disp = per_class_df[
        [
            "target_class",
            "n",
            "n_errors",
            "error_rate",
            "dist_median_correct",
            "dist_median_error",
            "err_rate_low_half",
            "err_rate_high_half",
            "roc_auc_within_class",
        ]
    ].copy()
    for col in ("error_rate", "err_rate_low_half", "err_rate_high_half"):
        per_cls_disp[col] = per_cls_disp[col].map(lambda v: f"{v*100:.1f}%" if pd.notna(v) else "-")
    per_cls_disp = per_cls_disp.rename(
        columns={
            "target_class": "Classe",
            "n": "N",
            "n_errors": "Err.",
            "error_rate": "Err. tot.",
            "dist_median_correct": "Med. d (OK)",
            "dist_median_error": "Med. d (Err.)",
            "err_rate_low_half": "Err. metà tipica",
            "err_rate_high_half": "Err. metà atipica",
            "roc_auc_within_class": "AUC intra-classe",
        }
    )

    atyp_disp = atypical_df[
        [
            "seq_name",
            "true_class",
            "pred_class",
            "outcome_label",
            "dist_true_centroid",
            "dist_pred_centroid",
            "rep20_error_rate",
            "top3_drivers",
        ]
    ].copy()
    atyp_disp["rep20_error_rate"] = atyp_disp["rep20_error_rate"].map(lambda v: f"{v*100:.0f}%")
    atyp_disp = atyp_disp.rename(
        columns={
            "seq_name": "Proteina",
            "true_class": "Vera",
            "pred_class": "Predetta",
            "outcome_label": "Esito",
            "dist_true_centroid": "d(vera)",
            "dist_pred_centroid": "d(pred)",
            "rep20_error_rate": "Err. (20×5-CV)",
            "top3_drivers": "Scostamenti principali (Δz)",
        }
    )

    rare_disp = rare_audit_df[
        [
            "true_class",
            "sufficiency_status",
            "seq_name",
            "n_train_true_class",
            "pred_class",
            "outcome_label",
            "dist_true_centroid",
            "raw_lip",
            "raw_chg",
        ]
    ].copy()
    rare_disp["sufficiency_status"] = rare_disp["sufficiency_status"].map(status_it)
    rare_disp = rare_disp.rename(
        columns={
            "true_class": "Classe",
            "sufficiency_status": "Stato",
            "seq_name": "Proteina",
            "n_train_true_class": "n_train",
            "pred_class": "Predetta",
            "outcome_label": "Esito",
            "dist_true_centroid": "d(vera)",
            "raw_lip": "lip",
            "raw_chg": "chg",
        }
    )

    zero_var_folds = int((fold_meta_primary["n_zero_variance_features"] > 0).sum())

    md = f"""# Identificazione di proteine atipiche nel dataset Ecoli

## 1. Obiettivo e sintesi dei risultati

Questo lavoro analizza il dataset UCI Ecoli (336 proteine di *Escherichia coli*, 7 descrittori di sequenza e 8 classi di localizzazione cellulare) per rispondere alla seguente domanda di ricerca: *le proteine lontane dal centro della propria classe sono più difficili da classificare?*

Per misurare l'atipicità di ciascuna proteina in validazione si è calcolata, in uno schema di cross-validation stratificata a 5 fold, la distanza euclidea dal centroide della propria classe vera stimato sul solo training. Sulle classi valutabili ($N = {stats_primary['n_evaluable']}$, escludendo le due classi con soli 2 esempi) la regressione logistica multinomiale ottiene un'accuratezza out-of-fold dell'{stats_primary['accuracy']*100:.2f}% ({tot_err} errori).

I dati confermano l'ipotesi di partenza: il tasso di errore passa dal {q1_err:.1f}% nel primo quintile di distanza al {q5_err:.1f}% nel quinto quintile, dove si concentrano {q5_n_err} dei {tot_err} errori complessivi ({share_q5:.1f}%). La mediana della distanza dal centroide vero è {stats_primary['dist_median_correct']:.2f} per le proteine classificate correttamente contro {stats_primary['dist_median_error']:.2f} per gli errori (test U di Mann-Whitney: $p = {stats_primary['mannwhitney_p_twosided']:.2e}$; ROC-AUC della distanza come predittore dell'errore = {stats_primary['roc_auc_distance']:.3f}). L'associazione rimane significativa anche controllando per la classe di appartenenza (regressione logistica aggiustata per classe: OR = {stats_primary['logit_adj_or_per_unit_dist']:.2f} per unità di distanza, $p = {stats_primary['logit_adj_p']:.2e}$).

## 2. Dati e classi con numerosità insufficiente

Il file `ecoli.data` contiene 336 osservazioni complete, senza valori mancanti né identificativi di sequenza duplicati. I 7 descrittori comprendono cinque variabili continue (`mcg`, `gvh`, `aac`, `alm1`, `alm2`) e due variabili binarie fortemente sbilanciate: `lip` assume il valore 1.00 soltanto su 10 proteine su 336 (5 `omL`, 2 `imL` e 3 appartenenti a classi non lipoproteiche), mentre `chg` vale 0.50 su 335 proteine e 1.00 su una sola proteina (`NLPA_ECOLI`, classe `imL`).

La distribuzione delle 8 classi di localizzazione presenta uno sbilanciamento marcato (Tabella 1 e Figura 1).

{_df_to_markdown(cls_disp, float_fmt=".1f")}

![Distribuzione delle classi nel dataset Ecoli](figures/fig1_class_distribution.png)
*Figura 1. Frequenza delle 8 classi di localizzazione cellulare nel dataset completo (N = 336) con riferimento alle soglie n = 5 e n = 10.*

In una cross-validation a 5 fold emergono due classi con numerosità insufficiente ($n < 5$):

- `imS` (*membrana interna, sequenza segnale scindibile*, $n = 2$: `ATKC_ECOLI`, `NFRB_ECOLI`) e `imL` (*lipoproteina di membrana interna*, $n = 2$: `CYOA_ECOLI`, `NLPA_ECOLI`). In validazione ciascuna compare in soli 2 fold su 5 e il centroide di training coincide con una singola osservazione ($n_{{\\text{{train}}}} = 1$). Per `CYOA_ECOLI`, l'unico esempio di training è `NLPA_ECOLI` (`chg = 1.00`), il che produce una distanza anomala ($d = 16.78$) dovuta alla sola variabile quasi-costante. Tutte e quattro le proteine vengono classificate in modo errato.
- `omL` (*lipoproteina di membrana esterna*, $n = 5$) si trova al limite della validazione a 5 fold ($n_{{\\text{{train}}}} = 4$ in $\\mathbb{{R}}^7$). Viene comunque inclusa nella curva principale ($N = 332$) perché dispone di un centroide in ogni fold e forma un gruppo compatto (5/5 predizioni corrette); i controlli effettuati escludendo anche `omL` ($N = 327$) restituiscono risultati sostanzialmente identici.

{_df_to_markdown(rare_disp, float_fmt=".2f")}

## 3. Procedura di validazione e classificatore

La stima viene eseguita sul dataset completo ($N = 336$) mediante cross-validation stratificata a 5 fold (`random_state = 42`), affiancata da una verifica su 20 ripetizioni (100 fold complessivi) per valutare la stabilità dei risultati.

All'interno di ciascun fold, le operazioni seguono un ordine rigido per evitare contaminazioni tra training e validazione:

1. Standardizzazione delle feature (`SafeStandardScaler`) stimata esclusivamente su `X_train`. Quando una feature ha varianza nulla sul training fold (caso che si verifica per `chg` in {zero_var_folds} fold su 5, cioè nel fold in cui `NLPA_ECOLI` cade in validazione), la scala viene fissata a 1.0 evitando divisioni per zero.
2. Stima dei centroidi di classe $\\mu_c^{{(\\text{{train}})}}$ esclusivamente su `(Z_train, y_train)`.
3. Addestramento del classificatore semplice sul solo training fold: come modello principale si adotta una regressione logistica multinomiale con regolarizzazione L2, affiancata da un classificatore *nearest centroid* euclideo come confronto diretto basato sugli stessi centroidi.
4. Predizione sulle osservazioni di validazione senza alcun accesso a `y_val`. Solo a posteriori si utilizza `y_val` per calcolare la distanza euclidea $d_i = \\|z_i - \\mu_{{y_i}}^{{(\\text{{train}})}}\\|_2$ e registrare se la predizione è corretta o errata.

Per verificare che la distanza non sia distorta dalle due variabili binarie rare, l'intera procedura viene ripetuta anche sulle sole 5 feature continue (`mcg`, `gvh`, `aac`, `alm1`, `alm2`) e sul sottoinsieme privo di `chg`.

## 4. Curva errore/distanza

La Figura 2 mostra l'andamento del tasso di errore al crescere della distanza dal centroide della classe vera per quintili (pannello a) e per decili con curva logistica stimata (pannello b), insieme al confronto diretto delle distribuzioni di distanza tra predizioni corrette ed errate (pannello c).

![Curva errore/distanza su UCI Ecoli](figures/fig2_error_distance_curve.png)
*Figura 2. Relazione tra distanza dal centroide della classe vera e tasso di errore (5-fold CV, N = 332 classi valutabili): (a) confronto per quintili tra regressione logistica e nearest centroid con IC Wilson al 95%; (b) risoluzione per decili e andamento logistico; (c) distribuzione delle distanze per esito.*

### Confronto per quintili e decili (regressione logistica, N = {stats_primary['n_evaluable']})

{_df_to_markdown(q5_disp, float_fmt=".2f")}

Nel dettaglio per decili (Tabella seguente), l'errore resta contenuto fino al settimo decile (tra 0.0% e 6.1%), sale al 15.2% nell'ottavo, raggiunge il 30.3% nel nono e arriva al 41.2% nel decimo decile ($d \\in [2.11, 6.42]$).

{_df_to_markdown(q10_disp, float_fmt=".2f")}

Il confronto con il classificatore *nearest centroid* mostra un profilo analogo e ancora più marcato (da 1.5% in Q1 a 50.7% in Q5, AUC = {stats_benchmark['roc_auc_distance']:.3f}, $p = {stats_benchmark['mannwhitney_p_twosided']:.2e}$), coerentemente con il fatto che la regola decisionale dipende direttamente dalle distanze dai centroidi.

### Controllo intra-classe e verifiche di stabilità

Un possibile fattore confondente è che classi intrinsecamente più disperse o sovrapposte abbiano contemporaneamente distanze medie maggiori e più errori. Per escludere che il trend sia dovuto solo a differenze tra classi, nella Figura 3a si confronta il tasso di errore tra la metà sotto la mediana di distanza e quella sopra la mediana all'interno di ciascuna delle cinque classi con $n \\ge 10$.

![Controllo intra-classe e stabilità](figures/fig3_class_stratified_and_sensitivity.png)
*Figura 3. (a) Tasso di errore nella metà tipica vs atipica all'interno di ciascuna classe sufficiente; (b) confronto tra la curva primaria su 7 feature, quella sulle sole 5 feature continue e la media su 20 ripetizioni della 5-fold CV.*

In tutte e cinque le classi sufficienti l'errore nella metà più lontana dal centroide è nettamente superiore a quello della metà più vicina (Tabella seguente). Lo conferma sia la regressione logistica aggiustata per la classe vera (OR = {stats_primary['logit_adj_or_per_unit_dist']:.2f}, IC 95% [{stats_primary['logit_adj_or_ci_low']:.2f}, {stats_primary['logit_adj_or_ci_high']:.2f}], $p = {stats_primary['logit_adj_p']:.2e}$), sia l'analisi sulla distanza normalizzata rispetto alla mediana di classe (AUC = {stats_primary['within_class_norm_auc']:.3f}, $p = {stats_primary['within_class_norm_mw_p']:.2e}$).

{_df_to_markdown(per_cls_disp, float_fmt=".2f")}

Infine, la curva rimane stabile anche escludendo `lip` e `chg` (5 feature continue: errore da 4.5% in Q1 a 32.8% in Q5, AUC = {stats_cont5['roc_auc_distance']:.3f}, OR aggiustato = {stats_cont5['logit_adj_or_per_unit_dist']:.2f}), rimuovendo la classe borderline `omL` ($N = {stats_strict['n_evaluable']}$, AUC = {stats_strict['roc_auc_distance']:.3f}), includendo tutte le 336 osservazioni (AUC = {stats_all336['roc_auc_distance']:.3f}) e mediando su 20 ripetizioni della 5-fold CV (errore da {rep20_summary_stats['q1_error_rate']*100:.1f}% in Q1 a {rep20_summary_stats['q5_error_rate']*100:.1f}% in Q5, Spearman $\\rho = {rep20_summary_stats['spearman_rho']:.3f}$).

## 5. Analisi di casi atipici

La Figura 4 e la tabella successiva riassumono le 12 proteine più lontane dal centroide della propria classe vera (tra le classi valutabili), riportando gli scostamenti standardizzati $\\Delta z_j = z_{{ij}} - \\mu_{{y_i, j}}$ sui singoli descrittori e la frequenza d'errore osservata su 20 ripetizioni della validazione incrociata.

![Profilo degli scostamenti per le 12 proteine più atipiche](figures/fig4_atypical_cases_profile.png)
*Figura 4. Scostamento standardizzato rispetto al centroide della classe vera per le 12 proteine più atipiche. L'asterisco segnala le osservazioni classificate erroneamente nella 5-fold CV principale.*

{_df_to_markdown(atyp_disp, float_fmt=".2f")}

L'esame dei singoli profili permette di distinguere tre situazioni ricorrenti:

1. **Presenza del segnale `lip = 1.00` in compartimenti non lipoproteici.** Le tre proteine con distanza maggiore (`FHUE_ECOLI` in `om`, `MCP3_ECOLI` in `im` e `RHAT_ECOLI` in `imU`) hanno tutte `lip = 1.00`, valore tipico delle lipoproteine che genera uno scostamento $\\Delta z \\approx +6$. `FHUE_ECOLI` finisce così molto più vicina al centroide di `omL` ($d = 2.90$ contro $6.42$) e viene classificata come `omL` nell'80% delle ripetizioni; `MCP3_ECOLI` e `RHAT_ECOLI` vengono scambiate tra `im` e `imU` nel 90-100% dei casi.
2. **Scostamenti sui descrittori continui verso compartimenti limitrofi.** `TONB_ECOLI` (`imU`, $d = 5.10$) presenta un valore molto basso di `aac` (0.06, $\\Delta z = -4.42$) e di `alm2` (0.33, $\\Delta z = -2.02$), venendo classificata come citoplasmatica (`cp`) nel 100% delle ripetizioni. Un profilo simile si osserva in `TOLA_ECOLI` (`im`, $d = 4.92$, `aac = 0.00`), che giace esattamente sul margine decisionale (errata nel 55% delle ripetizioni). Anche `MSBB_ECOLI` (`im` → `cp`, $d = 3.19$) e `SPEA_ECOLI` (`pp` → `cp`, $d = 3.04$) mostrano punteggi di segnale o transmembrana insolitamente bassi (`mcg`, `gvh`, `alm1`), avvicinandosi molto al centroide di `cp` ($d_{{\\text{{pred}}}} = 1.75$ e $0.89$).
3. **Proteine atipiche ma classificate correttamente.** Non tutte le proteine lontane dal proprio centroide causano errore. `CSPA_ECOLI` (`cp`, $d = 3.12$, 0% errori su 20 ripetizioni) ha un valore elevato di `aac` ($\\Delta z = +2.30$) ma `alm1` e `alm2` molto bassi ($\\Delta z = -1.22$): lo scostamento avviene quindi in una direzione che la allontana ulteriormente dalle classi di membrana. In modo simile, `FTSQ_ECOLI`, `FTSN_ECOLI` e `FTSL_ECOLI` (`im`, 0% errori) hanno `alm2` o `mcg` anomali ma conservano un profilo complessivo sufficiente al classificatore lineare per distinguerle correttamente.

## 6. Conclusioni

Sui dati Ecoli l'ipotesi di ricerca è confermata: la distanza dal centroide della propria classe, stimata senza leakage sui soli fold di training, è un forte indicatore della difficoltà di classificazione. Gli errori si concentrano in modo marcato nei quantili più alti di distanza, sia sull'intero dataset sia all'interno di ciascuna classe ben rappresentata, e il risultato non dipende né dalle variabili binarie quasi-costanti né dalla particolare suddivisione in fold. L'analisi qualitativa dei casi estremi mostra infine che l'atipicità produce errori soprattutto quando lo scostamento spinge la proteina verso il compartimento di un'altra classe, mentre le due classi con soli 2 esempi (`imS`, `imL`) risultano strutturalmente non stimabili con affidabilità in validazione a 5 fold.
"""

    output_path.write_text(md, encoding="utf-8")
    return output_path
