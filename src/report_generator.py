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
    """Scrive un riepilogo automatico allineato alle figure e alle metriche correnti."""
    q1_err = q5_primary.iloc[0]["error_rate"] * 100.0
    q5_err = q5_primary.iloc[-1]["error_rate"] * 100.0
    q5_n_err = int(round(q5_primary.iloc[-1]["n_errors"]))
    tot_err = int(stats_primary["n_errors"])
    share_q5 = 100.0 * q5_n_err / tot_err if tot_err > 0 else 0.0

    b_q1_err = q5_benchmark.iloc[0]["error_rate"] * 100.0
    b_q5_err = q5_benchmark.iloc[-1]["error_rate"] * 100.0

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
            "f1_class",
            "n_errors",
            "error_rate",
            "dist_median_correct",
            "dist_median_error",
            "err_rate_low_half",
            "err_rate_high_half",
            "roc_auc_within_class",
            "mannwhitney_p_holm",
        ]
    ].copy()
    for col in ("error_rate", "err_rate_low_half", "err_rate_high_half"):
        per_cls_disp[col] = per_cls_disp[col].map(lambda v: f"{v*100:.1f}%" if pd.notna(v) else "-")
    per_cls_disp["f1_class"] = per_cls_disp["f1_class"].map(lambda v: f"{v:.3f}" if pd.notna(v) else "-")
    per_cls_disp["mannwhitney_p_holm"] = per_cls_disp["mannwhitney_p_holm"].map(
        lambda v: f"{v:.4f}" if pd.notna(v) else "-"
    )
    per_cls_disp = per_cls_disp.rename(
        columns={
            "target_class": "Classe",
            "n": "N",
            "f1_class": "F1 (N=336)",
            "n_errors": "Err.",
            "error_rate": "Err. tot.",
            "dist_median_correct": "Med. d (OK)",
            "dist_median_error": "Med. d (Err.)",
            "err_rate_low_half": "Err. metà tipica",
            "err_rate_high_half": "Err. metà atipica",
            "roc_auc_within_class": "AUC intra-classe",
            "mannwhitney_p_holm": "p (Holm)",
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
            "rep20_error_rate": "Err. (20x5-CV)",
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
    rep_acc = rep20_summary_stats.get("accuracy_mean", float("nan")) * 100.0
    rep_acc_sd = rep20_summary_stats.get("accuracy_std", float("nan")) * 100.0
    rep_bal = rep20_summary_stats.get("balanced_accuracy_mean", float("nan")) * 100.0
    rep_bal_sd = rep20_summary_stats.get("balanced_accuracy_std", float("nan")) * 100.0
    rep_f1 = rep20_summary_stats.get("macro_f1_mean", float("nan"))
    rep_f1_sd = rep20_summary_stats.get("macro_f1_std", float("nan"))
    rep_auc = rep20_summary_stats.get("roc_auc_mean", float("nan"))
    rep_auc_sd = rep20_summary_stats.get("roc_auc_std", float("nan"))

    md = f"""# Riepilogo automatico: Identificazione di proteine atipiche (UCI Ecoli)

## 1. Sintesi dei risultati

Questo riepilogo riassume i risultati generati dalla pipeline sul dataset UCI Ecoli (336 proteine di *Escherichia coli*, 7 descrittori di sequenza e 8 compartimenti cellulari).

Sulle 6 classi valutabili ($N = {stats_primary['n_evaluable']}$, escludendo `imS` e `imL` che contano solo 2 osservazioni ciascuna), la regressione logistica multinomiale ottiene un'accuratezza out-of-fold dell'{stats_primary['accuracy']*100:.2f}% ({tot_err} errori), Balanced Accuracy {stats_primary['balanced_accuracy']*100:.2f}% e Macro-F1 {stats_primary['macro_f1']:.3f}.

Il tasso di errore sale dal {q1_err:.1f}% nel primo quintile di distanza al {q5_err:.1f}% nel quinto quintile, che raccoglie {q5_n_err} dei {tot_err} errori complessivi ({share_q5:.1f}%). La distanza mediana dal centroide vero è {stats_primary['dist_median_correct']:.2f} per le predizioni corrette contro {stats_primary['dist_median_error']:.2f} per gli errori (Mann-Whitney $p = {stats_primary['mannwhitney_p_twosided']:.2e}$; ROC-AUC = {stats_primary['roc_auc_distance']:.3f}). L'associazione resta significativa controllando per la classe reale (OR aggiustato = {stats_primary['logit_adj_or_per_unit_dist']:.2f}, $p = {stats_primary['logit_adj_p']:.2e}$).

## 2. Dati, EDA e classi con numerosità insufficiente

{_df_to_markdown(cls_disp, float_fmt=".1f")}

![Distribuzione delle classi nel dataset Ecoli](figures/fig1_class_distribution.png)
*Figura 1. Frequenza delle 8 classi di localizzazione cellulare nel dataset completo (N = 336).*

![Analisi esplorativa dei descrittori](figures/fig2_eda_features.png)
*Figura 2. Correlazione di Pearson tra i 7 descrittori e profili medi standardizzati per compartimento (n >= 10).*

In una cross-validation a 5 fold (`random_state = 42`), `chg` ha varianza nulla nel training in {zero_var_folds} fold su 5 e viene gestita da `SafeStandardScaler` con scala fissata a `1.0`. Le due classi `imS` e `imL` ($n = 2$) registrano il 100% di errori e vengono esaminate nell'audit seguente insieme alla classe al limite `omL` ($n = 5$).

{_df_to_markdown(rare_disp, float_fmt=".2f")}

## 3. Curva errore/distanza

![Curva errore/distanza su UCI Ecoli](figures/fig3_error_distance_curve.png)
*Figura 3. Curva errore/distanza out-of-fold (5-fold CV, N = 332): quintili, decili con andamento logistico e distribuzione delle distanze per esito.*

### Quintili (regressione logistica, N = {stats_primary['n_evaluable']})

{_df_to_markdown(q5_disp, float_fmt=".2f")}

### Decili (regressione logistica, N = {stats_primary['n_evaluable']})

{_df_to_markdown(q10_disp, float_fmt=".2f")}

Sul benchmark *Nearest Centroid* addestrato sulle 6 classi valutabili, l'accuratezza è {stats_benchmark['accuracy']*100:.2f}% (Balanced Accuracy {stats_benchmark['balanced_accuracy']*100:.2f}%, Macro-F1 {stats_benchmark['macro_f1']:.3f}) e l'errore cresce dal {b_q1_err:.1f}% in Q1 al {b_q5_err:.1f}% in Q5 (ROC-AUC = {stats_benchmark['roc_auc_distance']:.3f}, $p = {stats_benchmark['mannwhitney_p_twosided']:.2e}$).

## 4. Controllo intra-classe e stabilità

![Controllo intra-classe e stabilità](figures/fig4_class_stratified_and_sensitivity.png)
*Figura 4. Errore nella metà tipica rispetto a quella atipica per classe (n >= 10) e stabilità su 5 feature continue e 20 ripetizioni di 5-fold CV.*

{_df_to_markdown(per_cls_disp, float_fmt=".2f")}

Verifiche di sensibilità principali:
- Solo 5 feature continue (senza `lip` e `chg`): Balanced Accuracy {stats_cont5['balanced_accuracy']*100:.2f}%, Macro-F1 {stats_cont5['macro_f1']:.3f}, ROC-AUC = {stats_cont5['roc_auc_distance']:.3f}, OR aggiustato = {stats_cont5['logit_adj_or_per_unit_dist']:.2f}.
- Senza `omL` ($N = {stats_strict['n_evaluable']}$): Balanced Accuracy {stats_strict['balanced_accuracy']*100:.2f}%, Macro-F1 {stats_strict['macro_f1']:.3f}, ROC-AUC = {stats_strict['roc_auc_distance']:.3f}.
- Dataset completo ($N = {stats_all336['n_evaluable']}$): Balanced Accuracy {stats_all336['balanced_accuracy']*100:.2f}%, Macro-F1 {stats_all336['macro_f1']:.3f}, ROC-AUC = {stats_all336['roc_auc_distance']:.3f}.
- Media su 20 ripetizioni di 5-fold CV ($N = 332$): Accuratezza {rep_acc:.2f}% ± {rep_acc_sd:.2f}%, Balanced Accuracy {rep_bal:.2f}% ± {rep_bal_sd:.2f}%, Macro-F1 {rep_f1:.3f} ± {rep_f1_sd:.3f}, ROC-AUC {rep_auc:.3f} ± {rep_auc_sd:.3f}, errore Q1 -> Q5 dal {rep20_summary_stats['q1_error_rate']*100:.1f}% al {rep20_summary_stats['q5_error_rate']*100:.1f}% (Spearman $\\rho = {rep20_summary_stats['spearman_rho']:.3f}$).

## 5. Analisi dei 12 casi più atipici

![Profilo degli scostamenti per le 12 proteine più atipiche](figures/fig5_atypical_cases_profile.png)
*Figura 5. Scostamento standardizzato rispetto al centroide della classe vera per le 12 proteine più atipiche.*

{_df_to_markdown(atyp_disp, float_fmt=".2f")}
"""

    output_path.write_text(md, encoding="utf-8")
    return output_path
