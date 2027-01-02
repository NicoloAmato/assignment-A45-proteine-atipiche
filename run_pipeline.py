"""Entrypoint unico e deterministico per l'analisi delle proteine atipiche su UCI Ecoli."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from scipy import stats

from src.analysis import (
    compute_per_class_analysis,
    compute_quantile_error_table,
    compute_repeated_cv_metrics,
    compute_statistical_tests,
    extract_atypical_cases,
    extract_rare_classes_audit,
    filter_by_class_sufficiency,
)
from src.cv_pipeline import run_cv_experiment
from src.data_loader import (
    CONTINUOUS_FEATURE_COLS,
    FEATURE_COLS,
    NO_CHG_FEATURE_COLS,
    compute_feature_correlations,
    load_ecoli_dataset,
    summarize_classes,
    summarize_features,
)
from src.models import get_classifier_spec, list_classifiers
from src.report_generator import generate_markdown_report
from src.visualization import (
    plot_atypical_cases_heatmap,
    plot_class_distribution,
    plot_eda_features,
    plot_error_distance_curve,
    plot_within_class_and_sensitivity,
)


def run_full_pipeline(
    project_dir: Path,
    primary_clf: str = "logreg",
    benchmark_clf: str = "nearest_centroid",
    n_splits: int = 5,
    n_repeats_stability: int = 20,
    random_state: int = 42,
    write_summary: bool = False,
) -> dict:
    """Esegue l'intera pipeline: carico dati, CV, statistica, grafici e report."""
    data_path = project_dir / "data" / "raw" / "ecoli.data"
    tables_dir = project_dir / "results" / "tables"
    figures_dir = project_dir / "results" / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    # 1. Caricamento e profilazione dataset
    df = load_ecoli_dataset(data_path, verify_checksum=True)
    class_summary_df = summarize_classes(df, n_splits=n_splits, borderline_threshold=10)
    feature_summary_df = summarize_features(df, FEATURE_COLS)
    feature_corr_df = compute_feature_correlations(df, FEATURE_COLS)

    class_summary_df.to_csv(tables_dir / "class_summary.csv", index=False)
    feature_summary_df.to_csv(tables_dir / "feature_summary.csv", index=False)
    feature_corr_df.to_csv(tables_dir / "feature_correlations.csv", index=True)

    # Sottoinsieme delle 6 classi valutabili (n >= n_splits) per verifica fit senza classi rare
    evaluable_classes = set(
        class_summary_df.loc[class_summary_df["evaluable_primary"], "target_class"]
    )
    df_6cls = df[df["target_class"].isin(evaluable_classes)].reset_index(drop=True)

    # 2. Esperimenti CV senza leakage
    exp_primary = run_cv_experiment(
        df,
        classifier_key=primary_clf,
        feature_cols=FEATURE_COLS,
        n_splits=n_splits,
        n_repeats=1,
        random_state=random_state,
    )
    exp_benchmark = run_cv_experiment(
        df,
        classifier_key=benchmark_clf,
        feature_cols=FEATURE_COLS,
        n_splits=n_splits,
        n_repeats=1,
        random_state=random_state,
    )
    exp_primary_6cls = run_cv_experiment(
        df_6cls,
        classifier_key=primary_clf,
        feature_cols=FEATURE_COLS,
        n_splits=n_splits,
        n_repeats=1,
        random_state=random_state,
    )
    exp_benchmark_6cls = run_cv_experiment(
        df_6cls,
        classifier_key=benchmark_clf,
        feature_cols=FEATURE_COLS,
        n_splits=n_splits,
        n_repeats=1,
        random_state=random_state,
    )
    exp_balanced_8cls = run_cv_experiment(
        df,
        classifier_key="logreg_balanced",
        feature_cols=FEATURE_COLS,
        n_splits=n_splits,
        n_repeats=1,
        random_state=random_state,
    )
    exp_balanced = run_cv_experiment(
        df_6cls,
        classifier_key="logreg_balanced",
        feature_cols=FEATURE_COLS,
        n_splits=n_splits,
        n_repeats=1,
        random_state=random_state,
    )
    exp_rep20 = run_cv_experiment(
        df,
        classifier_key=primary_clf,
        feature_cols=FEATURE_COLS,
        n_splits=n_splits,
        n_repeats=n_repeats_stability,
        random_state=random_state,
    )
    exp_cont5 = run_cv_experiment(
        df,
        classifier_key=primary_clf,
        feature_cols=CONTINUOUS_FEATURE_COLS,
        n_splits=n_splits,
        n_repeats=1,
        random_state=random_state,
    )
    exp_no_chg = run_cv_experiment(
        df,
        classifier_key=primary_clf,
        feature_cols=NO_CHG_FEATURE_COLS,
        n_splits=n_splits,
        n_repeats=1,
        random_state=random_state,
    )

    exp_primary.predictions_df.to_csv(tables_dir / "oof_predictions_primary.csv", index=False)
    exp_benchmark.predictions_df.to_csv(tables_dir / "oof_predictions_benchmark.csv", index=False)
    exp_benchmark_6cls.predictions_df.to_csv(tables_dir / "oof_predictions_benchmark_6cls.csv", index=False)
    exp_balanced.predictions_df.to_csv(tables_dir / "oof_predictions_balanced.csv", index=False)
    exp_primary.fold_metadata_df.to_csv(tables_dir / "fold_metadata_primary.csv", index=False)
    exp_rep20.protein_summary_df.to_csv(tables_dir / "repeated_cv20_protein_summary.csv", index=False)

    # 3. Filtri per sufficienza campionaria e tabelle quantili
    eval_primary = filter_by_class_sufficiency(exp_primary.predictions_df, class_summary_df, mode="primary")
    eval_benchmark = filter_by_class_sufficiency(exp_benchmark.predictions_df, class_summary_df, mode="primary")
    eval_primary_6cls = exp_primary_6cls.predictions_df.copy()
    eval_benchmark_6cls = exp_benchmark_6cls.predictions_df.copy()
    eval_balanced_8cls = filter_by_class_sufficiency(exp_balanced_8cls.predictions_df, class_summary_df, mode="primary")
    eval_balanced = exp_balanced.predictions_df.copy()
    eval_cont5 = filter_by_class_sufficiency(exp_cont5.predictions_df, class_summary_df, mode="primary")
    eval_no_chg = filter_by_class_sufficiency(exp_no_chg.predictions_df, class_summary_df, mode="primary")
    eval_strict = filter_by_class_sufficiency(exp_primary.predictions_df, class_summary_df, mode="strict")
    eval_all336 = filter_by_class_sufficiency(exp_primary.predictions_df, class_summary_df, mode="all")
    eval_rep20 = filter_by_class_sufficiency(exp_rep20.protein_summary_df, class_summary_df, mode="primary")

    q5_primary = compute_quantile_error_table(eval_primary, n_bins=5, prefix="Q")
    q10_primary = compute_quantile_error_table(eval_primary, n_bins=10, prefix="D")
    q5_benchmark = compute_quantile_error_table(eval_benchmark, n_bins=5, prefix="Q")
    q5_benchmark_6cls = compute_quantile_error_table(eval_benchmark_6cls, n_bins=5, prefix="Q")
    q5_balanced = compute_quantile_error_table(eval_balanced, n_bins=5, prefix="Q")
    q5_cont5 = compute_quantile_error_table(eval_cont5, n_bins=5, prefix="Q")
    q5_rep20 = compute_quantile_error_table(
        eval_rep20,
        dist_col="mean_dist_true_centroid",
        error_col="mean_error_rate",
        conf_col="mean_pred_confidence",
        n_bins=5,
        prefix="Q",
    )

    q5_primary.to_csv(tables_dir / "quantile_error_quintiles.csv", index=False)
    q10_primary.to_csv(tables_dir / "quantile_error_deciles.csv", index=False)
    q5_benchmark.to_csv(tables_dir / "quantile_error_quintiles_benchmark.csv", index=False)
    q5_benchmark_6cls.to_csv(tables_dir / "quantile_error_quintiles_benchmark_6cls.csv", index=False)
    q5_balanced.to_csv(tables_dir / "quantile_error_quintiles_balanced.csv", index=False)
    q5_cont5.to_csv(tables_dir / "quantile_error_quintiles_cont5.csv", index=False)
    q5_rep20.to_csv(tables_dir / "quantile_error_quintiles_rep20.csv", index=False)

    # 4. Test statistici e confronti di sensibilità
    stats_primary = compute_statistical_tests(eval_primary)
    stats_benchmark = compute_statistical_tests(eval_benchmark)
    stats_primary_6cls = compute_statistical_tests(eval_primary_6cls)
    stats_benchmark_6cls = compute_statistical_tests(eval_benchmark_6cls)
    stats_balanced_8cls = compute_statistical_tests(eval_balanced_8cls)
    stats_balanced = compute_statistical_tests(eval_balanced)
    stats_cont5 = compute_statistical_tests(eval_cont5)
    stats_no_chg = compute_statistical_tests(eval_no_chg)
    stats_strict = compute_statistical_tests(eval_strict)
    stats_all336 = compute_statistical_tests(eval_all336)

    rep20_per_repeat_df, rep20_repeat_metrics = compute_repeated_cv_metrics(
        exp_rep20.predictions_df, class_summary_df, mode="primary"
    )
    rep20_per_repeat_df.to_csv(tables_dir / "repeated_cv20_per_repeat_metrics.csv", index=False)

    rep_spearman = stats.spearmanr(
        eval_rep20["mean_dist_true_centroid"], eval_rep20["mean_error_rate"]
    )
    rep20_summary_stats = {
        "n_evaluable": int(len(eval_rep20)),
        "mean_error_rate": float(eval_rep20["mean_error_rate"].mean()),
        "spearman_rho": float(rep_spearman.statistic),
        "spearman_p": float(rep_spearman.pvalue),
        "q1_error_rate": float(q5_rep20.iloc[0]["error_rate"]),
        "q5_error_rate": float(q5_rep20.iloc[-1]["error_rate"]),
        **rep20_repeat_metrics,
    }
    pd.DataFrame([rep20_summary_stats]).to_csv(
        tables_dir / "repeated_cv20_metrics_summary.csv", index=False
    )

    sensitivity_rows = [
        {"scenario": f"Primario ({primary_clf}, fit 8 classi, eval n>=5)", **stats_primary},
        {"scenario": f"Primario fit 6 classi ({primary_clf}, n>=5)", **stats_primary_6cls},
        {"scenario": f"Benchmark ({benchmark_clf}, fit 8 classi, eval n>=5)", **stats_benchmark},
        {"scenario": f"Benchmark fit 6 classi ({benchmark_clf}, n>=5)", **stats_benchmark_6cls},
        {"scenario": "LogReg bilanciata (fit 8 classi, eval n>=5, balanced)", **stats_balanced_8cls},
        {"scenario": "LogReg bilanciata (fit 6 classi, class_weight=balanced)", **stats_balanced},
        {"scenario": f"Sensibilità 5 feat continue ({primary_clf}, eval n>=5)", **stats_cont5},
        {"scenario": f"Sensibilità senza chg ({primary_clf}, 6 feat, eval n>=5)", **stats_no_chg},
        {"scenario": f"Stretto senza omL ({primary_clf}, 7 feat, eval n>=10)", **stats_strict},
        {"scenario": f"Dataset completo ({primary_clf}, 7 feat, tutte N=336)", **stats_all336},
    ]
    sensitivity_df = pd.DataFrame(sensitivity_rows)
    sensitivity_df.to_csv(tables_dir / "sensitivity_comparison.csv", index=False)
    pd.DataFrame([stats_primary]).to_csv(tables_dir / "statistical_tests_summary.csv", index=False)

    # 5. Analisi per classe, casi atipici e audit classi rare
    per_class_df = compute_per_class_analysis(exp_primary.predictions_df, class_summary_df)
    per_class_df.to_csv(tables_dir / "per_class_error_distance.csv", index=False)

    atypical_df = extract_atypical_cases(
        exp_primary.predictions_df,
        class_summary_df,
        feature_cols=FEATURE_COLS,
        top_n=12,
        repeated_summary_df=exp_rep20.protein_summary_df,
    )
    atypical_df.to_csv(tables_dir / "atypical_cases_detailed.csv", index=False)

    rare_audit_df = extract_rare_classes_audit(
        exp_primary.predictions_df,
        class_summary_df,
        feature_cols=FEATURE_COLS,
        repeated_summary_df=exp_rep20.protein_summary_df,
    )
    rare_audit_df.to_csv(tables_dir / "rare_classes_audit.csv", index=False)

    # 6. Generazione figure ad alta risoluzione
    primary_spec = get_classifier_spec(primary_clf)
    bench_spec = get_classifier_spec(benchmark_clf)

    fig1 = plot_class_distribution(class_summary_df, figures_dir / "fig1_class_distribution.png")
    plt.close(fig1)

    fig2_eda = plot_eda_features(df, FEATURE_COLS, figures_dir / "fig2_eda_features.png")
    plt.close(fig2_eda)

    fig3 = plot_error_distance_curve(
        q5_primary=q5_primary,
        q5_benchmark=q5_benchmark_6cls,
        q10_primary=q10_primary,
        eval_primary_df=eval_primary,
        stats_primary=stats_primary,
        primary_label=primary_spec.label if primary_clf != "logreg" else "Regressione logistica (fit 8 classi)",
        benchmark_label=bench_spec.label if benchmark_clf != "nearest_centroid" else "Nearest centroid (fit 6 classi)",
        output_path=figures_dir / "fig3_error_distance_curve.png",
    )
    plt.close(fig3)

    fig4 = plot_within_class_and_sensitivity(
        per_class_df=per_class_df,
        q5_all7=q5_primary,
        q5_cont5=q5_cont5,
        q5_rep20=q5_rep20,
        stats_primary=stats_primary,
        output_path=figures_dir / "fig4_class_stratified_and_sensitivity.png",
    )
    plt.close(fig4)

    fig5 = plot_atypical_cases_heatmap(
        atypical_df=atypical_df,
        feature_cols=FEATURE_COLS,
        output_path=figures_dir / "fig5_atypical_cases_profile.png",
    )
    plt.close(fig5)

    # 7. Generazione riepilogo Markdown automatico (opzionale, per non duplicare results/report.md)
    report_path: Path | None = None
    if write_summary:
        report_path = generate_markdown_report(
            output_path=project_dir / "results" / "report_summary.md",
            class_summary_df=class_summary_df,
            q5_primary=q5_primary,
            q5_benchmark=q5_benchmark_6cls,
            q10_primary=q10_primary,
            stats_primary=stats_primary,
            stats_benchmark=stats_benchmark_6cls,
            stats_cont5=stats_cont5,
            stats_strict=stats_strict,
            stats_all336=stats_all336,
            per_class_df=per_class_df,
            atypical_df=atypical_df,
            rare_audit_df=rare_audit_df,
            fold_meta_primary=exp_primary.fold_metadata_df,
            rep20_summary_stats=rep20_summary_stats,
        )

    return {
        "report_path": report_path,
        "stats_primary": stats_primary,
        "stats_benchmark": stats_benchmark,
        "q5_primary": q5_primary,
        "atypical_df": atypical_df,
        "rare_audit_df": rare_audit_df,
        "rep20_summary_stats": rep20_summary_stats,
    }


def main() -> None:
    available = [s.key for s in list_classifiers(only_defaults=False)]
    parser = argparse.ArgumentParser(
        description="Pipeline di identificazione proteine atipiche su dataset UCI Ecoli."
    )
    parser.add_argument(
        "--primary-clf",
        default="logreg",
        choices=available,
        help="Classificatore primario (default: logreg).",
    )
    parser.add_argument(
        "--benchmark-clf",
        default="nearest_centroid",
        choices=available,
        help="Classificatore benchmark di confronto (default: nearest_centroid).",
    )
    parser.add_argument("--splits", type=int, default=5, help="Numero di fold CV (default: 5).")
    parser.add_argument(
        "--repeats",
        type=int,
        default=20,
        help="Numero di ripetizioni per la verifica di stabilità (default: 20).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Seed casuale (default: 42).")
    parser.add_argument(
        "--write-summary",
        action="store_true",
        help="Genera anche il riepilogo Markdown automatico in results/report_summary.md.",
    )
    args = parser.parse_args()

    project_dir = Path(__file__).resolve().parent
    res = run_full_pipeline(
        project_dir=project_dir,
        primary_clf=args.primary_clf,
        benchmark_clf=args.benchmark_clf,
        n_splits=args.splits,
        n_repeats_stability=args.repeats,
        random_state=args.seed,
        write_summary=args.write_summary,
    )
    sp = res["stats_primary"]
    q5 = res["q5_primary"]
    print("=== Pipeline UCI Ecoli completata ===")
    print(f"Classificatore primario: {args.primary_clf} | Benchmark: {args.benchmark_clf}")
    print(
        f"Metriche OOF (classi valutabili N={sp['n_evaluable']}): "
        f"Acc={sp['accuracy']*100:.2f}% | BalAcc={sp['balanced_accuracy']*100:.2f}% | "
        f"Macro-F1={sp['macro_f1']:.3f} (Errori: {sp['n_errors']})"
    )
    print(f"Errore Q1 -> Q5: {q5.iloc[0]['error_rate']*100:.1f}% -> {q5.iloc[-1]['error_rate']*100:.1f}%")
    print(f"Mediana dist. Corrette vs Errate: {sp['dist_median_correct']:.2f} vs {sp['dist_median_error']:.2f} (p={sp['mannwhitney_p_twosided']:.2e})")
    print(f"ROC-AUC distanza: {sp['roc_auc_distance']:.3f} | Logit aggiustato per classe OR={sp['logit_adj_or_per_unit_dist']:.2f} (p={sp['logit_adj_p']:.2e})")
    if res["report_path"] is not None:
        print(f"Report automatico generato: {res['report_path']}")


if __name__ == "__main__":
    main()
