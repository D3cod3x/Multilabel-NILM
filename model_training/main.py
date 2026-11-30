import config
from model_training.training import ModelTrainer
from model_training.evaluation import ModelEvaluator, GlobalMetrics
from model_training.analysis import FeatureImportanceAnalyzer, ResultsSaver
def main():
    # Główna funkcja 

    print("\n" + "="*80)
    print("NILM - TRENING RANDOM FOREST")
    print("="*80)
    print("Metoda: 5-Fold Stratified Cross-Validation")
    print("="*80)

    # 1. TRENING (z CV)
    trainer = ModelTrainer(n_splits=5)
    models, cv_predictions = trainer.train_all_models()

    # 2. EWALUACJA PER-URZĄDZENIE (z CV)
    evaluator = ModelEvaluator(cv_predictions)
    df_results = evaluator.evaluate_all()
    evaluator.display_results(df_results)

    # 3. METRYKI GLOBALNE (z CV)
    global_metrics_calc = GlobalMetrics(cv_predictions)
    global_metrics = global_metrics_calc.compute()

    # 4. FEATURE IMPORTANCE (z CV)
    analyzer = FeatureImportanceAnalyzer(cv_predictions)
    feature_importance = analyzer.analyze()
    analyzer.display_results(feature_importance)

    # 5. ZAPIS
    ResultsSaver.save_models(models)
    ResultsSaver.save_results(df_results, global_metrics, feature_importance)

    # PODSUMOWANIE 
    print("\n" + "="*80)
    print("✅ TRENING ZAKOŃCZONY POMYŚLNIE!")
    print("="*80)
    print(f"\nPodsumowanie:")
    print(f"  • Metoda: 5-Fold Cross-Validation")
    print(f"  • Wytrenowane modele: {len(models)}")
    print(f"  • Global Accuracy: {global_metrics['global_accuracy']:.4f} ({global_metrics['global_accuracy']*100:.2f}%)")
    print(f"  • Global F-score: {global_metrics['global_f_score']:.4f} ({global_metrics['global_f_score']*100:.2f}%)")
    print(f"\nModele: {config.MODELS_DIR}")
    print(f"Wyniki: {config.RESULTS_DIR}")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()
