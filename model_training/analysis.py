import numpy as np
import pickle
import json
import config


class FeatureImportanceAnalyzer:
    def __init__(self, cv_predictions):

        self.cv_predictions = cv_predictions

    def analyze(self):

        print("\n" + "="*80)
        print("FEATURE IMPORTANCE (CV)")
        print("="*80)

        # Suma importance ze wszystkich modeli ze wszystkich foldów
        importance_sum = np.zeros(len(config.FEATURE_NAMES))
        n_models_total = 0

        for fold_data in self.cv_predictions:
            models = fold_data['models']
            for model in models.values():
                importance_sum += model.feature_importances_
                n_models_total += 1

        # Średnia
        avg_importance = importance_sum / n_models_total
        importance_dict = dict(zip(config.FEATURE_NAMES, avg_importance))

        return importance_dict

    def display_results(self, importance_dict):
        # Wyświetl tabelkę feature importance

        sorted_features = sorted(
            importance_dict.items(),
            key=lambda x: x[1],
            reverse=True
        )

        print(f"\n{'Cecha':<10} {'Importance':>12} {'Procent':>10}")
        print("-" * 60)

        for feature, importance in sorted_features:
            print(f"{feature:<10} {importance:>12.4f} {importance*100:>9.1f}%")

        print("-" * 60)
        total = sum(importance_dict.values())
        print(f"{'SUMA':<10} {total:>12.4f} {total*100:>9.1f}%")
        print("="*80)


class ResultsSaver:
    # Zapis modeli i wyników

    @staticmethod
    def save_models(models):

        for device, model in models.items():
            safe_name = device.replace(' ', '_').replace('.', '_')
            filename = config.MODELS_DIR / f"{safe_name}.pkl"

            with open(filename, 'wb') as f:
                pickle.dump(model, f)

        metadata = {
            'n_models': len(models),
            'devices': list(models.keys()),
            'rf_params': config.RF_PARAMS,
            'feature_names': config.FEATURE_NAMES,
            'method': '5-fold cross-validation',
            'note': 'Models from best fold (highest accuracy)'
        }

        with open(config.MODELS_DIR / "models_metadata.json", 'w', encoding='utf-8') as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)

    @staticmethod
    def save_results(df_results, global_metrics, feature_importance):

        df_results.to_csv(
            config.RESULTS_DIR / "per_device_results.csv",
            index=False
        )

        with open(config.RESULTS_DIR / "global_metrics.json", 'w') as f:
            json.dump(global_metrics, f, indent=2)

        with open(config.RESULTS_DIR / "feature_importance.json", 'w') as f:
            json.dump(feature_importance, f, indent=2)