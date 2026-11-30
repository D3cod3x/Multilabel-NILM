import pandas as pd
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)


class ModelEvaluator:
    # Ewaluacja modeli CV - metryki per-urządzenie

    def __init__(self, cv_predictions):
        self.cv_predictions = cv_predictions
        self.results = []

    def evaluate_all(self):

        print("\n" + "=" * 80)
        print("EWALUACJA MODELI (CV)")
        print("=" * 80)

        # Zbierz wyniki z każdego foldu
        device_metrics = {}

        # Najpierw zbierz wszystkie urządzenia
        all_devices = self.cv_predictions[0]['y_true'].columns

        for device in all_devices:
            device_metrics[device] = {
                'precision': [],
                'recall': [],
                'f1': []
            }

        # Dla każdego foldu oblicz metryki
        for fold_data in self.cv_predictions:
            y_true = fold_data['y_true']
            y_pred = fold_data['y_pred']

            for device in all_devices:
                if device not in y_pred.columns:
                    continue

                y_true_device = y_true[device]
                y_pred_device = y_pred[device]

                precision = precision_score(y_true_device, y_pred_device, zero_division=0)
                recall = recall_score(y_true_device, y_pred_device, zero_division=0)
                f1 = f1_score(y_true_device, y_pred_device, zero_division=0)

                device_metrics[device]['precision'].append(precision)
                device_metrics[device]['recall'].append(recall)
                device_metrics[device]['f1'].append(f1)

        print("\n" + "=" * 100)
        print("SZCZEGÓŁOWE WYNIKI PER-FOLD (dla sprawdzenia)")
        print("=" * 100)

        # Wybierz 3 przykładowe urządzenia 
        example_devices = ['kettle', 'microwave', 'phone_charger']

        for device in example_devices:
            if device not in device_metrics:
                continue

            metrics = device_metrics[device]
            print(f"\n📊 {device.upper()}:")
            print("-" * 100)
            print(f"{'Fold':<10} {'Precision':>12} {'Recall':>12} {'F1':>12}")
            print("-" * 100)

            for fold_idx in range(len(metrics['precision'])):
                print(f"Fold {fold_idx+1:<5} "
                      f"{metrics['precision'][fold_idx]:>12.4f} "
                      f"{metrics['recall'][fold_idx]:>12.4f} "
                      f"{metrics['f1'][fold_idx]:>12.4f}")

            # Średnie
            avg_p = np.mean(metrics['precision'])
            avg_r = np.mean(metrics['recall'])
            avg_f1 = np.mean(metrics['f1'])

            print("-" * 100)
            print(f"{'ŚREDNIA':<10} {avg_p:>12.4f} {avg_r:>12.4f} {avg_f1:>12.4f}")
            print("-" * 100)


        print("(Tylko 3 przykładowe urządzenia)")
        print("=" * 100)

        # Agreguj 
        for device in all_devices:
            metrics = device_metrics[device]

            if len(metrics['f1']) == 0:
                continue

            self.results.append({
                'device': device,
                'precision': np.mean(metrics['precision']),
                'recall': np.mean(metrics['recall']),
                'f1_score': np.mean(metrics['f1'])
            })

        return pd.DataFrame(self.results)

    def display_results(self, df):
        # Wyświetl wyniki w tabelce

        print(f"\n{'Urządzenie':<30} {'Precision':>12} {'Recall':>12} {'F1':>12}")
        print("-" * 68)

        for _, row in df.iterrows():
            print(f"{row['device']:<30} "
                  f"{row['precision']:>12.3f} "
                  f"{row['recall']:>12.3f} "
                  f"{row['f1_score']:>12.3f}")

        print("-" * 68)
        print(f"{'ŚREDNIE':<30} "
              f"{df['precision'].mean():>12.3f} "
              f"{df['recall'].mean():>12.3f} "
              f"{df['f1_score'].mean():>12.3f}")

        print("=" * 80)


class GlobalMetrics:
    # Metryki globalne z CV

    def __init__(self, cv_predictions):

        self.cv_predictions = cv_predictions

    def compute(self):

        print("\n" + "=" * 80)
        print("METRYKI GLOBALNE (CV)")
        print("=" * 80)

        fold_results = []

        for fold_data in self.cv_predictions:
            y_true = fold_data['y_true']
            y_pred = fold_data['y_pred']

            # Global Accuracy
            correct = (y_pred == y_true).sum().sum()
            total = y_pred.size
            global_accuracy = correct / total

            # Global F-score
            f_scores = []
            for device in y_true.columns:
                if device in y_pred.columns:
                    f1 = f1_score(y_true[device], y_pred[device], zero_division=0)
                    f_scores.append(f1)

            global_f_score = np.mean(f_scores) if f_scores else 0

            fold_results.append({
                'fold': fold_data['fold'],
                'global_accuracy': global_accuracy,
                'global_f_score': global_f_score
            })

        # Wyświetl wyniki per-fold
        print(f"\n{'Fold':<10} {'Global Accuracy':>20} {'Global F-score':>20}")
        print("-" * 55)

        for result in fold_results:
            print(f"Fold {result['fold']:<5} "
                  f"{result['global_accuracy']:>20.4f} "
                  f"{result['global_f_score']:>20.4f}")

        # Tylko średnie
        global_acc_mean = np.mean([r['global_accuracy'] for r in fold_results])
        global_f1_mean = np.mean([r['global_f_score'] for r in fold_results])

        print("-" * 55)
        print(f"{'ŚREDNIE':<10} {global_acc_mean:>20.4f} {global_f1_mean:>20.4f}")

        print("\n" + "-" * 55)
        print(f"Global Accuracy: {global_acc_mean:.4f} ({global_acc_mean*100:.2f}%)")
        print(f"Global F-score:  {global_f1_mean:.4f} ({global_f1_mean*100:.2f}%)")
        print("=" * 80)

        return {
            'global_accuracy': global_acc_mean,
            'global_f_score': global_f1_mean,
            'n_models': len(fold_results[0]) if fold_results else 0,
            'fold_results': fold_results
        }
