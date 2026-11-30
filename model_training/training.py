import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
import pickle  
import config
class ModelTrainer:
    def __init__(self, n_splits=5):
        self.X = pd.read_csv(config.PROCESSED_DATA_DIR / "features.csv")
        self.y = pd.read_csv(config.PROCESSED_DATA_DIR / "labels.csv")
        self.y = self.y.fillna(0).astype(int)

        self.n_splits = n_splits
        self.models = {}  # Najlepsze modele (z foldu o najwyższej accuracy)
        self.cv_predictions = []  # Predykcje z każdego foldu

    def train_all_models(self):
        print("\n" + "=" * 80)
        print(f"{self.n_splits}-FOLD CROSS-VALIDATION - TRENING")
        print("=" * 80)

        # Stratified K-Fold
        first_device = self.y.columns[0]
        skf = StratifiedKFold(n_splits=self.n_splits, shuffle=True, random_state=config.RANDOM_STATE)

        best_fold_acc = 0
        best_fold_models = None

        fold_num = 1
        for train_idx, test_idx in skf.split(self.X, self.y[first_device]):
            print(f"\nFold {fold_num}/{self.n_splits}:")

            X_train_fold = self.X.iloc[train_idx]
            X_test_fold = self.X.iloc[test_idx]
            y_train_fold = self.y.iloc[train_idx]
            y_test_fold = self.y.iloc[test_idx]

            fold_models = {}
            y_pred_fold = pd.DataFrame(index=test_idx, columns=self.y.columns)

            # Trenuj model dla każdego urządzenia
            for device in self.y.columns:
                y_device_train = y_train_fold[device]


                n_positive = y_device_train.sum()

                if n_positive < 2:
                    y_pred_fold[device] = 0
                    continue

                # Trenuj Random Forest
                rf = RandomForestClassifier(**config.RF_PARAMS)
                rf.fit(X_train_fold, y_device_train)
                fold_models[device] = rf

                # Predykcja
                y_pred = rf.predict(X_test_fold)
                y_pred_fold[device] = y_pred

            y_pred_fold = y_pred_fold.fillna(0).astype(int)

            # Zapisz predykcje tego foldu
            self.cv_predictions.append({
                'fold': fold_num,
                'test_idx': test_idx,
                'y_true': y_test_fold,
                'y_pred': y_pred_fold,
                'models': fold_models
            })

            # Oblicz accuracy tego foldu 
            correct = (y_pred_fold == y_test_fold).sum().sum()
            total = y_pred_fold.size
            fold_acc = correct / total

            print(f"  ✓ Wytrenowano {len(fold_models)} modeli (Accuracy: {fold_acc:.4f})")

            # Zapisz modele z najlepszego foldu
            if fold_acc > best_fold_acc:
                best_fold_acc = fold_acc
                best_fold_models = fold_models

            fold_num += 1

        self.models = best_fold_models

        print("\n" + "-" * 80)
        print(f"✓ Cross-Validation zakończona")
        print(f"✓ Najlepszy fold: Accuracy = {best_fold_acc:.4f}")
        print(f"✓ Zapisano {len(self.models)} modeli z najlepszego foldu")
        print("=" * 80)

        # Zapisz predykcje CV do pickle
        cv_pred_path = config.RESULTS_DIR / 'cv_predictions.pkl'
        with open(cv_pred_path, 'wb') as f:
            pickle.dump(self.cv_predictions, f)
        print(f"\nZapisano predykcje CV: {cv_pred_path}")
    

        return self.models, self.cv_predictions