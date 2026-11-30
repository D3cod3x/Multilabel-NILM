# debug_training.py

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
import config

print("=" * 80)
print("DEBUG: TRAINING.PY - KROK PO KROKU")
print("=" * 80)

# ============================================================================
# KROK 1: WCZYTANIE DANYCH
# ============================================================================
print("\n" + "=" * 80)
print("KROK 1: WCZYTANIE DANYCH")
print("=" * 80)

X = pd.read_csv(config.PROCESSED_DATA_DIR / "features.csv")
y = pd.read_csv(config.PROCESSED_DATA_DIR / "labels.csv")
y = y.fillna(0).astype(int)

print(f"\n📊 X (cechy):")
print(f"   Wymiary: {X.shape}")
print(f"   Kolumny: {list(X.columns)}")
print(f"\n   Pierwsze 3 wiersze:")
print(X.head(3))

print(f"\n📊 y (etykiety):")
print(f"   Wymiary: {y.shape}")
print(f"   Kolumny: {list(y.columns)}")
print(f"\n   Pierwsze 3 wiersze:")
print(y.head(3))

print(f"\n🔗 ZWIĄZEK:")
print(f"   Wiersz #0 z X odpowiada wierszowi #0 z y")
print(f"   Wiersz #1 z X odpowiada wierszowi #1 z y")
print(f"   itd.")

input("\n⏸️  Naciśnij ENTER aby kontynuować...")

# ============================================================================
# KROK 2: PRZYGOTOWANIE STRATIFIED K-FOLD
# ============================================================================
print("\n" + "=" * 80)
print("KROK 2: STRATIFIED K-FOLD")
print("=" * 80)

n_splits = 5
first_device = y.columns[0]

print(f"\n⚙️  Ustawienia:")
print(f"   Liczba foldów: {n_splits}")
print(f"   Urządzenie do stratyfikacji: '{first_device}'")

print(f"\n📊 Rozkład '{first_device}' w całym datasecie:")
print(f"   Włączony (1): {y[first_device].sum()} próbek")
print(f"   Wyłączony (0): {(y[first_device] == 0).sum()} próbek")

skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=config.RANDOM_STATE)

print(f"\n✅ StratifiedKFold utworzony")
print(f"   Każdy fold będzie miał ~{len(X) // n_splits} próbek testowych")
print(f"   Trening: ~{len(X) - len(X) // n_splits} próbek (80%)")
print(f"   Test: ~{len(X) // n_splits} próbek (20%)")

input("\n⏸️  Naciśnij ENTER aby kontynuować...")

# ============================================================================
# KROK 3: WIZUALIZACJA PODZIAŁÓW
# ============================================================================
print("\n" + "=" * 80)
print("KROK 3: PODZIAŁ NA FOLDY (WIZUALIZACJA)")
print("=" * 80)

fold_splits = []
for fold_num, (train_idx, test_idx) in enumerate(skf.split(X, y[first_device]), 1):
    fold_splits.append((fold_num, train_idx, test_idx))

    print(f"\n📁 FOLD {fold_num}:")
    print(f"   Train indeksy: [{train_idx[0]}, {train_idx[1]}, {train_idx[2]}, ..., {train_idx[-1]}]")
    print(f"   Train długość: {len(train_idx)}")
    print(f"   Test indeksy: [{test_idx[0]}, {test_idx[1]}, {test_idx[2]}, ..., {test_idx[-1]}]")
    print(f"   Test długość: {len(test_idx)}")

    # Sprawdź stratyfikację
    train_positive = y[first_device].iloc[train_idx].sum()
    test_positive = y[first_device].iloc[test_idx].sum()

    print(f"   Stratyfikacja '{first_device}':")
    print(f"      Train: {train_positive}/{len(train_idx)} włączonych ({train_positive / len(train_idx) * 100:.1f}%)")
    print(f"      Test:  {test_positive}/{len(test_idx)} włączonych ({test_positive / len(test_idx) * 100:.1f}%)")

input("\n⏸️  Naciśnij ENTER aby trenować FOLD 1...")

# ============================================================================
# KROK 4: SZCZEGÓŁOWY TRENING FOLD 1
# ============================================================================
print("\n" + "=" * 80)
print("KROK 4: TRENING FOLD 1 (SZCZEGÓŁOWO)")
print("=" * 80)

fold_num, train_idx, test_idx = fold_splits[0]

print(f"\n🔄 Podział danych dla FOLD {fold_num}:")
X_train_fold = X.iloc[train_idx]
X_test_fold = X.iloc[test_idx]
y_train_fold = y.iloc[train_idx]
y_test_fold = y.iloc[test_idx]

print(f"   X_train_fold: {X_train_fold.shape}")
print(f"   X_test_fold: {X_test_fold.shape}")
print(f"   y_train_fold: {y_train_fold.shape}")
print(f"   y_test_fold: {y_test_fold.shape}")

print(f"\n📋 Przykład pierwszej próbki treningowej:")
print(f"   Indeks: {train_idx[0]}")
print(f"   Cechy (X):")
for col in X.columns:
    print(f"      {col:10s} = {X_train_fold.iloc[0][col]:.4f}")
print(f"   Etykiety (y):")
for col in y.columns[:5]:  # Tylko 5 pierwszych
    print(f"      {col:20s} = {y_train_fold.iloc[0][col]}")
print(f"      ...")

input("\n⏸️  Naciśnij ENTER aby trenować pierwsze urządzenie...")

# ============================================================================
# KROK 5: TRENING JEDNEGO URZĄDZENIA (SZCZEGÓŁOWO)
# ============================================================================
print("\n" + "=" * 80)
print("KROK 5: TRENING MODELU DLA PIERWSZEGO URZĄDZENIA")
print("=" * 80)

device = y.columns[0]
print(f"\n🎯 Urządzenie: '{device}'")

y_device_train = y_train_fold[device]
y_device_test = y_test_fold[device]

print(f"\n📊 Dane treningowe dla '{device}':")
print(f"   y_device_train: {y_device_train.shape}")
print(f"   Pierwsze 10 wartości: {list(y_device_train.head(10).values)}")

n_positive = y_device_train.sum()
n_negative = (y_device_train == 0).sum()

print(f"\n📈 Statystyki:")
print(f"   Włączony (1): {n_positive} próbek ({n_positive / len(y_device_train) * 100:.1f}%)")
print(f"   Wyłączony (0): {n_negative} próbek ({n_negative / len(y_device_train) * 100:.1f}%)")

if n_positive < 2:
    print(f"\n⚠️  Za mało próbek włączonych ({n_positive} < 2)")
    print(f"   Pomijam trening, przewiduję zawsze 0")
else:
    print(f"\n✅ Wystarczająco danych, trenujemy model!")

    print(f"\n🌲 Tworzenie Random Forest:")
    print(f"   Parametry:")
    for key, val in config.RF_PARAMS.items():
        print(f"      {key:20s} = {val}")

    rf = RandomForestClassifier(**config.RF_PARAMS)

    print(f"\n🔧 Trenowanie modelu...")
    print(f"   Uczę się na {len(X_train_fold)} próbkach...")

    rf.fit(X_train_fold, y_device_train)

    print(f"   ✅ Model wytrenowany!")
    print(f"   Liczba drzew: {rf.n_estimators}")
    print(f"   Feature importances (3 najważniejsze):")
    importances = rf.feature_importances_
    indices = np.argsort(importances)[::-1][:3]
    for i in indices:
        print(f"      {X.columns[i]:10s}: {importances[i]:.4f}")

input("\n⏸️  Naciśnij ENTER aby przetestować model...")

# ============================================================================
# KROK 6: TESTOWANIE MODELU
# ============================================================================
print("\n" + "=" * 80)
print("KROK 6: TESTOWANIE MODELU")
print("=" * 80)

print(f"\n🧪 Predykcja na zbiorze testowym ({len(X_test_fold)} próbek)...")

y_pred = rf.predict(X_test_fold)

print(f"   ✅ Predykcje gotowe!")
print(f"   Wymiar: {y_pred.shape}")
print(f"   Pierwsze 10 predykcji: {list(y_pred[:10])}")

print(f"\n📊 Porównanie z prawdą:")
print(f"   {'Indeks':>8} {'Prawda':>8} {'Predykcja':>10} {'Status':>10}")
print(f"   {'-' * 40}")
for i in range(min(10, len(test_idx))):
    idx = test_idx[i]
    true_val = y_device_test.iloc[i]
    pred_val = y_pred[i]
    status = "✅" if true_val == pred_val else "❌"
    print(f"   {idx:8d} {true_val:8d} {pred_val:10d} {status:>10}")

# Oblicz accuracy
correct = (y_pred == y_device_test).sum()
total = len(y_device_test)
accuracy = correct / total

print(f"\n📈 Wyniki dla '{device}':")
print(f"   Poprawne: {correct}/{total}")
print(f"   Accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")

input("\n⏸️  Naciśnij ENTER aby zobaczyć proces dla WSZYSTKICH urządzeń...")

# ============================================================================
# KROK 7: TRENING WSZYSTKICH URZĄDZEŃ (FOLD 1)
# ============================================================================
print("\n" + "=" * 80)
print("KROK 7: TRENING WSZYSTKICH 18 URZĄDZEŃ")
print("=" * 80)

fold_models = {}
y_pred_fold = pd.DataFrame(index=test_idx, columns=y.columns)

for device_num, device in enumerate(y.columns, 1):
    print(f"\n[{device_num}/18] Trenowanie modelu dla '{device}'...")

    y_device_train = y_train_fold[device]
    y_device_test = y_test_fold[device]

    n_positive = y_device_train.sum()

    if n_positive < 2:
        print(f"   ⚠️  Tylko {n_positive} próbek włączonych - pomijam")
        y_pred_fold[device] = 0
        continue

    print(f"   📊 Próbki: {n_positive} włączonych / {len(y_device_train) - n_positive} wyłączonych")

    rf = RandomForestClassifier(**config.RF_PARAMS)
    rf.fit(X_train_fold, y_device_train)

    y_pred = rf.predict(X_test_fold)
    y_pred_fold[device] = y_pred

    fold_models[device] = rf

    # Accuracy dla tego urządzenia
    acc = (y_pred == y_device_test).sum() / len(y_device_test)
    print(f"   ✅ Accuracy: {acc:.4f} ({acc * 100:.2f}%)")

y_pred_fold = y_pred_fold.fillna(0).astype(int)

print(f"\n✅ Wszystkie modele wytrenowane!")
print(f"   Liczba modeli: {len(fold_models)}")

input("\n⏸️  Naciśnij ENTER aby obliczyć accuracy całego foldu...")

# ============================================================================
# KROK 8: ACCURACY CAŁEGO FOLDU
# ============================================================================
print("\n" + "=" * 80)
print("KROK 8: ACCURACY CAŁEGO FOLDU")
print("=" * 80)

print(f"\n📊 Porównanie predykcji z prawdą:")
print(f"   y_test_fold: {y_test_fold.shape}")
print(f"   y_pred_fold: {y_pred_fold.shape}")

comparison = (y_pred_fold == y_test_fold)

print(f"\n🔍 Przykład porównania (pierwsze 3 próbki, pierwsze 5 urządzeń):")
print(f"   {'Indeks':>8} | ", end="")
for col in y.columns[:5]:
    print(f"{col[:12]:>12} | ", end="")
print()
print(f"   {'-' * 80}")

for i in range(min(3, len(test_idx))):
    idx = test_idx[i]
    print(f"   {idx:8d} | ", end="")
    for col in y.columns[:5]:
        true_val = y_test_fold.iloc[i][col]
        pred_val = y_pred_fold.iloc[i][col]
        match = "✅" if true_val == pred_val else "❌"
        print(f"{true_val}/{pred_val} {match:>7} | ", end="")
    print()

correct = comparison.sum().sum()
total = y_pred_fold.size

fold_acc = correct / total

print(f"\n📈 WYNIKI FOLD 1:")
print(f"   Poprawne predykcje: {correct}")
print(f"   Wszystkie predykcje: {total}")
print(f"   Accuracy: {fold_acc:.4f} ({fold_acc * 100:.2f}%)")

print(f"\n💡 Interpretacja:")
print(f"   Model poprawnie przewidział {correct} z {total} predykcji")
print(f"   To {fold_acc * 100:.2f}% wszystkich predykcji")

input("\n⏸️  Naciśnij ENTER aby zobaczyć proces dla pozostałych foldów...")

# ============================================================================
# KROK 9: POZOSTAŁE FOLDY (SKRÓT)
# ============================================================================
print("\n" + "=" * 80)
print("KROK 9: TRENING POZOSTAŁYCH FOLDÓW (2-5)")
print("=" * 80)

best_fold_acc = fold_acc
best_fold_num = 1
all_fold_accs = [fold_acc]

for fold_num, train_idx, test_idx in fold_splits[1:]:
    print(f"\n{'=' * 80}")
    print(f"FOLD {fold_num}")
    print(f"{'=' * 80}")

    X_train_fold = X.iloc[train_idx]
    X_test_fold = X.iloc[test_idx]
    y_train_fold = y.iloc[train_idx]
    y_test_fold = y.iloc[test_idx]

    print(f"   Trenowanie {len(y.columns)} modeli...")

    fold_models_temp = {}
    y_pred_fold = pd.DataFrame(index=test_idx, columns=y.columns)

    for device in y.columns:
        y_device_train = y_train_fold[device]
        n_positive = y_device_train.sum()

        if n_positive < 2:
            y_pred_fold[device] = 0
            continue

        rf = RandomForestClassifier(**config.RF_PARAMS)
        rf.fit(X_train_fold, y_device_train)
        y_pred = rf.predict(X_test_fold)
        y_pred_fold[device] = y_pred
        fold_models_temp[device] = rf

    y_pred_fold = y_pred_fold.fillna(0).astype(int)

    correct = (y_pred_fold == y_test_fold).sum().sum()
    total = y_pred_fold.size
    fold_acc = correct / total
    all_fold_accs.append(fold_acc)

    print(f"   ✅ Accuracy: {fold_acc:.4f} ({fold_acc * 100:.2f}%)")

    if fold_acc > best_fold_acc:
        best_fold_acc = fold_acc
        best_fold_num = fold_num
        print(f"   🏆 NOWY NAJLEPSZY FOLD!")

input("\n⏸️  Naciśnij ENTER aby zobaczyć podsumowanie...")

# ============================================================================
# KROK 10: PODSUMOWANIE
# ============================================================================
print("\n" + "=" * 80)
print("KROK 10: PODSUMOWANIE CROSS-VALIDATION")
print("=" * 80)

print(f"\n📊 Wyniki wszystkich foldów:")
print(f"   {'Fold':>6} | {'Accuracy':>10} | {'Status':>10}")
print(f"   {'-' * 35}")
for i, acc in enumerate(all_fold_accs, 1):
    status = "🏆 BEST" if i == best_fold_num else ""
    print(f"   {i:6d} | {acc:10.4f} | {status:>10}")

mean_acc = np.mean(all_fold_accs)
std_acc = np.std(all_fold_accs)

print(f"\n📈 Statystyki:")
print(f"   Średnia accuracy: {mean_acc:.4f} ({mean_acc * 100:.2f}%)")
print(f"   Odchylenie std: {std_acc:.4f}")
print(f"   Min accuracy: {min(all_fold_accs):.4f}")
print(f"   Max accuracy: {max(all_fold_accs):.4f}")

print(f"\n🏆 NAJLEPSZY FOLD: {best_fold_num}")
print(f"   Accuracy: {best_fold_acc:.4f} ({best_fold_acc * 100:.2f}%)")
print(f"   Modele z tego foldu zostaną zapisane")

print(f"\n💡 CO TO OZNACZA?")
print(f"   1. Wytrenowaliśmy {len(y.columns)} modeli 5 razy (razem {len(y.columns) * 5} modeli)")
print(f"   2. Każdy fold testował na INNYCH próbkach")
print(f"   3. Średnia accuracy {mean_acc * 100:.2f}% oznacza, że model radzi sobie dobrze")
print(f"   4. Zapisujemy tylko modele z fold {best_fold_num} (najlepsze)")

print(f"\n✅ DEBUG ZAKOŃCZONY!")
print("=" * 80)