import pandas as pd
import pickle
import json
import config
import numpy as np

def load():
    print("\n" + "="*80)
    print("WCZYTYWANIE SYSTEMU NILM")
    print("="*80)

    # Modele
    with open(config.MODELS_DIR / "models_metadata.json", 'r', encoding='utf-8') as f:
        metadata = json.load(f)

    models = {}
    for device in metadata['devices']:
        safe = device.replace(' ', '_').replace('.', '_')
        with open(config.MODELS_DIR / f"{safe}.pkl", 'rb') as f:
            models[device] = pickle.load(f)

    # Dane CV
    with open(config.RESULTS_DIR / 'cv_predictions.pkl', 'rb') as f:
        cv_data = pickle.load(f)

    features = pd.read_csv(config.PROCESSED_DATA_DIR / "features.csv")

    samples = []
    for fold in cv_data:
        X = features.iloc[fold['test_idx']]
        y = fold['y_true']
        for i, idx in enumerate(fold['test_idx']):
            samples.append({'X': X.iloc[[i]], 'y': y.iloc[i].values, 'idx': idx})

    print(f"✓ {len(models)} modeli, {len(samples)} próbek")
    print("="*80)
    return models, samples

def predict(models, X):
    # Predykcja
    result = {}
    for device, model in models.items():
        pred = model.predict(X)[0]
        prob = model.predict_proba(X)[0][1]
        if pred == 1:
            result[device] = prob
    return result


def show(X, result, y_true=None):
    print("\n" + "="*80)
    print("PARAMETRY:")
    print("="*80)
    for name in config.FEATURE_NAMES:
        print(f"  {name:10s}: {X[name].values[0]:8.2f}")

    print("\n" + "="*80)
    print("WYKRYTE URZĄDZENIA:")
    print("="*80)
    if result:
        for device, prob in sorted(result.items(), key=lambda x: -x[1]):
            print(f"  {device:30s} {prob*100:.1f}%")
    else:
        print("  (brak)")

    if y_true is not None:
        devices_list = list(predict.models_cache.keys())
        true = [d for i, d in enumerate(devices_list) if y_true[i] == 1]
        pred = list(result.keys())

        print("\n" + "="*80)
        print("WERYFIKACJA:")
        print("="*80)
        print(f"  Prawda:     {', '.join(true) if true else '(brak)'}")
        print(f"  Predykcja:  {', '.join(pred) if pred else '(brak)'}")
        print(f"  {'✅' if set(pred)==set(true) else '❌'}")

    print("="*80)

def main():
    try:
        models, samples = load()
    except:
        print("\nBŁĄD: Uruchom najpierw: python main.py")
        return


    predict.models_cache = models

    while True:
        print("\n[1] Losowa próbka  [2] Ręczne  [0] Wyjście")
        choice = input("Wybór: ").strip()

        if choice == '1':
            # Losowa
            s = np.random.choice(samples)
            print(f"\n→ Próbka #{s['idx']}")
            result = predict(models, s['X'])
            show(s['X'], result, s['y'])

        elif choice == '2':
            # Ręczne
            print("\nWprowadź 8 wartości (ENTER = przykład):")
            ex = [10.5, 2400, 350, 0.85, 14.2, 3.5, 1.8, 0.9]
            vals = []
            for i, name in enumerate(config.FEATURE_NAMES):
                v = input(f"  {name} ({ex[i]}): ").strip()
                vals.append(float(v) if v else ex[i])

            X = pd.DataFrame([vals], columns=config.FEATURE_NAMES)
            result = predict(models, X)
            show(X, result)

        elif choice == '0':
            break

        input("\nENTER...")

if __name__ == "__main__":
    main()