# Multilabel-NILM

Wielo-etykietowa klasyfikacja urządzeń elektrycznych metodą NILM (*Non-Intrusive Load Monitoring*) z użyciem Random Forest. Projekt powstał jako praca inżynierska.

Na podstawie pojedynczego pomiaru parametrów prądu w stanie ustalonym system rozpoznaje, które z urządzeń są jednocześnie włączone.

## Jak to działa

- **Wejście:** 8 cech z pomiaru jednego cyklu sieci: `IRMS`, `P`, `Q`, `PF`, `FW` (1. harmoniczna prądu), `HAR3rd`, `HAR5rd`, `HAR7rd`.
- **Wyjście:** wektor binarny – dla każdego urządzenia 1 (włączone) lub 0 (wyłączone).
- **Model:** osobny `RandomForestClassifier` dla każdego urządzenia (podejście *binary relevance*), z `class_weight='balanced'` dla rzadkich klas.
- **Walidacja:** 5-krotna walidacja krzyżowa (`StratifiedKFold`, stratyfikacja po pierwszym urządzeniu).
- **Przygotowanie etykiet:** `sandwich_maker` i `toaster` scalone w jedną klasę; urządzenia z mniej niż `MIN_SAMPLES = 20` próbkami są usuwane.

## Struktura projektu

```
.
├── config.py                  # ścieżki, parametry RF, nazwy cech
├── feature_extraction.py      # Excel -> features.csv + labels.csv
├── main.py                    # trening, ewaluacja, zapis wyników
├── predict_app.py             # interaktywna demonstracja predykcji
├── Stany_ustalone_gotowe.xlsx # zbiór danych
├── model_training/
│   ├── __init__.py
│   ├── training.py            # ModelTrainer – CV + trening modeli
│   ├── evaluation.py          # metryki per urządzenie i globalne
│   └── analysis.py            # feature importance, zapis modeli i wyników
└── output/                    # tworzony automatycznie
    ├── processed_data/        # features.csv, labels.csv
    ├── models/                # modele .pkl + models_metadata.json
    └── results/               # metryki, feature importance, cv_predictions.pkl
```

## Wymagania

- Python 3.9+
- `pandas`, `numpy`, `scikit-learn`, `openpyxl`

```bash
pip install pandas numpy scikit-learn openpyxl
```

## Uruchomienie

Kroki należy wykonać w tej kolejności:

```bash
# 1. Ekstrakcja cech i etykiet ze zbioru danych
python feature_extraction.py

# 2. Trening, walidacja krzyżowa, ewaluacja i zapis modeli
python main.py

# 3. (opcjonalnie) Interaktywna demonstracja
python predict_app.py
```

### Demonstracja (`predict_app.py`)

Menu pozwala:
1. **Losowa próbka** – wybiera próbkę ze zbiorów testowych CV, pokazuje wykryte urządzenia z prawdopodobieństwami i porównuje je z prawdziwymi etykietami.
2. **Ręczne wprowadzenie** – użytkownik podaje 8 wartości cech i dostaje listę wykrytych urządzeń.

## Parametry modelu

Zdefiniowane w `config.py`:

| Parametr | Wartość |
|---|---|
| `n_estimators` | 400 |
| `max_features` | 4 |
| `min_samples_leaf` | 3 |
| `max_depth` | 35 |
| `class_weight` | `balanced` |
| `random_state` | 42 |

## Wyniki

Po uruchomieniu `main.py` w `output/results/` znajdują się:

- `per_device_results.csv` – Precision, Recall i F1 dla każdego urządzenia (średnia z foldów),
- `global_metrics.json` – Global Accuracy i Global F-score oraz wyniki per fold,
- `feature_importance.json` – średnia ważność cech ze wszystkich modeli i foldów,
- `cv_predictions.pkl` – predykcje i modele z każdego foldu.

Modele zapisane w `output/models/` pochodzą z foldu o najwyższej accuracy.

## Dane

Zbiór `Stany_ustalone_gotowe.xlsx` zawiera pomiary stanów ustalonych (prąd, moc czynna i bierna, współczynnik mocy, harmoniczne) wraz z etykietami włączonych urządzeń. Liczby w formacie z przecinkiem dziesiętnym oraz z sufiksami (np. `0,999 CAP`) są czyszczone w `feature_extraction.py`.

## Autor

Aleksander Kret – praca inżynierska, informatyka.
