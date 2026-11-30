from pathlib import Path

# ŚCIEŻKI
BASE_DIR = Path(__file__).parent
DATASET_PATH = BASE_DIR / "Stany_ustalone_gotowe.xlsx"

OUTPUT_DIR = BASE_DIR / "output"
PROCESSED_DATA_DIR = OUTPUT_DIR / "processed_data"
MODELS_DIR = OUTPUT_DIR / "models"
RESULTS_DIR = OUTPUT_DIR / "results"

# Tworzenie folderów
for dir_path in [PROCESSED_DATA_DIR, MODELS_DIR, RESULTS_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)


# PARAMETRY DATASETU
TEST_SIZE = 0.2          # 20% danych na test
RANDOM_STATE = 42        # Powtarzalność wyników
MIN_SAMPLES = 20       # Minimum próbek na urządzenie

RF_PARAMS = {
    'n_estimators': 400,      # 400 drzew w lesie
    'max_features': 4,         # Losuje 4 cechy przy każdym podziale
    'min_samples_leaf': 3,     # Min. 3 próbki w liściu
    'max_depth': 35,           # Max głębokość drzewa (zapobiega overfitting)
    'class_weight': 'balanced', # Automatyczne wagi dla niezbalansowanych klas
    'random_state': 42,        # Powtarzalność
    'n_jobs': -1              # Użyj wszystkich rdzeni CPU
}

# CECHY (8 cech)
FEATURE_NAMES = ['IRMS', 'P', 'Q', 'PF', 'FW', 'HAR3rd', 'HAR5rd', 'HAR7rd']