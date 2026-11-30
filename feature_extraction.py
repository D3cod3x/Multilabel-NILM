import pandas as pd
import numpy as np
import config

class FeatureExtractor:

    def __init__(self):
        self.data = None
        self.features = None
        self.labels = None

    def load_data(self):

        print("\n" + "="*80)
        print("WCZYTYWANIE DANYCH")
        print("="*80)

        self.data = pd.read_excel(config.DATASET_PATH)

        print(f"✓ Wczytano: {len(self.data)} próbek")
        print(f"✓ Kolumny: {len(self.data.columns)}")

    def _clean_number(self, value):
        # Uniwersalna funkcja czyszcząca liczby
        #
        # Obsługuje:
        # - '8,029945' → 8.029945
        # - '0,999 CAP' → 0.999
        # - '0,999CAP' → 0.999
        # - '123.456' → 123.456
        # - 42 → 42.0
        if isinstance(value, (int, float)):
            return float(value)

        try:
            val = str(value).strip()

            # Usuń litery, zostaw tylko cyfry i , . -
            cleaned = ''
            for char in val:
                if char.isdigit() or char in [',', '.', '-']:
                    cleaned += char
                else:
                    break

            val = cleaned
            val = val.replace(',', '.')
            return float(val)

        except:
            return 0.0

    def extract_features(self):
        # Wyekstrahuj wszystkie 8 cech
        print("\n" + "="*80)
        print("EKSTRAKCJA CECH")
        print("="*80)

        features = pd.DataFrame()

        # 1. IRMS
        features['IRMS'] = self.data['RMS I1 (Cycle) [A]'].apply(self._clean_number)
        print("  ✓ IRMS")

        # 2. P
        features['P'] = self.data['Active Power 1 (Cycle) [W]'].apply(self._clean_number)
        print("  ✓ P")

        # 3. Q
        features['Q'] = self.data['Reactive Power 1 (Cycle) [VAr]'].apply(self._clean_number)
        print("  ✓ Q")

        # 4. PF
        features['PF'] = self.data['Power Factor 1 (Cycle) (Load)'].apply(self._clean_number)
        print("  ✓ PF")

        # 5. FW
        features['FW'] = self.data['Voltage and Current - Harmonics Amplitude I1 Harmonic 1 (Cycle) [A]'].apply(self._clean_number)
        print("  ✓ FW")

        # 6. HAR3rd
        features['HAR3rd'] = self.data['Voltage and Current - Harmonics Amplitude I1 Harmonic 3 (Cycle) [A]'].apply(self._clean_number)
        print("  ✓ HAR3rd")

        # 7. HAR5rd
        features['HAR5rd'] = self.data['Voltage and Current - Harmonics Amplitude I1 Harmonic 5 (Cycle) [A]'].apply(self._clean_number)
        print("  ✓ HAR5rd")

        # 8. HAR7rd
        features['HAR7rd'] = self.data['Voltage and Current - Harmonics Amplitude I1 Harmonic 7 (Cycle) [A]'].apply(self._clean_number)
        print("  ✓ HAR7rd")

        self.features = features
        print(f"\n✓ Wyekstrahowano: {len(features)} × {len(features.columns)} cech")

        return features

    def extract_labels(self):
        print("\n" + "="*80)
        print("EKSTRAKCJA ETYKIET")
        print("="*80)

        # Kolumny 2-27 to urządzenia
        device_cols = self.data.columns[2:27]
        labels = self.data[device_cols].copy()
        labels = labels.fillna(0).astype(int)

        # POŁĄCZ sandwich_maker i toaster
        if 'sandwich_maker' in labels.columns and 'toaster' in labels.columns:
            print("\nŁączenie sandwich_maker + toaster → sandwich_maker")
            # Jeśli którekolwiek jest 1, to wynikowa kolumna = 1
            labels['sandwich_maker'] = labels[['sandwich_maker', 'toaster']].max(axis=1)
            # Usuń kolumnę toaster
            labels = labels.drop(columns=['toaster'])
            print("  ✓ Połączono")

        # Policz próbki
        device_counts = labels.sum()

        print(f"\nLiczba próbek per urządzenie:")
        print("-" * 60)

        for device, count in device_counts.items():
            status = "✓ OK" if count >= config.MIN_SAMPLES else "✗ USUŃ"
            print(f"  {device:30s}: {count:4d} [{status}]")

        # Usuń rzadkie
        rare_devices = device_counts[device_counts < config.MIN_SAMPLES].index
        labels = labels.drop(columns=rare_devices)

        print("-" * 60)
        print(f"✗ Usuniętych: {len(rare_devices)}")
        print(f"✓ Pozostałych: {len(labels.columns)}")

        self.labels = labels
        return labels

    def save_data(self):
        # Zapisz dane
        print("\n" + "="*80)
        print("ZAPIS DANYCH")
        print("="*80)

        features_path = config.PROCESSED_DATA_DIR / "features.csv"
        self.features.to_csv(features_path, index=False)
        print(f"✓ features.csv ({self.features.shape})")

        labels_path = config.PROCESSED_DATA_DIR / "labels.csv"
        self.labels.to_csv(labels_path, index=False)
        print(f"✓ labels.csv ({self.labels.shape})")

        print(f"\n✓ Zapisano w: {config.PROCESSED_DATA_DIR}")
        print("="*80)


def main():
    extractor = FeatureExtractor()
    extractor.load_data()
    extractor.extract_features()
    extractor.extract_labels()
    extractor.save_data()


if __name__ == "__main__":
    main()