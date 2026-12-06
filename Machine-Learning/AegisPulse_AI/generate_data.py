
from pathlib import Path

import numpy as np
import pandas as pd


def generate_dataset(n_samples=5000, random_state=42):
    """Generate synthetic IoT readings with simulated anomalies."""

    rng = np.random.default_rng(random_state)

    timestamps = pd.date_range(
        start="2026-01-01",
        periods=n_samples,
        freq="min",
    )

    # Normal temperature and power readings
    temperature = rng.normal(loc=30, scale=3, size=n_samples)
    power_value = rng.normal(loc=100, scale=10, size=n_samples)

    # 0 = Normal, 1 = Simulated anomaly
    label = np.zeros(n_samples, dtype=int)
    scenario = np.full(n_samples, "normal", dtype=object)

    # Select 10% of readings to represent simulated anomalies
    anomaly_count = int(n_samples * 0.10)
    anomaly_indices = rng.choice(
        n_samples,
        size=anomaly_count,
        replace=False,
    )

    for index in anomaly_indices:
        anomaly_type = rng.choice(
            ["temperature_spike", "power_anomaly", "sensor_fault"]
        )

        if anomaly_type == "temperature_spike":
            temperature[index] += rng.uniform(15, 30)

        elif anomaly_type == "power_anomaly":
            power_value[index] += rng.choice([-1, 1]) * rng.uniform(40, 80)

        else:
            # Simulated faulty sensor reading
            temperature[index] = rng.choice([0.0, 100.0])
            power_value[index] = rng.choice([0.0, 250.0])

        label[index] = 1
        scenario[index] = anomaly_type

    dataset = pd.DataFrame(
        {
            "timestamp": timestamps,
            "device_id": "IoT_Device_01",
            "temperature": temperature.round(2),
            "power_value": power_value.round(2),
            "scenario": scenario,
            "label": label,
        }
    )

    return dataset


def main():
    output_dir = Path("data")
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset = generate_dataset()
    output_path = output_dir / "synthetic_dataset.csv"
    dataset.to_csv(output_path, index=False)

    print("Dataset generated successfully!")
    print(f"File: {output_path.resolve()}")
    print(f"Total readings: {len(dataset)}")
    print(f"Normal readings: {(dataset['label'] == 0).sum()}")
    print(f"Simulated anomalies: {(dataset['label'] == 1).sum()}")
    print("\nFirst five rows:")
    print(dataset.head())


if __name__ == "__main__":
    main()
