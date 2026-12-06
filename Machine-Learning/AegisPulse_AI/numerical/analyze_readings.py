
import pandas as pd

from numerical.differentiation import calculate_rate_of_change
from numerical.integration import trapezoidal_integration


def analyze_readings(csv_path="data/synthetic_dataset.csv"):
    # 1. Read the sensor dataset
    df = pd.read_csv(csv_path)

    # 2. Extract temperature and power readings
    temperature = df["temperature"].to_numpy()
    power = df["power_value"].to_numpy()

    # 3. Calculate temperature change per minute
    temperature_rate = calculate_rate_of_change(
        temperature,
        time_step=1.0,
    )

    # 4. Estimate energy using the trapezoidal rule
    # Each reading represents one minute.
    energy_estimate = trapezoidal_integration(
        power,
        time_step=1.0 / 60.0,
    )

    # 5. Add the calculated rate to the dataset
    df["temperature_change_per_minute"] = temperature_rate

    # 6. Display the results
    print("Numerical analysis completed!")
    print("\nFirst five temperature readings:")
    print(df["temperature"].head().to_string(index=False))

    print("\nFirst five temperature change rates:")
    print(
        df["temperature_change_per_minute"]
        .head()
        .round(3)
        .to_string(index=False)
    )

    print(f"\nEstimated energy: {energy_estimate:.3f} power-hours")

    return df


if __name__ == "__main__":
    analyze_readings()
