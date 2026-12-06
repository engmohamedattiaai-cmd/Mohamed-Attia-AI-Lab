
import pandas as pd

from generate_data import generate_dataset


def test_generate_dataset_returns_dataframe():
    df = generate_dataset()

    assert isinstance(df, pd.DataFrame)
    assert not df.empty


def test_generate_dataset_has_required_columns():
    df = generate_dataset()

    required_columns = {
        "timestamp",
        "device_id",
        "temperature",
        "power_value",
        "scenario",
        "label",
    }

    assert required_columns.issubset(df.columns)
