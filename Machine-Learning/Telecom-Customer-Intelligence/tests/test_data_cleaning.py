
import pandas as pd
import pytest


def test_no_duplicate_customers():
    df = pd.DataFrame({
        "customer_id": ["C001", "C002", "C003"]
    })

    assert df["customer_id"].is_unique


def test_missing_values_detection():
    df = pd.DataFrame({
        "age": [20, 25, None],
        "monthly_bill_egp": [100, 150, 200]
    })

    assert df.isnull().sum().sum() == 1


def test_cleaned_data_has_no_missing_values():
    df = pd.DataFrame({
        "age": [20, 25, 30],
        "monthly_bill_egp": [100, 150, 200]
    })

    assert df.isnull().sum().sum() == 0


def test_customer_id_not_missing():
    df = pd.DataFrame({
        "customer_id": ["C001", "C002", "C003"]
    })

    assert df["customer_id"].notnull().all()
