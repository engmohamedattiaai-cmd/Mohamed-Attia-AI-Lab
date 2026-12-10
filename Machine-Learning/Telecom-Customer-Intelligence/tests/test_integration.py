
import pandas as pd


def test_customer_segments_merge():
    customers = pd.DataFrame({
        "customer_id": ["C001", "C002", "C003"],
        "monthly_bill_egp": [100, 200, 300]
    })

    segments = pd.DataFrame({
        "customer_id": ["C001", "C002", "C003"],
        "cluster": [0, 1, 0]
    })

    merged = customers.merge(
        segments,
        on="customer_id",
        how="inner"
    )

    assert len(merged) == 3
    assert "cluster" in merged.columns
    assert merged["cluster"].notnull().all()


def test_segment_churn_calculation():
    df = pd.DataFrame({
        "cluster": [0, 0, 1, 1],
        "churn": ["Yes", "No", "Yes", "Yes"]
    })

    churn_rates = (
        df.assign(churned=df["churn"].eq("Yes"))
        .groupby("cluster")["churned"]
        .mean()
    )

    assert churn_rates.loc[0] == 0.5
    assert churn_rates.loc[1] == 1.0


def test_merged_data_has_customer_ids():
    customers = pd.DataFrame({
        "customer_id": ["C001", "C002"],
        "age": [25, 30]
    })

    segments = pd.DataFrame({
        "customer_id": ["C001", "C002"],
        "cluster": [0, 1]
    })

    merged = customers.merge(
        segments,
        on="customer_id",
        how="inner"
    )

    assert merged["customer_id"].notnull().all()
    assert merged["customer_id"].is_unique


def test_no_customers_lost_during_merge():
    customers = pd.DataFrame({
        "customer_id": ["C001", "C002", "C003"]
    })

    segments = pd.DataFrame({
        "customer_id": ["C001", "C002", "C003"],
        "cluster": [0, 1, 0]
    })

    merged = customers.merge(
        segments,
        on="customer_id",
        how="inner",
        validate="one_to_one"
    )

    assert len(merged) == len(customers)
