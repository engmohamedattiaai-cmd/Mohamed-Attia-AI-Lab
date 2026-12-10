
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# Project directories
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = PROJECT_ROOT / "data" / "processed"

OUTPUT_PATH = (
    PROJECT_ROOT / "outputs" / "part1_eda" / "figures"
)

OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")


def find_column(df, possible_names):
    """Find a column using possible column names."""

    for column in df.columns:
        if column.lower().strip() in possible_names:
            return column

    return None


def load_cleaned_data():
    """Load cleaned datasets."""

    customers = pd.read_csv(
        DATA_PATH / "customers_cleaned.csv"
    )

    usage = pd.read_csv(
        DATA_PATH / "usage_behavior_cleaned.csv"
    )

    transactions = pd.read_csv(
        DATA_PATH / "service_transactions_cleaned.csv"
    )

    return customers, usage, transactions


def plot_churn_distribution(customers):
    """Visualize customer churn distribution."""

    churn_col = find_column(
        customers,
        {"churn"}
    )

    if churn_col is None:
        print("Churn column not found.")
        return

    plt.figure(figsize=(7, 5))

    sns.countplot(
        data=customers,
        x=churn_col
    )

    plt.title("Customer Churn Distribution")
    plt.xlabel("Churn")
    plt.ylabel("Number of Customers")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_PATH / "01_churn_distribution.png"
    )

    plt.close()


def plot_monthly_bill(customers):
    """Visualize monthly bill distribution."""

    bill_col = find_column(
        customers,
        {"monthly_bill_egp", "monthly_bill"}
    )

    if bill_col is None:
        print("Monthly bill column not found.")
        return

    plt.figure(figsize=(7, 5))

    sns.histplot(
        data=customers,
        x=bill_col,
        kde=True
    )

    plt.title("Monthly Bill Distribution")
    plt.xlabel("Monthly Bill (EGP)")
    plt.ylabel("Frequency")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_PATH / "02_monthly_bill_distribution.png"
    )

    plt.close()


def plot_usage_vs_bill(customers):
    """Explore relationship between usage and monthly bill."""

    usage_col = find_column(
        customers,
        {"data_usage_gb"}
    )

    bill_col = find_column(
        customers,
        {"monthly_bill_egp", "monthly_bill"}
    )

    if usage_col is None or bill_col is None:
        print("Usage or bill column not found.")
        return

    plt.figure(figsize=(7, 5))

    sns.scatterplot(
        data=customers,
        x=usage_col,
        y=bill_col
    )

    plt.title("Data Usage vs Monthly Bill")
    plt.xlabel("Data Usage (GB)")
    plt.ylabel("Monthly Bill (EGP)")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_PATH / "03_usage_vs_bill.png"
    )

    plt.close()


def plot_correlation(customers):
    """Visualize correlations between numerical features."""

    numeric_data = customers.select_dtypes(
        include="number"
    )

    if numeric_data.shape[1] < 2:
        print("Not enough numeric columns for correlation.")
        return

    correlation = numeric_data.corr()

    plt.figure(figsize=(12, 8))

    sns.heatmap(
        correlation,
        annot=True,
        cmap="coolwarm",
        fmt=".2f"
    )

    plt.title("Numerical Features Correlation")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_PATH / "04_correlation_heatmap.png"
    )

    plt.close()


def plot_usage_features(usage):
    """Visualize numerical usage behavior features."""

    numeric_columns = usage.select_dtypes(
        include="number"
    ).columns

    if len(numeric_columns) == 0:
        print("No numerical usage features found.")
        return

    selected_columns = list(numeric_columns[:6])

    plt.figure(figsize=(11, 6))

    sns.boxplot(
        data=usage[selected_columns]
    )

    plt.title("Usage Behavior Features Distribution")
    plt.xticks(rotation=30)

    plt.tight_layout()

    plt.savefig(
        OUTPUT_PATH / "05_usage_behavior_boxplot.png"
    )

    plt.close()


def analyze_churn_rate(customers):
    """Calculate overall customer churn rate."""

    churn_col = find_column(
        customers,
        {"churn"}
    )

    if churn_col is None:
        print("Churn column not found.")
        return

    churn_rate = (
        customers[churn_col]
        .astype(str)
        .str.strip()
        .str.lower()
        .isin(["yes", "1", "true", "churned"])
        .mean() * 100
    )

    print("\nCustomer Churn Rate:")
    print(f"{churn_rate:.2f}%")

    print("\nChurn Value Counts:")
    print(customers[churn_col].value_counts())


def save_summary(customers, usage, transactions):
    """Save numerical summary statistics."""

    summary = {
        "customers": customers.describe(
            include="all"
        ).to_string(),

        "usage_behavior": usage.describe(
            include="all"
        ).to_string(),

        "service_transactions": transactions.describe(
            include="all"
        ).to_string()
    }

    output_file = (
        PROJECT_ROOT / "outputs" / "part1_eda"
        / "eda_summary.txt"
    )

    with open(output_file, "w", encoding="utf-8") as file:
        for name, content in summary.items():
            file.write(f"\n{'=' * 50}\n")
            file.write(f"{name.upper()}\n")
            file.write(f"{'=' * 50}\n")
            file.write(content)
            file.write("\n")

    print("\nEDA summary saved:", output_file)


if __name__ == "__main__":

    customers, usage, transactions = load_cleaned_data()

    print("EDA Started Successfully!")

    analyze_churn_rate(customers)

    plot_churn_distribution(customers)
    plot_monthly_bill(customers)
    plot_usage_vs_bill(customers)
    plot_correlation(customers)
    plot_usage_features(usage)

    save_summary(
        customers,
        usage,
        transactions
    )

    print("\nEDA Analysis Completed!")
    print("Figures saved in:", OUTPUT_PATH)
