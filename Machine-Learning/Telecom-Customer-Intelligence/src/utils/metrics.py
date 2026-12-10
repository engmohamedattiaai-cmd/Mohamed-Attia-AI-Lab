
def safe_divide(numerator, denominator):
    """Divide safely and return 0 if denominator is zero."""
    if denominator == 0:
        return 0
    return numerator / denominator


def calculate_percentage(part, total):
    """Calculate percentage safely."""
    return safe_divide(part, total) * 100


def calculate_churn_rate(data, churn_column="churn"):
    """Calculate customer churn rate."""
    if churn_column not in data.columns:
        raise ValueError(f"Column '{churn_column}' not found.")

    total_customers = len(data)

    if total_customers == 0:
        return 0

    churned_customers = (
        data[churn_column]
        .astype(str)
        .str.strip()
        .str.lower()
        .isin(["yes", "1", "true"])
        .sum()
    )

    return calculate_percentage(churned_customers, total_customers)


def validate_columns(data, required_columns):
    """Check whether required columns exist in a DataFrame."""
    missing_columns = [
        column for column in required_columns
        if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    return True


def format_percentage(value, decimals=2):
    """Format a number as a percentage string."""
    return f"{value:.{decimals}f}%"


if __name__ == "__main__":
    print("Helpers Utility")
    print("----------------")

    print("Percentage:", format_percentage(
        calculate_percentage(25, 100)
    ))

    print("Safe Division:", safe_divide(10, 2))
