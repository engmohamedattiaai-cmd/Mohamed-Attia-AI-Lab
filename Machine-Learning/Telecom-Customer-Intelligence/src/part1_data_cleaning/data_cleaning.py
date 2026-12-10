
from pathlib import Path
import pandas as pd

from data_loading import load_datasets


# تحديد مسارات المشروع
PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_PATH = PROJECT_ROOT / "data" / "processed"

# إنشاء مجلد processed لو مش موجود
PROCESSED_PATH.mkdir(parents=True, exist_ok=True)


def clean_dataset(df, dataset_name):
    print(f"\nCleaning {dataset_name}...")

    # الاحتفاظ بنسخة من البيانات الأصلية
    cleaned_df = df.copy()

    # تنظيف أسماء الأعمدة
    cleaned_df.columns = cleaned_df.columns.str.strip()

    # تنظيف الأعمدة النصية
    for column in cleaned_df.select_dtypes(include=["object", "string"]).columns:
        cleaned_df[column] = cleaned_df[column].str.strip()

    # تحويل النصوص الفارغة إلى Missing Values
    cleaned_df = cleaned_df.replace(r"^\s*$", pd.NA, regex=True)

    print("Original shape:", df.shape)
    print("Cleaned shape:", cleaned_df.shape)
    print("Missing values:", cleaned_df.isna().sum().sum())

    return cleaned_df


def save_dataset(df, filename):
    file_path = PROCESSED_PATH / filename
    df.to_csv(file_path, index=False)
    print(f"Saved successfully: {file_path}")


if __name__ == "__main__":

    # تحميل البيانات
    customers, usage_behavior, service_transactions = load_datasets()

    # تنظيف البيانات
    customers_cleaned = clean_dataset(customers, "Customers")
    usage_cleaned = clean_dataset(usage_behavior, "Usage Behavior")
    transactions_cleaned = clean_dataset(
        service_transactions, "Service Transactions"
    )

    # حفظ الملفات
    save_dataset(customers_cleaned, "customers_cleaned.csv")
    save_dataset(usage_cleaned, "usage_behavior_cleaned.csv")
    save_dataset(transactions_cleaned, "service_transactions_cleaned.csv")

    print("\nAll datasets cleaned and saved successfully!")

