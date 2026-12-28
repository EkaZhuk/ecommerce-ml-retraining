
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# Пути к файлам
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "online_shoppers_intention.csv"
REPORTS_PATH = PROJECT_ROOT / "reports"

REPORTS_PATH.mkdir(exist_ok=True)


def run_eda():
    print("=" * 50)
    print("EXPLORATORY DATA ANALYSIS")
    print("=" * 50)

    # 1. Загружаем данные
    df = pd.read_csv(DATA_PATH)

    print("\n1. DATASET INFO")
    print(f"Rows: {df.shape[0]}")
    print(f"Columns: {df.shape[1]}")

    # 2. Проверяем типы данных
    print("\n2. DATA TYPES")
    print(df.dtypes)

    # 3. Проверяем пропуски
    print("\n3. MISSING VALUES")
    missing = df.isnull().sum()
    print(missing[missing > 0])

    # 4. Проверяем дубликаты
    print("\n4. DUPLICATES")
    print(f"Duplicates: {df.duplicated().sum()}")

    # 5. Статистика числовых признаков
    print("\n5. NUMERIC STATISTICS")
    print(df.describe())

    # 6. Анализ целевой переменной
    print("\n6. TARGET DISTRIBUTION")
    print(df["Revenue"].value_counts())
    print("\nTarget percentage:")
    print(df["Revenue"].value_counts(normalize=True) * 100)

    # 7. График распределения покупок
    plt.figure(figsize=(7, 5))
    sns.countplot(data=df, x="Revenue")
    plt.title("Distribution of Purchase Intentions")
    plt.xlabel("Purchase")
    plt.ylabel("Number of sessions")
    plt.tight_layout()

    plt.savefig(REPORTS_PATH / "revenue_distribution.png")
    plt.close()

    # 8. Корреляционная матрица числовых признаков
    numeric_df = df.select_dtypes(include="number")

    plt.figure(figsize=(12, 8))
    sns.heatmap(
        numeric_df.corr(),
        annot=True,
        fmt=".2f",
        cmap="coolwarm"
    )
    plt.title("Correlation Matrix")
    plt.tight_layout()

    plt.savefig(REPORTS_PATH / "correlation_matrix.png")
    plt.close()

    # 9. Сохраняем текстовый отчёт
    with open(REPORTS_PATH / "eda_report.txt", "w", encoding="utf-8") as file:
        file.write("EXPLORATORY DATA ANALYSIS\n")
        file.write(f"Rows: {df.shape[0]}\n")
        file.write(f"Columns: {df.shape[1]}\n")
        file.write(f"Duplicates: {df.duplicated().sum()}\n")
        file.write("\nMissing values:\n")
        file.write(missing.to_string())
        file.write("\n\nTarget distribution:\n")
        file.write(df["Revenue"].value_counts().to_string())

    print("\nEDA COMPLETED SUCCESSFULLY!")
    print(f"Reports saved to: {REPORTS_PATH}")


if __name__ == "__main__":
    run_eda()
