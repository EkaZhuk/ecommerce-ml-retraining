
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_ROOT / "data" / "raw" / "online_shoppers_intention.csv"
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed"

OUTPUT_PATH.mkdir(parents=True, exist_ok=True)


def prepare_data():
    print("Loading dataset...")

    df = pd.read_csv(DATA_PATH)

    print(f"Original rows: {len(df)}")

    # Удаляем полные дубликаты
    df = df.drop_duplicates()

    print(f"Rows after removing duplicates: {len(df)}")

    # Разделяем признаки и целевую переменную
    X = df.drop(columns=["Revenue"])
    y = df["Revenue"]

    # Делим данные на train и test
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Возвращаем целевую переменную в таблицы
    train_df = X_train.copy()
    train_df["Revenue"] = y_train

    test_df = X_test.copy()
    test_df["Revenue"] = y_test

    # Сохраняем результаты
    train_df.to_csv(OUTPUT_PATH / "train.csv", index=False)
    test_df.to_csv(OUTPUT_PATH / "test.csv", index=False)

    print("\nDATA PREPARATION COMPLETED")
    print(f"Training rows: {len(train_df)}")
    print(f"Testing rows: {len(test_df)}")

    print("\nTrain target distribution:")
    print(train_df["Revenue"].value_counts(normalize=True))

    print("\nTest target distribution:")
    print(test_df["Revenue"].value_counts(normalize=True))

    print(f"\nFiles saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    prepare_data()
