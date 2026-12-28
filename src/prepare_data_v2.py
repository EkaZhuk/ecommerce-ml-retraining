from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


PROJECT_ROOT = Path(__file__).resolve().parent.parent

SOURCE_PATH = PROJECT_ROOT / "data" / "backup_v1"
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed_v2"


def prepare_data_v2():

    print("Loading original data splits...")

    original_train = pd.read_csv(
        SOURCE_PATH / "train.csv"
    )

    test_df = pd.read_csv(
        SOURCE_PATH / "test.csv"
    )

    print(f"Original train rows: {len(original_train)}")
    print(f"Original test rows: {len(test_df)}")

    # Разделяем старый Train на новый Train и Validation
    train_df, validation_df = train_test_split(
        original_train,
        test_size=0.25,
        random_state=42,
        stratify=original_train["Revenue"],
    )

    # Проверяем общее количество строк
    total_rows = (
        len(train_df)
        + len(validation_df)
        + len(test_df)
    )

    assert total_rows == len(original_train) + len(test_df)

    # Проверяем отсутствие пересечений
    combined = pd.concat(
        [train_df, validation_df, test_df],
        ignore_index=True,
    )

    assert combined.duplicated().sum() == 0, (
        "Duplicate rows detected between datasets."
    )

    # Создаём новую папку
    OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

    # Сохраняем новые наборы данных
    train_df.to_csv(
        OUTPUT_PATH / "train.csv",
        index=False,
    )

    validation_df.to_csv(
        OUTPUT_PATH / "validation.csv",
        index=False,
    )

    test_df.to_csv(
        OUTPUT_PATH / "test.csv",
        index=False,
    )

    print("\nDATA PREPARATION V2 COMPLETED")
    print("-" * 40)

    print(f"Train rows:      {len(train_df)}")
    print(f"Validation rows: {len(validation_df)}")
    print(f"Test rows:       {len(test_df)}")
    print(f"Total rows:      {total_rows}")

    print("\nTrain target distribution:")
    print(train_df["Revenue"].value_counts(normalize=True))

    print("\nValidation target distribution:")
    print(validation_df["Revenue"].value_counts(normalize=True))

    print("\nTest target distribution:")
    print(test_df["Revenue"].value_counts(normalize=True))

    print("\nData integrity checks: PASSED")
    print(f"\nFiles saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    prepare_data_v2()