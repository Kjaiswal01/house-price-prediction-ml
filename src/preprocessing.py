from pathlib import Path
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERICAL_FEATURES = [
    "bhk",
    "carpet_area_sqft",
    "bathrooms",
    "floor_num",
    "age_years",
    "parking",
]
CATEGORICAL_FEATURES = ["locality", "furnishing"]
TARGET_COLUMN = "price_lakhs"


def build_preprocessor() -> ColumnTransformer:
    """Create a scikit-learn ColumnTransformer for numerical and categorical features."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERICAL_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )
    return preprocessor


def prepare_data(
    raw_path: str = "data/raw/navi_mumbai_housing.csv",
    processed_dir: str = "data/processed",
    model_dir: str = "models",
    test_size: float = 0.2,
    random_state: int = 42,
):
    """Load raw data, split into train/test, fit preprocessor on train, and save artifacts."""
    df = pd.read_csv(raw_path)

    X = df[NUMERICAL_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET_COLUMN]

    # 1. Split BEFORE fitting transformers to prevent data leakage
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    # 2. Fit preprocessor ONLY on X_train, then transform both X_train and X_test
    preprocessor = build_preprocessor()
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    feature_names = preprocessor.get_feature_names_out()

    # 3. Save processed datasets and fitted preprocessor artifact
    Path(processed_dir).mkdir(parents=True, exist_ok=True)
    Path(model_dir).mkdir(parents=True, exist_ok=True)

    pd.DataFrame(X_train_processed, columns=feature_names).to_csv(
        Path(processed_dir) / "X_train.csv", index=False
    )
    pd.DataFrame(X_test_processed, columns=feature_names).to_csv(
        Path(processed_dir) / "X_test.csv", index=False
    )
    y_train.to_csv(Path(processed_dir) / "y_train.csv", index=False)
    y_test.to_csv(Path(processed_dir) / "y_test.csv", index=False)

    preprocessor_path = Path(model_dir) / "preprocessor.joblib"
    joblib.dump(preprocessor, preprocessor_path)

    print("Preprocessing completed successfully!")
    print(f"X_train shape: {X_train_processed.shape} | X_test shape: {X_test_processed.shape}")
    print(f"Transformed feature names ({len(feature_names)} total):")
    for name in feature_names:
        print(f"  - {name}")
    print(f"\nSaved fitted preprocessor to: {preprocessor_path}")


if __name__ == "__main__":
    prepare_data()
