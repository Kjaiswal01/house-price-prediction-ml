from pathlib import Path
import numpy as np
import pandas as pd


def generate_and_save_housing_data(
    raw_dir: str = "data/raw",
    filename: str = "navi_mumbai_housing.csv",
    n_samples: int = 5000,
    random_state: int = 42,
) -> pd.DataFrame:
    """Generate and persist a realistic Navi Mumbai & MMR housing dataset."""
    rng = np.random.default_rng(random_state)

    output_dir = Path(raw_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    file_path = output_dir / filename

    # Realistic base price per sq. ft. (in INR) across MMR / Navi Mumbai localities
    locality_rates = {
        "Panvel": 8200,
        "Kharghar": 11500,
        "CBD Belapur": 13500,
        "Nerul": 15200,
        "Vashi": 17500,
        "Thane West": 14800,
        "Andheri West": 26500,
    }
    localities = rng.choice(
        list(locality_rates.keys()),
        size=n_samples,
        p=[0.18, 0.22, 0.12, 0.14, 0.12, 0.14, 0.08],
    )

    bhk = rng.choice([1, 2, 3, 4], size=n_samples, p=[0.28, 0.44, 0.22, 0.06])

    # Carpet area scales realistically with BHK
    base_area = {1: 480, 2: 760, 3: 1120, 4: 1580}
    carpet_area_sqft = np.array(
        [int(rng.normal(base_area[b], base_area[b] * 0.14)) for b in bhk]
    )
    carpet_area_sqft = np.clip(carpet_area_sqft, 320, 2600)

    bathrooms = np.clip(bhk + rng.choice([-1, 0, 1], size=n_samples, p=[0.1, 0.75, 0.15]), 1, 5).astype(float)
    floor_num = rng.integers(1, 28, size=n_samples)
    age_years = rng.integers(0, 25, size=n_samples).astype(float)
    parking = rng.choice([0, 1, 2], size=n_samples, p=[0.25, 0.60, 0.15])
    furnishing = rng.choice(
        ["Unfurnished", "Semi-Furnished", "Furnished"],
        size=n_samples,
        p=[0.35, 0.45, 0.20],
    )

    # Calculate realistic property price in Lakhs (INR)
    furnishing_bonus = {"Unfurnished": 0.0, "Semi-Furnished": 4.5, "Furnished": 11.0}
    base_rates = np.array([locality_rates[loc] for loc in localities])
    furnish_add = np.array([furnishing_bonus[f] for f in furnishing])

    raw_price_inr = (
        carpet_area_sqft * base_rates
        + (floor_num * 35000)
        + (parking * 350000)
        - (age_years * 95000)
    )
    price_lakhs = (raw_price_inr / 100000.0) + furnish_add + rng.normal(0, 6.5, size=n_samples)
    price_lakhs = np.round(np.clip(price_lakhs, 22.0, None), 2)

    # Inject realistic missing values (~4%) in two columns to practice cleaning
    missing_age_idx = rng.choice(n_samples, size=int(n_samples * 0.04), replace=False)
    missing_bath_idx = rng.choice(n_samples, size=int(n_samples * 0.03), replace=False)
    age_years[missing_age_idx] = np.nan
    bathrooms[missing_bath_idx] = np.nan

    df = pd.DataFrame(
        {
            "locality": localities,
            "bhk": bhk,
            "carpet_area_sqft": carpet_area_sqft,
            "bathrooms": bathrooms,
            "floor_num": floor_num,
            "age_years": age_years,
            "parking": parking,
            "furnishing": furnishing,
            "price_lakhs": price_lakhs,
        }
    )

    df.to_csv(file_path, index=False)
    print(f"Dataset saved successfully to: {file_path}")
    print(f"Shape: {df.shape[0]} rows, {df.shape[1]} columns")
    print("\nMissing values per column:")
    print(df.isnull().sum())
    print("\nFirst 5 rows:")
    print(df.head())
    print("\nSummary Statistics (Numerical):")
    print(df.describe().round(2))

    return df


if __name__ == "__main__":
    generate_and_save_housing_data()
