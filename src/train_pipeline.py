"""Production ML & Data Processing Pipeline for APL Logistics Supply Chain Analytics."""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "APL_Logistics.csv"
MODELS_DIR = PROJECT_ROOT / "models"

REDUNDANT_COLUMNS = [
    "Benefit per order",
    "Sales per customer",
    "Order Customer Id",
    "Order Item Product Price",
]

NUMERIC_FEATURES = [
    "Order Item Discount Rate",
    "Order Item Quantity",
    "Product Price",
]

CATEGORICAL_FEATURES = [
    "Market",
    "Customer Segment",
    "Shipping Mode",
]


def load_data(filepath: Path = DATA_PATH) -> pd.DataFrame:
    """Load dataset with UTF-8 to Latin-1 encoding fallback."""
    try:
        df = pd.read_csv(filepath, encoding="utf-8")
        print(f"Loaded dataset with UTF-8 encoding: {df.shape[0]:,} rows, {df.shape[1]} columns")
    except UnicodeDecodeError:
        df = pd.read_csv(filepath, encoding="latin1")
        print(f"Loaded dataset with Latin-1 encoding: {df.shape[0]:,} rows, {df.shape[1]} columns")
    return df


def clean_and_validate(df: pd.DataFrame) -> pd.DataFrame:
    """Clean dataset, drop redundant columns, and engineer financial KPIs."""
    initial_rows = len(df)
    df = df[df["Sales"] > 0].copy()
    removed_rows = initial_rows - len(df)
    if removed_rows > 0:
        print(f"Removed {removed_rows:,} rows with Sales <= 0")

    df = df.drop(columns=REDUNDANT_COLUMNS, errors="ignore")

    df["Profit Margin (%)"] = (df["Order Profit Per Order"] / df["Sales"]) * 100.0
    df["Is_Profitable"] = (df["Order Profit Per Order"] > 0).astype(int)

    total_sales = df["Sales"].sum()
    total_profit = df["Order Profit Per Order"].sum()
    gross_margin = (total_profit / total_sales) * 100.0
    loss_pct = (1.0 - df["Is_Profitable"].mean()) * 100.0
    discount_erosion = df["Order Item Discount"].sum()

    print("\n--- Financial Validation Summary ---")
    print(f"Valid Orders:        {len(df):,}")
    print(f"Total Gross Sales:   ${total_sales:,.2f}")
    print(f"Total Net Profit:    ${total_profit:,.2f}")
    print(f"Gross Profit Margin: {gross_margin:.2f}%")
    print(f"Discount Erosion:    ${discount_erosion:,.2f}")
    print(f"Loss-Making Orders:  {loss_pct:.2f}%")
    return df


def train_customer_segmentation(df: pd.DataFrame, models_dir: Path) -> pd.DataFrame:
    """Train K-Means (k=4) on customer-level metrics and save artifacts."""
    print("\n--- Training Model 1: K-Means Customer Segmentation (k=4) ---")
    df["Customer_Name"] = (
        df["Customer Fname"].fillna("").astype(str).str.strip()
        + " "
        + df["Customer Lname"].fillna("").astype(str).str.strip()
    ).str.strip()

    customer_df = (
        df.groupby("Customer Id", as_index=False)
        .agg(
            Customer_Name=("Customer_Name", "first"),
            Customer_Segment=("Customer Segment", "first"),
            Customer_Country=("Customer Country", "first"),
            Total_Orders=("Sales", "count"),
            Total_Sales=("Sales", "sum"),
            Total_Profit=("Order Profit Per Order", "sum"),
            Avg_Discount=("Order Item Discount Rate", "mean"),
            Total_Discount=("Order Item Discount", "sum"),
        )
    )
    customer_df["Profit_Margin_Pct"] = np.where(
        customer_df["Total_Sales"] > 0,
        (customer_df["Total_Profit"] / customer_df["Total_Sales"]) * 100.0,
        0.0,
    )

    cluster_features = ["Total_Orders", "Total_Sales", "Total_Profit", "Avg_Discount"]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(customer_df[cluster_features])

    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
    customer_df["Cluster"] = kmeans.fit_predict(X_scaled)

    sample_size = min(10000, len(customer_df))
    sil_score = silhouette_score(X_scaled, customer_df["Cluster"], sample_size=sample_size, random_state=42)
    print(f"Unique Customers: {len(customer_df):,}")
    print(f"Silhouette Score: {sil_score:.4f}")

    # Rank clusters by mean Total_Profit so tier names are deterministic and interpretable
    cluster_order = (
        customer_df.groupby("Cluster")["Total_Profit"]
        .mean()
        .sort_values(ascending=False)
        .index.tolist()
    )
    tier_names = [
        "Tier 1: Platinum (High-Value)",
        "Tier 2: Gold (Core Profitable)",
        "Tier 3: Silver (Standard)",
        "Tier 4: At-Risk (Low/Negative Margin)",
    ]
    cluster_to_tier = {cid: tier_names[idx] for idx, cid in enumerate(cluster_order)}
    customer_df["Value_Tier"] = customer_df["Cluster"].map(cluster_to_tier)

    tier_summary = (
        customer_df.groupby("Value_Tier")[["Total_Orders", "Total_Sales", "Total_Profit", "Avg_Discount"]]
        .mean()
        .round(2)
    )
    print("\nCustomer Value Tier Means:")
    print(tier_summary.to_string())

    joblib.dump(kmeans, models_dir / "kmeans_model.pkl")
    joblib.dump(scaler, models_dir / "scaler.pkl")
    customer_df.to_csv(models_dir / "customer_segments.csv", index=False)
    print(f"Saved kmeans_model.pkl, scaler.pkl, customer_segments.csv to {models_dir}")
    return customer_df


def train_profitability_classifier(df: pd.DataFrame, models_dir: Path) -> Pipeline:
    """Train Random Forest Classifier to predict Is_Profitable and save model."""
    print("\n--- Training Model 2: Random Forest Profitability Classifier ---")
    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    model_df = df[feature_cols + ["Is_Profitable"]].dropna()

    X = model_df[feature_cols]
    y = model_df["Is_Profitable"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )

    clf = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=100,
                    max_depth=12,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall:    {rec:.4f}")
    print(f"F1-Score:  {f1:.4f}")

    ohe = clf.named_steps["preprocessor"].named_transformers_["cat"]
    cat_names = ohe.get_feature_names_out(CATEGORICAL_FEATURES).tolist()
    all_feature_names = NUMERIC_FEATURES + cat_names
    importances = clf.named_steps["classifier"].feature_importances_
    feat_imp = (
        pd.DataFrame({"Feature": all_feature_names, "Importance": importances})
        .sort_values("Importance", ascending=False)
        .reset_index(drop=True)
    )
    print("\nTop 10 Feature Importances:")
    print(feat_imp.head(10).to_string(index=False))

    joblib.dump(clf, models_dir / "rf_profit_model.pkl")
    print(f"Saved rf_profit_model.pkl to {models_dir}")
    return clf


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    df = load_data(DATA_PATH)
    df = clean_and_validate(df)
    train_customer_segmentation(df, MODELS_DIR)
    train_profitability_classifier(df, MODELS_DIR)
    print("\nPipeline completed successfully.")


if __name__ == "__main__":
    main()
