from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
df = pd.read_csv(ROOT / "data" / "housing.csv")
print("Dataset shape:", df.shape)
print("\nData types:\n", df.dtypes)
print("\nMissing values:\n", df.isna().sum())
print("\nSummary:\n", df.describe(include="all"))
print("\nCorrelation:\n", df.select_dtypes("number").corr()["price"].sort_values(ascending=False))

(ROOT / "reports").mkdir(exist_ok=True)
df.select_dtypes("number").hist(figsize=(10, 7))
plt.tight_layout()
plt.savefig(ROOT / "reports" / "feature_distributions.png", dpi=150)
plt.close()
plt.scatter(df["area_sqft"], df["price"], alpha=0.35)
plt.xlabel("Area (sq. ft.)")
plt.ylabel("Price (₹)")
plt.title("Area vs House Price")
plt.tight_layout()
plt.savefig(ROOT / "reports" / "area_vs_price.png", dpi=150)
print("\nCharts saved in reports/")
