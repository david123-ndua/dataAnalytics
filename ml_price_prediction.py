import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.model_selection import RepeatedKFold, cross_val_score, cross_val_predict
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline

df = pd.read_csv("catalog_products.csv")
df.columns = df.columns.str.strip()

df[["Color", "Material", "Item"]] = df["Product Name"].str.split(" ", n=2, expand=True)

cat_cols = ["Color", "Material", "Item"]
y = df["Price"]

print("=== CATEGORY VS PRICE ===")
for col in cat_cols:
    groups = [g["Price"].values for _, g in df.groupby(col)]
    h, p = stats.kruskal(*groups)
    print(f"\n{col}: Kruskal-Wallis p = {p:.3f}")
    print(df.groupby(col)["Price"].agg(["mean", "median", "count"]).round(2))

def make_pipeline(model, cols):
    pre = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), cols)])
    return Pipeline([("pre", pre), ("model", model)])

cv = RepeatedKFold(n_splits=5, n_repeats=20, random_state=42)

candidates = {
    "Baseline (mean price)": (DummyRegressor(), cat_cols),
    "Ridge: Material only": (Ridge(alpha=5), ["Material"]),
    "Ridge: Item only": (Ridge(alpha=5), ["Item"]),
    "Ridge: Color only": (Ridge(alpha=5), ["Color"]),
    "Ridge: all categories": (Ridge(alpha=5), cat_cols),
    "RandomForest: all categories": (
        RandomForestRegressor(200, min_samples_leaf=5, random_state=42),
        cat_cols,
    ),
}

print("\n=== CROSS-VALIDATED RESULTS (5-fold x 20 repeats) ===")
print(f"{'Model':32s} {'R2':>8s} {'± std':>8s} {'MAE ($)':>9s}")
results = {}
for name, (model, cols) in candidates.items():
    pipe = make_pipeline(model, cols)
    X = df[cols]
    r2 = cross_val_score(pipe, X, y, cv=cv, scoring="r2")
    mae = -cross_val_score(pipe, X, y, cv=cv, scoring="neg_mean_absolute_error")
    results[name] = r2.mean()
    print(f"{name:32s} {r2.mean():8.3f} {r2.std():8.3f} {mae.mean():9.2f}")

best_name = max((k for k in results if "Baseline" not in k), key=results.get)
model, cols = candidates[best_name]
preds = cross_val_predict(make_pipeline(model, cols), df[cols], y, cv=5)

plt.scatter(y, preds)
lims = [y.min(), y.max()]
plt.plot(lims, lims, color="red", label="Perfect prediction")
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price (cross-validated)")
plt.title(f"Predicting Price: {best_name}")
plt.legend()
plt.grid(True)
plt.show()

print(f"\nBest model: {best_name} (R2 = {results[best_name]:.3f})")
print("If R2 is at or below 0, categories do not predict price either.")