import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

from sklearn.model_selection import (
    train_test_split, RepeatedKFold, cross_val_score, cross_val_predict
)
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


df = pd.read_csv("hockey_teams.csv")
df.columns = df.columns.str.strip()

print("SHAPE:", df.shape)
print("\nMISSING VALUES")
print(df.isna().sum())

df = df.dropna(subset=["Wins", "GF", "GA", "Year"])
print("\nRows used:", len(df))
print(df[["Wins", "GF", "GA", "Goal Diff"]].describe().round(2))

df["GF_rel"] = df["GF"] / df.groupby("Year")["GF"].transform("mean")
df["GA_rel"] = df["GA"] / df.groupby("Year")["GA"].transform("mean")


print("\n=== CORRELATION WITH WINS ===")
for col in ["GF", "GA", "Goal Diff"]:
    sub = df.dropna(subset=[col])
    r, p = stats.pearsonr(sub[col], sub["Wins"])
    rho, p_s = stats.spearmanr(sub[col], sub["Wins"])
    print(f"{col:10s} Pearson r = {r:6.3f} (p = {p:.4f}) | "
          f"Spearman rho = {rho:6.3f} (p = {p_s:.4f})")


y = df["Wins"]
cv = RepeatedKFold(n_splits=5, n_repeats=5, random_state=42)

candidates = {
    "Baseline (mean wins)":         (DummyRegressor(), ["GF"]),
    "Linear: GF only":              (LinearRegression(), ["GF"]),
    "Linear: GA only":              (LinearRegression(), ["GA"]),
    "Linear: GF + GA":              (LinearRegression(), ["GF", "GA"]),
    "Linear: GF + GA + Year":       (LinearRegression(), ["GF", "GA", "Year"]),
    "Linear: relative GF + GA":     (LinearRegression(), ["GF_rel", "GA_rel"]),
    "Linear: relative GF + GA + Year": (
        LinearRegression(), ["GF_rel", "GA_rel", "Year"]),
    "RandomForest: GF + GA + Year": (
        RandomForestRegressor(100, min_samples_leaf=3, random_state=42, n_jobs=-1),
        ["GF", "GA", "Year"],
    ),
}

print("\n=== CROSS-VALIDATED RESULTS (5-fold x 5 repeats) ===")
print(f"{'Model':34s} {'R2':>8s} {'± std':>8s} {'MAE (wins)':>11s}")

scores = {}
for name, (model, cols) in candidates.items():
    X = df[cols]
    r2 = cross_val_score(model, X, y, cv=cv, scoring="r2")
    mae = -cross_val_score(model, X, y, cv=cv, scoring="neg_mean_absolute_error")
    scores[name] = r2.mean()
    print(f"{name:34s} {r2.mean():8.3f} {r2.std():8.3f} {mae.mean():11.2f}",
          flush=True)

best_name = max((k for k in scores if "Baseline" not in k), key=scores.get)
print(f"\nBest model: {best_name} (R2 = {scores[best_name]:.3f})")


train_idx, test_idx = train_test_split(df.index, test_size=0.20, random_state=42)
median_year = int(df["Year"].median())

feature_sets = {
    "GF + GA": ["GF", "GA"],
    "GF + GA + Year": ["GF", "GA", "Year"],
}

print("\n=== LINEAR REGRESSION (80/20 split, same split for both models) ===")
for label, cols in feature_sets.items():
    model = LinearRegression().fit(df.loc[train_idx, cols], y.loc[train_idx])
    pred = model.predict(df.loc[test_idx, cols])

    terms = " + ".join(f"({c:.4f} * {n})" for c, n in zip(model.coef_, cols))
    print(f"\nFeatures: {label}")
    print(f"Wins = {model.intercept_:.3f} + {terms}")
    print("Test rows:", len(test_idx))
    print("Mean Absolute Error:", round(mean_absolute_error(y.loc[test_idx], pred), 3))
    print("Mean Squared Error:", round(mean_squared_error(y.loc[test_idx], pred), 3))
    print("R2 Score:", round(r2_score(y.loc[test_idx], pred), 3))

    example = pd.DataFrame({"GF": [250], "GA": [220], "Year": [median_year]})[cols]
    note = f", Year={median_year}" if "Year" in cols else ""
    print(f"Predicted wins for GF=250, GA=220{note}:",
          round(model.predict(example)[0], 1))

pct_df = df.dropna(subset=["Win Pct"])
y_pct = pct_df["Win Pct"]
scale = 100 if y_pct.max() <= 1.5 else 1      # show errors in percentage points

pct_candidates = {
    "Baseline (mean Win Pct)":      (DummyRegressor(), ["GF"]),
    "Linear: GF + GA":              (LinearRegression(), ["GF", "GA"]),
    "Linear: GF + GA + Year":       (LinearRegression(), ["GF", "GA", "Year"]),
    "Linear: relative GF + GA":     (LinearRegression(), ["GF_rel", "GA_rel"]),
    "RandomForest: GF + GA + Year": (
        RandomForestRegressor(100, min_samples_leaf=3, random_state=42, n_jobs=-1),
        ["GF", "GA", "Year"],
    ),
}

print("\n=== TARGET: WIN PCT (5-fold x 5 repeats) ===")
print(f"{'Model':34s} {'R2':>8s} {'± std':>8s} {'MAE (pct pts)':>14s}")
for name, (model, cols) in pct_candidates.items():
    X_pct = pct_df[cols]
    r2 = cross_val_score(model, X_pct, y_pct, cv=cv, scoring="r2")
    mae = -cross_val_score(model, X_pct, y_pct, cv=cv,
                           scoring="neg_mean_absolute_error")
    print(f"{name:34s} {r2.mean():8.3f} {r2.std():8.3f} {mae.mean() * scale:14.2f}",
          flush=True)

sub = df.dropna(subset=["Goal Diff"])
fit = stats.linregress(sub["Goal Diff"], sub["Wins"])

plt.figure(figsize=(8, 5))
plt.scatter(sub["Goal Diff"], sub["Wins"], s=15, alpha=0.5, label="Team seasons")
xs = sub["Goal Diff"].sort_values()
plt.plot(xs, fit.intercept + fit.slope * xs, color="red", linewidth=2,
         label=f"Regression line (r = {fit.rvalue:.2f})")
plt.xlabel("Goal Difference (GF - GA)")
plt.ylabel("Wins")
plt.title("Goal Difference vs Wins")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# Predicted vs actual
cv_pred = cross_val_predict(LinearRegression(), df[["GF", "GA"]], y, cv=5)

plt.figure(figsize=(6, 6))
plt.scatter(y, cv_pred, s=15, alpha=0.5)
lims = [y.min(), y.max()]
plt.plot(lims, lims, color="red", label="Perfect prediction")
plt.xlabel("Actual Wins")
plt.ylabel("Predicted Wins (cross-validated)")
plt.title("Predicting Wins from GF and GA")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
