
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt

df = pd.read_csv("catalog_products.csv")

df.columns = df.columns.str.strip()

price = df["Price"]
rating = df["Rating"]

r, p = stats.pearsonr(price, rating)

print("Pearson Correlation (r):", round(r, 3))
print("P-value:", round(p, 4))

fit = stats.linregress(price, rating)

print("\nLinear Regression Equation:")
print("Rating =", round(fit.intercept, 3),
      "+", round(fit.slope, 4), "* Price")

new_price = 60

predicted_rating = (
    fit.intercept + fit.slope * new_price
)

print("\nPredicted rating at $60:",
      round(predicted_rating, 2))

plt.scatter(price, rating, label="Actual data")

sorted_price = price.sort_values()

predicted_line = (
    fit.intercept + fit.slope * sorted_price
)

plt.plot(sorted_price, predicted_line,
         color="red", label="Regression line")

plt.xlabel("Product Price")
plt.ylabel("Product Rating")
plt.title("Relationship Between Price and Rating")

plt.legend()
plt.grid(True)
plt.show()
