import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt

price = [41.40, 15.54, 105.11,71.67, 94.65,6.05,94.50,33.73,
         86.02, 54.04,85.04,27.13]

rating = [4.5,3.2,4.5,4.3,3.9,2.8,3.2,3.6,4.7,3.0,4.4,3.6]

r,p = stats.pearsonr(price,rating)
print("Correlation (r):",round(r, 3))

fit = stats.linregress(price,rating)
print("Rating = ", round(fit.intercept,3), "+", round(fit.slope, 4), "X Price")

new_price = 60
print("Predicted rating at $60:", round(fit.intercept + fit.slope * new_price,2))

plt.scatter(price, rating)
plt.plot(price, [fit.intercept + fit.slope * x for x in price],
         color="red")
plt.xlabel("Price");
plt.ylabel("Rating")
plt.show()