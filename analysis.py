
import pandas as pd

# Load the CSV file
df = pd.read_csv("catalog_products.csv")

# Display column names
print("\nDATASET FEATURES")
print(df.columns.tolist())

# Display number of rows and columns
print("\nDATASET SHAPE")
print(df.shape)

# Display data types
print("\nDATA TYPES")
print(df.dtypes)

# Display statistical summary
print("\nSTATISTICAL SUMMARY")
print(df.describe())


# Remove unnecessary spaces from column names
df.columns = df.columns.str.strip()

# Convert numerical columns
df["Price"] = pd.to_numeric(df["Price"], errors="coerce")
df["Rating"] = pd.to_numeric(df["Rating"], errors="coerce")

# Check missing values
print("\nMISSING VALUES")
print(df.isnull().sum())

# Check duplicates
print("\nDUPLICATE PRODUCTS")
print(df.duplicated(subset=["Product ID"]).sum())

# Check dataset information
print("\nCLEAN DATASET")
print(df.info())

print("\nDATASET READY FOR VISUALIZATION")
print(df.head())


#DATA VISUALIZATION

import matplotlib.pyplot as plt
import seaborn as sns

# Count products in each availability category
availability = df["Availability"].value_counts()

# Display the counts
print("\nPRODUCT AVAILABILITY")
print(availability)

# Create bar chart
plt.figure(figsize=(8, 5))

sns.barplot(
    x=availability.index,
    y=availability.values
)

plt.title("Product Availability")
plt.xlabel("Availability Status")
plt.ylabel("Number of Products")

plt.tight_layout()
plt.show()


# Calculate average price for each catalogue page
average_price = df.groupby("Catalogue Page")["Price"].mean()

# Display the results
print("\nAVERAGE PRICE PER CATALOGUE PAGE")
print(average_price)

# Create line chart
plt.figure(figsize=(8, 5))

sns.lineplot(
    x=average_price.index,
    y=average_price.values,
    marker="o"
)

plt.title("Average Product Price per Catalogue Page")
plt.xlabel("Catalogue Page")
plt.ylabel("Average Price")
plt.xticks([1, 2, 3, 4, 5])
plt.grid(True)

plt.tight_layout()
plt.show()

# Create scatter plot
plt.figure(figsize=(8, 5))

sns.scatterplot(
    data=df,
    x="Price",
    y="Rating",
    s=10
)

plt.title("Relationship Between Product Price and Rating")
plt.xlabel("Product Price")
plt.ylabel("Product Rating")

plt.grid(True)
plt.tight_layout()
plt.show()