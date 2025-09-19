import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn import datasets

sns.set(style="whitegrid")

# ----------------- Load dataset -----------------
iris = datasets.load_iris()
df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
df['species'] = pd.Categorical.from_codes(iris.target, iris.target_names)

# ----------------- Explore -----------------
print("First 5 rows:")
print(df.head())          # shows a table preview

print("\nData info:")
df.info()                 # prints summary (do NOT wrap with print(), it returns None)

print("\nMissing values per column:")
print(df.isnull().sum())  # count missing values

# ----------------- Basic statistics -----------------
print("\nBasic statistics:")
print(df.describe())      # mean, std, min, 25%, 50%, 75%, max

# ----------------- Grouping -----------------
# Explicitly set observed=True to adopt the future pandas default (silences the FutureWarning).
# numeric_only=True ensures we take mean only of numeric columns.
grouped = df.groupby('species', observed=True).mean(numeric_only=True)
print("\nMean petal length by species:")
print(grouped['petal length (cm)'])

# ----------------- Create figures folder -----------------
os.makedirs("figures", exist_ok=True)

# ----------------- Plot 1: Line (rolling mean as illustrative trend) -----------------
plt.figure(figsize=(8,4))
plt.plot(df['sepal length (cm)'].reset_index(drop=True).rolling(window=5).mean(), marker='o')
plt.title("Trend (rolling mean) of sepal length across samples (illustrative)")
plt.xlabel("Sample index")
plt.ylabel("Sepal length (cm)")
plt.grid(True)
plt.savefig("figures/sepal_length_trend.png")
plt.close()

# ----------------- Plot 2: Bar (average petal length per species) -----------------
plt.figure(figsize=(6,4))
grouped['petal length (cm)'].plot(kind='bar')
plt.title("Average Petal Length by Species")
plt.xlabel("Species")
plt.ylabel("Petal length (cm)")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("figures/avg_petal_length_by_species.png")
plt.close()

# ----------------- Plot 3: Histogram (distribution of sepal width) -----------------
plt.figure(figsize=(6,4))
plt.hist(df['sepal width (cm)'], bins=12)
plt.title("Distribution of Sepal Width")
plt.xlabel("Sepal width (cm)")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("figures/sepal_width_histogram.png")
plt.close()

# ----------------- Plot 4: Scatter (relationship sepal length vs petal length) -----------------
plt.figure(figsize=(6,5))
sns.scatterplot(data=df, x='sepal length (cm)', y='petal length (cm)', hue='species')
plt.title("Sepal length vs Petal length")
plt.xlabel("Sepal length (cm)")
plt.ylabel("Petal length (cm)")
plt.legend(title='Species')
plt.tight_layout()
plt.savefig("figures/sepal_v_petal_scatter.png")
plt.close()

print("\nPlots saved to figures/ folder.")