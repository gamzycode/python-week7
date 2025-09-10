import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import os

# --- Part 1: Load and Explore the Dataset ---
# We will use the Iris dataset, a classic for data analysis, which is
# available via the scikit-learn library.

print("--- Task 1: Data Loading and Exploration ---")

try:
    from sklearn.datasets import load_iris
    # Load the Iris dataset from scikit-learn
    iris_data = load_iris()
    # Create a Pandas DataFrame from the data
    df = pd.DataFrame(data=iris_data.data, columns=iris_data.feature_names)
    # Add the species column for categorical analysis
    df['species'] = iris_data.target_names[iris_data.target]
    print("Dataset loaded successfully.")

except ImportError:
    print("Error: scikit-learn is not installed. Please install it using 'pip install scikit-learn'.")
    exit()

# Display the first few rows to inspect the data
print("\nFirst 5 rows of the DataFrame:")
print(df.head())

# Explore the structure of the dataset
print("\nDataset Information (Data types and non-null counts):")
df.info()

# Check for missing values. The Iris dataset is known to be clean,
# but this is a crucial step for any new dataset.
print("\nChecking for missing values:")
print(df.isnull().sum())

# No need to clean this dataset as there are no missing values.
# If there were, we could use methods like df.dropna() or df.fillna().


# --- Task 2: Basic Data Analysis ---
print("\n--- Task 2: Basic Data Analysis ---")

# Compute basic statistics for numerical columns
print("Statistical Summary of Numerical Columns:")
print(df.describe())

# Observations from df.describe():
# - All columns have 150 non-null entries, confirming no missing data.
# - The mean, standard deviation, min, and max values give us a quick sense of the data's range.
# - For example, the average sepal length is around 5.84 cm.

# Group by a categorical column ('species') and compute the mean of numerical columns
print("\nAverage numerical values for each species:")
species_mean = df.groupby('species').mean()
print(species_mean)

# Observations from the grouping:
# - We can clearly see that the 'virginica' species generally has the longest sepals and petals,
#   while 'setosa' has the shortest. This suggests that petal and sepal length are good
#   features for distinguishing between species.


# --- Task 3: Data Visualization ---
print("\n--- Task 3: Data Visualization ---")
# Using Matplotlib and Seaborn for aesthetic plots

# Set Seaborn style for better aesthetics
sns.set_theme(style="whitegrid")

# 1. Bar Chart: Average Petal Length per Species
plt.figure(figsize=(8, 6))
sns.barplot(x='species', y='petal length (cm)', data=df, ci=None)
plt.title('Average Petal Length by Species')
plt.xlabel('Species')
plt.ylabel('Average Petal Length (cm)')
plt.show()


# 2. Histogram: Distribution of Petal Length
plt.figure(figsize=(8, 6))
sns.histplot(data=df, x='petal length (cm)', bins=10, kde=True)
plt.title('Distribution of Petal Length')
plt.xlabel('Petal Length (cm)')
plt.ylabel('Frequency')
plt.show()


# 3. Scatter Plot: Relationship between Sepal Length and Petal Length
# The 'hue' parameter in Seaborn will color the points by species, revealing clear clusters.
plt.figure(figsize=(10, 8))
sns.scatterplot(x='sepal length (cm)', y='petal length (cm)', hue='species', data=df, s=80)
plt.title('Sepal Length vs. Petal Length')
plt.xlabel('Sepal Length (cm)')
plt.ylabel('Petal Length (cm)')
plt.legend(title='Species')
plt.show()


# 4. Line Chart: Sepal Length Trend (using index as a pseudo-time series)
# We can use the row index to visualize a trend. While not a true time series,
# this demonstrates the use of a line chart for visualizing change.
plt.figure(figsize=(12, 6))
plt.plot(df.index, df['sepal length (cm)'], label='Sepal Length', color='purple')
plt.title('Sepal Length Over Sample Index')
plt.xlabel('Sample Index')
plt.ylabel('Sepal Length (cm)')
plt.legend()
plt.show()

print("\nAll tasks completed. Please check the pop-up windows for the visualizations.")
