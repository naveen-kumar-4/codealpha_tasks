# Import required libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# Load the dataset
df = pd.read_csv("Unemployment in india.csv")


# Display the first 5 rows
print("First 5 Rows of the Dataset:")
print(df.head())


# Display column names
print("\nColumn Names:")
print(df.columns)


# Check for missing values
print("\nMissing Values:")
print(df.isnull().sum())


# Remove rows with missing values
df.dropna(inplace=True)


# Convert Date column to datetime format
df[' Date'] = pd.to_datetime(df[' Date'])


# Display dataset information
print("\nDataset Information:")
print(df.info())


# Display statistical summary
print("\nStatistical Summary:")
print(df.describe())


# -------------------------------
# Distribution of Unemployment Rate
# -------------------------------
plt.figure(figsize=(10, 5))
sns.histplot(df[' Estimated Unemployment Rate (%)'], bins=20)

plt.title("Distribution of Unemployment Rate")
plt.xlabel("Unemployment Rate (%)")
plt.ylabel("Frequency")

plt.show()


# -------------------------------
# Unemployment Rate Over Time
# -------------------------------
plt.figure(figsize=(14, 6))

sns.lineplot(
    x=' Date',
    y=' Estimated Unemployment Rate (%)',
    data=df
)

plt.title("Unemployment Rate Over Time")
plt.xlabel("Date")
plt.ylabel("Unemployment Rate (%)")

plt.xticks(rotation=45)

plt.show()


# -------------------------------
# Comparison Before and After COVID-19
# -------------------------------
before_covid = df[df[' Date'] < '2020-03-01']
after_covid = df[df[' Date'] >= '2020-03-01']

print("\nAverage Unemployment Rate Before COVID-19:")
print(before_covid[' Estimated Unemployment Rate (%)'].mean())

print("\nAverage Unemployment Rate After COVID-19:")
print(after_covid[' Estimated Unemployment Rate (%)'].mean())


# -------------------------------
# State-wise Unemployment Rate
# -------------------------------
plt.figure(figsize=(14, 7))

sns.barplot(
    x='Region',
    y=' Estimated Unemployment Rate (%)',
    data=df
)

plt.title("State-wise Unemployment Rate")
plt.xlabel("State")
plt.ylabel("Unemployment Rate (%)")

plt.xticks(rotation=90)

plt.show()


# -------------------------------
# Monthly Average Unemployment Rate
# -------------------------------
df['Month'] = df[' Date'].dt.month

monthly_average = df.groupby('Month')[
    ' Estimated Unemployment Rate (%)'
].mean()

print("\nMonthly Average Unemployment Rate:")
print(monthly_average)

monthly_average.plot(
    kind='line',
    marker='o',
    figsize=(8, 5)
)

plt.title("Monthly Average Unemployment Rate")
plt.xlabel("Month")
plt.ylabel("Unemployment Rate (%)")

plt.show()