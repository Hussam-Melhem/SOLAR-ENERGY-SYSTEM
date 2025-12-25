# ==============================
# Data Exploration - Solar Data
# ==============================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load the CSV file (raw data)
df = pd.read_csv(r"C:\Users\USER\Desktop\Jordan_Solar_All_Governorates_Until_2025-10-19.csv")

# 1 Overview of the data
print(" First 5 rows:")
print(df.head())

print("\n Data Info:")
print(df.info())

print("\n Summary Statistics:")
print(df.describe())

# 2️ Check for missing values
print("\n Missing Values:")
print(df.isna().sum())

# 3️ Data distribution by Governorate
print("\n Governorate Counts:")
print(df['Governorate'].value_counts())

# 4️ Average Solar Power per Governorate
avg_power = df.groupby('Governorate')['Solar Power'].mean().sort_values(ascending=False)
print("\n Average Solar Power per Governorate:")
print(avg_power)

# Select only numeric columns
numeric_df = df.select_dtypes(include=np.number)

# ==============================
# 5️ Correlation Heatmap
# ==============================
plt.figure(figsize=(12,8))
corr = numeric_df.corr()
sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f")
plt.title("Correlation Heatmap")
plt.show()

# ==============================
# 6️ Pairplot (Features vs Target)
# ==============================
features = ['GHI', 'DNI', 'DHI', 'Temperature', 'Wind Speed', 'Humidity', 'Pressure',
            'Hour', 'Day of Week', 'Month']

# Ensure only numeric features are used
numeric_features = [f for f in features if f in numeric_df.columns]

sns.pairplot(numeric_df, x_vars=numeric_features, y_vars='Solar Power', kind='reg', height=3, aspect=1)
plt.suptitle("Pairplot: Features vs Solar Power", y=1.02)
plt.show()

# ==============================
# 7️ Scatter Plots for Top Correlated Features
# ==============================
strong_corr_features = corr['Solar Power'].abs().sort_values(ascending=False).index[1:6]  # Top 5 features

plt.figure(figsize=(15,10))
for i, feature in enumerate(strong_corr_features, 1):
    plt.subplot(2, 3, i)
    plt.scatter(numeric_df[feature], numeric_df['Solar Power'], alpha=0.5)
    plt.xlabel(feature)
    plt.ylabel('Solar Power')
    plt.title(f'Solar Power vs {feature}')
plt.tight_layout()
plt.show()

# ==============================
# 8️ Boxplots for Hour and Month
# ==============================
plt.figure(figsize=(12,5))
sns.boxplot(x='Hour', y='Solar Power', data=numeric_df)
plt.title("Solar Power Distribution by Hour")
plt.show()

plt.figure(figsize=(12,5))
sns.boxplot(x='Month', y='Solar Power', data=numeric_df)
plt.title("Solar Power Distribution by Month")
plt.show()
