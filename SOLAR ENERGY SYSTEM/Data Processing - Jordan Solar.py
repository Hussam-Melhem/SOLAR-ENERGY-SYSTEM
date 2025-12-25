# ==============================
# Data Preprocessing - Solar Data
# ==============================
import pandas as pd
import numpy as np

# Load raw data
df = pd.read_csv(r"C:\Users\USER\Desktop\Jordan_Solar_All_Governorates_Until_2025-10-19.csv")

# Display statistical summary
print(df.describe())

# Columns
solar_cols = ['GHI', 'DNI', 'DHI']
humidity_col = 'Humidity'
wind_col = 'Wind Speed'
pressure_col = 'Pressure'
temp_col = 'Temperature'
target_col = 'Solar Power'

# Handle negative values or -999
for col in solar_cols + [humidity_col, wind_col, pressure_col]:
    df[col] = df[col].replace(-999, np.nan)
    df[col] = df[col].apply(lambda x: np.nan if x < 0 else x)
    median_val = df[col].median()
    df[col].fillna(median_val, inplace=True)

# Temperature: negative values are valid, only replace -999
df[temp_col] = df[temp_col].replace(-999, np.nan)
median_temp = df[temp_col].median()
df[temp_col].fillna(median_temp, inplace=True)

# Solar Power: replace any negative values with zero
df[target_col] = df[target_col].apply(lambda x: 0 if x < 0 else x)

# Display statistical summary to verify results
print(df.describe())

# Save preprocessed data
df.to_csv(r"C:\Users\USER\Desktop\Jordan_Solar_Preprocessed.csv", index=False)
print("Preprocessed data saved as 'Jordan_Solar_Preprocessed.csv'")
