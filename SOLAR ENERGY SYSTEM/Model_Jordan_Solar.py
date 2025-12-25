# ==============================
# Solar Power Prediction - DNN Model (Improved)
# ==============================
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
import tensorflow as tf
import pickle
import matplotlib.pyplot as plt

# ==============================
# 1 Load Data
# ==============================
df = pd.read_csv(r"C:\Users\USER\Desktop\Jordan_Solar_Preprocessed.csv")

# Features and Target
features = ['GHI', 'DNI', 'DHI', 'Temperature', 'Wind Speed', 'Humidity', 'Pressure',
            'Hour', 'Day of Week', 'Month']
target = 'Solar Power'

X = df[features].values
y = df[target].values

# ==============================
# 2 Normalize Data
# ==============================
scaler_X = MinMaxScaler()
X_scaled = scaler_X.fit_transform(X)

scaler_y = MinMaxScaler()
y_scaled = scaler_y.fit_transform(y.reshape(-1, 1))

# Save scalers
pickle.dump(scaler_X, open("scaler_X.pkl", "wb"))
pickle.dump(scaler_y, open("scaler_y.pkl", "wb"))

# ==============================
# 3️ Split Data with Shuffle
# ==============================
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_scaled, test_size=0.2, random_state=42, shuffle=True
)

# ==============================
# 4️ Build DNN Model with Regularization
# ==============================
model = Sequential([
    Dense(128, activation='relu', kernel_regularizer=tf.keras.regularizers.l2(0.001), input_shape=(X_train.shape[1],)),
    Dropout(0.3),
    Dense(64, activation='relu', kernel_regularizer=tf.keras.regularizers.l2(0.001)),
    Dropout(0.3),
    Dense(1, activation='linear')
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss='mse',
    metrics=['mae', 'mse', tf.keras.metrics.RootMeanSquaredError()]
)
model.summary()

# ==============================
# 5️ Callbacks
# ==============================
checkpoint = ModelCheckpoint("dnn_solar_best_improved.keras", monitor="val_loss",
                             save_best_only=True, mode="min", verbose=1)

early_stop = EarlyStopping(monitor="val_loss", patience=10,
                           restore_best_weights=True, verbose=1)

# ==============================
# 6️ Train Model
# ==============================
history = model.fit(
    X_train, y_train,
    validation_split=0.2,
    epochs=100,
    batch_size=32,
    callbacks=[checkpoint, early_stop],
    verbose=1,
    shuffle=True
)

# ==============================
# 7️ Save Model
# ==============================
model.save("dnn_solar_jordan_improved.keras")
print(" Model trained and saved successfully")

# ==============================
# 8️ Evaluate Model on Test Set
# ==============================
y_pred_scaled = model.predict(X_test)
y_pred = scaler_y.inverse_transform(y_pred_scaled)
y_true = scaler_y.inverse_transform(y_test)

mae = mean_absolute_error(y_true, y_pred)
mse = mean_squared_error(y_true, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_true, y_pred)

print(f"\n Model Evaluation on Test Set:")
print(f"MAE: {mae:.2f} W/m²")
print(f"MSE: {mse:.5f}")
print(f"RMSE: {rmse:.2f} W/m²")
print(f"R² Score: {r2:.4f}")

# ==============================
# 9️ Plot Actual vs Predicted
# ==============================
plt.figure(figsize=(10,6))
plt.plot(y_true[:200], label='Actual')
plt.plot(y_pred[:200], label='Predicted')
plt.xlabel('Sample')
plt.ylabel('Solar Power (W/m²)')
plt.title('Actual vs Predicted Solar Power')
plt.legend()
plt.show()


# # ==============================
# # 10 Function to Predict User System Power
# # ==============================
# def predict_system_power(model, scaler_X, scaler_y, user_data, area_m2, efficiency):
#     df_user = pd.DataFrame([user_data])
#     X_user_scaled = scaler_X.transform(df_user.values)
#     solar_power_scaled = model.predict(X_user_scaled)
#     solar_power_wm2 = scaler_y.inverse_transform(solar_power_scaled)[0][0]
#     system_power_w = solar_power_wm2 * area_m2 * efficiency
#     return system_power_w

# # Example Usage
# example_input = {
#     'GHI': 500, 'DNI': 400, 'DHI': 100,
#     'Temperature': 30, 'Wind Speed': 2,
#     'Humidity': 40, 'Pressure': 1010,
#     'Hour': 12, 'Day of Week': 1, 'Month': 6
# }
# area = 20  # m²
# eff = 0.18  # 18%

# predicted_power = predict_system_power(model, scaler_X, scaler_y, example_input, area, eff)
# print(f"\n Predicted System Power: {predicted_power:.2f} W")
