import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import yfinance as yf

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout


# ---------------------------
# 1. Download stock data
# ---------------------------
stock = "AAPL"   # Change stock symbol if needed
data = yf.download(stock, start="2015-01-01", end="2024-01-01", progress=False)

if data.empty:
    raise ValueError("No data downloaded. Check internet or stock symbol.")

data = data[['Close']]


# ---------------------------
# 2. Scale the data
# ---------------------------
scaler = MinMaxScaler(feature_range=(0, 1))
scaled_data = scaler.fit_transform(data)


# ---------------------------
# 3. Create dataset for LSTM
# ---------------------------
def create_dataset(dataset, time_step=60):
    X, y = [], []
    for i in range(time_step, len(dataset)):
        X.append(dataset[i-time_step:i, 0])
        y.append(dataset[i, 0])
    return np.array(X), np.array(y)


time_step = 60
X, y = create_dataset(scaled_data, time_step)


# ---------------------------
# 4. Train-test split
# ---------------------------
train_size = int(len(X) * 0.8)

X_train = X[:train_size]
X_test = X[train_size:]

y_train = y[:train_size]
y_test = y[train_size:]

X_train = X_train.reshape(X_train.shape[0], X_train.shape[1], 1)
X_test = X_test.reshape(X_test.shape[0], X_test.shape[1], 1)


# ---------------------------
# 5. Build LSTM model
# ---------------------------
model = Sequential()

model.add(LSTM(50, return_sequences=True, input_shape=(time_step, 1)))
model.add(Dropout(0.2))

model.add(LSTM(50))
model.add(Dropout(0.2))

model.add(Dense(1))

model.compile(optimizer='adam', loss='mean_squared_error')

model.summary()


# ---------------------------
# 6. Train model
# ---------------------------
model.fit(
    X_train,
    y_train,
    validation_data=(X_test, y_test),
    epochs=20,
    batch_size=32,
    verbose=1
)


# ---------------------------
# 7. Make predictions
# ---------------------------
train_predict = model.predict(X_train)
test_predict = model.predict(X_test)

train_predict = scaler.inverse_transform(train_predict)
test_predict = scaler.inverse_transform(test_predict)

y_train_actual = scaler.inverse_transform(y_train.reshape(-1, 1))
y_test_actual = scaler.inverse_transform(y_test.reshape(-1, 1))


# ---------------------------
# 8. RMSE calculation
# ---------------------------
rmse = np.sqrt(mean_squared_error(y_test_actual, test_predict))
print("RMSE:", rmse)


# ---------------------------
# 9. Plot results
# ---------------------------
plt.figure(figsize=(12, 6))
plt.plot(data.index, data['Close'], label="Actual Price")

train_plot = np.empty(len(data))
train_plot[:] = np.nan
train_plot[time_step:train_size + time_step] = train_predict.flatten()

test_plot = np.empty(len(data))
test_plot[:] = np.nan
test_plot[train_size + time_step:] = test_predict.flatten()

plt.plot(data.index, train_plot, label="Train Prediction")
plt.plot(data.index, test_plot, label="Test Prediction")

plt.title("Stock Price Prediction using LSTM")
plt.xlabel("Date")
plt.ylabel("Price")
plt.legend()
plt.show()


# ---------------------------
# 10. Predict next day price
# ---------------------------
# Take the last 60 days of scaled data
last_60_days = scaled_data[-time_step:]
last_60_days = last_60_days.reshape(1, time_step, 1)

# Predict the next day
next_day_scaled = model.predict(last_60_days)
next_day_price = scaler.inverse_transform(next_day_scaled)

print("Predicted Next Day Closing Price:", round(next_day_price[0][0], 2))


# ---------------------------
# 11. Optional: Predict multiple future days
# ---------------------------
# Example: predict next 7 days
future_days = 7
temp_input = scaled_data[-time_step:].tolist()  # last 60 days as list
future_predictions = []

for i in range(future_days):
    x_input = np.array(temp_input[-time_step:]).reshape(1, time_step, 1)
    pred = model.predict(x_input)
    future_predictions.append(pred[0,0])
    temp_input.append(pred[0,0])  # append prediction for next step

future_predictions = scaler.inverse_transform(np.array(future_predictions).reshape(-1,1))
print("Predicted Prices for next 7 days:")
for i, price in enumerate(future_predictions.flatten(), 1):
    print(f"Day {i}: {round(price,2)}")
