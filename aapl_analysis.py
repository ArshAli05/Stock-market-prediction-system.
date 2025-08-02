import yfinance as yf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import MinMaxScaler
from keras.models import Sequential
from keras.layers import LSTM, Dense

# Step 1: Download data
data = yf.download("AAPL", start="2020-01-01", end="2025-01-01")
close_data = data[['Close']].dropna()

# Step 2: Scale data
scaler = MinMaxScaler(feature_range=(0, 1))
scaled_data = scaler.fit_transform(close_data)

# Step 3: Create sequences
sequence_length = 60
X, y = [], []

for i in range(sequence_length, len(scaled_data)):
    X.append(scaled_data[i - sequence_length:i, 0])
    y.append(scaled_data[i, 0])

X = np.array(X)
y = np.array(y)

# Reshape for LSTM input
X = np.reshape(X, (X.shape[0], X.shape[1], 1))

# Step 4: Split into training set
train_size = int(len(X) * 0.8)
X_train = X[:train_size]
y_train = y[:train_size]

# Step 5: Build and train LSTM
model = Sequential()
model.add(LSTM(50, return_sequences=True, input_shape=(X.shape[1], 1)))
model.add(LSTM(50))
model.add(Dense(1))

model.compile(optimizer='adam', loss='mean_squared_error')
model.fit(X_train, y_train, epochs=20, batch_size=32)

def predict_future_prices(model, data, sequence_length, num_predictions):
    prediction_list = []

    last_sequence = data[-sequence_length:]

    for _ in range(num_predictions):
        input_seq = last_sequence[-sequence_length:]
        input_seq = input_seq.reshape((1, sequence_length, 1))
        next_price = model.predict(input_seq, verbose=0)[0][0]
        prediction_list.append(next_price)
        last_sequence = np.append(last_sequence, next_price)

    return prediction_list

# Step 6: Predict next 30 days
future_predictions = predict_future_prices(model, scaled_data, sequence_length=60, num_predictions=30)
future_predictions_actual = scaler.inverse_transform(np.array(future_predictions).reshape(-1, 1))

# --- Create moving averages ---
data['MA20'] = data['Close'].rolling(window=20).mean()
data['MA50'] = data['Close'].rolling(window=50).mean()

# --- Create future dates for predictions ---
last_date = data.index[-1]
future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=30)

# --- Plot everything ---
plt.figure(figsize=(14, 6))
plt.plot(data['Close'], label='Close Price', color='blue')
plt.plot(data['MA20'], label='20-Day MA', color='orange')
plt.plot(data['MA50'], label='50-Day MA', color='green')
plt.plot(future_dates, future_predictions_actual, label='Future Prediction', color='red')
plt.title("AAPL Price with Moving Averages + 30-Day Forecast")
plt.xlabel("Date")
plt.ylabel("Price (USD)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# Backtesting on last 60 days (30 for input, 30 for prediction)
backtest_data = scaled_data[-(sequence_length + 30):]  # Last 90 days

# Create input sequences for test
X_test = []
for i in range(sequence_length, len(backtest_data)):
    X_test.append(backtest_data[i - sequence_length:i, 0])
X_test = np.array(X_test).reshape(-1, sequence_length, 1)

# Predict with trained model
predicted_prices = model.predict(X_test)
predicted_prices = scaler.inverse_transform(predicted_prices)

# Actual closing prices for last 30 days
actual_prices = data['Close'][-30:].values

# Plot backtest comparison
plt.figure(figsize=(14, 6))
plt.plot(actual_prices, label='Actual Prices', color='blue')
plt.plot(predicted_prices, label='Predicted Prices', color='red')
plt.title("Model Backtest: Actual vs Predicted (Last 30 Days)")
plt.xlabel("Day")
plt.ylabel("Price")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# Backtesting on last 60 days (30 for input, 30 for prediction)
backtest_data = scaled_data[-(sequence_length + 30):]  # Last 90 days

# Create input sequences for test
X_test = []
for i in range(sequence_length, len(backtest_data)):
    X_test.append(backtest_data[i - sequence_length:i, 0])
X_test = np.array(X_test).reshape(-1, sequence_length, 1)

# Predict with trained model
predicted_prices = model.predict(X_test)
predicted_prices = scaler.inverse_transform(predicted_prices)

# Actual closing prices for last 30 days
actual_prices = data['Close'][-30:].values

# Plot backtest comparison
plt.figure(figsize=(14, 6))
plt.plot(actual_prices, label='Actual Prices', color='blue')
plt.plot(predicted_prices, label='Predicted Prices', color='red')
plt.title("Model Backtest: Actual vs Predicted (Last 30 Days)")
plt.xlabel("Day")
plt.ylabel("Price")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# Save historical data + moving averages
data.to_excel("historical_data_with_ma.xlsx", engine='openpyxl')

# Save 30-day future predictions
future_df = pd.DataFrame({
    'Date': future_dates,
    'Predicted Price': future_predictions_actual.flatten()
})
future_df.to_excel("future_predictions.xlsx", index=False, engine='openpyxl')

# Save backtest: actual vs predicted
backtest_df = pd.DataFrame({
    'Day': list(range(1, 31)),
    'Actual Price': actual_prices.flatten(),
    'Predicted Price': predicted_prices.flatten()
})
backtest_df.to_excel("backtest_results.xlsx", index=False, engine='openpyxl')
print("✅ All Excel files exported successfully!")

# Plotting actual vs predicted prices
plt.figure(figsize=(12, 6))
plt.plot(backtest_df['Day'], backtest_df['Actual Price'], label='Actual Price')
plt.plot(backtest_df['Day'], backtest_df['Predicted Price'], label='Predicted Price')
plt.title('Model Backtest: Actual vs Predicted Stock Prices')
plt.xlabel('Day')
plt.ylabel('Price')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()