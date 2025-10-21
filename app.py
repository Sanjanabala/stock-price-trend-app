# app.py
import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
from sklearn.metrics import mean_squared_error
from tensorflow.keras.models import load_model

# ----------------------------------
# PAGE CONFIGURATION
# ----------------------------------
st.set_page_config(page_title="Stock Price Trend Predictor", layout="centered")
st.title("📈 Stock Price Trend Predictor using LSTM")

# ----------------------------------
# USER INPUT
# ----------------------------------
ticker = st.text_input("Enter Stock Symbol (e.g., AAPL, TSLA, MSFT):", "AAPL")
start_date = st.date_input("Start Date", pd.to_datetime("2015-01-01"))
end_date = st.date_input("End Date", pd.to_datetime("2024-12-31"))

# ----------------------------------
# DATA FETCHING
# ----------------------------------
st.write(f"Fetching {ticker} stock data from {start_date} to {end_date} ...")
data = yf.download(ticker, start=start_date, end=end_date)
if data.empty:
    st.warning("⚠️ No data found. Try a different stock or date range.")
    st.stop()

if isinstance(data.columns, pd.MultiIndex):
    data.columns = data.columns.get_level_values(0)
data.reset_index(inplace=True)

st.subheader("📊 Historical Closing Prices")
st.line_chart(data[['Date', 'Close']].set_index('Date'))

# ----------------------------------
# LOAD TRAINED MODEL & SCALER
# ----------------------------------
try:
    model = load_model("stock_lstm_model.keras")
    scaler = joblib.load("scaler.save")
    st.success("✅ Model and Scaler loaded successfully.")
except Exception as e:
    st.error("❌ Missing model or scaler file. Please ensure both are in the same folder as app.py.")
    st.stop()

# ----------------------------------
# DATA PREPARATION (same as training)
# ----------------------------------
time_step = 60
scaled_data = scaler.transform(data[['Close']])

# Create test sequences for evaluation
X_test, y_test = [], []
for i in range(time_step, len(scaled_data)):
    X_test.append(scaled_data[i-time_step:i, 0])
    y_test.append(scaled_data[i, 0])

X_test = np.array(X_test)
y_test = np.array(y_test)
X_test = X_test.reshape(X_test.shape[0], X_test.shape[1], 1)

# ----------------------------------
# MODEL EVALUATION
# ----------------------------------
pred_scaled = model.predict(X_test, batch_size=64, verbose=0)
pred_prices = scaler.inverse_transform(pred_scaled)
real_prices = scaler.inverse_transform(y_test.reshape(-1, 1))

mse = mean_squared_error(real_prices, pred_prices)
rmse = np.sqrt(mse)
st.subheader("📉 Model Evaluation")
st.write(f"**Mean Squared Error (MSE):** {mse:.4f}")
st.write(f"**Root Mean Squared Error (RMSE):** {rmse:.4f}")

# ----------------------------------
# NEXT-DAY PREDICTION
# ----------------------------------
X_input = scaled_data[-time_step:]
X_input = X_input.reshape(1, time_step, 1)
predicted_scaled = model.predict(X_input)
predicted_price = scaler.inverse_transform(predicted_scaled)[0][0]
last_real_price = data["Close"].iloc[-1]

st.subheader("🔮 Next-Day Price Prediction")
st.write(f"**Last Real Closing Price:** ${last_real_price:.2f}")
st.write(f"**Predicted Next Closing Price:** ${predicted_price:.2f}")

if predicted_price > last_real_price:
    st.success("📈 Predicted Trend: UPTREND – Price expected to increase.")
elif predicted_price < last_real_price:
    st.error("📉 Predicted Trend: DOWNTREND – Price expected to decrease.")
else:
    st.info("➖ Predicted Trend: STABLE – No major change expected.")

# ----------------------------------
# VISUALIZATION (Actual vs Predicted)
# ----------------------------------
st.subheader("📊 Actual vs Predicted Prices (Test Data)")
fig, ax = plt.subplots(figsize=(8,4))
ax.plot(real_prices, color="blue", label="Actual Prices")
ax.plot(pred_prices, color="red", linestyle="dashed", label="Predicted Prices")
ax.set_title(f"{ticker} - Actual vs Predicted")
ax.set_xlabel("Days")
ax.set_ylabel("Price ($)")
ax.legend()
st.pyplot(fig)

# ----------------------------------
# LAST 60 DAYS + NEXT PREDICTION
# ----------------------------------
st.subheader("📆 Last 60-Day Trend + Next Prediction")
fig2, ax2 = plt.subplots(figsize=(8,4))
ax2.plot(data["Date"].iloc[-60:], data["Close"].iloc[-60:], color="blue", label="Last 60 Days")
ax2.scatter(data["Date"].iloc[-1] + pd.Timedelta(days=1),
            predicted_price, color="red", label="Predicted Next Price")
ax2.set_title(f"{ticker} - 60-Day Trend and Next-Day Forecast")
ax2.set_xlabel("Date")
ax2.set_ylabel("Price ($)")
ax2.legend()
plt.xticks(rotation=45)
st.pyplot(fig2)

st.caption("Developed by Team Market Forecasters — LSTM-based Stock Trend Prediction")
