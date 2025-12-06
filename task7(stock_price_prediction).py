import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error


TICKER = 'MSFT'
START_DATE = '2020-01-01'
END_DATE = '2024-01-01'
FUTURE_DAYS = 30 # Number of days into the future to predict


data = yf.download(TICKER, start=START_DATE, end=END_DATE)


if data.empty:
    print(f"Error: Could not download data for {TICKER}.")
    exit()


data['Prediction'] = data['Close'].shift(-FUTURE_DAYS)


data['Day_Index'] = np.arange(len(data))


df = data.dropna()


X = np.array(df[['Day_Index']])
y = np.array(df['Prediction'])


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)


X_future = np.array(data[['Day_Index']].tail(FUTURE_DAYS))


linear_model = LinearRegression()
linear_model.fit(X_train, y_train)


y_pred_test = linear_model.predict(X_test)
rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
print(f"Model Training Complete.")
print(f"Root Mean Squared Error (RMSE) on Test Set: {rmse:.2f}")


y_pred_future = linear_model.predict(X_future)



plt.figure(figsize=(14, 7))


plt.plot(data.index, data['Close'], label='Historical Close Price', color='blue')


test_dates = data.index[-len(y_test):]
plt.plot(test_dates, y_pred_test, label='Predicted Price (Test)', color='green', linestyle='--')


last_date = data.index[-1]
# --- THE FIX IS HERE: REMOVE 'closed='right'' ---
future_dates = pd.date_range(start=last_date, periods=FUTURE_DAYS + 1)[1:]
plt.plot(future_dates, y_pred_future, label=f'Predicted Price ({FUTURE_DAYS} Days Future)', color='red')

plt.title(f'{TICKER} Stock Price Prediction using Linear Regression')
plt.xlabel('Date')
plt.ylabel('Price (USD)')
plt.legend()
plt.grid(True)
plt.show()


future_df = pd.DataFrame({
    'Date': future_dates, # Only take FUTURE_DAYS predictions
    'Predicted_Price': y_pred_future
})
print("\n--- FUTURE PRICE PREDICTIONS ---")
print(future_df.head(5))