import pandas as pd
import matplotlib.pyplot as plt
import joblib
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from google.colab import drive, files

drive.mount('/content/drive')

# Load data
data = pd.read_csv("/content/drive/MyDrive/Netflix_stock_data.csv")
data['Date'] = pd.to_datetime(data['Date'])
data.sort_values('Date', inplace=True)
data.set_index('Date', inplace=True)
data.dropna(subset=['Close'], inplace=True)

# Features
data['MA_5'] = data['Close'].rolling(window=5).mean()
data['MA_10'] = data['Close'].rolling(window=10).mean()

# Fix: target = next day's close
data['Target'] = data['Close'].shift(-1)
data.dropna(subset=['MA_5', 'MA_10', 'Target'], inplace=True)

X = data[['MA_5', 'MA_10']]
y = data['Target']

# Time order split (no shuffle)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, shuffle=False
)

model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

print("MSE:", mean_squared_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))

# Actual vs predicted graph
plt.figure(figsize=(10, 5))
plt.plot(y_test.index, y_test, label='Actual')
plt.plot(y_test.index, y_pred, label='Predicted')
plt.title("Next-Day Close: Actual vs Predicted")
plt.legend()
plt.show()

# Save and download model
joblib.dump(model, "stock_model.pkl")
files.download("stock_model.pkl")
