import streamlit as st
import joblib
import pandas as pd
import matplotlib.pyplot as plt

st.set_page_config(page_title="Stock Predictor", layout="centered")

st.title("Stock Price Trend Prediction System")
st.write("Predict next-day stock price based on Moving Averages")

model = joblib.load("stock_model.pkl")

st.subheader("Enter Moving Average Values")

ma5_input = st.number_input("5-Day Moving Average (MA5)", min_value=0.0, step=0.01, format="%.2f")
ma10_input = st.number_input("10-Day Moving Average (MA10)", min_value=0.0, step=0.01, format="%.2f")

if st.button("Predict Stock Price"):
    if ma5_input <= 0 or ma10_input <= 0:
        st.error("Please enter values greater than 0")
        st.stop()

    input_df = pd.DataFrame([[ma5_input, ma10_input]], columns=["MA_5", "MA_10"])
    prediction = model.predict(input_df)[0]

    st.success(f"Predicted Next-Day Closing Price: ${prediction:.2f}")

    if ma5_input > ma10_input:
        st.info("Bullish Signal: Short-term trend is UP")
    elif ma5_input < ma10_input:
        st.warning("Bearish Signal: Short-term trend is DOWN")
    else:
        st.write("Neutral Trend: No major movement expected")

    st.subheader("Moving Average Comparison")
    fig, ax = plt.subplots()
    ax.bar(["MA 5", "MA 10"], [ma5_input, ma10_input])
    ax.set_ylabel("Price Value")
    ax.set_title("Moving Average Comparison")
    st.pyplot(fig)
