# Step 1: Import Required Libraries
import yfinance as yf
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from tkinter import StringVar
import ttkbootstrap as ttk
from ttkbootstrap.constants import *
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# Step 2: Define prediction function
def predict_stock():
    ticker = stock_var.get().upper()
    if not ticker:
        result_label.config(text="Please enter a stock ticker.")
        return

    # Fetch stock data
    df = yf.download(ticker, period="6mo")
    df = df[['Open', 'High', 'Low', 'Close', 'Volume']]
    df['next_close_price'] = df['Close'].shift(-1)
    df.dropna(inplace=True)

    X = df[['Open', 'High', 'Low', 'Close', 'Volume']]
    y = df['next_close_price']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    # Show prediction and plot
    result_label.config(text=f"Predicted close: ${y_pred[-1]:.2f}")

    fig, ax = plt.subplots(figsize=(6, 3))
    ax.plot(y_test.values[:50], label='Actual', marker='o')
    ax.plot(y_pred[:50], label='Predicted', marker='x')
    ax.set_title("Predicted vs Actual Closing Prices")
    ax.set_ylabel("Price")
    ax.legend()
    ax.grid(True)

    # Embed plot in tkinter
    canvas = FigureCanvasTkAgg(fig, master=window)
    canvas.draw()
    canvas.get_tk_widget().grid(row=4, column=0, columnspan=2, pady=10)

# Step 3: Set up GUI
window = ttk.Window(themename="superhero")
window.title("Stock Price Predictor")
window.geometry("700x500")

# Stock input
stock_var = StringVar()
ttk.Label(window, text="Enter Stock Ticker:", font=('Arial', 12)).grid(row=0, column=0, padx=10, pady=10)
entry = ttk.Entry(window, textvariable=stock_var, font=('Arial', 12))
entry.grid(row=0, column=1, padx=10, pady=10)

# Predict button
predict_btn = ttk.Button(window, text="Predict", command=predict_stock, bootstyle=PRIMARY)
predict_btn.grid(row=1, column=0, columnspan=2, pady=10)

# Result label
result_label = ttk.Label(window, text="", font=('Arial', 14))
result_label.grid(row=2, column=0, columnspan=2, pady=10)

# Run the app
window.mainloop()
