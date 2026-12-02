
<div align="center">

# 📈 Stock Market Price Prediction

### A Machine Learning Project Using Python, Pandas, Scikit-learn & Streamlit

<p>
  <img src="https://img.shields.io/badge/Python-3.x-blue?style=for-the-badge&logo=python">
  <img src="https://img.shields.io/badge/Pandas-Data%20Analysis-150458?style=for-the-badge&logo=pandas">
  <img src="https://img.shields.io/badge/Scikit--learn-Machine%20Learning-F7931E?style=for-the-badge&logo=scikitlearn">
  <img src="https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?style=for-the-badge&logo=streamlit">
</p>

<p>
  <b>A machine learning-based stock market return prediction system using historical market data, technical indicators and an interactive Buy/Sell prediction dashboard.</b>
</p>

</div>

---

## 📌 Project Overview

The **Stock Market Price Prediction** project is a machine learning-based application developed to analyze historical stock market data and predict next-day stock returns.

The project combines historical stock prices, technical indicators and machine learning regression algorithms to estimate potential market movements.

An interactive dashboard was developed using **Streamlit** to display stock information, compare model predictions and generate Buy/Sell signals.

The system focuses on:

- 📈 Next-day stock return prediction
- 📊 Technical indicator analysis
- 🤖 Machine learning model comparison
- 💹 Estimated next-day stock prices
- 🟢 Buy/Sell signal generation
- 📉 Model performance evaluation

---

# 🎯 Objectives

<table>
<tr>
<td width="50%">

### 📊 Stock Market Analysis

- Analyze historical stock prices
- Study historical market data
- Calculate technical indicators
- Examine historical returns

</td>
<td width="50%">

### 🤖 Machine Learning

- Train multiple regression models
- Predict next-day stock returns
- Compare model performance
- Evaluate prediction results

</td>
</tr>
<tr>
<td>

### 📈 Feature Engineering

- Generate moving averages
- Calculate RSI and MACD
- Analyze market volatility
- Create price-based features

</td>
<td>

### 💹 Prediction Dashboard

- Display predicted returns
- Estimate next-day prices
- Generate Buy/Sell signals
- Compare model predictions

</td>
</tr>
</table>

---

# 🗂️ Dataset

The project uses historical stock market data stored in five CSV files.

### Supported Stocks

| Stock Symbol | Company |
|---|---|
| ADANIPORTS | Adani Ports and Special Economic Zone |
| HDFCBANK | HDFC Bank |
| INFOSYS | Infosys |
| RELIANCE | Reliance Industries |
| TCS | Tata Consultancy Services |

### Dataset Information

- **Number of Stocks:** 5
- **Data Format:** CSV
- **Data Type:** Historical stock market data
- **Target Variable:** Next-day percentage return
- **Prediction Type:** Regression

---

# 🧹 Data Preprocessing & Feature Engineering

Historical stock market data was processed to generate features for machine learning models.

### Technical Indicators & Features

| Feature | Description |
|---|---|
| Open_vs_PrevClose | Opening price relative to previous closing price |
| Close_vs_SMA20 | Closing price relative to 20-day moving average |
| SMA50_vs_SMA200 | Relationship between 50-day and 200-day moving averages |
| BB_pct | Bollinger Bands percentage |
| RSI_14 | 14-period Relative Strength Index |
| RSI_14_lag1 | Previous day's RSI value |
| MACD_hist_norm | Normalized MACD histogram |
| MACD_hist_lag1 | Previous day's MACD histogram value |
| Return_1d | One-day historical return |
| Return_5d | Five-day historical return |
| Return_21d | Twenty-one-day historical return |
| Momentum_10d | Ten-day price momentum |
| Vol_20d | 20-day historical volatility |
| Vol_ratio | Relative trading volume |
| Vol_price_ratio | Volume-price relationship |
| HL_spread | High-Low price spread relative to closing price |
| Body_size | Difference between opening and closing prices relative to opening price |
| DOW_0–DOW_4 | One-hot encoded weekday features |

### Data Processing Steps

- Loaded historical stock market datasets.
- Generated technical indicators.
- Created price-based and volume-based features.
- Calculated historical returns and volatility.
- Generated lagged indicator features.
- Prepared features for machine learning models.
- Applied feature scaling where required.

---

# 🤖 Machine Learning Models

Three regression algorithms were implemented and evaluated.

### 1. Ridge Regression

- Linear regression with L2 regularization.
- Helps control model complexity.
- Used as a baseline regression model.
- Uses feature scaling through StandardScaler.

### 2. Random Forest Regressor

- Ensemble learning algorithm.
- Combines multiple decision trees.
- Captures nonlinear relationships in market data.
- Uses multiple trees to generate predictions.

### 3. Gradient Boosting Regressor

- Sequential ensemble learning algorithm.
- Improves predictions by learning from previous errors.
- Captures complex relationships between features.

### Model Configuration

| Model | Configuration |
|---|---|
| Ridge Regression | Alpha = 1.0 |
| Random Forest | 300 estimators, max depth = 6, min samples leaf = 10, max features = 0.5 |
| Gradient Boosting | 300 estimators, learning rate = 0.03, max depth = 3 |

The models were trained and evaluated using an **80:20 training-testing split**.

---

# 📊 Model Performance Evaluation

The models were evaluated using directional accuracy to measure how often their predictions correctly identified the direction of the next-day stock return.

### Average Directional Accuracy

| Machine Learning Model | Average Directional Accuracy |
|---|---:|
| Ridge Regression | 48.43% |
| Random Forest | 50.25% |
| Gradient Boosting | 48.93% |

### Key Observations

- Random Forest achieved the highest average directional accuracy among the three models.
- Ridge Regression provided a linear baseline for comparison.
- Gradient Boosting offered another ensemble-based approach.
- Model performance varied across individual stocks.
- All evaluated models produced negative R² scores across the five stocks, indicating limited predictive performance compared with a mean-prediction baseline.

**Note:** Directional accuracy measures whether the predicted return direction matches the actual return direction. It does not represent the percentage accuracy of predicted stock prices.

The results indicate that stock market prediction remains challenging and that the models have limitations in capturing market movements.

---

# 💹 Stock Prediction & Buy/Sell Signals

The system predicts the next-day percentage return and estimates the corresponding next-day stock price.

### Prediction Formula

```text
Predicted Next-Day Price =
Current Stock Price × (1 + Predicted Return / 100)
```

### Example Prediction

**Stock: RELIANCE**

| Model | Predicted Return | Predicted Price | Signal |
|---|---:|---:|---|
| Ridge Regression | +0.372% | ₹3,843.70 | BUY |
| Random Forest | +0.676% | ₹3,855.34 | BUY |
| Gradient Boosting | +1.182% | ₹3,874.72 | BUY |

*Illustrative project prediction results.*

The dashboard uses predicted returns to generate Buy/Sell signals based on the project's decision logic.

---

# 🖥️ Interactive Dashboard

The project includes a Streamlit-based dashboard designed to make stock predictions easier to explore.

### Dashboard Features

- Select from five supported stocks.
- View current stock information.
- Generate next-day return predictions.
- Compare predictions from three machine learning models.
- View estimated next-day stock prices.
- Display Buy/Sell signals.
- View directional accuracy and R² performance metrics.
- Explore recent historical market data.
- Compare model prediction results.

---

# 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical computation |
| Scikit-learn | Machine learning algorithms |
| Streamlit | Interactive dashboard |
| Git & GitHub | Version control and project hosting |

---

# 📁 Project Structure

```text
Stock-Market-Price-Prediction/
│
├── Data/
│   ├── ADANIPORTS.csv
│   ├── HDFCBANK.csv
│   ├── INFOSYS.csv
│   ├── RELIANCE.csv
│   └── TCS.csv
│
├── results/
│   ├── ADANIPORTS_predictions.csv
│   ├── HDFCBANK_predictions.csv
│   ├── INFOSYS_predictions.csv
│   ├── RELIANCE_predictions.csv
│   ├── TCS_predictions.csv
│   └── model_summary.csv
│
├── app.py
├── data_loader.py
├── evaluate_all.py
├── feature.py
├── file.py
├── model.py
├── predict.py
├── requirements.txt
├── test_loader.py
├── train_all.py
└── README.md
```

---

# ⚙️ Installation & Setup

### 1. Clone the Repository

```bash
git clone https://github.com/akashbiswas31oct-collab/Stock-Market-Price-Prediction.git
```

### 2. Navigate to the Project Directory

```bash
cd Stock-Market-Price-Prediction
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment:

**Windows:**

```bash
venv\Scripts\activate
```

**Linux / macOS:**

```bash
source venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the Streamlit Application

```bash
streamlit run app.py
```

The application will open in your browser.

---

# 🚀 Future Improvements

- Integrating real-time stock market data.
- Exploring LSTM and other deep learning models.
- Improving model performance through feature engineering.
- Experimenting with additional regression algorithms.
- Adding interactive historical stock price charts.
- Improving prediction reliability through additional validation.
- Deploying the application online.

---

# ⚠️ Disclaimer

This project was developed for academic and educational purposes only.

Stock market predictions are inherently uncertain. The generated predictions and Buy/Sell signals are not guaranteed to be accurate and should not be considered financial advice or recommendations for actual trading.

---

# 👨‍💻 Author

**Akash Biswas**

MCA Graduate | Aspiring Data Scientist

- GitHub: [akashbiswas31oct-collab](https://github.com/akashbiswas31oct-collab)

---

<div align="center">

### ⭐ If you find this project interesting, consider giving it a star!

**Built with Python, Machine Learning & Streamlit.**

</div>
