<img src="assets/logo.png" alt="Farmsharp Logo" width="280"/>

# 🌽 Farmsharp

[![Open in Streamlit](https://streamlit.io)](https://streamlit.app)

Maize price forecasting and farm profitability decision tool for **Ilorin, Kwara State**, built with Python and Streamlit.

---

## 📖 Overview

**Farmsharp** helps maize farmers, traders, and agribusinesses in Ilorin make data-driven pricing and selling decisions using historical World Bank/FAO commodity data (`maize_fao`).

The application consists of two main modules:
1. **Market and Forecast:** Displays current market prices (₦/kg), identifies peak and low seasonal selling months based on a 10-year seasonal index, and generates a 3-month recursive price forecast with empirical 5th–95th percentile confidence bands.
2. **ProfitWise:** A farm cost and margin calculator that evaluates total production expenses (seeds, fertilizer, labor, pesticides, land preparation, transport, and other costs) against current and forecasted market prices to recommend optimal selling prices and timing.

---

## 📸 Screenshots

### Market & 3-Month Forecast
![Market and Forecast](assets/forecast.png)

### ProfitWise Calculator
![ProfitWise](assets/profitwise.png)

---

## ✨ Features

* **3-Month Price Forecasting:** Uses an autoregressive `LinearRegression` model trained on log-transformed prices, cyclical month encodings (`month_sin`, `month_cos`), rolling averages, price lags, inflation, trust scores, and historical price spread.
* **Empirical Risk Bands:** Estimates low (5th percentile) and high (95th percentile) forecast bounds from historical rolling price movements.
* **Seasonal Price Index:** Analyzes 10 years of historical ratios to highlight the historically best and cheapest calendar months to sell maize.
* **ProfitWise Advisory Engine:** Calculates unit cost per kilogram (`₦/kg`), target selling price, and provides actionable alerts when market prices or worst-case scenarios fall below break-even costs.
* **Interactive Visualizations:** Built with Plotly for exploring 24-month historical trends alongside future projections.

---

## 📁 Project Structure

```text
FARM_SHARP/
├── assets/
│   ├── logo.png           # Application branding logo
│   ├── forecast.png       # Screenshot of Market & Forecast view
│   └── profitwise.png     # Screenshot of ProfitWise calculator
├── data/
│   └── farmsharp.csv      # Historical Ilorin maize price dataset (World Bank/FAO)
├── app.py                 # Main Streamlit application & forecasting pipeline
├── requirements.txt       # Python dependencies
└── README.md              # Project documentation
```

---

## 🚀 Getting Started

### 1. Clone the repository
```bash
git clone https://github.com
cd FARM_SHARP
```

### 2. Create and activate a virtual environment
**macOS / Linux:**
```bash
python -m venv .venv
source .venv/bin/activate
```

**Windows:**
```bash
python -m venv .venv
.venv\Scripts\activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the application
```bash
streamlit run app.py
```

---

## 🛠️ Tech Stack

* **Frontend & UI:** [Streamlit](https://streamlit.io)
* **Data Processing:** Pandas, NumPy
* **Machine Learning:** Scikit-learn (`LinearRegression`)
* **Visualization:** Plotly

---

## 📊 Dataset

The model uses `data/farmsharp.csv`, containing historical monthly maize price records for Ilorin, Kwara State (`maize_fao`), along with high/low price bounds (`h_maize_fao`, `l_maize_fao`), food price inflation (`inflation_maize_fao`), and data reliability scores (`trust_maize_fao`).

---

## 👥 Contributors

* **Ayeni Mary Abiola** – [@ayeniabiola](https://github.com)
* **Manzuma Halimat Jumai** – [@Hally-Manz](https://github.com)
* **Amusan Hannah Oluwaseun** – [@hannahamusan](https://github.com)

---

## 📄 License

This project is licensed under the MIT License – see the [LICENSE](LICENSE) file for details.

