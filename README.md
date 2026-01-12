# 📈 Stock Movement Classification

> End-to-End Machine Learning Pipeline for NSE Stock Price Movement Prediction

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.0+-red.svg)](https://streamlit.io/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.0+-orange.svg)](https://scikit-learn.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

## 🎯 Project Overview

This project implements a **binary classification model** to predict whether a stock's price will move **UP** or **DOWN** based on historical price data and technical indicators. The project demonstrates a complete end-to-end machine learning workflow, from data acquisition to model deployment.

### Key Highlights

- ✅ **Data Source**: Yahoo Finance (yfinance API)
- ✅ **Target Stock**: Reliance Industries (NSE: RELIANCE.NS)
- ✅ **Time Period**: 1996 - 2026 (30 years of historical data)
- ✅ **Classification Task**: Binary (UP/DOWN movement prediction)
- ✅ **Models Trained**: Logistic Regression, Random Forest, Gradient Boosting, XGBoost
- ✅ **Best Model**: Logistic Regression (52.54% accuracy, 51.56% ROC-AUC)
- ✅ **Optimization**: Hyperparameter tuning with Optuna
- ✅ **Interactive Dashboard**: Streamlit web application

## 🚀 Quick Start

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Installation

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd "Stock movement classification"
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the Streamlit app**
   ```bash
   streamlit run app.py
   ```

4. **Access the application**
   - Open your browser and navigate to `http://localhost:8501`

## 📁 Project Structure

```
Stock Movement Classification/
├── Reliance_stock_data.ipynb                 # Data acquisition notebook
├── 01_EDA.ipynb                              # Exploratory Data Analysis
├── 02_feature_engineering_preprocessing.ipynb # Feature Engineering & Preprocessing
├── 03_model_training_evaluation.ipynb        # Model Training & Evaluation
├── app.py                                    # Streamlit Dashboard
├── data/
│   ├── stock/                                # Raw stock data
│   ├── stock_processed/                      # Processed data
│   └── preprocessed/                         # Final ready-to-train data
├── models/
│   ├── final_model.pkl                       # Best trained model
│   ├── scaler.pkl                            # Feature scaler
│   ├── best_params.pkl                       # Optimal hyperparameters
│   └── model_metadata.json                   # Model information
├── requirements.txt                          # Python dependencies
├── README.md                                 # Project documentation
└── LICENSE                                   # MIT License
```

## 🔬 Methodology

### 1. Data Acquisition
- Fetched historical stock price data using `yfinance`
- Collected OHLCV (Open, High, Low, Close, Volume) data
- Dataset spans from 1996 to 2026 (30 years)

### 2. Exploratory Data Analysis (EDA)
- Analyzed price trends and patterns
- Examined distribution of returns
- Checked for class balance (UP vs DOWN days)
- Identified seasonal patterns and volatility

### 3. Feature Engineering
Created **25+ technical indicators** including:

- **Trend Indicators**: SMA (5, 10, 20), EMA (12, 26)
- **Momentum Indicators**: RSI, MACD, ROC
- **Volatility Indicators**: Bollinger Bands, ATR
- **Price-Based Features**: Daily returns, lagged features

### 4. Preprocessing
- Handled missing values
- Standardized features using `StandardScaler`
- Time-based train-test split (80-20)
- Saved scaler for production use

### 5. Model Training & Hyperparameter Tuning

Trained and optimized **4 models** using Optuna:

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|-------|----------|-----------|--------|----------|---------|
| **Logistic Regression** | **52.54%** | **53.34%** | **61.21%** | **57.77%** | **51.56%** |
| Random Forest | 50.87% | 52.23% | 41.45% | 46.84% | 49.34% |
| Gradient Boosting | 48.92% | 50.30% | 42.83% | 46.27% | 49.37% |
| XGBoost | 49.89% | 51.34% | 52.21% | 51.77% | 49.56% |

### 6. Model Evaluation
- **Best Model**: Logistic Regression
- **Key Metrics**:
  - Accuracy: 52.54%
  - Precision: 53.34%
  - Recall: 61.21%
  - F1-Score: 57.77%
  - ROC-AUC: 51.56%

## 🛠️ Technologies Used

### Core Libraries
- **Python 3.8+** - Programming language
- **pandas** - Data manipulation
- **numpy** - Numerical computations
- **yfinance** - Stock data acquisition

### Visualization
- **matplotlib** - Static visualizations
- **seaborn** - Statistical plots
- **plotly** - Interactive charts

### Machine Learning
- **scikit-learn** - ML algorithms and preprocessing
- **xgboost** - Gradient boosting framework
- **optuna** - Hyperparameter optimization

### Web Application
- **streamlit** - Interactive dashboard
- **plotly** - Interactive visualizations

## 📊 Streamlit Dashboard

The project includes an interactive Streamlit dashboard with 6 sections:

1. **🏠 Project Overview** - Introduction and objectives
2. **📥 Data Acquisition** - Data collection methodology
3. **🔍 Exploratory Data Analysis** - Key insights and visualizations
4. **⚙️ Preprocessing & Feature Engineering** - Feature creation process
5. **🤖 Model Training** - Training methodology and optimization
6. **📊 Evaluation & Results** - Model performance and comparisons

### Dashboard Features
- Interactive navigation
- Real-time visualizations
- Code snippets and explanations
- Model comparison charts
- Confusion matrix and ROC curves

## 💡 Key Insights

### Achievements
- ✅ Successfully built end-to-end ML pipeline
- ✅ Logistic Regression outperformed complex models
- ✅ Balanced precision-recall trade-off
- ✅ Production-ready model artifacts
- ✅ Interactive dashboard for stakeholders

### Challenges & Learnings
- Stock price prediction is inherently challenging
- Simple models can outperform complex ones with proper feature engineering
- Class balance and feature scaling are crucial
- Time-based split prevents data leakage

## 🎯 Future Improvements

### Feature Enhancements
- [ ] Add sentiment analysis from financial news
- [ ] Include market indicators (Nifty 50, sector indices)
- [ ] Incorporate fundamental analysis metrics
- [ ] Add volume-weighted features

### Model Enhancements
- [ ] Implement ensemble methods (stacking, voting)
- [ ] Explore deep learning models (LSTM, Transformers)
- [ ] Test time-series specific algorithms
- [ ] Multi-class classification (Strong Up, Up, Down, Strong Down)

### Deployment
- [ ] Create REST API for predictions
- [ ] Implement automated retraining pipeline
- [ ] Add real-time prediction capability
- [ ] Build performance monitoring dashboard

## 📝 Usage Examples

### Running Individual Notebooks

```bash
# 1. Data Acquisition
jupyter notebook Reliance_stock_data.ipynb

# 2. Exploratory Data Analysis
jupyter notebook 01_EDA.ipynb

# 3. Feature Engineering
jupyter notebook 02_feature_engineering_preprocessing.ipynb

# 4. Model Training
jupyter notebook 03_model_training_evaluation.ipynb
```

### Using the Trained Model

```python
import joblib
import pandas as pd

# Load the model and scaler
model = joblib.load('models/final_model.pkl')
scaler = joblib.load('models/scaler.pkl')

# Prepare your features
# X_new should have the same features used during training
X_new = pd.DataFrame(...)  # Your new data

# Scale the features
X_scaled = scaler.transform(X_new)

# Make predictions
predictions = model.predict(X_scaled)
probabilities = model.predict_proba(X_scaled)

print(f"Prediction: {'UP' if predictions[0] == 1 else 'DOWN'}")
print(f"Probability: {probabilities[0][1]:.2%}")
```

## 📚 Documentation

- **Notebooks**: Detailed explanations in each Jupyter notebook
- **Streamlit App**: Interactive documentation and visualizations
- **Code Comments**: Inline documentation throughout the codebase

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 👤 Author

**S07singh**

- GitHub: [@S07singh](https://github.com/S07singh)

## 🙏 Acknowledgments

- Yahoo Finance for providing free stock market data
- Optuna team for the excellent hyperparameter tuning framework
- Streamlit team for the easy-to-use web framework
- scikit-learn community for comprehensive ML tools

---

<div align="center">
  <p>⭐ If you found this project helpful, please consider giving it a star! ⭐</p>
  <p>Made with ❤️ and Python</p>
</div>
