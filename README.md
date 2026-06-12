# AI-Based Sales & Demand Forecasting Dashboard

A professional Machine Learning dashboard that forecasts future sales or demand from historical business data and explains trends, seasonality, model performance, and business insights for non-technical stakeholders.

## Objective

The system helps businesses forecast future sales and make better operational decisions using Machine Learning. It is designed for:

- Inventory planning
- Cash flow management
- Staffing preparation
- Reducing overstocking and losses
- Business decision-making

## Technologies

- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- VS Code compatible
- Jupyter Notebook optional

## Workflow

```text
Historical Sales Data
↓
Data Cleaning
↓
Time-Based Feature Engineering
↓
Trend & Seasonality Analysis
↓
Forecast Model Training
↓
Future Prediction
↓
Business Insights
↓
Visualization Dashboard
↓
Download Forecast Reports
```

## Dashboard Pages

1. Landing / Home Page
2. Upload Dataset
3. Data Cleaning & Preprocessing
4. Time-Based Feature Engineering
5. Trend & Seasonality Analysis Dashboard
6. Forecast Model Training
7. Model Evaluation & Error Analysis
8. Future Sales Forecasting
9. Business Insights Dashboard
10. Download Reports

## Dataset Format

The app expects a CSV file with these required columns:

```csv
Date,Product,Sales,Revenue,Quantity,Category,Region
2025-01-01,Laptop,95,85500,19,Electronics,North
```

Required columns:

- `Date`
- `Product`
- `Sales`
- `Revenue`
- `Quantity`

Optional columns:

- `Category`
- `Region`

If required columns are missing, the app displays clear warning messages.

## Robust Upload Support

The upload system automatically tries these CSV encodings:

- UTF-8
- latin1
- ISO-8859-1

It also maps common public dataset columns into the dashboard schema. Examples:

- `Order Date` → `Date`
- `Product Name` → `Product`
- `Sales` → `Sales` and `Revenue`
- `InvoiceDate` → `Date`
- `Description` → `Product`
- `Quantity x UnitPrice` → `Revenue` and `Sales`
- `family` → `Product` for Kaggle Store Sales style files

This makes the dashboard compatible with common datasets such as Superstore Sales, Kaggle Store Sales, and Online Retail.

## Models

The project trains and compares:

- Linear Regression
- Random Forest Regressor

The best model is selected by RMSE and used for future forecasting.

## Evaluation Metrics

- MAE
- MSE
- RMSE
- R2 Score

## Visualizations

- Overall sales trend line chart
- Monthly sales analysis
- Seasonal sales patterns
- Product/category-wise sales chart
- Revenue distribution chart
- Correlation heatmap
- Top selling products chart
- Region-wise sales chart when `Region` exists
- Actual vs predicted graph
- Residual error plot
- Forecast accuracy comparison chart
- Random Forest feature importance chart

## Folder Structure

```text
FUTURE_ML_01/
|
├── app.py
├── requirements.txt
├── README.md
├── dataset/
│   └── sample_sales_data.csv
├── models/
├── notebooks/
├── utils/
│   ├── __init__.py
│   ├── config.py
│   ├── data_processing.py
│   ├── feature_engineering.py
│   ├── forecasting.py
│   ├── insights.py
│   ├── model_training.py
│   └── visualizations.py
├── assets/
│   └── business_analytics_banner.svg
├── outputs/
└── reports/
```

## How To Run

```bash
cd FUTURE_ML_01
pip install -r requirements.txt
streamlit run app.py
```

You can also run:

```bash
python -m streamlit run app.py
```

## Suitable For

- Internship submission
- GitHub portfolio
- LinkedIn showcase
- Resume project
- Business analytics presentation
- College project presentation
