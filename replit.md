# Overview

A comprehensive Sales Forecasting Dashboard built with Streamlit that provides advanced time series analysis, forecasting, and business intelligence capabilities. The application uses Facebook Prophet as the primary forecasting engine, with additional support for ARIMA and Moving Average models. It features interactive visualizations, automated data quality assessment, feature engineering, and model evaluation tools designed for business users to analyze sales patterns and generate accurate forecasts.

# User Preferences

Preferred communication style: Simple, everyday language.

# System Architecture

## Frontend Architecture
- **Framework**: Streamlit web application with wide layout configuration
- **UI Components**: Sidebar navigation for data upload and controls, main dashboard area for visualizations and analysis
- **Interactive Elements**: File uploader for CSV data, dynamic filtering controls, and real-time chart updates
- **Visualization Engine**: Plotly for interactive charts with hover effects, zoom capabilities, and confidence intervals

## Backend Architecture
- **Modular Design**: Six core modules in `/src/` directory handling distinct responsibilities
- **Data Processing Pipeline**: Sequential flow from data loading → preprocessing → feature engineering → modeling → evaluation → visualization
- **Model Management**: Support for multiple forecasting algorithms with unified interface and model persistence
- **Session Management**: Streamlit session state for maintaining data and model states across user interactions

## Core Components
- **DataLoader**: Handles CSV file uploads, data validation, and sample data generation
- **DataPreprocessor**: Performs data quality assessment, missing value handling, and outlier detection
- **FeatureEngineer**: Creates time-based features, lag variables, rolling statistics, and holiday indicators
- **ForecastingModels**: Implements Prophet, ARIMA, and Moving Average models with configurable parameters
- **ModelEvaluator**: Calculates performance metrics (MAE, RMSE, MAPE) and cross-validation results
- **Visualizations**: Generates interactive time series plots, forecast charts, and analytical dashboards

## Data Architecture
- **Input Format**: CSV files with required columns (date, sales) and optional dimensions (product, region, category)
- **Data Validation**: Automatic type checking, date parsing, and quality assessment
- **Feature Storage**: Engineered features include date decomposition, seasonal indicators, lag variables, and rolling statistics
- **Model Persistence**: Support for saving and loading trained models using joblib

## Forecasting Engine
- **Primary Model**: Facebook Prophet with configurable seasonality, holiday effects, and trend components
- **Baseline Models**: ARIMA with automated parameter selection and Moving Average for comparison
- **Evaluation Framework**: Time series cross-validation, multiple performance metrics, and residual analysis
- **Forecast Output**: Point predictions with confidence intervals and uncertainty quantification

# External Dependencies

## Core Libraries
- **Streamlit**: Web application framework for interactive dashboard
- **Pandas**: Data manipulation and analysis
- **NumPy**: Numerical computing and array operations
- **Plotly**: Interactive visualization library for charts and graphs

## Forecasting Libraries
- **Facebook Prophet**: Primary time series forecasting model with seasonality and holiday support
- **Statsmodels**: ARIMA implementation, seasonal decomposition, and statistical tests
- **Scikit-learn**: Model evaluation metrics and performance assessment

## Visualization Dependencies
- **Matplotlib**: Backend plotting support
- **Seaborn**: Statistical visualization enhancements

## Utility Libraries
- **Holidays**: Country-specific holiday calendar integration
- **Joblib**: Model serialization and persistence
- **Datetime**: Date and time manipulation
- **Warnings**: Error handling and suppression

## Optional Data Sources
- CSV file uploads for custom datasets
- Sample data generation for demonstration purposes
- Support for time series data with daily, weekly, or monthly frequencies