import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
from datetime import datetime, timedelta
import joblib
import os

# Import custom modules
from src.data_loader import DataLoader
from src.data_preprocessor import DataPreprocessor
from src.feature_engineering import FeatureEngineer
from src.forecasting_models import ForecastingModels
from src.visualizations import Visualizations
from src.model_evaluation import ModelEvaluator

# Page configuration
st.set_page_config(
    page_title="Sales Forecasting Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for attractive styling
st.markdown("""
<style>
    /* Main theme colors */
    :root {
        --primary-color: #1f77b4;
        --secondary-color: #ff7f0e;
        --success-color: #2ca02c;
        --warning-color: #d62728;
        --info-color: #9467bd;
        --light-bg: #f8f9fa;
        --dark-text: #212529;
    }
    
    /* Hide default Streamlit elements */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    
    /* Custom header styling */
    .main-header {
        background: linear-gradient(90deg, #1f77b4, #2ca02c);
        padding: 2rem;
        border-radius: 10px;
        margin-bottom: 2rem;
        text-align: center;
        color: white;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    
    .main-header h1 {
        font-size: 3rem;
        margin-bottom: 0.5rem;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
    }
    
    .main-header p {
        font-size: 1.2rem;
        margin: 0;
        opacity: 0.9;
    }
    
    /* Sidebar styling */
    .css-1d391kg {
        background: linear-gradient(180deg, #f8f9fa, #e9ecef);
    }
    
    /* Metric cards styling */
    div[data-testid="metric-container"] {
        background: linear-gradient(135deg, #ffffff, #f8f9fa);
        border: 1px solid #e9ecef;
        padding: 1rem;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        transition: transform 0.2s;
    }
    
    div[data-testid="metric-container"]:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 8px rgba(0,0,0,0.15);
    }
    
    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        white-space: pre-wrap;
        background: linear-gradient(135deg, #ffffff, #f8f9fa);
        border-radius: 10px 10px 0 0;
        border: 1px solid #e9ecef;
        color: #495057;
        font-weight: 600;
    }
    
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #1f77b4, #4dabf7);
        color: white;
    }
    
    /* Welcome section styling */
    .welcome-section {
        background: linear-gradient(135deg, #fff5f5, #f0f9ff);
        padding: 2rem;
        border-radius: 15px;
        border-left: 5px solid #1f77b4;
        margin: 1rem 0;
    }
    
    /* Feature cards */
    .feature-card {
        background: white;
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 4px solid #2ca02c;
        margin: 1rem 0;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    
    /* Success/Info boxes */
    .stSuccess, .stInfo {
        border-radius: 10px;
    }
    
    /* Button styling */
    .stButton > button {
        background: linear-gradient(135deg, #1f77b4, #4dabf7);
        color: white;
        border: none;
        border-radius: 10px;
        padding: 0.5rem 2rem;
        font-weight: 600;
        transition: all 0.2s;
    }
    
    .stButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 4px 8px rgba(31, 119, 180, 0.3);
    }
    
    /* Custom footer */
    .custom-footer {
        position: fixed;
        left: 0;
        bottom: 0;
        width: 100%;
        background: linear-gradient(90deg, #1f77b4, #2ca02c);
        color: white;
        text-align: center;
        padding: 10px 0;
        font-size: 14px;
        z-index: 999;
        box-shadow: 0 -2px 4px rgba(0,0,0,0.1);
    }
    
    /* Add padding to main content to account for footer */
    .main .block-container {
        padding-bottom: 60px;
    }
    
    /* Dataframe styling */
    .dataframe {
        border-radius: 10px;
        overflow: hidden;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    
    /* Progress bar styling */
    .stProgress > div > div > div > div {
        background: linear-gradient(90deg, #1f77b4, #2ca02c);
    }
    
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'data_loaded' not in st.session_state:
    st.session_state.data_loaded = False
if 'model_trained' not in st.session_state:
    st.session_state.model_trained = False

def main():
    # Custom header with attractive styling
    st.markdown("""
    <div class="main-header">
        <h1>📈 Sales Forecasting Dashboard</h1>
        <p>🚀 Advanced Time Series Analysis & Business Intelligence Platform</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Sidebar for navigation and controls
    with st.sidebar:
        st.markdown("""
        <div style="text-align: center; padding: 1rem; background: linear-gradient(135deg, #1f77b4, #4dabf7); border-radius: 10px; margin-bottom: 1rem;">
            <h2 style="color: white; margin: 0;">📊 Dashboard Controls</h2>
        </div>
        """, unsafe_allow_html=True)
        
        # Data upload section
        st.markdown("""
        <div style="background: #f8f9fa; padding: 1rem; border-radius: 8px; margin: 1rem 0; border-left: 4px solid #2ca02c;">
            <h3 style="margin: 0; color: #495057;">📁 Data Management</h3>
        </div>
        """, unsafe_allow_html=True)
        uploaded_file = st.file_uploader(
            "Upload Sales Data (CSV)",
            type=['csv'],
            help="Upload a CSV file with columns: date, sales, and optional: product, region"
        )
        
        # Initialize data loader
        data_loader = DataLoader()
        
        if uploaded_file is not None:
            try:
                # Load data
                df = data_loader.load_data(uploaded_file)
                st.session_state.df = df
                st.session_state.data_loaded = True
                st.success(f"✅ Data loaded: {len(df)} records")
                
                # Display data info
                st.write(f"**Date range:** {df['date'].min().date()} to {df['date'].max().date()}")
                st.write(f"**Columns:** {', '.join(df.columns)}")
                
            except Exception as e:
                st.error(f"❌ Error loading data: {str(e)}")
                st.session_state.data_loaded = False
        
        elif os.path.exists('data/sample_sales_data.csv'):
            # Load sample data if available
            try:
                df = data_loader.load_sample_data()
                st.session_state.df = df
                st.session_state.data_loaded = True
                st.info("📋 Using sample data")
                st.write(f"**Records:** {len(df)}")
                st.write(f"**Date range:** {df['date'].min().date()} to {df['date'].max().date()}")
            except Exception as e:
                st.error(f"❌ Error loading sample data: {str(e)}")
        
        # Filters section (only show if data is loaded)
        if st.session_state.data_loaded:
            st.markdown("""
            <div style="background: #f8f9fa; padding: 1rem; border-radius: 8px; margin: 1rem 0; border-left: 4px solid #ff7f0e;">
                <h3 style="margin: 0; color: #495057;">🔍 Smart Filters</h3>
            </div>
            """, unsafe_allow_html=True)
            df = st.session_state.df
            
            # Product filter (if product column exists)
            if 'product' in df.columns:
                products = ['All'] + sorted(df['product'].unique().tolist())
                selected_product = st.selectbox("Product", products)
                if selected_product != 'All':
                    df = df[df['product'] == selected_product]
            
            # Region filter (if region column exists)
            if 'region' in df.columns:
                regions = ['All'] + sorted(df['region'].unique().tolist())
                selected_region = st.selectbox("Region", regions)
                if selected_region != 'All':
                    df = df[df['region'] == selected_region]
            
            # Date range filter
            min_date = df['date'].min().date()
            max_date = df['date'].max().date()
            
            date_range = st.date_input(
                "Date Range",
                value=(min_date, max_date),
                min_value=min_date,
                max_value=max_date
            )
            
            if len(date_range) == 2:
                start_date, end_date = date_range
                df = df[(df['date'].dt.date >= start_date) & (df['date'].dt.date <= end_date)]
            
            st.session_state.filtered_df = df
    
    # Main content area
    if not st.session_state.data_loaded:
        # Welcome screen with attractive styling
        st.markdown("""
        <div class="welcome-section">
            <h2 style="color: #1f77b4; margin-bottom: 1rem;">🎯 Welcome to the Advanced Sales Forecasting Platform!</h2>
            <p style="font-size: 1.1rem; margin-bottom: 1.5rem;">Unlock the power of AI-driven sales forecasting with our comprehensive analytics dashboard.</p>
        </div>
        """, unsafe_allow_html=True)
        
        # Feature highlights with cards
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("""
            <div class="feature-card">
                <h4>🔮 Advanced AI Forecasting</h4>
                <p>Facebook Prophet-based time series forecasting with seasonality detection and confidence intervals</p>
            </div>
            
            <div class="feature-card">
                <h4>📊 Interactive Analytics</h4>
                <p>Comprehensive EDA with dynamic visualizations and real-time filtering capabilities</p>
            </div>
            
            <div class="feature-card">
                <h4>🎯 Model Evaluation</h4>
                <p>Cross-validation, performance metrics, and residual analysis for model accuracy</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown("""
            <div class="feature-card">
                <h4>📈 Business Intelligence</h4>
                <p>KPI tracking, seasonal patterns, and actionable business insights</p>
            </div>
            
            <div class="feature-card">
                <h4>🔄 Multiple Models</h4>
                <p>Prophet, ARIMA, and Moving Average models for comprehensive forecasting</p>
            </div>
            
            <div class="feature-card">
                <h4>📋 Smart Data Management</h4>
                <p>Automated data validation, quality assessment, and anomaly detection</p>
            </div>
            """, unsafe_allow_html=True)
        
        # Getting started section
        st.markdown("""
        <div style="background: linear-gradient(135deg, #e3f2fd, #f3e5f5); padding: 2rem; border-radius: 15px; margin: 2rem 0; text-align: center;">
            <h3 style="color: #1565c0; margin-bottom: 1rem;">🚀 Get Started in 3 Easy Steps</h3>
            <div style="display: flex; justify-content: space-around; flex-wrap: wrap;">
                <div style="margin: 1rem; flex: 1; min-width: 200px;">
                    <h4 style="color: #2e7d32;">1️⃣ Upload Data</h4>
                    <p>Upload your sales CSV file via the sidebar</p>
                </div>
                <div style="margin: 1rem; flex: 1; min-width: 200px;">
                    <h4 style="color: #f57c00;">2️⃣ Analyze</h4>
                    <p>Explore patterns with our EDA tools</p>
                </div>
                <div style="margin: 1rem; flex: 1; min-width: 200px;">
                    <h4 style="color: #7b1fa2;">3️⃣ Forecast</h4>
                    <p>Generate AI-powered sales predictions</p>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        # Enhanced sample data format section
        st.markdown("""
        <div style="background: #f8f9fa; padding: 1.5rem; border-radius: 10px; margin: 1rem 0; border: 1px solid #e9ecef;">
            <h4 style="color: #495057; margin-bottom: 1rem;">📋 Expected Data Format</h4>
            <p style="margin-bottom: 1rem;">Your CSV file should contain these columns:</p>
        </div>
        """, unsafe_allow_html=True)
        
        sample_format = pd.DataFrame({
            'date': ['2023-01-01', '2023-01-02', '2023-01-03'],
            'sales': [1000, 1200, 900],
            'product': ['Product A', 'Product A', 'Product B'],
            'region': ['North', 'North', 'South']
        })
        st.dataframe(sample_format, use_container_width=True)
        
        return
    
    # Main dashboard content
    df = st.session_state.filtered_df
    
    # Tabs for different sections
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📊 Overview", "🔍 EDA", "🔮 Forecasting", "📈 Model Evaluation", "💼 Business Insights"
    ])
    
    with tab1:
        display_overview(df)
    
    with tab2:
        display_eda(df)
    
    with tab3:
        display_forecasting(df)
    
    with tab4:
        display_model_evaluation(df)
    
    with tab5:
        display_business_insights(df)
    
    # Custom footer with Manmohan Mishra
    st.markdown("""
    <div class="custom-footer">
        <div style="max-width: 1200px; margin: 0 auto; display: flex; justify-content: space-between; align-items: center; padding: 0 20px;">
            <div>
                <strong>© 2024 Sales Forecasting Dashboard</strong> | Advanced Analytics Platform
            </div>
            <div style="font-size: 16px; font-weight: 600;">
                🚀 Developed by <span style="color: #ffd700;">Manmohan Mishra</span>
            </div>
            <div>
                Powered by 🤖 AI & 📈 Prophet
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

def display_overview(df):
    """Display overview KPIs and summary statistics"""
    st.markdown("""
    <div style="background: linear-gradient(135deg, #e8f5e8, #f0f8ff); padding: 1.5rem; border-radius: 10px; margin-bottom: 2rem; text-align: center;">
        <h2 style="color: #2e7d32; margin: 0;">📊 Sales Performance Overview</h2>
        <p style="color: #555; margin-top: 0.5rem;">Key metrics and trends analysis</p>
    </div>
    """, unsafe_allow_html=True)
    
    # KPI metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        total_sales = df['sales'].sum()
        st.metric("Total Sales", f"${total_sales:,.0f}")
    
    with col2:
        avg_daily_sales = df['sales'].mean()
        st.metric("Avg Daily Sales", f"${avg_daily_sales:,.0f}")
    
    with col3:
        max_sales = df['sales'].max()
        st.metric("Peak Sales Day", f"${max_sales:,.0f}")
    
    with col4:
        sales_growth = calculate_growth_rate(df)
        st.metric("Growth Rate", f"{sales_growth:.1f}%")
    
    # Time series visualization
    st.subheader("📈 Sales Trend")
    visualizer = Visualizations()
    fig = visualizer.plot_time_series(df)
    st.plotly_chart(fig, use_container_width=True)
    
    # Enhanced recent performance section
    st.markdown("""
    <div style="background: linear-gradient(135deg, #f8f9fa, #fff); padding: 1rem; border-radius: 8px; margin: 1.5rem 0; border-left: 4px solid #28a745;">
        <h3 style="color: #28a745; margin: 0;">📅 Recent Performance (Last 30 Days)</h3>
    </div>
    """, unsafe_allow_html=True)
    recent_data = df.tail(30)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("**Summary Statistics:**")
        st.write(f"- Average: ${recent_data['sales'].mean():,.0f}")
        st.write(f"- Median: ${recent_data['sales'].median():,.0f}")
        st.write(f"- Std Dev: ${recent_data['sales'].std():,.0f}")
        st.write(f"- Min: ${recent_data['sales'].min():,.0f}")
        st.write(f"- Max: ${recent_data['sales'].max():,.0f}")
    
    with col2:
        # Mini chart for recent trend
        fig_recent = px.line(
            recent_data, x='date', y='sales',
            title="Last 30 Days Trend"
        )
        fig_recent.update_layout(height=300)
        st.plotly_chart(fig_recent, use_container_width=True)

def display_eda(df):
    """Display exploratory data analysis"""
    st.markdown("""
    <div style="background: linear-gradient(135deg, #fff3e0, #f3e5f5); padding: 1.5rem; border-radius: 10px; margin-bottom: 2rem; text-align: center;">
        <h2 style="color: #f57c00; margin: 0;">🔍 Exploratory Data Analysis</h2>
        <p style="color: #555; margin-top: 0.5rem;">Deep dive into data patterns and insights</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Data preprocessing
    preprocessor = DataPreprocessor()
    
    # Data quality check
    st.subheader("🔍 Data Quality Assessment")
    quality_report = preprocessor.data_quality_report(df)
    
    col1, col2 = st.columns(2)
    with col1:
        st.write("**Missing Values:**")
        missing_data = df.isnull().sum()
        if missing_data.sum() == 0:
            st.success("✅ No missing values found")
        else:
            st.dataframe(missing_data[missing_data > 0])
    
    with col2:
        st.write("**Data Types:**")
        st.dataframe(df.dtypes.to_frame('Type'))
    
    # Feature engineering
    feature_engineer = FeatureEngineer()
    df_engineered = feature_engineer.create_features(df.copy())
    
    # Seasonal analysis
    st.subheader("📅 Seasonal Patterns")
    visualizer = Visualizations()
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Monthly seasonality
        monthly_sales = df_engineered.groupby('month')['sales'].mean().reset_index()
        fig_monthly = px.bar(
            monthly_sales, x='month', y='sales',
            title="Average Sales by Month",
            labels={'month': 'Month', 'sales': 'Average Sales'}
        )
        st.plotly_chart(fig_monthly, use_container_width=True)
    
    with col2:
        # Day of week seasonality
        dow_sales = df_engineered.groupby('day_of_week')['sales'].mean().reset_index()
        dow_names = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
        dow_sales['day_name'] = dow_sales['day_of_week'].map(lambda x: dow_names[x])
        
        fig_dow = px.bar(
            dow_sales, x='day_name', y='sales',
            title="Average Sales by Day of Week",
            labels={'day_name': 'Day', 'sales': 'Average Sales'}
        )
        st.plotly_chart(fig_dow, use_container_width=True)
    
    # Distribution analysis
    st.subheader("📊 Sales Distribution")
    
    col1, col2 = st.columns(2)
    
    with col1:
        fig_hist = px.histogram(
            df, x='sales', nbins=50,
            title="Sales Distribution",
            labels={'sales': 'Sales Value', 'count': 'Frequency'}
        )
        st.plotly_chart(fig_hist, use_container_width=True)
    
    with col2:
        fig_box = px.box(
            df, y='sales',
            title="Sales Box Plot (Outlier Detection)"
        )
        st.plotly_chart(fig_box, use_container_width=True)
    
    # Correlation analysis (if additional features exist)
    if len(df_engineered.select_dtypes(include=[np.number]).columns) > 2:
        st.subheader("🔗 Feature Correlations")
        correlation_matrix = df_engineered.select_dtypes(include=[np.number]).corr()
        
        fig_corr = px.imshow(
            correlation_matrix,
            title="Feature Correlation Matrix",
            color_continuous_scale="RdBu",
            aspect="auto"
        )
        st.plotly_chart(fig_corr, use_container_width=True)

def display_forecasting(df):
    """Display forecasting section"""
    st.markdown("""
    <div style="background: linear-gradient(135deg, #e3f2fd, #f1f8e9); padding: 1.5rem; border-radius: 10px; margin-bottom: 2rem; text-align: center;">
        <h2 style="color: #1565c0; margin: 0;">🔮 AI-Powered Sales Forecasting</h2>
        <p style="color: #555; margin-top: 0.5rem;">Generate accurate predictions with advanced models</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Forecasting parameters
    col1, col2 = st.columns([1, 3])
    
    with col1:
        st.markdown("""
        <div style="background: linear-gradient(135deg, #f1f8e9, #fff); padding: 1rem; border-radius: 8px; margin: 1rem 0; border-left: 4px solid #1565c0;">
            <h3 style="color: #1565c0; margin: 0;">⚙️ Forecast Settings</h3>
        </div>
        """, unsafe_allow_html=True)
        
        forecast_days = st.slider(
            "Forecast Period (Days)",
            min_value=7, max_value=365, value=30,
            help="Number of days to forecast into the future"
        )
        
        model_type = st.selectbox(
            "Model Type",
            ["Prophet", "ARIMA", "Moving Average"],
            help="Select the forecasting algorithm"
        )
        
        # Initialize default values
        include_holidays = True
        seasonality_mode = "additive"
        
        if model_type == "Prophet":
            include_holidays = st.checkbox(
                "Include Holiday Effects",
                value=True,
                help="Account for holiday patterns in forecasting"
            )
            
            seasonality_mode = st.selectbox(
                "Seasonality Mode",
                ["additive", "multiplicative"],
                help="How seasonal effects combine with trend"
            )
        
        run_forecast = st.button("🚀 Generate Forecast", type="primary")
    
    with col2:
        if run_forecast:
            with st.spinner("Training model and generating forecast..."):
                try:
                    # Initialize forecasting models
                    forecaster = ForecastingModels()
                    
                    if model_type == "Prophet":
                        model, forecast_df, metrics = forecaster.train_prophet_model(
                            df, 
                            forecast_days=forecast_days,
                            include_holidays=include_holidays,
                            seasonality_mode=seasonality_mode
                        )
                    elif model_type == "ARIMA":
                        model, forecast_df, metrics = forecaster.train_arima_model(
                            df, forecast_days=forecast_days
                        )
                    else:  # Moving Average
                        model, forecast_df, metrics = forecaster.train_moving_average_model(
                            df, forecast_days=forecast_days
                        )
                    
                    # Store results in session state
                    st.session_state.model = model
                    st.session_state.forecast_df = forecast_df
                    st.session_state.metrics = metrics
                    st.session_state.model_trained = True
                    st.session_state.model_type = model_type
                    
                    st.success("✅ Forecast generated successfully!")
                    
                except Exception as e:
                    st.error(f"❌ Error generating forecast: {str(e)}")
                    return
        
        # Display forecast if available
        if st.session_state.model_trained:
            st.markdown("""
            <div style="background: linear-gradient(135deg, #e8f5e8, #fff); padding: 1rem; border-radius: 8px; margin: 1rem 0; border-left: 4px solid #2ca02c;">
                <h3 style="color: #2ca02c; margin: 0;">📈 Forecast Results</h3>
            </div>
            """, unsafe_allow_html=True)
            
            # Forecast visualization
            visualizer = Visualizations()
            fig = visualizer.plot_forecast(
                df, 
                st.session_state.forecast_df,
                model_type=st.session_state.model_type
            )
            st.plotly_chart(fig, use_container_width=True)
            
            # Forecast summary
            forecast_df = st.session_state.forecast_df
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                avg_forecast = forecast_df['forecast'].mean()
                st.metric("Avg Forecast", f"${avg_forecast:,.0f}")
            
            with col2:
                total_forecast = forecast_df['forecast'].sum()
                st.metric("Total Forecast", f"${total_forecast:,.0f}")
            
            with col3:
                if 'upper_bound' in forecast_df.columns:
                    confidence_range = (forecast_df['upper_bound'] - forecast_df['lower_bound']).mean()
                    st.metric("Avg Confidence Range", f"±${confidence_range:,.0f}")
            
            # Forecast table
            st.subheader("📋 Forecast Details")
            display_forecast = forecast_df.copy()
            display_forecast['date'] = display_forecast['date'].dt.strftime('%Y-%m-%d')
            
            # Format numeric columns
            numeric_cols = display_forecast.select_dtypes(include=[np.number]).columns
            for col in numeric_cols:
                display_forecast[col] = display_forecast[col].apply(lambda x: f"${x:,.0f}")
            
            st.dataframe(display_forecast, use_container_width=True)
            
            # Export functionality
            st.subheader("💾 Export Options")
            col1, col2 = st.columns(2)
            
            with col1:
                # Export forecast data
                csv = forecast_df.to_csv(index=False)
                st.download_button(
                    label="📥 Download Forecast (CSV)",
                    data=csv,
                    file_name=f"sales_forecast_{datetime.now().strftime('%Y%m%d')}.csv",
                    mime="text/csv"
                )
            
            with col2:
                # Export model
                if st.button("💾 Save Model"):
                    try:
                        model_filename = f"forecast_model_{st.session_state.model_type.lower()}_{datetime.now().strftime('%Y%m%d')}.pkl"
                        joblib.dump(st.session_state.model, model_filename)
                        st.success(f"✅ Model saved as {model_filename}")
                    except Exception as e:
                        st.error(f"❌ Error saving model: {str(e)}")

def display_model_evaluation(df):
    """Display model evaluation metrics and validation"""
    st.markdown("""
    <div style="background: linear-gradient(135deg, #fce4ec, #e8f5e8); padding: 1.5rem; border-radius: 10px; margin-bottom: 2rem; text-align: center;">
        <h2 style="color: #c2185b; margin: 0;">📈 Model Performance Evaluation</h2>
        <p style="color: #555; margin-top: 0.5rem;">Comprehensive accuracy assessment and validation</p>
    </div>
    """, unsafe_allow_html=True)
    
    if not st.session_state.model_trained:
        st.info("🔮 Please generate a forecast first to see evaluation metrics.")
        return
    
    # Get model evaluation
    evaluator = ModelEvaluator()
    
    try:
        # Perform cross-validation
        with st.spinner("Evaluating model performance..."):
            cv_results = evaluator.cross_validate_model(
                df, 
                st.session_state.model,
                model_type=st.session_state.model_type
            )
        
        # Display metrics
        st.subheader("📊 Performance Metrics")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("MAE", f"${cv_results['mae']:,.0f}")
        
        with col2:
            st.metric("RMSE", f"${cv_results['rmse']:,.0f}")
        
        with col3:
            st.metric("MAPE", f"{cv_results['mape']:.1f}%")
        
        with col4:
            st.metric("R²", f"{cv_results['r2']:.3f}")
        
        # Residual analysis
        st.subheader("🔍 Residual Analysis")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Residuals vs predictions
            residuals_df = cv_results['residuals_df']
            fig_residuals = px.scatter(
                residuals_df, x='predicted', y='residuals',
                title="Residuals vs Predictions",
                labels={'predicted': 'Predicted Values', 'residuals': 'Residuals'}
            )
            fig_residuals.add_hline(y=0, line_dash="dash", line_color="red")
            st.plotly_chart(fig_residuals, use_container_width=True)
        
        with col2:
            # Residuals distribution
            fig_hist = px.histogram(
                residuals_df, x='residuals',
                title="Residuals Distribution",
                labels={'residuals': 'Residuals', 'count': 'Frequency'}
            )
            st.plotly_chart(fig_hist, use_container_width=True)
        
        # Actual vs Predicted
        st.subheader("🎯 Actual vs Predicted")
        
        fig_scatter = px.scatter(
            residuals_df, x='actual', y='predicted',
            title="Actual vs Predicted Values",
            labels={'actual': 'Actual Sales', 'predicted': 'Predicted Sales'}
        )
        
        # Add perfect prediction line
        min_val = min(residuals_df['actual'].min(), residuals_df['predicted'].min())
        max_val = max(residuals_df['actual'].max(), residuals_df['predicted'].max())
        fig_scatter.add_trace(
            go.Scatter(
                x=[min_val, max_val], 
                y=[min_val, max_val],
                mode='lines',
                name='Perfect Prediction',
                line=dict(dash='dash', color='red')
            )
        )
        
        st.plotly_chart(fig_scatter, use_container_width=True)
        
        # Model interpretation (for Prophet)
        if st.session_state.model_type == "Prophet":
            st.subheader("🧠 Model Components (Prophet)")
            
            visualizer = Visualizations()
            components_fig = visualizer.plot_prophet_components(
                st.session_state.model, 
                st.session_state.forecast_df
            )
            st.plotly_chart(components_fig, use_container_width=True)
    
    except Exception as e:
        st.error(f"❌ Error in model evaluation: {str(e)}")

def display_business_insights(df):
    """Display business insights and recommendations"""
    st.markdown("""
    <div style="background: linear-gradient(135deg, #f3e5f5, #e0f2f1); padding: 1.5rem; border-radius: 10px; margin-bottom: 2rem; text-align: center;">
        <h2 style="color: #7b1fa2; margin: 0;">💼 Strategic Business Insights</h2>
        <p style="color: #555; margin-top: 0.5rem;">Actionable recommendations and market intelligence</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Business KPIs
    st.subheader("📊 Key Business Metrics")
    
    # Calculate business metrics
    feature_engineer = FeatureEngineer()
    df_features = feature_engineer.create_features(df.copy())
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Seasonal insights
        st.write("**🗓️ Seasonal Patterns:**")
        
        # Best performing month
        monthly_avg = df_features.groupby('month')['sales'].mean()
        best_month = monthly_avg.idxmax()
        worst_month = monthly_avg.idxmin()
        
        month_names = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                      'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
        
        st.write(f"- **Peak month:** {month_names[best_month-1]} (${monthly_avg[best_month]:,.0f})")
        st.write(f"- **Lowest month:** {month_names[worst_month-1]} (${monthly_avg[worst_month]:,.0f})")
        
        # Best day of week
        dow_avg = df_features.groupby('day_of_week')['sales'].mean()
        best_dow = dow_avg.idxmax()
        dow_names = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
        st.write(f"- **Peak day:** {dow_names[best_dow]} (${dow_avg[best_dow]:,.0f})")
    
    with col2:
        # Trend insights
        st.write("**📈 Trend Analysis:**")
        
        # Calculate trend
        recent_trend = calculate_trend(df)
        growth_rate = calculate_growth_rate(df)
        
        if growth_rate > 5:
            trend_emoji = "🚀"
            trend_desc = "Strong growth"
        elif growth_rate > 0:
            trend_emoji = "📈"
            trend_desc = "Positive growth"
        elif growth_rate > -5:
            trend_emoji = "📊"
            trend_desc = "Stable"
        else:
            trend_emoji = "📉"
            trend_desc = "Declining"
        
        st.write(f"- **Overall trend:** {trend_emoji} {trend_desc}")
        st.write(f"- **Growth rate:** {growth_rate:.1f}% per month")
        st.write(f"- **Volatility:** {df['sales'].std()/df['sales'].mean()*100:.1f}%")
    
    # Recommendations
    st.subheader("💡 Strategic Recommendations")
    
    recommendations = generate_recommendations(df, df_features)
    
    for i, rec in enumerate(recommendations, 1):
        st.write(f"**{i}. {rec['title']}**")
        st.write(f"   {rec['description']}")
        st.write(f"   *Impact:* {rec['impact']}")
        st.write("")
    
    # Forecast-based insights
    if st.session_state.model_trained:
        st.subheader("🔮 Forecast-Based Planning")
        
        forecast_df = st.session_state.forecast_df
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Inventory recommendations
            st.write("**📦 Inventory Planning:**")
            
            avg_forecast = forecast_df['forecast'].mean()
            max_forecast = forecast_df['forecast'].max()
            
            # Safety stock calculation (simplified)
            safety_stock = forecast_df['forecast'].std() * 1.65  # 95% service level
            
            st.write(f"- **Average daily demand:** ${avg_forecast:,.0f}")
            st.write(f"- **Peak demand expected:** ${max_forecast:,.0f}")
            st.write(f"- **Recommended safety stock:** ${safety_stock:,.0f}")
        
        with col2:
            # Revenue projections
            st.write("**💰 Revenue Projections:**")
            
            total_forecast = forecast_df['forecast'].sum()
            current_total = df.tail(len(forecast_df))['sales'].sum()
            
            projected_change = (total_forecast - current_total) / current_total * 100
            
            st.write(f"- **Projected period revenue:** ${total_forecast:,.0f}")
            st.write(f"- **vs. Previous period:** {projected_change:+.1f}%")
            
            if 'upper_bound' in forecast_df.columns:
                optimistic = forecast_df['upper_bound'].sum()
                pessimistic = forecast_df['lower_bound'].sum()
                st.write(f"- **Best case:** ${optimistic:,.0f}")
                st.write(f"- **Worst case:** ${pessimistic:,.0f}")
    
    # Export insights
    st.subheader("📋 Export Business Report")
    
    if st.button("📄 Generate Business Report"):
        report = generate_business_report(df, df_features, recommendations)
        
        st.download_button(
            label="📥 Download Report (TXT)",
            data=report,
            file_name=f"business_insights_report_{datetime.now().strftime('%Y%m%d')}.txt",
            mime="text/plain"
        )

def calculate_growth_rate(df):
    """Calculate monthly growth rate"""
    try:
        # Resample to monthly data
        monthly_data = df.set_index('date').resample('M')['sales'].sum()
        
        if len(monthly_data) < 2:
            return 0.0
        
        # Calculate month-over-month growth
        growth_rates = monthly_data.pct_change().dropna() * 100
        return growth_rates.mean()
    
    except:
        return 0.0

def calculate_trend(df):
    """Calculate overall trend direction"""
    try:
        # Simple linear regression on time series
        df_sorted = df.sort_values('date')
        x = np.arange(len(df_sorted))
        y = df_sorted['sales'].values
        
        slope = np.polyfit(x, y, 1)[0]
        return slope
    
    except:
        return 0.0

def generate_recommendations(df, df_features):
    """Generate business recommendations based on data analysis"""
    recommendations = []
    
    # Seasonal recommendations
    monthly_avg = df_features.groupby('month')['sales'].mean()
    peak_month = monthly_avg.idxmax()
    low_month = monthly_avg.idxmin()
    
    month_names = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                  'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
    
    recommendations.append({
        'title': f'Optimize for {month_names[peak_month-1]} Peak Season',
        'description': f'Increase inventory and marketing spend before {month_names[peak_month-1]} to capitalize on peak demand.',
        'impact': 'High - Can increase revenue by 15-25%'
    })
    
    recommendations.append({
        'title': f'Address {month_names[low_month-1]} Performance Gap',
        'description': f'Develop promotional campaigns or product launches to boost sales in {month_names[low_month-1]}.',
        'impact': 'Medium - Can reduce seasonal variance by 10-15%'
    })
    
    # Day of week recommendations
    dow_avg = df_features.groupby('day_of_week')['sales'].mean()
    best_dow = dow_avg.idxmax()
    worst_dow = dow_avg.idxmin()
    
    dow_names = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    
    recommendations.append({
        'title': f'Leverage {dow_names[best_dow]} Success',
        'description': f'Analyze what makes {dow_names[best_dow]} successful and replicate strategies on other days.',
        'impact': 'Medium - Can increase weekly sales by 8-12%'
    })
    
    # Volatility recommendations
    volatility = df['sales'].std() / df['sales'].mean()
    
    if volatility > 0.3:
        recommendations.append({
            'title': 'Implement Demand Smoothing Strategies',
            'description': 'High sales volatility detected. Consider loyalty programs, subscription models, or dynamic pricing.',
            'impact': 'High - Can reduce inventory costs by 20-30%'
        })
    
    # Growth recommendations
    growth_rate = calculate_growth_rate(df)
    
    if growth_rate < 0:
        recommendations.append({
            'title': 'Address Declining Trend',
            'description': 'Sales showing negative growth. Immediate action needed: customer research, competitive analysis, product refresh.',
            'impact': 'Critical - Essential for business sustainability'
        })
    elif growth_rate < 2:
        recommendations.append({
            'title': 'Accelerate Growth Initiatives',
            'description': 'Sales growth is below market average. Consider expansion, new customer acquisition, or product innovation.',
            'impact': 'High - Can double growth rate to 4-6%'
        })
    
    return recommendations

def generate_business_report(df, df_features, recommendations):
    """Generate a comprehensive business report"""
    report = f"""
SALES FORECASTING BUSINESS INTELLIGENCE REPORT
Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

=== EXECUTIVE SUMMARY ===

Data Period: {df['date'].min().strftime('%Y-%m-%d')} to {df['date'].max().strftime('%Y-%m-%d')}
Total Records: {len(df):,}
Total Sales: ${df['sales'].sum():,.0f}
Average Daily Sales: ${df['sales'].mean():,.0f}
Growth Rate: {calculate_growth_rate(df):.1f}% per month

=== KEY METRICS ===

Sales Performance:
- Peak Sales Day: ${df['sales'].max():,.0f}
- Lowest Sales Day: ${df['sales'].min():,.0f}
- Sales Volatility: {df['sales'].std()/df['sales'].mean()*100:.1f}%

Seasonal Patterns:
- Peak Month: {df_features.groupby('month')['sales'].mean().idxmax()}
- Low Month: {df_features.groupby('month')['sales'].mean().idxmin()}
- Peak Day of Week: {df_features.groupby('day_of_week')['sales'].mean().idxmax()}

=== STRATEGIC RECOMMENDATIONS ===

"""
    
    for i, rec in enumerate(recommendations, 1):
        report += f"{i}. {rec['title']}\n"
        report += f"   {rec['description']}\n"
        report += f"   Impact: {rec['impact']}\n\n"
    
    report += """
=== FORECAST INSIGHTS ===

"""
    
    if st.session_state.model_trained:
        forecast_df = st.session_state.forecast_df
        report += f"Forecast Period: {len(forecast_df)} days\n"
        report += f"Projected Total Sales: ${forecast_df['forecast'].sum():,.0f}\n"
        report += f"Average Daily Forecast: ${forecast_df['forecast'].mean():,.0f}\n"
        
        if 'upper_bound' in forecast_df.columns:
            report += f"Best Case Scenario: ${forecast_df['upper_bound'].sum():,.0f}\n"
            report += f"Worst Case Scenario: ${forecast_df['lower_bound'].sum():,.0f}\n"
    else:
        report += "No forecast data available. Generate forecast for detailed projections.\n"
    
    report += f"""

=== NEXT STEPS ===

1. Review and prioritize recommendations based on business impact
2. Implement monitoring dashboard for key metrics
3. Schedule regular forecast updates (weekly/monthly)
4. Conduct deep-dive analysis on identified opportunities
5. Monitor forecast accuracy and retrain models as needed

Report generated by Sales Forecasting Dashboard v1.0
"""
    
    return report

if __name__ == "__main__":
    main()
