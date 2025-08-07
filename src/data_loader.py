import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import streamlit as st

class DataLoader:
    """Class for loading and initial validation of sales data"""
    
    def __init__(self):
        self.required_columns = ['date', 'sales']
        self.optional_columns = ['product', 'region', 'category']
    
    def load_data(self, uploaded_file):
        """
        Load data from uploaded CSV file
        
        Args:
            uploaded_file: Streamlit uploaded file object
            
        Returns:
            pandas.DataFrame: Cleaned and validated dataframe
        """
        try:
            # Read the CSV file
            df = pd.read_csv(uploaded_file)
            
            # Validate and clean the data
            df = self._validate_and_clean(df)
            
            return df
            
        except Exception as e:
            raise Exception(f"Error loading data: {str(e)}")
    
    def load_sample_data(self):
        """
        Load sample data for demonstration
        
        Returns:
            pandas.DataFrame: Sample sales data
        """
        try:
            # Try to load from file first
            df = pd.read_csv('data/sample_sales_data.csv')
            df = self._validate_and_clean(df)
            return df
        except:
            # If file doesn't exist, create sample data
            return self._create_sample_data()
    
    def _validate_and_clean(self, df):
        """
        Validate and clean the dataframe
        
        Args:
            df (pandas.DataFrame): Raw dataframe
            
        Returns:
            pandas.DataFrame: Cleaned dataframe
        """
        # Check required columns
        missing_cols = set(self.required_columns) - set(df.columns)
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")
        
        # Convert date column
        df['date'] = pd.to_datetime(df['date'], errors='coerce')
        
        # Remove rows with invalid dates
        df = df.dropna(subset=['date'])
        
        # Ensure sales column is numeric
        df['sales'] = pd.to_numeric(df['sales'], errors='coerce')
        
        # Remove rows with invalid sales values
        df = df.dropna(subset=['sales'])
        
        # Remove negative sales (assuming they're errors)
        df = df[df['sales'] >= 0]
        
        # Sort by date
        df = df.sort_values('date').reset_index(drop=True)
        
        # Validate date range (not too far in future/past)
        current_date = datetime.now()
        future_limit = current_date + timedelta(days=30)
        past_limit = current_date - timedelta(days=3650)  # 10 years
        
        df = df[
            (df['date'] <= future_limit) & 
            (df['date'] >= past_limit)
        ]
        
        if len(df) == 0:
            raise ValueError("No valid data remaining after cleaning")
        
        return df
    
    def _create_sample_data(self):
        """
        Create sample sales data for demonstration
        
        Returns:
            pandas.DataFrame: Sample data
        """
        # Generate date range for last 2 years
        end_date = datetime.now().date()
        start_date = end_date - timedelta(days=730)
        
        date_range = pd.date_range(start=start_date, end=end_date, freq='D')
        
        # Generate realistic sales data with seasonality and trend
        np.random.seed(42)  # For reproducible results
        
        # Base trend
        trend = np.linspace(1000, 1200, len(date_range))
        
        # Seasonal patterns
        seasonal = (
            100 * np.sin(2 * np.pi * np.arange(len(date_range)) / 365.25) +  # Annual
            50 * np.sin(2 * np.pi * np.arange(len(date_range)) / 7)  # Weekly
        )
        
        # Random noise
        noise = np.random.normal(0, 50, len(date_range))
        
        # Combine components
        sales = trend + seasonal + noise
        
        # Ensure positive values
        sales = np.maximum(sales, 100)
        
        # Create dataframe
        df = pd.DataFrame({
            'date': date_range,
            'sales': sales.round(2)
        })
        
        # Add optional columns
        products = ['Product A', 'Product B', 'Product C']
        regions = ['North', 'South', 'East', 'West']
        
        df['product'] = np.random.choice(products, len(df))
        df['region'] = np.random.choice(regions, len(df))
        
        return df
    
    def get_data_info(self, df):
        """
        Get basic information about the dataset
        
        Args:
            df (pandas.DataFrame): Dataframe to analyze
            
        Returns:
            dict: Data information
        """
        info = {
            'rows': len(df),
            'columns': len(df.columns),
            'date_range': {
                'start': df['date'].min(),
                'end': df['date'].max(),
                'days': (df['date'].max() - df['date'].min()).days
            },
            'sales_stats': {
                'mean': df['sales'].mean(),
                'median': df['sales'].median(),
                'min': df['sales'].min(),
                'max': df['sales'].max(),
                'std': df['sales'].std()
            },
            'missing_values': df.isnull().sum().to_dict(),
            'data_types': df.dtypes.to_dict()
        }
        
        return info
