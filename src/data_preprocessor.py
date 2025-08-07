import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import streamlit as st

class DataPreprocessor:
    """Class for data preprocessing and quality assessment"""
    
    def __init__(self):
        pass
    
    def data_quality_report(self, df):
        """
        Generate a comprehensive data quality report
        
        Args:
            df (pandas.DataFrame): Input dataframe
            
        Returns:
            dict: Quality assessment results
        """
        report = {
            'basic_stats': {
                'total_rows': len(df),
                'total_columns': len(df.columns),
                'date_range_days': (df['date'].max() - df['date'].min()).days,
                'memory_usage': df.memory_usage(deep=True).sum()
            },
            'missing_data': {
                'total_missing': df.isnull().sum().sum(),
                'missing_by_column': df.isnull().sum().to_dict(),
                'missing_percentage': (df.isnull().sum() / len(df) * 100).to_dict()
            },
            'duplicates': {
                'duplicate_rows': df.duplicated().sum(),
                'duplicate_dates': df['date'].duplicated().sum()
            },
            'data_types': df.dtypes.to_dict(),
            'sales_quality': self._assess_sales_quality(df),
            'date_quality': self._assess_date_quality(df),
            'outliers': self._detect_outliers(df)
        }
        
        return report
    
    def _assess_sales_quality(self, df):
        """Assess quality of sales data"""
        sales = df['sales']
        
        quality_metrics = {
            'negative_values': (sales < 0).sum(),
            'zero_values': (sales == 0).sum(),
            'extreme_values': ((sales > sales.quantile(0.99)) | (sales < sales.quantile(0.01))).sum(),
            'variance': sales.var(),
            'coefficient_variation': sales.std() / sales.mean() if sales.mean() != 0 else float('inf')
        }
        
        return quality_metrics
    
    def _assess_date_quality(self, df):
        """Assess quality of date data"""
        dates = df['date']
        
        # Check for gaps in time series
        date_range = pd.date_range(start=dates.min(), end=dates.max(), freq='D')
        missing_dates = set(date_range) - set(dates)
        
        quality_metrics = {
            'missing_dates_count': len(missing_dates),
            'date_gaps': len(missing_dates) > 0,
            'future_dates': (dates > datetime.now()).sum(),
            'weekend_coverage': self._check_weekend_coverage(df),
            'temporal_consistency': self._check_temporal_consistency(dates)
        }
        
        return quality_metrics
    
    def _check_weekend_coverage(self, df):
        """Check if weekends are represented in the data"""
        df['day_of_week'] = df['date'].dt.dayofweek
        weekend_days = df[df['day_of_week'].isin([5, 6])]  # Saturday, Sunday
        
        return {
            'has_weekends': len(weekend_days) > 0,
            'weekend_percentage': len(weekend_days) / len(df) * 100
        }
    
    def _check_temporal_consistency(self, dates):
        """Check for temporal consistency in dates"""
        sorted_dates = dates.sort_values()
        date_diffs = sorted_dates.diff().dropna()
        
        return {
            'is_sorted': dates.is_monotonic_increasing,
            'avg_gap_days': date_diffs.dt.days.mean(),
            'max_gap_days': date_diffs.dt.days.max(),
            'irregular_gaps': (date_diffs.dt.days > 7).sum()  # Gaps > 1 week
        }
    
    def _detect_outliers(self, df):
        """Detect outliers in sales data using multiple methods"""
        sales = df['sales']
        
        # IQR method
        Q1 = sales.quantile(0.25)
        Q3 = sales.quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        iqr_outliers = ((sales < lower_bound) | (sales > upper_bound)).sum()
        
        # Z-score method
        z_scores = np.abs((sales - sales.mean()) / sales.std())
        z_outliers = (z_scores > 3).sum()
        
        # Modified Z-score method
        median = sales.median()
        mad = np.median(np.abs(sales - median))
        modified_z_scores = 0.6745 * (sales - median) / mad
        modified_z_outliers = (np.abs(modified_z_scores) > 3.5).sum()
        
        return {
            'iqr_outliers': iqr_outliers,
            'z_score_outliers': z_outliers,
            'modified_z_outliers': modified_z_outliers,
            'outlier_percentage': iqr_outliers / len(sales) * 100
        }
    
    def handle_missing_values(self, df, method='interpolate'):
        """
        Handle missing values in the dataset
        
        Args:
            df (pandas.DataFrame): Input dataframe
            method (str): Method for handling missing values
                         ('interpolate', 'forward_fill', 'backward_fill', 'drop')
        
        Returns:
            pandas.DataFrame: Dataframe with missing values handled
        """
        df_cleaned = df.copy()
        
        if method == 'interpolate':
            # Linear interpolation for sales values
            df_cleaned['sales'] = df_cleaned['sales'].interpolate(method='linear')
            
        elif method == 'forward_fill':
            # Forward fill missing values
            df_cleaned['sales'] = df_cleaned['sales'].ffill()
            
        elif method == 'backward_fill':
            # Backward fill missing values
            df_cleaned['sales'] = df_cleaned['sales'].bfill()
            
        elif method == 'drop':
            # Drop rows with missing values
            df_cleaned = df_cleaned.dropna(subset=['sales'])
        
        return df_cleaned
    
    def remove_outliers(self, df, method='iqr', threshold=1.5):
        """
        Remove outliers from the dataset
        
        Args:
            df (pandas.DataFrame): Input dataframe
            method (str): Outlier detection method ('iqr', 'z_score', 'modified_z')
            threshold (float): Threshold for outlier detection
        
        Returns:
            pandas.DataFrame: Dataframe with outliers removed
        """
        df_cleaned = df.copy()
        sales = df_cleaned['sales']
        
        if method == 'iqr':
            Q1 = sales.quantile(0.25)
            Q3 = sales.quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - threshold * IQR
            upper_bound = Q3 + threshold * IQR
            
            mask = (sales >= lower_bound) & (sales <= upper_bound)
            df_cleaned = df_cleaned[mask]
            
        elif method == 'z_score':
            z_scores = np.abs((sales - sales.mean()) / sales.std())
            mask = z_scores <= threshold
            df_cleaned = df_cleaned[mask]
            
        elif method == 'modified_z':
            median = sales.median()
            mad = np.median(np.abs(sales - median))
            modified_z_scores = 0.6745 * (sales - median) / mad
            mask = np.abs(modified_z_scores) <= threshold
            df_cleaned = df_cleaned[mask]
        
        return df_cleaned
    
    def fill_missing_dates(self, df, freq='D'):
        """
        Fill missing dates in the time series
        
        Args:
            df (pandas.DataFrame): Input dataframe
            freq (str): Frequency for date range ('D' for daily, 'W' for weekly)
        
        Returns:
            pandas.DataFrame: Dataframe with complete date range
        """
        # Create complete date range
        full_date_range = pd.date_range(
            start=df['date'].min(),
            end=df['date'].max(),
            freq=freq
        )
        
        # Create dataframe with complete date range
        complete_df = pd.DataFrame({'date': full_date_range})
        
        # Merge with original data
        df_complete = complete_df.merge(df, on='date', how='left')
        
        # Interpolate missing sales values
        df_complete['sales'] = df_complete['sales'].interpolate(method='linear')
        
        # Forward fill other columns
        for col in df.columns:
            if col not in ['date', 'sales']:
                df_complete[col] = df_complete[col].ffill()
        
        return df_complete
    
    def smooth_data(self, df, window=7, method='rolling_mean'):
        """
        Apply smoothing to reduce noise in the data
        
        Args:
            df (pandas.DataFrame): Input dataframe
            window (int): Window size for smoothing
            method (str): Smoothing method ('rolling_mean', 'exponential', 'savgol')
        
        Returns:
            pandas.DataFrame: Dataframe with smoothed sales data
        """
        df_smoothed = df.copy()
        
        if method == 'rolling_mean':
            df_smoothed['sales_smoothed'] = df_smoothed['sales'].rolling(
                window=window, center=True
            ).mean()
            
        elif method == 'exponential':
            df_smoothed['sales_smoothed'] = df_smoothed['sales'].ewm(
                span=window
            ).mean()
            
        elif method == 'savgol':
            from scipy.signal import savgol_filter
            df_smoothed['sales_smoothed'] = savgol_filter(
                df_smoothed['sales'], window, 3
            )
        
        # Fill any NaN values created by smoothing
        df_smoothed['sales_smoothed'] = df_smoothed['sales_smoothed'].fillna(
            df_smoothed['sales']
        )
        
        return df_smoothed
