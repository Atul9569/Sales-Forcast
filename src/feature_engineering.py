import pandas as pd
import numpy as np
from datetime import datetime
import holidays

class FeatureEngineer:
    """Class for creating time series features and transformations"""
    
    def __init__(self, country='US'):
        self.country = country
        self.holidays = holidays.CountryHoliday(country)
    
    def create_features(self, df):
        """
        Create comprehensive feature set for time series analysis
        
        Args:
            df (pandas.DataFrame): Input dataframe with date and sales columns
        
        Returns:
            pandas.DataFrame: Dataframe with engineered features
        """
        df_features = df.copy()
        
        # Ensure date column is datetime
        df_features['date'] = pd.to_datetime(df_features['date'])
        
        # Date decomposition features
        df_features = self._create_date_features(df_features)
        
        # Lag features
        df_features = self._create_lag_features(df_features)
        
        # Rolling statistics
        df_features = self._create_rolling_features(df_features)
        
        # Holiday and event features
        df_features = self._create_holiday_features(df_features)
        
        # Seasonal features
        df_features = self._create_seasonal_features(df_features)
        
        # Trend features
        df_features = self._create_trend_features(df_features)
        
        return df_features
    
    def _create_date_features(self, df):
        """Create date-based features"""
        df['year'] = df['date'].dt.year
        df['month'] = df['date'].dt.month
        df['day'] = df['date'].dt.day
        df['day_of_year'] = df['date'].dt.dayofyear
        df['week_of_year'] = df['date'].dt.isocalendar().week
        df['day_of_week'] = df['date'].dt.dayofweek
        df['quarter'] = df['date'].dt.quarter
        
        # Weekend indicator
        df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)
        
        # Month name and day name for interpretation
        df['month_name'] = df['date'].dt.month_name()
        df['day_name'] = df['date'].dt.day_name()
        
        # Beginning/end of month indicators
        df['is_month_start'] = df['date'].dt.is_month_start.astype(int)
        df['is_month_end'] = df['date'].dt.is_month_end.astype(int)
        
        # Season indicator
        df['season'] = df['month'].map(self._get_season)
        
        return df
    
    def _create_lag_features(self, df, lags=[1, 7, 14, 30]):
        """Create lagged features"""
        for lag in lags:
            df[f'sales_lag_{lag}'] = df['sales'].shift(lag)
        
        # Lag differences
        df['sales_diff_1'] = df['sales'].diff(1)
        df['sales_diff_7'] = df['sales'].diff(7)
        
        # Percentage change
        df['sales_pct_change_1'] = df['sales'].pct_change(1)
        df['sales_pct_change_7'] = df['sales'].pct_change(7)
        
        return df
    
    def _create_rolling_features(self, df, windows=[7, 14, 30]):
        """Create rolling window statistics"""
        for window in windows:
            # Rolling mean
            df[f'sales_rolling_mean_{window}'] = df['sales'].rolling(
                window=window, min_periods=1
            ).mean()
            
            # Rolling standard deviation
            df[f'sales_rolling_std_{window}'] = df['sales'].rolling(
                window=window, min_periods=1
            ).std()
            
            # Rolling min/max
            df[f'sales_rolling_min_{window}'] = df['sales'].rolling(
                window=window, min_periods=1
            ).min()
            
            df[f'sales_rolling_max_{window}'] = df['sales'].rolling(
                window=window, min_periods=1
            ).max()
            
            # Rolling median
            df[f'sales_rolling_median_{window}'] = df['sales'].rolling(
                window=window, min_periods=1
            ).median()
        
        # Exponential moving averages
        for span in [7, 14, 30]:
            df[f'sales_ema_{span}'] = df['sales'].ewm(span=span).mean()
        
        return df
    
    def _create_holiday_features(self, df):
        """Create holiday and special event features"""
        # Holiday indicator
        df['is_holiday'] = df['date'].dt.date.apply(
            lambda x: x in self.holidays
        ).astype(int)
        
        # Days to/from holiday
        df['days_to_holiday'] = 0
        df['days_from_holiday'] = 0
        
        for idx, date in enumerate(df['date'].dt.date):
            # Find nearest holiday
            future_holidays = [h for h in self.holidays.keys() if h > date]
            past_holidays = [h for h in self.holidays.keys() if h < date]
            
            if future_holidays:
                next_holiday = min(future_holidays)
                df.loc[idx, 'days_to_holiday'] = (next_holiday - date).days
            
            if past_holidays:
                last_holiday = max(past_holidays)
                df.loc[idx, 'days_from_holiday'] = (date - last_holiday).days
        
        # Holiday proximity (within 3 days)
        df['near_holiday'] = (
            (df['days_to_holiday'] <= 3) | (df['days_from_holiday'] <= 3)
        ).astype(int)
        
        # Specific holidays (major ones)
        df['is_christmas'] = df['date'].dt.strftime('%m-%d').eq('12-25').astype(int)
        df['is_new_year'] = df['date'].dt.strftime('%m-%d').eq('01-01').astype(int)
        df['is_thanksgiving'] = 0  # Placeholder for US Thanksgiving logic
        
        # Black Friday (day after Thanksgiving)
        df['is_black_friday'] = 0  # Placeholder
        
        return df
    
    def _create_seasonal_features(self, df):
        """Create seasonal and cyclical features"""
        # Trigonometric features for cyclical patterns
        
        # Annual cycle
        df['sin_day_of_year'] = np.sin(2 * np.pi * df['day_of_year'] / 365.25)
        df['cos_day_of_year'] = np.cos(2 * np.pi * df['day_of_year'] / 365.25)
        
        # Monthly cycle
        df['sin_month'] = np.sin(2 * np.pi * df['month'] / 12)
        df['cos_month'] = np.cos(2 * np.pi * df['month'] / 12)
        
        # Weekly cycle
        df['sin_day_of_week'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
        df['cos_day_of_week'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
        
        # Quarterly cycle
        df['sin_quarter'] = np.sin(2 * np.pi * df['quarter'] / 4)
        df['cos_quarter'] = np.cos(2 * np.pi * df['quarter'] / 4)
        
        return df
    
    def _create_trend_features(self, df):
        """Create trend-based features"""
        # Linear trend
        df['trend'] = np.arange(len(df))
        
        # Quadratic trend
        df['trend_squared'] = df['trend'] ** 2
        
        # Detrended sales (sales relative to trend)
        from sklearn.linear_model import LinearRegression
        
        lr = LinearRegression()
        X_trend = df[['trend']].values
        y_sales = df['sales'].values
        
        # Fit trend and calculate residuals
        lr.fit(X_trend, y_sales)
        trend_prediction = lr.predict(X_trend)
        df['sales_detrended'] = y_sales - trend_prediction
        
        # Sales relative to recent average
        df['sales_vs_recent_avg'] = df['sales'] / df['sales_rolling_mean_30']
        
        return df
    
    def _get_season(self, month):
        """Map month to season"""
        if month in [12, 1, 2]:
            return 'Winter'
        elif month in [3, 4, 5]:
            return 'Spring'
        elif month in [6, 7, 8]:
            return 'Summer'
        else:
            return 'Fall'
    
    def create_target_encoding(self, df, categorical_cols=['product', 'region']):
        """
        Create target encoding for categorical variables
        
        Args:
            df (pandas.DataFrame): Input dataframe
            categorical_cols (list): List of categorical columns to encode
        
        Returns:
            pandas.DataFrame: Dataframe with target-encoded features
        """
        df_encoded = df.copy()
        
        for col in categorical_cols:
            if col in df.columns:
                # Calculate mean sales for each category
                target_mean = df.groupby(col)['sales'].mean()
                
                # Map to dataframe
                df_encoded[f'{col}_target_mean'] = df_encoded[col].map(target_mean)
                
                # Calculate smoothed target encoding to avoid overfitting
                global_mean = df['sales'].mean()
                category_counts = df[col].value_counts()
                
                # Smooth the target encoding
                smoothing_factor = 10
                smoothed_encoding = {}
                
                for category in df[col].unique():
                    category_mean = target_mean[category]
                    category_count = category_counts[category]
                    
                    smoothed_value = (
                        category_count * category_mean + smoothing_factor * global_mean
                    ) / (category_count + smoothing_factor)
                    
                    smoothed_encoding[category] = smoothed_value
                
                df_encoded[f'{col}_target_smoothed'] = df_encoded[col].map(smoothed_encoding)
        
        return df_encoded
    
    def create_interaction_features(self, df):
        """Create interaction features between different variables"""
        # Weekend × Holiday interaction
        if 'is_weekend' in df.columns and 'is_holiday' in df.columns:
            df['weekend_holiday'] = df['is_weekend'] * df['is_holiday']
        
        # Month × Day of week interactions for seasonal-weekly patterns
        if 'month' in df.columns and 'day_of_week' in df.columns:
            df['month_dow_interaction'] = df['month'] * df['day_of_week']
        
        # Season × Weekend interaction
        if 'season' in df.columns and 'is_weekend' in df.columns:
            # Convert season to numeric for interaction
            season_map = {'Winter': 0, 'Spring': 1, 'Summer': 2, 'Fall': 3}
            df['season_numeric'] = df['season'].map(season_map)
            df['season_weekend'] = df['season_numeric'] * df['is_weekend']
        
        return df
    
    def select_features(self, df, feature_importance_threshold=0.01):
        """
        Select relevant features based on correlation with target
        
        Args:
            df (pandas.DataFrame): Dataframe with features
            feature_importance_threshold (float): Minimum correlation threshold
        
        Returns:
            list: List of selected feature names
        """
        # Get numeric columns only
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        
        # Remove target variable
        if 'sales' in numeric_cols:
            numeric_cols.remove('sales')
        
        # Calculate correlations with sales
        correlations = df[numeric_cols].corrwith(df['sales']).abs()
        
        # Select features above threshold
        selected_features = correlations[
            correlations >= feature_importance_threshold
        ].index.tolist()
        
        # Always include basic date features
        basic_features = ['year', 'month', 'day_of_week', 'quarter']
        for feature in basic_features:
            if feature in df.columns and feature not in selected_features:
                selected_features.append(feature)
        
        return selected_features
