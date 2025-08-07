import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Prophet imports
try:
    from prophet import Prophet
    PROPHET_AVAILABLE = True
except ImportError:
    PROPHET_AVAILABLE = False

# ARIMA imports
try:
    from statsmodels.tsa.arima.model import ARIMA
    from statsmodels.tsa.seasonal import seasonal_decompose
    from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
    from statsmodels.tsa.stattools import adfuller
    STATSMODELS_AVAILABLE = True
except ImportError:
    STATSMODELS_AVAILABLE = False

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

class ForecastingModels:
    """Class for time series forecasting using various algorithms"""
    
    def __init__(self):
        self.models = {}
        self.forecasts = {}
    
    def train_prophet_model(self, df, forecast_days=30, include_holidays=True, 
                          seasonality_mode='additive', yearly_seasonality=True,
                          weekly_seasonality=True, daily_seasonality=False):
        """
        Train Facebook Prophet model
        
        Args:
            df (pandas.DataFrame): Training data with 'date' and 'sales' columns
            forecast_days (int): Number of days to forecast
            include_holidays (bool): Whether to include holiday effects
            seasonality_mode (str): 'additive' or 'multiplicative'
            yearly_seasonality (bool): Include yearly seasonality
            weekly_seasonality (bool): Include weekly seasonality
            daily_seasonality (bool): Include daily seasonality
        
        Returns:
            tuple: (model, forecast_df, metrics)
        """
        if not PROPHET_AVAILABLE:
            raise ImportError("Prophet is not available. Please install: pip install prophet")
        
        # Prepare data for Prophet (requires 'ds' and 'y' columns)
        prophet_df = df[['date', 'sales']].copy()
        prophet_df.columns = ['ds', 'y']
        prophet_df = prophet_df.sort_values('ds').reset_index(drop=True)
        
        # Initialize Prophet model
        model = Prophet(
            yearly_seasonality=yearly_seasonality,
            weekly_seasonality=weekly_seasonality,
            daily_seasonality=daily_seasonality,
            seasonality_mode=seasonality_mode,
            uncertainty_samples=1000
        )
        
        # Add holiday effects if requested
        if include_holidays:
            try:
                import holidays
                us_holidays = holidays.US()
                holiday_df = self._create_holiday_df(prophet_df['ds'], us_holidays)
                if not holiday_df.empty:
                    model.add_country_holidays(country_name='US')
            except ImportError:
                pass  # Skip holidays if package not available
        
        # Add custom seasonalities if needed
        # model.add_seasonality(name='monthly', period=30.5, fourier_order=5)
        
        # Fit the model
        model.fit(prophet_df)
        
        # Create future dataframe
        future = model.make_future_dataframe(periods=forecast_days)
        
        # Generate forecast
        forecast = model.predict(future)
        
        # Prepare forecast results
        forecast_df = forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].tail(forecast_days).copy()
        forecast_df.columns = ['date', 'forecast', 'lower_bound', 'upper_bound']
        forecast_df = forecast_df.reset_index(drop=True)
        
        # Calculate metrics on training data
        train_predictions = forecast[['ds', 'yhat']].head(len(prophet_df))
        metrics = self._calculate_metrics(
            prophet_df['y'].values,
            train_predictions['yhat'].values
        )
        
        # Store model
        self.models['prophet'] = model
        self.forecasts['prophet'] = forecast_df
        
        return model, forecast_df, metrics
    
    def train_arima_model(self, df, forecast_days=30, auto_order=True, 
                         order=(1, 1, 1), seasonal_order=(1, 1, 1, 12)):
        """
        Train ARIMA model
        
        Args:
            df (pandas.DataFrame): Training data
            forecast_days (int): Number of days to forecast
            auto_order (bool): Automatically determine ARIMA order
            order (tuple): ARIMA order (p, d, q) if not auto
            seasonal_order (tuple): Seasonal ARIMA order (P, D, Q, S)
        
        Returns:
            tuple: (model, forecast_df, metrics)
        """
        if not STATSMODELS_AVAILABLE:
            raise ImportError("Statsmodels is not available. Please install: pip install statsmodels")
        
        # Prepare data
        ts_data = df.set_index('date')['sales'].sort_index()
        
        # Auto-determine order if requested
        if auto_order:
            order = self._auto_arima_order(ts_data)
        
        try:
            # Fit ARIMA model
            model = ARIMA(ts_data, order=order)
            fitted_model = model.fit()
            
            # Generate forecast
            forecast_result = fitted_model.forecast(steps=forecast_days)
            forecast_index = pd.date_range(
                start=ts_data.index[-1] + timedelta(days=1),
                periods=forecast_days,
                freq='D'
            )
            
            # Get confidence intervals
            forecast_ci = fitted_model.get_forecast(steps=forecast_days).conf_int()
            
            # Prepare forecast dataframe
            forecast_df = pd.DataFrame({
                'date': forecast_index,
                'forecast': forecast_result.values,
                'lower_bound': forecast_ci.iloc[:, 0].values,
                'upper_bound': forecast_ci.iloc[:, 1].values
            })
            
            # Calculate metrics
            fitted_values = fitted_model.fittedvalues
            metrics = self._calculate_metrics(
                ts_data.values[1:],  # Skip first value due to differencing
                fitted_values.values
            )
            
            # Store model
            self.models['arima'] = fitted_model
            self.forecasts['arima'] = forecast_df
            
            return fitted_model, forecast_df, metrics
            
        except Exception as e:
            # Fallback to simple ARIMA if complex model fails
            simple_order = (1, 1, 1)
            model = ARIMA(ts_data, order=simple_order)
            fitted_model = model.fit()
            
            forecast_result = fitted_model.forecast(steps=forecast_days)
            forecast_index = pd.date_range(
                start=ts_data.index[-1] + timedelta(days=1),
                periods=forecast_days,
                freq='D'
            )
            
            forecast_df = pd.DataFrame({
                'date': forecast_index,
                'forecast': forecast_result.values,
                'lower_bound': forecast_result.values * 0.9,  # Simple approximation
                'upper_bound': forecast_result.values * 1.1
            })
            
            fitted_values = fitted_model.fittedvalues
            metrics = self._calculate_metrics(
                ts_data.values[1:],
                fitted_values.values
            )
            
            self.models['arima'] = fitted_model
            self.forecasts['arima'] = forecast_df
            
            return fitted_model, forecast_df, metrics
    
    def train_moving_average_model(self, df, forecast_days=30, window=7):
        """
        Train simple moving average model
        
        Args:
            df (pandas.DataFrame): Training data
            forecast_days (int): Number of days to forecast
            window (int): Moving average window size
        
        Returns:
            tuple: (model_params, forecast_df, metrics)
        """
        # Prepare data
        sales_data = df['sales'].values
        
        # Calculate moving average
        moving_avg = pd.Series(sales_data).rolling(window=window).mean()
        
        # Use last moving average value for forecast
        last_ma_value = moving_avg.iloc[-1]
        
        # Simple forecast (last MA value repeated)
        forecast_values = np.full(forecast_days, last_ma_value)
        
        # Add some variance for confidence intervals
        std_dev = pd.Series(sales_data).rolling(window=window).std().iloc[-1]
        
        # Create forecast dates
        forecast_dates = pd.date_range(
            start=df['date'].max() + timedelta(days=1),
            periods=forecast_days,
            freq='D'
        )
        
        # Prepare forecast dataframe
        forecast_df = pd.DataFrame({
            'date': forecast_dates,
            'forecast': forecast_values,
            'lower_bound': forecast_values - 1.96 * std_dev,
            'upper_bound': forecast_values + 1.96 * std_dev
        })
        
        # Calculate metrics using last available moving average values
        valid_ma = moving_avg.dropna()
        actual_values = sales_data[window-1:]
        
        metrics = self._calculate_metrics(actual_values, valid_ma.values)
        
        # Store model parameters
        model_params = {
            'type': 'moving_average',
            'window': window,
            'last_value': last_ma_value,
            'std_dev': std_dev
        }
        
        self.models['moving_average'] = model_params
        self.forecasts['moving_average'] = forecast_df
        
        return model_params, forecast_df, metrics
    
    def _create_holiday_df(self, dates, holiday_dict):
        """Create holiday dataframe for Prophet"""
        holidays_list = []
        
        for date in dates:
            if date.date() in holiday_dict:
                holidays_list.append({
                    'holiday': holiday_dict[date.date()],
                    'ds': date,
                    'lower_window': -1,
                    'upper_window': 1
                })
        
        return pd.DataFrame(holidays_list) if holidays_list else pd.DataFrame()
    
    def _auto_arima_order(self, ts_data, max_p=3, max_q=3):
        """
        Automatically determine ARIMA order using AIC
        
        Args:
            ts_data (pandas.Series): Time series data
            max_p (int): Maximum AR order
            max_q (int): Maximum MA order
        
        Returns:
            tuple: Best ARIMA order (p, d, q)
        """
        # Determine differencing order
        d = 0
        temp_data = ts_data.copy()
        
        # Test for stationarity
        while d < 2:
            try:
                adf_result = adfuller(temp_data.dropna())
                if adf_result[1] <= 0.05:  # p-value
                    break
                temp_data = temp_data.diff()
                d += 1
            except:
                d = 1
                break
        
        # Grid search for best p and q
        best_aic = float('inf')
        best_order = (1, d, 1)
        
        for p in range(max_p + 1):
            for q in range(max_q + 1):
                try:
                    model = ARIMA(ts_data, order=(p, d, q))
                    fitted = model.fit()
                    
                    if fitted.aic < best_aic:
                        best_aic = fitted.aic
                        best_order = (p, d, q)
                except:
                    continue
        
        return best_order
    
    def _calculate_metrics(self, actual, predicted):
        """Calculate forecasting metrics"""
        # Ensure arrays are the same length
        min_length = min(len(actual), len(predicted))
        actual = actual[-min_length:]
        predicted = predicted[-min_length:]
        
        # Remove any NaN values
        mask = ~(np.isnan(actual) | np.isnan(predicted))
        actual = actual[mask]
        predicted = predicted[mask]
        
        if len(actual) == 0:
            return {
                'mae': float('inf'),
                'rmse': float('inf'),
                'mape': float('inf'),
                'r2': 0
            }
        
        mae = mean_absolute_error(actual, predicted)
        rmse = np.sqrt(mean_squared_error(actual, predicted))
        
        # MAPE (Mean Absolute Percentage Error)
        # Avoid division by zero
        non_zero_mask = actual != 0
        if np.any(non_zero_mask):
            mape = np.mean(np.abs((actual[non_zero_mask] - predicted[non_zero_mask]) / actual[non_zero_mask])) * 100
        else:
            mape = float('inf')
        
        # R-squared
        try:
            r2 = r2_score(actual, predicted)
        except:
            r2 = 0
        
        return {
            'mae': mae,
            'rmse': rmse,
            'mape': mape,
            'r2': r2
        }
    
    def compare_models(self, df, forecast_days=30):
        """
        Compare multiple forecasting models
        
        Args:
            df (pandas.DataFrame): Training data
            forecast_days (int): Forecast horizon
        
        Returns:
            pandas.DataFrame: Comparison results
        """
        comparison_results = []
        
        # Train Prophet model
        if PROPHET_AVAILABLE:
            try:
                _, _, prophet_metrics = self.train_prophet_model(df, forecast_days)
                prophet_metrics['model'] = 'Prophet'
                comparison_results.append(prophet_metrics)
            except Exception as e:
                print(f"Prophet model failed: {e}")
        
        # Train ARIMA model
        if STATSMODELS_AVAILABLE:
            try:
                _, _, arima_metrics = self.train_arima_model(df, forecast_days)
                arima_metrics['model'] = 'ARIMA'
                comparison_results.append(arima_metrics)
            except Exception as e:
                print(f"ARIMA model failed: {e}")
        
        # Train Moving Average model
        try:
            _, _, ma_metrics = self.train_moving_average_model(df, forecast_days)
            ma_metrics['model'] = 'Moving Average'
            comparison_results.append(ma_metrics)
        except Exception as e:
            print(f"Moving Average model failed: {e}")
        
        if comparison_results:
            comparison_df = pd.DataFrame(comparison_results)
            comparison_df = comparison_df[['model', 'mae', 'rmse', 'mape', 'r2']]
            return comparison_df.sort_values('mae')
        else:
            return pd.DataFrame()
    
    def get_model_summary(self, model_name):
        """Get summary of trained model"""
        if model_name in self.models:
            model = self.models[model_name]
            
            if model_name == 'prophet' and hasattr(model, 'params'):
                return {
                    'model_type': 'Prophet',
                    'seasonalities': list(model.seasonalities.keys()),
                    'holidays': hasattr(model, 'holidays'),
                    'parameters': len(model.params)
                }
            elif model_name == 'arima':
                return {
                    'model_type': 'ARIMA',
                    'order': model.model.order,
                    'aic': model.aic,
                    'bic': model.bic
                }
            elif model_name == 'moving_average':
                return {
                    'model_type': 'Moving Average',
                    'window': model['window'],
                    'last_value': model['last_value']
                }
        
        return {}
