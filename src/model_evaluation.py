import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
import warnings
warnings.filterwarnings('ignore')

class ModelEvaluator:
    """Class for evaluating forecasting model performance"""
    
    def __init__(self):
        self.evaluation_metrics = {}
        self.cv_results = {}
    
    def calculate_metrics(self, actual, predicted):
        """
        Calculate comprehensive evaluation metrics
        
        Args:
            actual (array-like): Actual values
            predicted (array-like): Predicted values
        
        Returns:
            dict: Dictionary of metrics
        """
        # Convert to numpy arrays and handle NaN values
        actual = np.array(actual)
        predicted = np.array(predicted)
        
        # Remove NaN values
        mask = ~(np.isnan(actual) | np.isnan(predicted))
        actual_clean = actual[mask]
        predicted_clean = predicted[mask]
        
        if len(actual_clean) == 0:
            return self._empty_metrics()
        
        # Basic metrics
        mae = mean_absolute_error(actual_clean, predicted_clean)
        mse = mean_squared_error(actual_clean, predicted_clean)
        rmse = np.sqrt(mse)
        
        # Mean Absolute Percentage Error (MAPE)
        non_zero_mask = actual_clean != 0
        if np.sum(non_zero_mask) > 0:
            mape = np.mean(np.abs((actual_clean[non_zero_mask] - predicted_clean[non_zero_mask]) / actual_clean[non_zero_mask])) * 100
        else:
            mape = float('inf')
        
        # R-squared
        try:
            r2 = r2_score(actual_clean, predicted_clean)
        except:
            r2 = 0
        
        # Mean Error (Bias)
        mean_error = np.mean(predicted_clean - actual_clean)
        
        # Mean Absolute Scaled Error (MASE) - for time series
        try:
            mase = self._calculate_mase(actual_clean, predicted_clean)
        except:
            mase = float('inf')
        
        # Symmetric Mean Absolute Percentage Error (sMAPE)
        try:
            smape = self._calculate_smape(actual_clean, predicted_clean)
        except:
            smape = float('inf')
        
        # Normalized metrics
        normalized_mae = mae / np.mean(actual_clean) if np.mean(actual_clean) != 0 else float('inf')
        normalized_rmse = rmse / np.mean(actual_clean) if np.mean(actual_clean) != 0 else float('inf')
        
        return {
            'mae': mae,
            'mse': mse,
            'rmse': rmse,
            'mape': mape,
            'r2': r2,
            'mean_error': mean_error,
            'mase': mase,
            'smape': smape,
            'normalized_mae': normalized_mae,
            'normalized_rmse': normalized_rmse,
            'n_samples': len(actual_clean)
        }
    
    def cross_validate_model(self, df, model, model_type='prophet', n_splits=5):
        """
        Perform time series cross-validation
        
        Args:
            df (pandas.DataFrame): Data with date and sales columns
            model: Trained model object
            model_type (str): Type of model ('prophet', 'arima', 'moving_average')
            n_splits (int): Number of CV splits
        
        Returns:
            dict: Cross-validation results
        """
        # Prepare data
        df_sorted = df.sort_values('date').reset_index(drop=True)
        
        # Time series split
        tscv = TimeSeriesSplit(n_splits=n_splits)
        
        cv_scores = []
        all_actual = []
        all_predicted = []
        
        for train_idx, test_idx in tscv.split(df_sorted):
            train_data = df_sorted.iloc[train_idx]
            test_data = df_sorted.iloc[test_idx]
            
            try:
                # Make predictions based on model type
                if model_type == 'prophet':
                    predictions = self._predict_prophet_cv(model, train_data, len(test_data))
                elif model_type == 'arima':
                    predictions = self._predict_arima_cv(model, train_data, len(test_data))
                elif model_type == 'moving_average':
                    predictions = self._predict_ma_cv(model, train_data, len(test_data))
                else:
                    continue
                
                # Calculate metrics for this fold
                actual_values = test_data['sales'].values
                
                if len(predictions) == len(actual_values):
                    fold_metrics = self.calculate_metrics(actual_values, predictions)
                    cv_scores.append(fold_metrics)
                    
                    all_actual.extend(actual_values)
                    all_predicted.extend(predictions)
                
            except Exception as e:
                continue
        
        if not cv_scores:
            return self._empty_cv_results()
        
        # Aggregate CV results
        cv_results = self._aggregate_cv_scores(cv_scores)
        
        # Add overall metrics
        if all_actual and all_predicted:
            overall_metrics = self.calculate_metrics(all_actual, all_predicted)
            cv_results.update(overall_metrics)
            
            # Create residuals dataframe
            cv_results['residuals_df'] = pd.DataFrame({
                'actual': all_actual,
                'predicted': all_predicted,
                'residuals': np.array(all_actual) - np.array(all_predicted)
            })
        
        return cv_results
    
    def evaluate_forecast_accuracy(self, forecast_df, actual_df):
        """
        Evaluate forecast accuracy against actual values
        
        Args:
            forecast_df (pandas.DataFrame): Forecast results
            actual_df (pandas.DataFrame): Actual values for comparison
        
        Returns:
            dict: Evaluation results
        """
        # Merge forecast and actual data on date
        merged_df = pd.merge(
            forecast_df[['date', 'forecast']],
            actual_df[['date', 'sales']],
            on='date',
            how='inner'
        )
        
        if len(merged_df) == 0:
            return self._empty_metrics()
        
        # Calculate metrics
        metrics = self.calculate_metrics(
            merged_df['sales'].values,
            merged_df['forecast'].values
        )
        
        # Add coverage metrics if confidence intervals available
        if 'lower_bound' in forecast_df.columns and 'upper_bound' in forecast_df.columns:
            coverage_metrics = self._calculate_coverage_metrics(
                merged_df, forecast_df
            )
            metrics.update(coverage_metrics)
        
        return metrics
    
    def _calculate_mase(self, actual, predicted):
        """Calculate Mean Absolute Scaled Error"""
        # Use naive forecast (previous value) as baseline
        naive_forecast = actual[:-1]
        actual_naive = actual[1:]
        
        if len(naive_forecast) == 0:
            return float('inf')
        
        naive_mae = np.mean(np.abs(actual_naive - naive_forecast))
        
        if naive_mae == 0:
            return float('inf')
        
        mae = np.mean(np.abs(actual - predicted))
        return mae / naive_mae
    
    def _calculate_smape(self, actual, predicted):
        """Calculate Symmetric Mean Absolute Percentage Error"""
        numerator = np.abs(predicted - actual)
        denominator = (np.abs(actual) + np.abs(predicted)) / 2
        
        # Avoid division by zero
        valid_mask = denominator != 0
        if np.sum(valid_mask) == 0:
            return float('inf')
        
        smape = np.mean(numerator[valid_mask] / denominator[valid_mask]) * 100
        return smape
    
    def _predict_prophet_cv(self, model, train_data, forecast_periods):
        """Make predictions for Prophet model in CV"""
        try:
            # Retrain Prophet model on training data
            from src.forecasting_models import ForecastingModels
            forecaster = ForecastingModels()
            
            _, forecast_df, _ = forecaster.train_prophet_model(
                train_data, forecast_days=forecast_periods
            )
            
            return forecast_df['forecast'].values
        except:
            return np.array([])
    
    def _predict_arima_cv(self, model, train_data, forecast_periods):
        """Make predictions for ARIMA model in CV"""
        try:
            from src.forecasting_models import ForecastingModels
            forecaster = ForecastingModels()
            
            _, forecast_df, _ = forecaster.train_arima_model(
                train_data, forecast_days=forecast_periods
            )
            
            return forecast_df['forecast'].values
        except:
            return np.array([])
    
    def _predict_ma_cv(self, model, train_data, forecast_periods):
        """Make predictions for Moving Average model in CV"""
        try:
            window = model.get('window', 7)
            last_values = train_data['sales'].tail(window).mean()
            
            return np.full(forecast_periods, last_values)
        except:
            return np.array([])
    
    def _calculate_coverage_metrics(self, merged_df, forecast_df):
        """Calculate prediction interval coverage metrics"""
        # Merge with forecast bounds
        forecast_bounds = forecast_df[['date', 'lower_bound', 'upper_bound']]
        full_merged = pd.merge(merged_df, forecast_bounds, on='date', how='inner')
        
        if len(full_merged) == 0:
            return {}
        
        # Calculate coverage
        within_bounds = (
            (full_merged['sales'] >= full_merged['lower_bound']) &
            (full_merged['sales'] <= full_merged['upper_bound'])
        )
        
        coverage_rate = within_bounds.mean() * 100
        
        # Calculate average interval width
        avg_interval_width = (
            full_merged['upper_bound'] - full_merged['lower_bound']
        ).mean()
        
        return {
            'coverage_rate': coverage_rate,
            'avg_interval_width': avg_interval_width,
            'intervals_evaluated': len(full_merged)
        }
    
    def _aggregate_cv_scores(self, cv_scores):
        """Aggregate cross-validation scores"""
        if not cv_scores:
            return self._empty_cv_results()
        
        # Calculate mean and std for each metric
        aggregated = {}
        
        for metric in cv_scores[0].keys():
            if metric != 'n_samples':
                values = [score[metric] for score in cv_scores if not np.isnan(score[metric]) and not np.isinf(score[metric])]
                
                if values:
                    aggregated[f'{metric}_mean'] = np.mean(values)
                    aggregated[f'{metric}_std'] = np.std(values)
                else:
                    aggregated[f'{metric}_mean'] = float('inf')
                    aggregated[f'{metric}_std'] = 0
        
        # Use mean values as primary metrics
        for metric in ['mae', 'rmse', 'mape', 'r2']:
            if f'{metric}_mean' in aggregated:
                aggregated[metric] = aggregated[f'{metric}_mean']
        
        aggregated['cv_folds'] = len(cv_scores)
        
        return aggregated
    
    def _empty_metrics(self):
        """Return empty metrics dictionary"""
        return {
            'mae': float('inf'),
            'mse': float('inf'),
            'rmse': float('inf'),
            'mape': float('inf'),
            'r2': 0,
            'mean_error': 0,
            'mase': float('inf'),
            'smape': float('inf'),
            'normalized_mae': float('inf'),
            'normalized_rmse': float('inf'),
            'n_samples': 0
        }
    
    def _empty_cv_results(self):
        """Return empty CV results"""
        empty_metrics = self._empty_metrics()
        cv_results = {}
        
        for metric in empty_metrics.keys():
            cv_results[metric] = empty_metrics[metric]
            cv_results[f'{metric}_mean'] = empty_metrics[metric]
            cv_results[f'{metric}_std'] = 0
        
        cv_results['cv_folds'] = 0
        cv_results['residuals_df'] = pd.DataFrame()
        
        return cv_results
    
    def generate_evaluation_report(self, metrics):
        """
        Generate a comprehensive evaluation report
        
        Args:
            metrics (dict): Evaluation metrics
        
        Returns:
            str: Formatted evaluation report
        """
        if not metrics or metrics.get('n_samples', 0) == 0:
            return "No evaluation data available."
        
        report = f"""
MODEL EVALUATION REPORT
========================

Sample Size: {metrics.get('n_samples', 0):,} observations

ACCURACY METRICS:
-----------------
• Mean Absolute Error (MAE): ${metrics.get('mae', 0):,.2f}
• Root Mean Square Error (RMSE): ${metrics.get('rmse', 0):,.2f}
• Mean Absolute Percentage Error (MAPE): {metrics.get('mape', 0):.2f}%
• R-squared (R²): {metrics.get('r2', 0):.4f}

ADVANCED METRICS:
-----------------
• Mean Absolute Scaled Error (MASE): {metrics.get('mase', 0):.4f}
• Symmetric MAPE (sMAPE): {metrics.get('smape', 0):.2f}%
• Mean Error (Bias): ${metrics.get('mean_error', 0):,.2f}

NORMALIZED METRICS:
-------------------
• Normalized MAE: {metrics.get('normalized_mae', 0):.4f}
• Normalized RMSE: {metrics.get('normalized_rmse', 0):.4f}

INTERPRETATION:
---------------
"""
        
        # Add interpretation based on metrics
        mae = metrics.get('mae', float('inf'))
        mape = metrics.get('mape', float('inf'))
        r2 = metrics.get('r2', 0)
        
        if mape < 10:
            report += "• Excellent forecasting accuracy (MAPE < 10%)\n"
        elif mape < 20:
            report += "• Good forecasting accuracy (MAPE < 20%)\n"
        elif mape < 50:
            report += "• Reasonable forecasting accuracy (MAPE < 50%)\n"
        else:
            report += "• Poor forecasting accuracy (MAPE ≥ 50%)\n"
        
        if r2 > 0.8:
            report += "• Model explains most of the variance (R² > 0.8)\n"
        elif r2 > 0.5:
            report += "• Model explains moderate variance (R² > 0.5)\n"
        else:
            report += "• Model explains limited variance (R² ≤ 0.5)\n"
        
        # Coverage metrics if available
        if 'coverage_rate' in metrics:
            coverage = metrics['coverage_rate']
            report += f"\nPREDICTION INTERVALS:\n"
            report += f"• Coverage Rate: {coverage:.1f}%\n"
            report += f"• Average Interval Width: ${metrics.get('avg_interval_width', 0):,.2f}\n"
            
            if coverage >= 90:
                report += "• Excellent interval coverage\n"
            elif coverage >= 80:
                report += "• Good interval coverage\n"
            else:
                report += "• Poor interval coverage - intervals may be too narrow\n"
        
        return report
