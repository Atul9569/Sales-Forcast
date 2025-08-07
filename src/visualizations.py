import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np

class Visualizations:
    """Class for creating interactive visualizations for sales forecasting"""
    
    def __init__(self):
        self.color_palette = {
            'primary': '#1f77b4',
            'secondary': '#ff7f0e',
            'success': '#2ca02c',
            'warning': '#d62728',
            'info': '#9467bd',
            'light': '#f8f9fa',
            'dark': '#212529'
        }
    
    def plot_time_series(self, df, title="Sales Time Series"):
        """
        Create interactive time series plot
        
        Args:
            df (pandas.DataFrame): Data with date and sales columns
            title (str): Plot title
        
        Returns:
            plotly.graph_objects.Figure: Interactive plot
        """
        fig = go.Figure()
        
        # Main time series line
        fig.add_trace(go.Scatter(
            x=df['date'],
            y=df['sales'],
            mode='lines',
            name='Sales',
            line=dict(color=self.color_palette['primary'], width=2),
            hovertemplate='<b>Date</b>: %{x}<br><b>Sales</b>: $%{y:,.0f}<extra></extra>'
        ))
        
        # Add trend line if data has enough points
        if len(df) > 30:
            # Calculate trend using rolling average
            trend = df['sales'].rolling(window=30, center=True).mean()
            
            fig.add_trace(go.Scatter(
                x=df['date'],
                y=trend,
                mode='lines',
                name='Trend (30-day avg)',
                line=dict(color=self.color_palette['secondary'], width=2, dash='dash'),
                hovertemplate='<b>Date</b>: %{x}<br><b>Trend</b>: $%{y:,.0f}<extra></extra>'
            ))
        
        # Update layout
        fig.update_layout(
            title=title,
            xaxis_title='Date',
            yaxis_title='Sales ($)',
            hovermode='x unified',
            showlegend=True,
            height=500,
            margin=dict(l=0, r=0, t=40, b=0)
        )
        
        # Format y-axis to show currency
        fig.update_layout(yaxis=dict(tickformat='$,.0f'))
        
        return fig
    
    def plot_forecast(self, historical_df, forecast_df, model_type="Forecast"):
        """
        Create forecast visualization with confidence intervals
        
        Args:
            historical_df (pandas.DataFrame): Historical data
            forecast_df (pandas.DataFrame): Forecast data
            model_type (str): Type of forecasting model
        
        Returns:
            plotly.graph_objects.Figure: Forecast plot
        """
        fig = go.Figure()
        
        # Historical data
        fig.add_trace(go.Scatter(
            x=historical_df['date'],
            y=historical_df['sales'],
            mode='lines',
            name='Historical Sales',
            line=dict(color=self.color_palette['primary'], width=2),
            hovertemplate='<b>Date</b>: %{x}<br><b>Sales</b>: $%{y:,.0f}<extra></extra>'
        ))
        
        # Forecast line
        fig.add_trace(go.Scatter(
            x=forecast_df['date'],
            y=forecast_df['forecast'],
            mode='lines',
            name=f'{model_type} Forecast',
            line=dict(color=self.color_palette['warning'], width=3),
            hovertemplate='<b>Date</b>: %{x}<br><b>Forecast</b>: $%{y:,.0f}<extra></extra>'
        ))
        
        # Confidence intervals (if available)
        if 'upper_bound' in forecast_df.columns and 'lower_bound' in forecast_df.columns:
            # Upper bound
            fig.add_trace(go.Scatter(
                x=forecast_df['date'],
                y=forecast_df['upper_bound'],
                mode='lines',
                line=dict(width=0),
                showlegend=False,
                hoverinfo='skip'
            ))
            
            # Lower bound and fill
            fig.add_trace(go.Scatter(
                x=forecast_df['date'],
                y=forecast_df['lower_bound'],
                mode='lines',
                line=dict(width=0),
                name='Confidence Interval',
                fill='tonexty',
                fillcolor='rgba(255, 127, 14, 0.2)',
                hovertemplate='<b>Date</b>: %{x}<br><b>Range</b>: $%{y:,.0f}<extra></extra>'
            ))
        
        # Add vertical line to separate historical and forecast
        last_historical_date = historical_df['date'].max()
        fig.add_vline(
            x=last_historical_date,
            line_dash="dash",
            line_color="gray",
            annotation_text="Forecast Start",
            annotation_position="top"
        )
        
        # Update layout
        fig.update_layout(
            title=f'Sales Forecast - {model_type}',
            xaxis_title='Date',
            yaxis_title='Sales ($)',
            hovermode='x unified',
            showlegend=True,
            height=600,
            margin=dict(l=0, r=0, t=40, b=0)
        )
        
        fig.update_layout(yaxis=dict(tickformat='$,.0f'))
        
        return fig
    
    def plot_seasonal_decomposition(self, df):
        """
        Create seasonal decomposition plot
        
        Args:
            df (pandas.DataFrame): Data with date and sales columns
        
        Returns:
            plotly.graph_objects.Figure: Decomposition plot
        """
        # Calculate seasonal decomposition
        from statsmodels.tsa.seasonal import seasonal_decompose
        
        # Prepare data
        ts_data = df.set_index('date')['sales']
        
        try:
            # Perform decomposition
            decomposition = seasonal_decompose(ts_data, model='additive', period=30)
            
            # Create subplots
            fig = make_subplots(
                rows=4, cols=1,
                subplot_titles=['Original', 'Trend', 'Seasonal', 'Residual'],
                vertical_spacing=0.08
            )
            
            # Original series
            fig.add_trace(go.Scatter(
                x=ts_data.index,
                y=ts_data.values,
                mode='lines',
                name='Original',
                line=dict(color=self.color_palette['primary'])
            ), row=1, col=1)
            
            # Trend
            fig.add_trace(go.Scatter(
                x=decomposition.trend.index,
                y=decomposition.trend.values,
                mode='lines',
                name='Trend',
                line=dict(color=self.color_palette['secondary'])
            ), row=2, col=1)
            
            # Seasonal
            fig.add_trace(go.Scatter(
                x=decomposition.seasonal.index,
                y=decomposition.seasonal.values,
                mode='lines',
                name='Seasonal',
                line=dict(color=self.color_palette['success'])
            ), row=3, col=1)
            
            # Residual
            fig.add_trace(go.Scatter(
                x=decomposition.resid.index,
                y=decomposition.resid.values,
                mode='lines',
                name='Residual',
                line=dict(color=self.color_palette['warning'])
            ), row=4, col=1)
            
            fig.update_layout(
                title='Seasonal Decomposition',
                height=800,
                showlegend=False,
                margin=dict(l=0, r=0, t=40, b=0)
            )
            
            return fig
            
        except Exception as e:
            # Fallback to simple plot if decomposition fails
            return self.plot_time_series(df, "Sales Time Series (Decomposition Failed)")
    
    def plot_prophet_components(self, prophet_model, forecast_df):
        """
        Plot Prophet model components
        
        Args:
            prophet_model: Fitted Prophet model
            forecast_df (pandas.DataFrame): Prophet forecast results
        
        Returns:
            plotly.graph_objects.Figure: Components plot
        """
        try:
            # Get forecast data from Prophet
            if hasattr(prophet_model, 'predict'):
                # Create future dataframe for components
                future = prophet_model.make_future_dataframe(periods=0)
                forecast = prophet_model.predict(future)
                
                # Create subplots
                fig = make_subplots(
                    rows=3, cols=1,
                    subplot_titles=['Trend', 'Weekly Seasonality', 'Yearly Seasonality'],
                    vertical_spacing=0.1
                )
                
                # Trend component
                fig.add_trace(go.Scatter(
                    x=forecast['ds'],
                    y=forecast['trend'],
                    mode='lines',
                    name='Trend',
                    line=dict(color=self.color_palette['primary'])
                ), row=1, col=1)
                
                # Weekly seasonality
                if 'weekly' in forecast.columns:
                    fig.add_trace(go.Scatter(
                        x=forecast['ds'],
                        y=forecast['weekly'],
                        mode='lines',
                        name='Weekly',
                        line=dict(color=self.color_palette['secondary'])
                    ), row=2, col=1)
                
                # Yearly seasonality
                if 'yearly' in forecast.columns:
                    fig.add_trace(go.Scatter(
                        x=forecast['ds'],
                        y=forecast['yearly'],
                        mode='lines',
                        name='Yearly',
                        line=dict(color=self.color_palette['success'])
                    ), row=3, col=1)
                
                fig.update_layout(
                    title='Prophet Model Components',
                    height=700,
                    showlegend=False,
                    margin=dict(l=0, r=0, t=40, b=0)
                )
                
                return fig
            
        except Exception as e:
            pass
        
        # Fallback plot
        fig = go.Figure()
        fig.add_annotation(
            text="Prophet components visualization not available",
            xref="paper", yref="paper",
            x=0.5, y=0.5,
            showarrow=False,
            font=dict(size=16)
        )
        
        fig.update_layout(
            title="Prophet Components",
            height=400,
            margin=dict(l=0, r=0, t=40, b=0)
        )
        
        return fig
    
    def plot_model_comparison(self, comparison_df):
        """
        Create model comparison visualization
        
        Args:
            comparison_df (pandas.DataFrame): Model comparison results
        
        Returns:
            plotly.graph_objects.Figure: Comparison plot
        """
        # Create subplots for different metrics
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=['MAE', 'RMSE', 'MAPE (%)', 'R²'],
            specs=[[{"type": "bar"}, {"type": "bar"}],
                   [{"type": "bar"}, {"type": "bar"}]]
        )
        
        models = comparison_df['model']
        
        # MAE
        fig.add_trace(go.Bar(
            x=models,
            y=comparison_df['mae'],
            name='MAE',
            marker_color=self.color_palette['primary'],
            text=[f'${x:,.0f}' for x in comparison_df['mae']],
            textposition='auto'
        ), row=1, col=1)
        
        # RMSE
        fig.add_trace(go.Bar(
            x=models,
            y=comparison_df['rmse'],
            name='RMSE',
            marker_color=self.color_palette['secondary'],
            text=[f'${x:,.0f}' for x in comparison_df['rmse']],
            textposition='auto'
        ), row=1, col=2)
        
        # MAPE
        fig.add_trace(go.Bar(
            x=models,
            y=comparison_df['mape'],
            name='MAPE',
            marker_color=self.color_palette['warning'],
            text=[f'{x:.1f}%' for x in comparison_df['mape']],
            textposition='auto'
        ), row=2, col=1)
        
        # R²
        fig.add_trace(go.Bar(
            x=models,
            y=comparison_df['r2'],
            name='R²',
            marker_color=self.color_palette['success'],
            text=[f'{x:.3f}' for x in comparison_df['r2']],
            textposition='auto'
        ), row=2, col=2)
        
        fig.update_layout(
            title='Model Performance Comparison',
            height=600,
            showlegend=False,
            margin=dict(l=0, r=0, t=40, b=0)
        )
        
        return fig
    
    def plot_residuals_analysis(self, actual, predicted):
        """
        Create residuals analysis plots
        
        Args:
            actual (array): Actual values
            predicted (array): Predicted values
        
        Returns:
            plotly.graph_objects.Figure: Residuals analysis plot
        """
        residuals = actual - predicted
        
        # Create subplots
        fig = make_subplots(
            rows=1, cols=2,
            subplot_titles=['Residuals vs Predicted', 'Residuals Distribution']
        )
        
        # Residuals vs Predicted
        fig.add_trace(go.Scatter(
            x=predicted,
            y=residuals,
            mode='markers',
            name='Residuals',
            marker=dict(
                color=self.color_palette['primary'],
                opacity=0.6,
                size=8
            ),
            hovertemplate='<b>Predicted</b>: $%{x:,.0f}<br><b>Residual</b>: $%{y:,.0f}<extra></extra>'
        ), row=1, col=1)
        
        # Add zero line
        fig.add_hline(y=0, line_dash="dash", line_color="red", row=1, col=1)
        
        # Residuals histogram
        fig.add_trace(go.Histogram(
            x=residuals,
            name='Distribution',
            marker_color=self.color_palette['secondary'],
            opacity=0.7,
            nbinsx=30
        ), row=1, col=2)
        
        fig.update_layout(
            title='Residuals Analysis',
            height=400,
            showlegend=False,
            margin=dict(l=0, r=0, t=40, b=0)
        )
        
        # Update axis labels
        fig.update_xaxes(title_text="Predicted Values", row=1, col=1)
        fig.update_yaxes(title_text="Residuals", row=1, col=1)
        fig.update_xaxes(title_text="Residuals", row=1, col=2)
        fig.update_yaxes(title_text="Frequency", row=1, col=2)
        
        return fig
    
    def plot_feature_importance(self, feature_names, importance_scores):
        """
        Create feature importance plot
        
        Args:
            feature_names (list): Names of features
            importance_scores (list): Importance scores
        
        Returns:
            plotly.graph_objects.Figure: Feature importance plot
        """
        # Sort features by importance
        sorted_data = sorted(zip(feature_names, importance_scores), 
                           key=lambda x: x[1], reverse=True)
        
        features, scores = zip(*sorted_data)
        
        fig = go.Figure(go.Bar(
            x=list(scores),
            y=list(features),
            orientation='h',
            marker_color=self.color_palette['primary'],
            text=[f'{score:.3f}' for score in scores],
            textposition='auto'
        ))
        
        fig.update_layout(
            title='Feature Importance',
            xaxis_title='Importance Score',
            yaxis_title='Features',
            height=max(400, len(features) * 25),
            margin=dict(l=0, r=0, t=40, b=0)
        )
        
        return fig
