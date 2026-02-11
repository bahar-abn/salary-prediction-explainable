"""
🎨 ماژول مصورسازی داده و نتایج
این ماژول شامل توابع رسم نمودارهای مختلف برای تحلیل و نمایش نتایج است
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from typing import Dict, List, Tuple, Optional, Any
import logging

from src.utils import setup_logger, format_currency, format_percentage

class Visualizer:
    """
    🎯 کلاس مصورسازی داده و نتایج
    
    این کلاس شامل:
    - نمودارهای تحلیل داده
    - نمودارهای ارزیابی مدل
    - نمودارهای توضیح‌پذیری
    - داشبوردهای تعاملی
    """
    
    def __init__(self, config_path: Optional[str] = None):
        """
        🏗 سازنده کلاس
        """
        # تنظیم استایل
        plt.style.use('seaborn-v0_8-darkgrid')
        sns.set_palette("husl")
        
        # تنظیم logger
        self.logger = setup_logger(
            'visualizer',
            log_file='outputs/logs/visualizer.log'
        )
        
        self.logger.info("✅ Visualizer initialized")
    
    # ============================================
    # نمودارهای تحلیل داده
    # ============================================
    
    def plot_salary_distribution(self, df: pd.DataFrame, column: str = 'salary') -> go.Figure:
        """
        📊 نمودار توزیع حقوق
        
        پارامترها:
            df: دیتافریم
            column: ستون حقوق
        
        بازگشت:
            fig: نمودار Plotly
        """
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=['توزیع حقوق', 'باکس پلات حقوق', 'هیستوگرام تعاملی', 'Q-Q Plot'],
            specs=[[{'type': 'histogram'}, {'type': 'box'}],
                   [{'type': 'histogram'}, {'type': 'scatter'}]]
        )
        
        # هیستوگرام
        fig.add_trace(
            go.Histogram(x=df[column], nbinsx=50, name='توزیع', marker_color='#636EFA'),
            row=1, col=1
        )
        
        # باکس پلات
        fig.add_trace(
            go.Box(y=df[column], name='باکس پلات', marker_color='#EF553B'),
            row=1, col=2
        )
        
        # هیستوگرام تعاملی
        fig.add_trace(
            go.Histogram(x=df[column], nbinsx=50, cumulative_enabled=True, name='تجمعی'),
            row=2, col=1
        )
        
        # Q-Q Plot
        from scipy import stats
        qq = stats.probplot(df[column].dropna(), dist="norm")
        fig.add_trace(
            go.Scatter(x=qq[0][0], y=qq[0][1], mode='markers', name='Q-Q Plot'),
            row=2, col=2
        )
        
        # خط رگرسیون
        x_line = np.array([qq[0][0].min(), qq[0][0].max()])
        y_line = qq[1][1] + qq[1][0] * x_line
        fig.add_trace(
            go.Scatter(x=x_line, y=y_line, mode='lines', name='خط نرمال', line=dict(dash='dash')),
            row=2, col=2
        )
        
        fig.update_layout(
            title_text="📊 تحلیل توزیع حقوق",
            height=800,
            showlegend=True
        )
        
        return fig
    
    def plot_experience_salary_relationship(self, df: pd.DataFrame) -> go.Figure:
        """
        📈 نمودار رابطه تجربه و حقوق
        
        پارامترها:
            df: دیتافریم
        
        بازگشت:
            fig: نمودار Plotly
        """
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=[
                'حقوق بر اساس سال‌ها تجربه',
                'میانگین حقوق بر اساس سطح تجربه',
                'حقوق بر اساس سن',
                'رگرسیون تجربه و حقوق'
            ]
        )
        
        # Scatter plot تجربه و حقوق
        fig.add_trace(
            go.Scatter(
                x=df['years_experience'],
                y=df['salary'],
                mode='markers',
                name='نمونه‌ها',
                marker=dict(
                    size=8,
                    color=df['salary'],
                    colorscale='Viridis',
                    showscale=True,
                    colorbar=dict(title="حقوق")
                )
            ),
            row=1, col=1
        )
        
        # میانگین حقوق بر اساس سطح تجربه
        if 'experience_level' in df.columns:
            exp_levels = df.groupby('experience_level')['salary'].agg(['mean', 'std']).reset_index()
            fig.add_trace(
                go.Bar(
                    x=exp_levels['experience_level'],
                    y=exp_levels['mean'],
                    error_y=dict(type='data', array=exp_levels['std']),
                    name='میانگین حقوق',
                    marker_color='#00CC96'
                ),
                row=1, col=2
            )
        
        # Scatter plot سن و حقوق
        fig.add_trace(
            go.Scatter(
                x=df['age'],
                y=df['salary'],
                mode='markers',
                name='سن',
                marker=dict(
                    size=8,
                    color=df['years_experience'],
                    colorscale='Plasma',
                    showscale=True,
                    colorbar=dict(title="سال‌ها تجربه")
                )
            ),
            row=2, col=1
        )
        
        # رگرسیون خطی
        from sklearn.linear_model import LinearRegression
        X = df['years_experience'].values.reshape(-1, 1)
        y = df['salary'].values
        model = LinearRegression()
        model.fit(X, y)
        
        x_range = np.linspace(df['years_experience'].min(), df['years_experience'].max(), 100)
        y_pred = model.predict(x_range.reshape(-1, 1))
        
        fig.add_trace(
            go.Scatter(
                x=x_range,
                y=y_pred,
                mode='lines',
                name=f'رگرسیون (R² = {model.score(X, y):.3f})',
                line=dict(color='red', width=3, dash='dash')
            ),
            row=2, col=2
        )
        
        fig.update_layout(
            title_text="📈 تحلیل رابطه تجربه و حقوق",
            height=800,
            showlegend=True
        )
        
        return fig
    
    def plot_education_salary(self, df: pd.DataFrame) -> go.Figure:
        """
        🎓 نمودار تاثیر تحصیلات بر حقوق
        """
        # محاسبه آمار
        edu_stats = df.groupby('education_level')['salary'].agg(['mean', 'std', 'count']).reset_index()
        edu_stats = edu_stats.sort_values('mean', ascending=True)
        
        fig = make_subplots(
            rows=1, cols=2,
            subplot_titles=['میانگین حقوق بر اساس تحصیلات', 'توزیع حقوق بر اساس تحصیلات'],
            specs=[[{'type': 'bar'}, {'type': 'box'}]]
        )
        
        # نمودار میله‌ای
        fig.add_trace(
            go.Bar(
                x=edu_stats['education_level'],
                y=edu_stats['mean'],
                error_y=dict(type='data', array=edu_stats['std']),
                marker_color='#AB63FA',
                text=[f"${v:,.0f}" for v in edu_stats['mean']],
                textposition='outside',
                name='میانگین حقوق'
            ),
            row=1, col=1
        )
        
        # باکس پلات
        for edu in df['education_level'].unique():
            edu_data = df[df['education_level'] == edu]['salary']
            fig.add_trace(
                go.Box(y=edu_data, name=edu, boxmean='sd'),
                row=1, col=2
            )
        
        fig.update_layout(
            title_text="🎓 تاثیر سطح تحصیلات بر حقوق",
            height=600,
            showlegend=False
        )
        
        return fig
    
    # ============================================
    # نمودارهای ارزیابی مدل
    # ============================================
    
    def plot_prediction_vs_actual(self, y_true: np.ndarray, y_pred: np.ndarray, title: str = "پیش‌بینی vs واقعی") -> go.Figure:
        """
        🎯 نمودار مقایسه مقادیر پیش‌بینی شده و واقعی
        """
        fig = make_subplots(
            rows=1, cols=2,
            subplot_titles=['پیش‌بینی vs واقعی', 'توزیع خطاها'],
            specs=[[{'type': 'scatter'}, {'type': 'histogram'}]]
        )
        
        # Scatter plot
        fig.add_trace(
            go.Scatter(
                x=y_true,
                y=y_pred,
                mode='markers',
                name='پیش‌بینی‌ها',
                marker=dict(
                    size=8,
                    color=np.abs(y_true - y_pred),
                    colorscale='RdYlGn_r',
                    showscale=True,
                    colorbar=dict(title="خطا")
                )
            ),
            row=1, col=1
        )
        
        # خط ایده‌آل
        min_val = min(y_true.min(), y_pred.min())
        max_val = max(y_true.max(), y_pred.max())
        fig.add_trace(
            go.Scatter(
                x=[min_val, max_val],
                y=[min_val, max_val],
                mode='lines',
                name='پیش‌بینی ایده‌آل',
                line=dict(color='red', dash='dash')
            ),
            row=1, col=1
        )
        
        # توزیع خطاها
        errors = y_true - y_pred
        fig.add_trace(
            go.Histogram(x=errors, nbinsx=30, name='خطا', marker_color='#FFA15A'),
            row=1, col=2
        )
        
        fig.update_layout(
            title_text=title,
            height=600,
            showlegend=True
        )
        
        fig.update_xaxes(title_text="مقادیر واقعی", row=1, col=1)
        fig.update_yaxes(title_text="مقادیر پیش‌بینی شده", row=1, col=1)
        fig.update_xaxes(title_text="خطا", row=1, col=2)
        
        return fig
    
    def plot_residuals(self, y_true: np.ndarray, y_pred: np.ndarray) -> go.Figure:
        """
        📉 نمودار Residuals
        """
        residuals = y_true - y_pred
        residuals_std = (residuals - residuals.mean()) / residuals.std()
        
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=[
                'Residuals vs Predicted',
                'Q-Q Plot Residuals',
                'توزیع Residuals',
                'Residuals vs Order'
            ]
        )
        
        # Residuals vs Predicted
        fig.add_trace(
            go.Scatter(
                x=y_pred,
                y=residuals,
                mode='markers',
                name='Residuals',
                marker=dict(color='#636EFA')
            ),
            row=1, col=1
        )
        
        # خط صفر
        fig.add_hline(y=0, line_dash="dash", line_color="red", row=1, col=1)
        
        # Q-Q Plot
        from scipy import stats
        qq = stats.probplot(residuals, dist="norm")
        fig.add_trace(
            go.Scatter(x=qq[0][0], y=qq[0][1], mode='markers', name='Q-Q'),
            row=1, col=2
        )
        
        # خط نرمال
        x_line = np.array([qq[0][0].min(), qq[0][0].max()])
        y_line = qq[1][1] + qq[1][0] * x_line
        fig.add_trace(
            go.Scatter(x=x_line, y=y_line, mode='lines', name='نرمال', line=dict(dash='dash')),
            row=1, col=2
        )
        
        # هیستوگرام
        fig.add_trace(
            go.Histogram(x=residuals, nbinsx=30, name='توزیع', marker_color='#EF553B'),
            row=2, col=1
        )
        
        # Residuals vs Order
        fig.add_trace(
            go.Scatter(
                x=list(range(len(residuals))),
                y=residuals,
                mode='markers+lines',
                name='Order',
                marker=dict(color='#00CC96')
            ),
            row=2, col=2
        )
        
        fig.update_layout(
            title_text="📉 تحلیل Residuals",
            height=800,
            showlegend=True
        )
        
        return fig
    
    def plot_feature_importance(self, 
                               importance_df: pd.DataFrame,
                               title: str = "اهمیت ویژگی‌ها") -> go.Figure:
        """
        📊 نمودار اهمیت ویژگی‌ها
        """
        # مرتب‌سازی
        importance_df = importance_df.sort_values('importance_percentage', ascending=True)
        
        fig = make_subplots(
            rows=1, cols=2,
            subplot_titles=['اهمیت ویژگی‌ها', 'اهمیت تجمعی'],
            specs=[[{'type': 'bar'}, {'type': 'scatter'}]]
        )
        
        # نمودار میله‌ای
        fig.add_trace(
            go.Bar(
                x=importance_df['importance_percentage'],
                y=importance_df['feature_persian'],
                orientation='h',
                marker_color=px.colors.sequential.Viridis,
                text=[f"{v:.1f}%" for v in importance_df['importance_percentage']],
                textposition='outside',
                name='اهمیت'
            ),
            row=1, col=1
        )
        
        # اهمیت تجمعی
        cumulative = importance_df['importance_percentage'].cumsum()
        fig.add_trace(
            go.Scatter(
                x=cumulative,
                y=importance_df['feature_persian'],
                mode='lines+markers',
                name='تجمعی',
                line=dict(color='red', width=3),
                marker=dict(size=10)
            ),
            row=1, col=2
        )
        
        # خط 80%
        fig.add_vline(x=80, line_dash="dash", line_color="green", row=1, col=2)
        fig.add_annotation(x=80, y=len(importance_df)-1, text="80%", showarrow=True, row=1, col=2)
        
        fig.update_layout(
            title_text=title,
            height=600,
            showlegend=True
        )
        
        fig.update_xaxes(title_text="درصد اهمیت", row=1, col=1)
        fig.update_xaxes(title_text="درصد تجمعی", row=1, col=2)
        
        return fig
    
    # ============================================
    # داشبورد جامع
    # ============================================
    
    def create_dashboard(self, 
                        df: pd.DataFrame,
                        y_true: np.ndarray,
                        y_pred: np.ndarray,
                        importance_df: pd.DataFrame,
                        model_name: str = "مدل") -> go.Figure:
        """
        📊 داشبورد جامع نتایج
        """
        fig = make_subplots(
            rows=3, cols=3,
            subplot_titles=[
                'توزیع حقوق',
                'پیش‌بینی vs واقعی',
                'اهمیت ویژگی‌ها',
                'رابطه تجربه و حقوق',
                'Residuals',
                'تحصیلات و حقوق',
                'خطای پیش‌بینی',
                'مقایسه مدل‌ها',
                'خلاصه عملکرد'
            ],
            specs=[
                [{'type': 'histogram'}, {'type': 'scatter'}, {'type': 'bar'}],
                [{'type': 'scatter'}, {'type': 'scatter'}, {'type': 'box'}],
                [{'type': 'indicator'}, {'type': 'indicator'}, {'type': 'indicator'}]
            ]
        )
        
        # 1. توزیع حقوق
        fig.add_trace(
            go.Histogram(x=df['salary'], nbinsx=30, marker_color='#636EFA'),
            row=1, col=1
        )
        
        # 2. پیش‌بینی vs واقعی
        fig.add_trace(
            go.Scatter(x=y_true, y=y_pred, mode='markers', marker=dict(color='#EF553B')),
            row=1, col=2
        )
        
        # خط ایده‌آل
        min_val = min(y_true.min(), y_pred.min())
        max_val = max(y_true.max(), y_pred.max())
        fig.add_trace(
            go.Scatter(x=[min_val, max_val], y=[min_val, max_val], 
                      mode='lines', line=dict(dash='dash', color='red')),
            row=1, col=2
        )
        
        # 3. اهمیت ویژگی‌ها (5 ویژگی برتر)
        top_features = importance_df.head(5)
        fig.add_trace(
            go.Bar(x=top_features['importance_percentage'], 
                   y=top_features['feature_persian'],
                   orientation='h',
                   marker_color='#00CC96'),
            row=1, col=3
        )
        
        # 4. رابطه تجربه و حقوق
        fig.add_trace(
            go.Scatter(x=df['years_experience'], y=df['salary'],
                      mode='markers', marker=dict(color='#AB63FA')),
            row=2, col=1
        )
        
        # 5. Residuals
        residuals = y_true - y_pred
        fig.add_trace(
            go.Scatter(x=y_pred, y=residuals, mode='markers', 
                      marker=dict(color='#FFA15A')),
            row=2, col=2
        )
        fig.add_hline(y=0, line_dash="dash", line_color="red", row=2, col=2)
        
        # 6. تحصیلات و حقوق
        edu_stats = df.groupby('education_level')['salary'].mean().reset_index()
        fig.add_trace(
            go.Box(x=df['education_level'], y=df['salary'], marker_color='#FF6692'),
            row=2, col=3
        )
        
        # 7-9. متریک‌ها
        rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
        mae = np.mean(np.abs(y_true - y_pred))
        r2 = 1 - np.sum((y_true - y_pred) ** 2) / np.sum((y_true - y_true.mean()) ** 2)
        
        fig.add_trace(
            go.Indicator(
                mode="number+gauge",
                value=r2,
                title={"text": "R²"},
                gauge={'axis': {'range': [0, 1]},
                       'bar': {'color': "#636EFA"},
                       'steps': [
                           {'range': [0, 0.5], 'color': "#FFB3B3"},
                           {'range': [0.5, 0.7], 'color': "#FFE0B3"},
                           {'range': [0.7, 0.9], 'color': "#B3FFB3"},
                           {'range': [0.9, 1], 'color': "#4CAF50"}
                       ]},
                domain={'row': 3, 'col': 1}
            ),
            row=3, col=1
        )
        
        fig.add_trace(
            go.Indicator(
                mode="number",
                value=mae,
                number={'prefix': "$", 'font': {'size': 40}},
                title={"text": f"MAE<br><span style='font-size:70%'>{model_name}</span>"},
                domain={'row': 3, 'col': 2}
            ),
            row=3, col=2
        )
        
        fig.add_trace(
            go.Indicator(
                mode="number",
                value=rmse,
                number={'prefix': "$", 'font': {'size': 40}},
                title={"text": "RMSE"},
                domain={'row': 3, 'col': 3}
            ),
            row=3, col=3
        )
        
        fig.update_layout(
            title_text=f"📊 داشبورد جامع - {model_name}",
            height=1000,
            showlegend=False,
            template='plotly_white'
        )
        
        return fig