"""
📊 ماژول ارزیابی مدل
این ماژول شامل توابع محاسبه متریک‌ها و ارزیابی عملکرد مدل‌ها است
"""

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import cross_val_score, KFold
from typing import Dict, List, Tuple, Optional, Any
import logging

from src.utils import setup_logger, calculate_rmse, calculate_mae, calculate_mape

class ModelEvaluator:
    """
    🎯 کلاس ارزیابی مدل‌های پیش‌بینی حقوق
    
    این کلاس شامل:
    - محاسبه متریک‌های مختلف (RMSE, MAE, R², MAPE)
    - اعتبارسنجی متقابل
    - تحلیل خطا
    - مقایسه مدل‌ها
    """
    
    def __init__(self):
        """
        🏗 سازنده کلاس
        """
        self.logger = setup_logger(
            'evaluator',
            log_file='outputs/logs/evaluator.log'
        )
        
        self.logger.info("✅ ModelEvaluator initialized")
    
    # ============================================
    # متریک‌های پایه
    # ============================================
    
    def calculate_metrics(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        """
        📈 محاسبه تمام متریک‌های ارزیابی
        
        پارامترها:
            y_true: مقادیر واقعی
            y_pred: مقادیر پیش‌بینی شده
        
        بازگشت:
            metrics: دیکشنری متریک‌ها
        """
        metrics = {
            'rmse': calculate_rmse(y_true, y_pred),
            'mae': calculate_mae(y_true, y_pred),
            'mape': calculate_mape(y_true, y_pred),
            'r2': r2_score(y_true, y_pred)
        }
        
        # RMSE نرمال شده
        metrics['normalized_rmse'] = metrics['rmse'] / (y_true.max() - y_true.min())
        
        # خطای میانگین
        metrics['bias'] = np.mean(y_pred - y_true)
        
        return metrics
    
    def print_metrics(self, metrics: Dict[str, float], model_name: str = "Model"):
        """
        📋 نمایش متریک‌ها به صورت فرمت شده
        """
        print(f"\n{'='*50}")
        print(f"📊 {model_name} - نتایج ارزیابی")
        print(f"{'='*50}")
        print(f"RMSE: ${metrics['rmse']:,.2f}")
        print(f"MAE:  ${metrics['mae']:,.2f}")
        print(f"MAPE: {metrics['mape']:.2f}%")
        print(f"R²:   {metrics['r2']:.4f}")
        print(f"Bias: ${metrics['bias']:,.2f}")
        print(f"{'='*50}\n")
    
    # ============================================
    # اعتبارسنجی متقابل
    # ============================================
    
    def cross_validate(self, 
                      model: Any,
                      X: pd.DataFrame, 
                      y: pd.Series,
                      cv_folds: int = 5,
                      scoring: List[str] = ['r2', 'neg_mean_squared_error']) -> Dict[str, Any]:
        """
        🔄 اعتبارسنجی متقابل
        
        پارامترها:
            model: مدل
            X: ویژگی‌ها
            y: هدف
            cv_folds: تعداد folds
            scoring: معیارهای ارزیابی
        
        بازگشت:
            cv_results: نتایج اعتبارسنجی متقابل
        """
        self.logger.info(f"🚀 شروع اعتبارسنجی متقابل با {cv_folds} folds...")
        
        cv_results = {}
        
        for score_name in scoring:
            scores = cross_val_score(
                model, X, y,
                cv=cv_folds,
                scoring=score_name,
                n_jobs=-1
            )
            
            cv_results[score_name] = {
                'scores': scores.tolist(),
                'mean': scores.mean(),
                'std': scores.std(),
                'min': scores.min(),
                'max': scores.max()
            }
        
        self.logger.info(f"✅ اعتبارسنجی متقابل completed")
        
        return cv_results
    
    # ============================================
    # تحلیل خطا
    # ============================================
    
    def error_analysis(self, 
                      y_true: np.ndarray, 
                      y_pred: np.ndarray,
                      X: Optional[pd.DataFrame] = None) -> Dict[str, Any]:
        """
        🔍 تحلیل خطاهای مدل
        
        پارامترها:
            y_true: مقادیر واقعی
            y_pred: مقادیر پیش‌بینی شده
            X: ویژگی‌ها (اختیاری)
        
        بازگشت:
            error_analysis: نتایج تحلیل خطا
        """
        errors = y_true - y_pred
        abs_errors = np.abs(errors)
        pct_errors = (abs_errors / y_true) * 100
        
        analysis = {
            'error_stats': {
                'mean_error': np.mean(errors),
                'std_error': np.std(errors),
                'min_error': np.min(errors),
                'max_error': np.max(errors),
                'median_error': np.median(errors),
                'q1_error': np.percentile(errors, 25),
                'q3_error': np.percentile(errors, 75)
            },
            'absolute_error_stats': {
                'mean_abs_error': np.mean(abs_errors),
                'std_abs_error': np.std(abs_errors),
                'median_abs_error': np.median(abs_errors)
            },
            'percentage_error_stats': {
                'mean_pct_error': np.mean(pct_errors),
                'std_pct_error': np.std(pct_errors),
                'median_pct_error': np.median(pct_errors)
            }
        }
        
        # دسته‌بندی خطاها
        error_bins = [0, 5000, 10000, 20000, 50000, np.inf]
        error_labels = ['0-5K', '5K-10K', '10K-20K', '20K-50K', '50K+']
        
        error_categories = pd.cut(abs_errors, bins=error_bins, labels=error_labels)
        category_counts = error_categories.value_counts().sort_index()
        
        analysis['error_distribution'] = {
            'bins': error_labels,
            'counts': category_counts.tolist(),
            'percentages': (category_counts / len(errors) * 100).round(2).tolist()
        }
        
        # اگر X داده شده باشد، تحلیل خطا بر اساس ویژگی‌ها
        if X is not None:
            analysis['feature_correlation'] = {}
            for col in X.columns[:5]:  # فقط 5 ویژگی اول
                corr = np.corrcoef(X[col].values, errors)[0, 1]
                if not pd.isna(corr):
                    analysis['feature_correlation'][col] = round(corr, 3)
        
        return analysis
    
    # ============================================
    # مقایسه مدل‌ها
    # ============================================
    
    def compare_models(self, 
                      models_results: Dict[str, Dict[str, float]],
                      X: Optional[pd.DataFrame] = None,
                      y: Optional[pd.Series] = None) -> pd.DataFrame:
        """
        🤝 مقایسه چند مدل
        
        پارامترها:
            models_results: دیکشنری نتایج مدل‌ها
            X, y: برای محاسبه اعتبارسنجی متقابل (اختیاری)
        
        بازگشت:
            comparison_df: دیتافریم مقایسه
        """
        comparison_data = []
        
        for model_name, metrics in models_results.items():
            row = {
                'Model': model_name,
                'RMSE': metrics.get('rmse', 0),
                'MAE': metrics.get('mae', 0),
                'MAPE': metrics.get('mape', 0),
                'R²': metrics.get('r2', 0),
                'Bias': metrics.get('bias', 0)
            }
            comparison_data.append(row)
        
        comparison_df = pd.DataFrame(comparison_data)
        comparison_df = comparison_df.sort_values('R²', ascending=False)
        
        # محاسبه رتبه
        comparison_df['Rank'] = range(1, len(comparison_df) + 1)
        
        self.logger.info(f"✅ مقایسه {len(models_results)} مدل انجام شد")
        self.logger.info(f"🏆 بهترین مدل: {comparison_df.iloc[0]['Model']} با R² = {comparison_df.iloc[0]['R²']:.4f}")
        
        return comparison_df
    
    # ============================================
    # تحلیل Residual
    # ============================================
    
    def residual_analysis(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
        """
        📉 تحلیل Residuals
        
        Residuals = مقادیر واقعی - مقادیر پیش‌بینی شده
        """
        residuals = y_true - y_pred
        residuals_std = (residuals - residuals.mean()) / residuals.std()
        
        analysis = {
            'residuals': residuals.tolist()[:100],  # فقط 100 نمونه اول
            'standardized_residuals': residuals_std.tolist()[:100],
            'normality_test': self._test_normality(residuals),
            'heteroscedasticity': self._test_heteroscedasticity(y_pred, residuals)
        }
        
        return analysis
    
    def _test_normality(self, residuals: np.ndarray) -> Dict[str, Any]:
        """
        📊 آزمون نرمال بودن residuals
        """
        from scipy import stats
        
        # Shapiro-Wilk test
        if len(residuals) < 5000:
            statistic, p_value = stats.shapiro(residuals[:5000])  # محدودیت 5000 نمونه
        else:
            statistic, p_value = stats.shapiro(residuals[:5000])
        
        return {
            'test': 'Shapiro-Wilk',
            'statistic': statistic,
            'p_value': p_value,
            'is_normal': p_value > 0.05
        }
    
    def _test_heteroscedasticity(self, y_pred: np.ndarray, residuals: np.ndarray) -> Dict[str, Any]:
        """
        📈 آزمون همگنی واریانس (Heteroscedasticity)
        """
        from scipy import stats
        
        # محاسبه همبستگی بین پیش‌بینی‌ها و قدر مطلق residuals
        correlation = stats.pearsonr(y_pred, np.abs(residuals))
        
        return {
            'test': 'Pearson Correlation',
            'statistic': correlation[0],
            'p_value': correlation[1],
            'is_homoscedastic': correlation[1] > 0.05
        }
    
    # ============================================
    # گزارش کامل ارزیابی
    # ============================================
    
    def generate_full_report(self,
                            model: Any,
                            model_name: str,
                            X_train: pd.DataFrame,
                            y_train: pd.Series,
                            X_test: pd.DataFrame,
                            y_test: pd.Series,
                            cv_folds: int = 5) -> Dict[str, Any]:
        """
        📋 گزارش کامل ارزیابی مدل
        """
        self.logger.info(f"🚀 تولید گزارش کامل برای {model_name}...")
        
        # پیش‌بینی‌ها
        y_train_pred = model.predict(X_train)
        y_test_pred = model.predict(X_test)
        
        # متریک‌ها
        train_metrics = self.calculate_metrics(y_train, y_train_pred)
        test_metrics = self.calculate_metrics(y_test, y_test_pred)
        
        # اعتبارسنجی متقابل
        cv_results = self.cross_validate(model, X_train, y_train, cv_folds)
        
        # تحلیل خطا
        error_analysis = self.error_analysis(y_test, y_test_pred, X_test)
        
        # تحلیل residuals
        residual_analysis = self.residual_analysis(y_test, y_test_pred)
        
        report = {
            'model_name': model_name,
            'train_metrics': train_metrics,
            'test_metrics': test_metrics,
            'cross_validation': cv_results,
            'error_analysis': error_analysis,
            'residual_analysis': residual_analysis,
            'overfitting_score': self._calculate_overfitting(train_metrics, test_metrics),
            'summary': self._generate_summary(model_name, train_metrics, test_metrics, cv_results)
        }
        
        self.logger.info(f"✅ گزارش کامل برای {model_name} تولید شد")
        
        return report
    
    def _calculate_overfitting(self, train_metrics: Dict, test_metrics: Dict) -> Dict[str, float]:
        """
        📉 محاسبه نمره بیش‌برازش
        """
        r2_diff = train_metrics['r2'] - test_metrics['r2']
        rmse_ratio = test_metrics['rmse'] / train_metrics['rmse']
        
        return {
            'r2_difference': r2_diff,
            'rmse_ratio': rmse_ratio,
            'overfitting_score': r2_diff * rmse_ratio,
            'is_overfitting': r2_diff > 0.1 or rmse_ratio > 1.2
        }
    
    def _generate_summary(self, 
                         model_name: str,
                         train_metrics: Dict, 
                         test_metrics: Dict,
                         cv_results: Dict) -> Dict[str, Any]:
        """
        📝 خلاصه ارزیابی
        """
        summary = {
            'model_name': model_name,
            'performance_grade': self._get_performance_grade(test_metrics['r2']),
            'train_test_gap': train_metrics['r2'] - test_metrics['r2'],
            'cv_mean_r2': cv_results.get('r2', {}).get('mean', 0),
            'cv_std_r2': cv_results.get('r2', {}).get('std', 0),
            'is_reliable': test_metrics['r2'] > 0.7 and test_metrics['mape'] < 20,
            'insights': []
        }
        
        # بینش‌ها
        if test_metrics['r2'] > 0.8:
            summary['insights'].append("🎯 مدل دقت بسیار بالایی دارد")
        elif test_metrics['r2'] > 0.6:
            summary['insights'].append("📊 مدل دقت قابل قبولی دارد")
        else:
            summary['insights'].append("⚠️ مدل نیاز به بهبود دارد")
        
        if summary['train_test_gap'] > 0.1:
            summary['insights'].append("⚠️ نشانه‌هایی از بیش‌برازش مشاهده می‌شود")
        
        if test_metrics['mape'] < 10:
            summary['insights'].append(f"✅ خطای پیش‌بینی فقط {test_metrics['mape']:.1f}% است")
        elif test_metrics['mape'] < 20:
            summary['insights'].append(f"📉 خطای پیش‌بینی {test_metrics['mape']:.1f}% است")
        
        return summary
    
    def _get_performance_grade(self, r2_score: float) -> str:
        """
        🏆 درجه‌بندی عملکرد
        """
        if r2_score >= 0.9:
            return "A+ (عالی)"
        elif r2_score >= 0.8:
            return "A (بسیار خوب)"
        elif r2_score >= 0.7:
            return "B (خوب)"
        elif r2_score >= 0.6:
            return "C (قابل قبول)"
        elif r2_score >= 0.5:
            return "D (ضعیف)"
        else:
            return "F (غیرقابل قبول)"