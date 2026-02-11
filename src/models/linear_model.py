"""
📈 مدل رگرسیون خطی برای پیش‌بینی حقوق
این ماژول شامل پیاده‌سازی، آموزش و ارزیابی مدل رگرسیون خطی است
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.model_selection import GridSearchCV
from typing import Dict, List, Tuple, Optional, Any
import joblib
import logging

from src.utils import setup_logger, save_model
from src.evaluator import ModelEvaluator

class LinearSalaryModel:
    """
    🎯 کلاس مدل رگرسیون خطی برای پیش‌بینی حقوق
    
    این کلاس شامل:
    - رگرسیون خطی ساده
    - Ridge Regression (L2)
    - Lasso Regression (L1)
    - ElasticNet (ترکیب L1 و L2)
    """
    
    def __init__(self, model_type: str = 'linear', config_path: Optional[str] = None):
        """
        🏗 سازنده کلاس
        
        پارامترها:
            model_type: نوع مدل ('linear', 'ridge', 'lasso', 'elasticnet')
            config_path: مسیر فایل تنظیمات
        """
        self.model_type = model_type
        self.model = None
        self.best_params = None
        self.feature_names = None
        
        # تنظیم logger
        self.logger = setup_logger(
            f'linear_model_{model_type}',
            log_file='outputs/logs/linear_model.log'
        )
        
        self.logger.info(f"✅ LinearSalaryModel ({model_type}) initialized")
    
    # ============================================
    # توابع آموزش مدل
    # ============================================
    
    def train(self, 
              X_train: pd.DataFrame, 
              y_train: pd.Series,
              tune_hyperparams: bool = False) -> Any:
        """
        📚 آموزش مدل
        
        پارامترها:
            X_train: ویژگی‌های آموزش
            y_train: هدف آموزش
            tune_hyperparams: تنظیم هایپرپارامترها
        
        بازگشت:
            model: مدل آموزش دیده
        """
        self.logger.info("🚀 شروع آموزش مدل...")
        self.feature_names = X_train.columns.tolist()
        
        if tune_hyperparams:
            self.model = self._train_with_tuning(X_train, y_train)
        else:
            self.model = self._train_default(X_train, y_train)
        
        self.logger.info(f"✅ مدل {self.model_type} با موفقیت آموزش دید")
        return self.model
    
    def _train_default(self, X_train: pd.DataFrame, y_train: pd.Series) -> Any:
        """
        📊 آموزش با پارامترهای پیش‌فرض
        """
        if self.model_type == 'linear':
            model = LinearRegression()
        
        elif self.model_type == 'ridge':
            model = Ridge(alpha=1.0)
        
        elif self.model_type == 'lasso':
            model = Lasso(alpha=1.0, max_iter=10000)
        
        elif self.model_type == 'elasticnet':
            from sklearn.linear_model import ElasticNet
            model = ElasticNet(alpha=1.0, l1_ratio=0.5, max_iter=10000)
        
        else:
            raise ValueError(f"مدل {self.model_type} پشتیبانی نمی‌شود")
        
        model.fit(X_train, y_train)
        
        # ذخیره ضرایب
        self.coefficients = dict(zip(self.feature_names, model.coef_))
        self.intercept = model.intercept_
        
        return model
    
    def _train_with_tuning(self, X_train: pd.DataFrame, y_train: pd.Series) -> Any:
        """
        🎛 آموزش با تنظیم هایپرپارامترها
        """
        if self.model_type == 'ridge':
            param_grid = {
                'alpha': [0.01, 0.1, 1.0, 10.0, 100.0]
            }
            model = Ridge()
        
        elif self.model_type == 'lasso':
            param_grid = {
                'alpha': [0.001, 0.01, 0.1, 1.0, 10.0]
            }
            model = Lasso(max_iter=10000)
        
        elif self.model_type == 'elasticnet':
            from sklearn.linear_model import ElasticNet
            param_grid = {
                'alpha': [0.01, 0.1, 1.0, 10.0],
                'l1_ratio': [0.1, 0.3, 0.5, 0.7, 0.9]
            }
            model = ElasticNet(max_iter=10000)
        
        else:
            return self._train_default(X_train, y_train)
        
        # Grid Search با Cross Validation
        grid_search = GridSearchCV(
            model, 
            param_grid, 
            cv=5, 
            scoring='neg_mean_squared_error',
            n_jobs=-1
        )
        
        grid_search.fit(X_train, y_train)
        
        self.best_params = grid_search.best_params_
        self.logger.info(f"✅ بهترین پارامترها: {self.best_params}")
        
        return grid_search.best_estimator_
    
    # ============================================
    # توابع پیش‌بینی
    # ============================================
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        🔮 پیش‌بینی حقوق
        
        پارامترها:
            X: ویژگی‌ها
        
        بازگشت:
            predictions: مقادیر پیش‌بینی شده
        """
        if self.model is None:
            raise ValueError("❌ مدل هنوز آموزش ندیده است!")
        
        return self.model.predict(X)
    
    # ============================================
    # توابع تحلیل ضرایب
    # ============================================
    
    def get_coefficients(self, top_n: int = 10) -> pd.DataFrame:
        """
        📊 دریافت ضرایب مدل
        
        پارامترها:
            top_n: تعداد ضرایب برتر
        
        بازگشت:
            coef_df: دیتافریم ضرایب
        """
        if self.model is None:
            raise ValueError("❌ مدل هنوز آموزش ندیده است!")
        
        # دریافت ضرایب
        if hasattr(self.model, 'coef_'):
            coefs = self.model.coef_
        else:
            coefs = self.model.feature_importances_
        
        # ساخت دیتافریم
        coef_df = pd.DataFrame({
            'feature': self.feature_names,
            'coefficient': coefs,
            'abs_coefficient': np.abs(coefs)
        })
        
        # مرتب‌سازی بر اساس قدر مطلق ضریب
        coef_df = coef_df.sort_values('abs_coefficient', ascending=False)
        
        # اضافه کردن درصد تاثیر
        total_impact = coef_df['abs_coefficient'].sum()
        coef_df['impact_percentage'] = (coef_df['abs_coefficient'] / total_impact * 100).round(2)
        
        # نام‌گذاری فارسی
        feature_names_mapping = {
            'age': 'سن',
            'years_experience': 'سال‌ها تجربه',
            'years_education': 'سال‌ها تحصیلات',
            'certifications_count': 'تعداد گواهینامه‌ها',
            'projects_completed': 'پروژه‌های انجام شده',
            'is_remote': 'دورکاری',
            'experience_squared': 'مجذور تجربه',
            'age_squared': 'مجذور سن',
            'experience_sqrt': 'جذر تجربه',
            'experience_education_interaction': 'تعامل تجربه و تحصیلات',
            'certs_experience_ratio': 'نسبت گواهینامه به تجربه',
            'projects_per_year': 'پروژه در سال',
            'company_size_value': 'اندازه شرکت',
            'education_value': 'سطح تحصیلات',
            'salary_per_experience': 'حقوق به ازای هر سال تجربه'
        }
        
        coef_df['feature_persian'] = coef_df['feature'].map(
            lambda x: next((v for k, v in feature_names_mapping.items() if k in x), x)
        )
        
        return coef_df.head(top_n)
    
    def interpret_coefficients(self) -> Dict[str, Any]:
        """
        📝 تفسیر ضرایب مدل
        
        بازگشت:
            interpretation: تفسیر ضرایب
        """
        coef_df = self.get_coefficients(20)
        
        interpretation = {
            'model_type': self.model_type,
            'intercept': self.intercept if hasattr(self, 'intercept') else 0,
            'top_positive': [],
            'top_negative': [],
            'insights': []
        }
        
        # ویژگی‌های با بیشترین تاثیر مثبت
        positive_coefs = coef_df[coef_df['coefficient'] > 0].head(5)
        for _, row in positive_coefs.iterrows():
            interpretation['top_positive'].append({
                'feature': row['feature_persian'],
                'coefficient': row['coefficient'],
                'impact': f"هر واحد افزایش در {row['feature_persian']}، حقوق را به میزان {row['coefficient']:,.0f} دلار افزایش می‌دهد"
            })
        
        # ویژگی‌های با بیشترین تاثیر منفی
        negative_coefs = coef_df[coef_df['coefficient'] < 0].head(5)
        for _, row in negative_coefs.iterrows():
            interpretation['top_negative'].append({
                'feature': row['feature_persian'],
                'coefficient': row['coefficient'],
                'impact': f"هر واحد افزایش در {row['feature_persian']}، حقوق را به میزان {abs(row['coefficient']):,.0f} دلار کاهش می‌دهد"
            })
        
        # بینش‌های کلی
        if 'years_experience' in coef_df['feature'].values:
            exp_coef = coef_df[coef_df['feature'] == 'years_experience']['coefficient'].values[0]
            interpretation['insights'].append(
                f"💰 هر سال تجربه اضافی به طور میانگین {exp_coef:,.0f} دلار به حقوق اضافه می‌کند"
            )
        
        if 'certifications_count' in coef_df['feature'].values:
            cert_coef = coef_df[coef_df['feature'] == 'certifications_count']['coefficient'].values[0]
            interpretation['insights'].append(
                f"📜 هر گواهینامه حرفه‌ای {cert_coef:,.0f} دلار به حقوق اضافه می‌کند"
            )
        
        return interpretation
    
    # ============================================
    # ذخیره و بارگذاری مدل
    # ============================================
    
    def save(self, path: Optional[str] = None) -> str:
        """
        💾 ذخیره مدل
        
        پارامترها:
            path: مسیر ذخیره
        
        بازگشت:
            save_path: مسیر فایل ذخیره شده
        """
        metadata = {
            'model_type': self.model_type,
            'feature_names': self.feature_names,
            'best_params': self.best_params,
            'coefficients': self.coefficients if hasattr(self, 'coefficients') else None,
            'intercept': self.intercept if hasattr(self, 'intercept') else None
        }
        
        save_path = save_model(self.model, f"linear_{self.model_type}", metadata)
        self.logger.info(f"💾 مدل در {save_path} ذخیره شد")
        
        return save_path
    
    def load(self, path: str):
        """
        📂 بارگذاری مدل
        
        پارامترها:
            path: مسیر فایل مدل
        """
        import joblib
        self.model = joblib.load(path)
        self.logger.info(f"📂 مدل از {path} بارگذاری شد")