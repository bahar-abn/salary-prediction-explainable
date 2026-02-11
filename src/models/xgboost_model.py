"""
⚡ مدل XGBoost برای پیش‌بینی حقوق
این ماژول شامل پیاده‌سازی، آموزش و ارزیابی مدل XGBoost است
"""

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from typing import Dict, List, Tuple, Optional, Any
import logging

from src.utils import setup_logger, save_model

class XGBoostSalaryModel:
    """
    🎯 کلاس مدل XGBoost برای پیش‌بینی حقوق
    
    XGBoost یک الگوریتم پیشرفته Gradient Boosting است که:
    - دقت بسیار بالایی دارد
    - با داده‌های غیرخطی و تعاملات پیچیده به خوبی کار می‌کند
    - قابلیت محاسبه اهمیت ویژگی را دارد
    - سرعت آموزش بالایی دارد
    """
    
    def __init__(self, config_path: Optional[str] = None):
        """
        🏗 سازنده کلاس
        """
        self.model = None
        self.feature_names = None
        self.feature_importances = None
        self.best_params = None
        self.evals_result = None
        
        # تنظیم logger
        self.logger = setup_logger(
            'xgboost',
            log_file='outputs/logs/xgboost.log'
        )
        
        self.logger.info("✅ XGBoostSalaryModel initialized")
    
    # ============================================
    # توابع آموزش مدل
    # ============================================
    
    def train(self, 
              X_train: pd.DataFrame, 
              y_train: pd.Series,
              X_val: Optional[pd.DataFrame] = None,
              y_val: Optional[pd.Series] = None,
              tune_hyperparams: bool = True,
              early_stopping_rounds: int = 10) -> Any:
        """
        📚 آموزش مدل XGBoost
        
        پارامترها:
            X_train: ویژگی‌های آموزش
            y_train: هدف آموزش
            X_val: ویژگی‌های اعتبارسنجی
            y_val: هدف اعتبارسنجی
            tune_hyperparams: تنظیم هایپرپارامترها
            early_stopping_rounds: توقف زودهنگام
        
        بازگشت:
            model: مدل آموزش دیده
        """
        self.logger.info("🚀 شروع آموزش مدل XGBoost...")
        self.feature_names = X_train.columns.tolist()
        
        if tune_hyperparams:
            self.model = self._train_with_tuning(X_train, y_train)
        else:
            self.model = self._train_default(X_train, y_train, X_val, y_val, early_stopping_rounds)
        
        # محاسبه اهمیت ویژگی‌ها
        self.feature_importances = dict(zip(
            self.feature_names,
            self.model.feature_importances_
        ))
        
        self.logger.info("✅ مدل XGBoost با موفقیت آموزش دید")
        return self.model
    
    def _train_default(self, 
                      X_train: pd.DataFrame, 
                      y_train: pd.Series,
                      X_val: Optional[pd.DataFrame] = None,
                      y_val: Optional[pd.Series] = None,
                      early_stopping_rounds: int = 10) -> xgb.XGBRegressor:
        """
        📊 آموزش با پارامترهای پیش‌فرض
        """
        model = xgb.XGBRegressor(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=-1
        )
        
        if X_val is not None and y_val is not None:
            # آموزش با Early Stopping
            eval_set = [(X_train, y_train), (X_val, y_val)]
            model.fit(
                X_train, y_train,
                eval_set=eval_set,
                early_stopping_rounds=early_stopping_rounds,
                verbose=False
            )
            self.evals_result = model.evals_result()
        else:
            model.fit(X_train, y_train)
        
        return model
    
    def _train_with_tuning(self, X_train: pd.DataFrame, y_train: pd.Series) -> xgb.XGBRegressor:
        """
        🎛 آموزش با تنظیم هایپرپارامترها
        """
        # تعریف فضای جستجوی هایپرپارامترها
        param_grid = {
            'n_estimators': [50, 100, 200],
            'max_depth': [3, 5, 7, 9],
            'learning_rate': [0.01, 0.05, 0.1, 0.2],
            'subsample': [0.6, 0.8, 1.0],
            'colsample_bytree': [0.6, 0.8, 1.0],
            'min_child_weight': [1, 3, 5]
        }
        
        # Randomized Search
        random_search = RandomizedSearchCV(
            xgb.XGBRegressor(random_state=42, n_jobs=-1),
            param_grid,
            n_iter=30,
            cv=5,
            scoring='neg_mean_squared_error',
            n_jobs=-1,
            verbose=1,
            random_state=42
        )
        
        random_search.fit(X_train, y_train)
        self.best_params = random_search.best_params_
        self.logger.info(f"✅ بهترین پارامترها: {self.best_params}")
        
        return random_search.best_estimator_
    
    # ============================================
    # توابع پیش‌بینی
    # ============================================
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        🔮 پیش‌بینی حقوق
        """
        if self.model is None:
            raise ValueError("❌ مدل هنوز آموزش ندیده است!")
        
        return self.model.predict(X)
    
    # ============================================
    # توابع اهمیت ویژگی
    # ============================================
    
    def get_feature_importance(self, top_n: int = 15, importance_type: str = 'gain') -> pd.DataFrame:
        """
        📊 دریافت اهمیت ویژگی‌ها
        
        پارامترها:
            top_n: تعداد ویژگی‌های برتر
            importance_type: نوع اهمیت ('weight', 'gain', 'cover', 'total_gain', 'total_cover')
        
        بازگشت:
            importance_df: دیتافریم اهمیت ویژگی‌ها
        """
        if self.model is None:
            raise ValueError("❌ مدل هنوز آموزش ندیده است!")
        
        # دریافت اهمیت از مدل
        importance_dict = self.model.get_booster().get_score(importance_type=importance_type)
        
        # تبدیل به دیتافریم
        importance_df = pd.DataFrame([
            {'feature': k, 'importance': v} 
            for k, v in importance_dict.items()
        ])
        
        if importance_df.empty:
            # اگر importance_dict خالی بود، از feature_importances_ استفاده کن
            importance_df = pd.DataFrame({
                'feature': self.feature_names,
                'importance': self.model.feature_importances_
            })
        
        # مرتب‌سازی
        importance_df = importance_df.sort_values('importance', ascending=False)
        
        # درصد اهمیت
        total_importance = importance_df['importance'].sum()
        importance_df['importance_percentage'] = (importance_df['importance'] / total_importance * 100).round(2)
        
        # اهمیت تجمعی
        importance_df['cumulative_importance'] = importance_df['importance_percentage'].cumsum()
        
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
        
        importance_df['feature_persian'] = importance_df['feature'].map(
            lambda x: next((v for k, v in feature_names_mapping.items() if k in x), x)
        )
        
        return importance_df.head(top_n)
    
    # ============================================
    # تحلیل منحنی یادگیری
    # ============================================
    
    def get_learning_curves(self) -> Dict[str, List[float]]:
        """
        📈 دریافت منحنی‌های یادگیری
        
        بازگشت:
            curves: منحنی‌های خطای آموزش و اعتبارسنجی
        """
        if self.evals_result is None:
            raise ValueError("❌ مدل با Early Stopping آموزش ندیده است!")
        
        return {
            'train_rmse': self.evals_result['validation_0']['rmse'],
            'val_rmse': self.evals_result['validation_1']['rmse']
        }
    
    # ============================================
    # ذخیره و بارگذاری
    # ============================================
    
    def save(self, path: Optional[str] = None) -> str:
        """
        💾 ذخیره مدل
        """
        metadata = {
            'model_type': 'xgboost',
            'feature_names': self.feature_names,
            'best_params': self.best_params,
            'feature_importance': self.feature_importances
        }
        
        save_path = save_model(self.model, "xgboost", metadata)
        self.logger.info(f"💾 مدل در {save_path} ذخیره شد")
        
        return save_path
    
    def save_as_json(self, path: str):
        """
        📄 ذخیره مدل به فرمت JSON
        """
        if self.model is None:
            raise ValueError("❌ مدل هنوز آموزش ندیده است!")
        
        self.model.save_model(path)
        self.logger.info(f"💾 مدل JSON در {path} ذخیره شد")