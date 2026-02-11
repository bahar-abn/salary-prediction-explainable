"""
🌳 مدل جنگل تصادفی برای پیش‌بینی حقوق
این ماژول شامل پیاده‌سازی، آموزش و ارزیابی مدل Random Forest است
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from typing import Dict, List, Tuple, Optional, Any
import logging

from src.utils import setup_logger, save_model

class RandomForestSalaryModel:
    """
    🎯 کلاس مدل جنگل تصادفی برای پیش‌بینی حقوق
    
    این مدل برای مسائل رگرسیون با داده‌های غیرخطی مناسب است
    و قابلیت محاسبه اهمیت ویژگی‌ها را دارد
    """
    
    def __init__(self, config_path: Optional[str] = None):
        """
        🏗 سازنده کلاس
        """
        self.model = None
        self.feature_names = None
        self.feature_importances = None
        self.best_params = None
        
        # تنظیم logger
        self.logger = setup_logger(
            'random_forest',
            log_file='outputs/logs/random_forest.log'
        )
        
        self.logger.info("✅ RandomForestSalaryModel initialized")
    
    # ============================================
    # توابع آموزش مدل
    # ============================================
    
    def train(self, 
              X_train: pd.DataFrame, 
              y_train: pd.Series,
              tune_hyperparams: bool = True,
              tune_method: str = 'grid') -> Any:
        """
        📚 آموزش مدل جنگل تصادفی
        
        پارامترها:
            X_train: ویژگی‌های آموزش
            y_train: هدف آموزش
            tune_hyperparams: تنظیم هایپرپارامترها
            tune_method: روش تنظیم ('grid' یا 'random')
        
        بازگشت:
            model: مدل آموزش دیده
        """
        self.logger.info("🚀 شروع آموزش مدل جنگل تصادفی...")
        self.feature_names = X_train.columns.tolist()
        
        if tune_hyperparams:
            self.model = self._train_with_tuning(X_train, y_train, tune_method)
        else:
            self.model = self._train_default(X_train, y_train)
        
        # محاسبه اهمیت ویژگی‌ها
        self.feature_importances = dict(zip(
            self.feature_names,
            self.model.feature_importances_
        ))
        
        self.logger.info("✅ مدل جنگل تصادفی با موفقیت آموزش دید")
        return self.model
    
    def _train_default(self, X_train: pd.DataFrame, y_train: pd.Series) -> RandomForestRegressor:
        """
        📊 آموزش با پارامترهای پیش‌فرض
        """
        model = RandomForestRegressor(
            n_estimators=100,
            max_depth=15,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        )
        
        model.fit(X_train, y_train)
        return model
    
    def _train_with_tuning(self, 
                          X_train: pd.DataFrame, 
                          y_train: pd.Series,
                          method: str = 'grid') -> RandomForestRegressor:
        """
        🎛 آموزش با تنظیم هایپرپارامترها
        """
        # تعریف فضای جستجوی هایپرپارامترها
        param_grid = {
            'n_estimators': [50, 100, 200],
            'max_depth': [10, 15, 20, 25, None],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4],
            'max_features': ['sqrt', 'log2', None]
        }
        
        if method == 'grid':
            # Grid Search
            grid_search = GridSearchCV(
                RandomForestRegressor(random_state=42, n_jobs=-1),
                param_grid,
                cv=5,
                scoring='neg_mean_squared_error',
                n_jobs=-1,
                verbose=1
            )
            
            grid_search.fit(X_train, y_train)
            self.best_params = grid_search.best_params_
            self.logger.info(f"✅ بهترین پارامترها (Grid Search): {self.best_params}")
            
            return grid_search.best_estimator_
        
        else:
            # Random Search
            random_search = RandomizedSearchCV(
                RandomForestRegressor(random_state=42, n_jobs=-1),
                param_grid,
                n_iter=20,
                cv=5,
                scoring='neg_mean_squared_error',
                n_jobs=-1,
                verbose=1,
                random_state=42
            )
            
            random_search.fit(X_train, y_train)
            self.best_params = random_search.best_params_
            self.logger.info(f"✅ بهترین پارامترها (Random Search): {self.best_params}")
            
            return random_search.best_estimator_
    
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
    
    def predict_with_confidence(self, X: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """
        🎲 پیش‌بینی با فاصله اطمینان
        
        پارامترها:
            X: ویژگی‌ها
        
        بازگشت:
            predictions: مقادیر پیش‌بینی شده
            std_dev: انحراف معیار پیش‌بینی‌ها
        """
        if self.model is None:
            raise ValueError("❌ مدل هنوز آموزش ندیده است!")
        
        # پیش‌بینی تمام درخت‌ها
        predictions = []
        for estimator in self.model.estimators_:
            predictions.append(estimator.predict(X))
        
        predictions = np.array(predictions)
        
        # میانگین و انحراف معیار
        mean_predictions = np.mean(predictions, axis=0)
        std_predictions = np.std(predictions, axis=0)
        
        return mean_predictions, std_predictions
    
    # ============================================
    # توابع اهمیت ویژگی
    # ============================================
    
    def get_feature_importance(self, top_n: int = 15) -> pd.DataFrame:
        """
        📊 دریافت اهمیت ویژگی‌ها
        
        پارامترها:
            top_n: تعداد ویژگی‌های برتر
        
        بازگشت:
            importance_df: دیتافریم اهمیت ویژگی‌ها
        """
        if self.feature_importances is None:
            raise ValueError("❌ مدل هنوز آموزش ندیده است!")
        
        # ساخت دیتافریم
        importance_df = pd.DataFrame({
            'feature': list(self.feature_importances.keys()),
            'importance': list(self.feature_importances.values())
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
    
    def plot_feature_importance(self, top_n: int = 15) -> Dict[str, Any]:
        """
        📈 رسم نمودار اهمیت ویژگی‌ها
        
        پارامترها:
            top_n: تعداد ویژگی‌های برتر
        
        بازگشت:
            plot_data: داده‌های نمودار
        """
        importance_df = self.get_feature_importance(top_n)
        
        plot_data = {
            'features': importance_df['feature_persian'].tolist(),
            'importance': importance_df['importance_percentage'].tolist(),
            'cumulative': importance_df['cumulative_importance'].tolist()
        }
        
        return plot_data
    
    # ============================================
    # تحلیل درختان
    # ============================================
    
    def get_tree_depth_stats(self) -> Dict[str, float]:
        """
        🌳 آمار عمق درختان
        
        بازگشت:
            depth_stats: آمار عمق درختان
        """
        if self.model is None:
            raise ValueError("❌ مدل هنوز آموزش ندیده است!")
        
        depths = [tree.tree_.max_depth for tree in self.model.estimators_]
        
        return {
            'mean_depth': np.mean(depths),
            'min_depth': np.min(depths),
            'max_depth': np.max(depths),
            'std_depth': np.std(depths)
        }
    
    # ============================================
    # ذخیره و بارگذاری
    # ============================================
    
    def save(self, path: Optional[str] = None) -> str:
        """
        💾 ذخیره مدل
        """
        metadata = {
            'model_type': 'random_forest',
            'feature_names': self.feature_names,
            'best_params': self.best_params,
            'n_estimators': self.model.n_estimators if self.model else None,
            'feature_importance': self.feature_importances
        }
        
        save_path = save_model(self.model, "random_forest", metadata)
        self.logger.info(f"💾 مدل در {save_path} ذخیره شد")
        
        return save_path