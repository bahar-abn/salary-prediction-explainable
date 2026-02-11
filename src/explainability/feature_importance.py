"""
📊 ماژول محاسبه اهمیت ویژگی‌ها
این ماژول شامل روش‌های مختلف محاسبه اهمیت ویژگی‌ها است
"""

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from typing import Dict, List, Tuple, Optional, Any
import logging

from src.utils import setup_logger

class FeatureImportanceAnalyzer:
    """
    🎯 کلاس تحلیل اهمیت ویژگی‌ها
    
    این کلاس شامل روش‌های مختلف برای محاسبه اهمیت ویژگی‌ها است:
    - اهمیت داخلی مدل (Model-specific)
    - اهمیت جایگشت (Permutation Importance)
    - ضرایب مدل خطی
    - تحلیل همبستگی
    """
    
    def __init__(self, model, X_train: pd.DataFrame, y_train: pd.Series, feature_names: Optional[List[str]] = None):
        """
        🏗 سازنده کلاس
        """
        self.model = model
        self.X_train = X_train
        self.y_train = y_train
        self.feature_names = feature_names or X_train.columns.tolist()
        
        self.logger = setup_logger(
            'feature_importance',
            log_file='outputs/logs/feature_importance.log'
        )
        
        self.logger.info("✅ FeatureImportanceAnalyzer initialized")
    
    # ============================================
    # اهمیت داخلی مدل
    # ============================================
    
    def get_model_importance(self) -> pd.DataFrame:
        """
        📊 دریافت اهمیت ویژگی از خود مدل
        
        برای مدل‌های:
        - Random Forest: feature_importances_
        - XGBoost: feature_importances_
        - Linear: coef_
        """
        importance_dict = {}
        
        if hasattr(self.model, 'feature_importances_'):
            # مدل‌های درختی
            importance_dict = dict(zip(
                self.feature_names,
                self.model.feature_importances_
            ))
            method = "Feature Importances (Tree-based)"
        
        elif hasattr(self.model, 'coef_'):
            # مدل‌های خطی
            coefs = self.model.coef_
            if len(coefs.shape) > 1:
                coefs = coefs[0]
            importance_dict = dict(zip(
                self.feature_names,
                np.abs(coefs)
            ))
            method = "Absolute Coefficients (Linear)"
        
        elif hasattr(self.model, 'get_booster'):
            # XGBoost
            importance_dict = self.model.get_booster().get_score(importance_type='gain')
            method = "XGBoost Gain Importance"
        
        else:
            raise ValueError("❌ مدل فاقد ویژگی importance است")
        
        # ساخت دیتافریم
        importance_df = pd.DataFrame([
            {'feature': k, 'importance': v} 
            for k, v in importance_dict.items()
        ])
        
        importance_df['method'] = method
        
        # نرمال‌سازی
        importance_df['importance_normalized'] = (
            importance_df['importance'] / importance_df['importance'].sum()
        )
        
        importance_df['importance_percentage'] = (
            importance_df['importance_normalized'] * 100
        ).round(2)
        
        return importance_df.sort_values('importance', ascending=False)
    
    # ============================================
    # اهمیت جایگشت
    # ============================================
    
    def get_permutation_importance(self, 
                                  X_val: pd.DataFrame, 
                                  y_val: pd.Series,
                                  n_repeats: int = 10,
                                  scoring: str = 'neg_mean_squared_error') -> pd.DataFrame:
        """
        🔄 محاسبه اهمیت جایگشت
        
        این روش با بهم زدن تصادفی هر ویژگی و اندازه‌گیری کاهش عملکرد مدل،
        اهمیت ویژگی را محاسبه می‌کند
        
        پارامترها:
            X_val: داده‌های اعتبارسنجی
            y_val: هدف اعتبارسنجی
            n_repeats: تعداد تکرار برای هر ویژگی
            scoring: معیار ارزیابی
        """
        self.logger.info("🚀 محاسبه Permutation Importance...")
        
        result = permutation_importance(
            self.model, X_val, y_val,
            n_repeats=n_repeats,
            scoring=scoring,
            n_jobs=-1,
            random_state=42
        )
        
        importance_df = pd.DataFrame({
            'feature': self.feature_names,
            'importance': result.importances_mean,
            'importance_std': result.importances_std,
            'method': 'Permutation Importance'
        })
        
        # نرمال‌سازی
        importance_df['importance_normalized'] = (
            np.abs(importance_df['importance']) / np.abs(importance_df['importance']).sum()
        )
        
        importance_df['importance_percentage'] = (
            importance_df['importance_normalized'] * 100
        ).round(2)
        
        self.logger.info("✅ Permutation Importance محاسبه شد")
        
        return importance_df.sort_values('importance', ascending=False)
    
    # ============================================
    # تحلیل همبستگی
    # ============================================
    
    def get_correlation_importance(self) -> pd.DataFrame:
        """
        📈 محاسبه اهمیت بر اساس همبستگی با هدف
        """
        correlations = []
        
        for feature in self.feature_names:
            corr = self.X_train[feature].corr(self.y_train)
            correlations.append({
                'feature': feature,
                'importance': abs(corr) if not pd.isna(corr) else 0,
                'correlation': corr if not pd.isna(corr) else 0,
                'method': 'Correlation with Target'
            })
        
        importance_df = pd.DataFrame(correlations)
        
        importance_df['importance_percentage'] = (
            importance_df['importance'] / importance_df['importance'].sum() * 100
        ).round(2)
        
        return importance_df.sort_values('importance', ascending=False)
    
    # ============================================
    # اهمیت ترکیبی
    # ============================================
    
    def get_ensemble_importance(self, 
                               X_val: pd.DataFrame, 
                               y_val: pd.Series,
                               weights: Dict[str, float] = None) -> pd.DataFrame:
        """
        🤝 محاسبه اهمیت ترکیبی از چند روش
        
        پارامترها:
            X_val: داده‌های اعتبارسنجی
            y_val: هدف اعتبارسنجی
            weights: وزن هر روش
        """
        if weights is None:
            weights = {
                'model': 0.4,
                'permutation': 0.4,
                'correlation': 0.2
            }
        
        # محاسبه اهمیت با روش‌های مختلف
        model_imp = self.get_model_importance()
        perm_imp = self.get_permutation_importance(X_val, y_val)
        corr_imp = self.get_correlation_importance()
        
        # ترکیب نتایج
        ensemble_scores = []
        
        for feature in self.feature_names:
            score = 0
            
            # اهمیت مدل
            model_score = model_imp[model_imp['feature'] == feature]['importance_normalized'].values
            if len(model_score) > 0:
                score += model_score[0] * weights['model']
            
            # اهمیت جایگشت
            perm_score = perm_imp[perm_imp['feature'] == feature]['importance_normalized'].values
            if len(perm_score) > 0:
                score += perm_score[0] * weights['permutation']
            
            # اهمیت همبستگی
            corr_score = corr_imp[corr_imp['feature'] == feature]['importance_normalized'].values
            if len(corr_score) > 0:
                score += corr_score[0] * weights['correlation']
            
            ensemble_scores.append({
                'feature': feature,
                'importance': score,
                'method': 'Ensemble Importance'
            })
        
        ensemble_df = pd.DataFrame(ensemble_scores)
        ensemble_df['importance_percentage'] = (
            ensemble_df['importance'] / ensemble_df['importance'].sum() * 100
        ).round(2)
        
        return ensemble_df.sort_values('importance', ascending=False)
    
    # ============================================
    # تحلیل حذف ویژگی
    # ============================================
    
    def get_importance_by_removal(self, 
                                 X_val: pd.DataFrame, 
                                 y_val: pd.Series,
                                 metric: str = 'r2') -> pd.DataFrame:
        """
        ❌ محاسبه اهمیت با حذف تدریجی ویژگی‌ها
        
        این روش نشان می‌دهد که با حذف هر ویژگی، عملکرد مدل چقدر کاهش می‌یابد
        """
        from sklearn.metrics import r2_score, mean_squared_error
        
        # عملکرد مدل با تمام ویژگی‌ها
        y_pred_full = self.model.predict(X_val)
        
        if metric == 'r2':
            base_score = r2_score(y_val, y_pred_full)
        else:
            base_score = -mean_squared_error(y_val, y_pred_full)
        
        importance_scores = []
        
        for feature in self.feature_names:
            # حذف ویژگی
            X_val_dropped = X_val.drop(columns=[feature])
            
            # آموزش مدل جدید
            if hasattr(self.model, 'fit'):
                from sklearn.ensemble import RandomForestRegressor
                temp_model = RandomForestRegressor(n_estimators=50, random_state=42)
                temp_model.fit(self.X_train.drop(columns=[feature]), self.y_train)
                y_pred = temp_model.predict(X_val_dropped)
            else:
                # اگر مدل قابل آموزش مجدد نیست، از جایگشت استفاده کن
                X_val_permuted = X_val.copy()
                X_val_permuted[feature] = np.random.permutation(X_val_permuted[feature])
                y_pred = self.model.predict(X_val_permuted)
            
            # محاسبه کاهش عملکرد
            if metric == 'r2':
                score = r2_score(y_val, y_pred)
                importance = base_score - score
            else:
                score = -mean_squared_error(y_val, y_pred)
                importance = base_score - score
            
            importance_scores.append({
                'feature': feature,
                'importance': max(0, importance),
                'score_without': score,
                'score_with': base_score,
                'method': 'Removal Importance'
            })
        
        importance_df = pd.DataFrame(importance_scores)
        importance_df['importance_percentage'] = (
            importance_df['importance'] / importance_df['importance'].sum() * 100
        ).round(2)
        
        return importance_df.sort_values('importance', ascending=False)
    
    # ============================================
    # گزارش کامل اهمیت
    # ============================================
    
    def generate_full_report(self, 
                            X_val: pd.DataFrame, 
                            y_val: pd.Series,
                            top_n: int = 15) -> Dict[str, Any]:
        """
        📋 گزارش کامل اهمیت ویژگی‌ها
        """
        report = {
            'model_importance': self.get_model_importance().head(top_n).to_dict('records'),
            'permutation_importance': self.get_permutation_importance(X_val, y_val).head(top_n).to_dict('records'),
            'correlation_importance': self.get_correlation_importance().head(top_n).to_dict('records'),
            'ensemble_importance': self.get_ensemble_importance(X_val, y_val).head(top_n).to_dict('records'),
            'summary': self._generate_summary(X_val, y_val)
        }
        
        return report
    
    def _generate_summary(self, X_val: pd.DataFrame, y_val: pd.Series) -> Dict[str, Any]:
        """
        📝 خلاصه تحلیل اهمیت
        """
        ensemble_imp = self.get_ensemble_importance(X_val, y_val)
        top_features = ensemble_imp.head(5)['feature'].tolist()
        
        # محاسبه آمار
        stats = {
            'top_5_features': top_features,
            'top_1_feature': ensemble_imp.iloc[0]['feature'],
            'top_1_importance': ensemble_imp.iloc[0]['importance_percentage'],
            'cumulative_top_5': ensemble_imp.head(5)['importance_percentage'].sum(),
            'num_important_features': len(ensemble_imp[ensemble_imp['importance_percentage'] > 1])
        }
        
        # بینش‌ها
        insights = []
        
        if 'years_experience' in top_features[:3]:
            insights.append("💰 سال‌ها تجربه مهم‌ترین عامل در تعیین حقوق است")
        
        if 'education_value' in top_features[:3]:
            insights.append("🎓 سطح تحصیلات تاثیر بسیار زیادی بر حقوق دارد")
        
        if 'certifications_count' in top_features[:5]:
            insights.append("📜 گواهینامه‌های حرفه‌ای ارزش افزوده قابل توجهی دارند")
        
        if 'is_remote' in top_features[:5]:
            insights.append("🏠 دورکاری باعث کاهش جزئی در حقوق می‌شود")
        
        stats['insights'] = insights
        
        return stats