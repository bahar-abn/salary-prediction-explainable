"""
🔍 ماژول تحلیل SHAP برای توضیح‌پذیری مدل
این ماژول شامل توابع محاسبه و مصورسازی مقادیر SHAP است
"""

import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple, Optional, Any
import logging

from src.utils import setup_logger

class SHAPExplainer:
    """
    🎯 کلاس تحلیل SHAP برای توضیح پیش‌بینی‌های مدل
    
    SHAP (SHapley Additive exPlanations) یک روش قدرتمند برای:
    - محاسبه سهم هر ویژگی در پیش‌بینی
    - تفسیر محلی (هر نمونه)
    - تفسیر سراسری (کل مدل)
    - شناسایی تعاملات بین ویژگی‌ها
    """
    
    def __init__(self, model, X_train: pd.DataFrame, feature_names: Optional[List[str]] = None):
        """
        🏗 سازنده کلاس
        
        پارامترها:
            model: مدل آموزش دیده
            X_train: داده‌های آموزش برای محاسبه مقادیر پایه
            feature_names: نام ویژگی‌ها
        """
        self.model = model
        self.X_train = X_train
        self.feature_names = feature_names or X_train.columns.tolist()
        self.explainer = None
        self.shap_values = None
        
        # تنظیم logger
        self.logger = setup_logger(
            'shap_explainer',
            log_file='outputs/logs/shap_explainer.log'
        )
        
        self.logger.info("✅ SHAPExplainer initialized")
    
    # ============================================
    # ایجاد Explainer
    # ============================================
    
    def create_explainer(self, method: str = 'tree') -> Any:
        """
        🔧 ایجاد SHAP Explainer بر اساس نوع مدل
        
        پارامترها:
            method: روش توضیح‌دهنده ('tree', 'kernel', 'linear')
        
        بازگشت:
            explainer: شیء SHAP Explainer
        """
        self.logger.info(f"🚀 ایجاد SHAP Explainer با روش {method}...")
        
        if method == 'tree':
            # برای مدل‌های درختی (Random Forest, XGBoost)
            self.explainer = shap.TreeExplainer(self.model)
        
        elif method == 'kernel':
            # برای هر مدلی (کندتر اما عمومی)
            self.explainer = shap.KernelExplainer(
                self.model.predict, 
                self.X_train.sample(n=min(100, len(self.X_train)), random_state=42)
            )
        
        elif method == 'linear':
            # برای مدل‌های خطی
            self.explainer = shap.LinearExplainer(self.model, self.X_train)
        
        else:
            raise ValueError(f"❌ روش {method} پشتیبانی نمی‌شود")
        
        self.logger.info("✅ SHAP Explainer ایجاد شد")
        return self.explainer
    
    # ============================================
    # محاسبه مقادیر SHAP
    # ============================================
    
    def compute_shap_values(self, X: Optional[pd.DataFrame] = None, n_samples: int = 100) -> np.ndarray:
        """
        📊 محاسبه مقادیر SHAP
        
        پارامترها:
            X: داده‌های مورد نظر
            n_samples: تعداد نمونه برای محاسبه
        
        بازگشت:
            shap_values: مقادیر SHAP
        """
        if self.explainer is None:
            self.create_explainer()
        
        if X is None:
            X = self.X_train.sample(n=min(n_samples, len(self.X_train)), random_state=42)
        
        self.logger.info(f"🚀 محاسبه مقادیر SHAP برای {len(X)} نمونه...")
        
        # محاسبه مقادیر SHAP
        if isinstance(self.explainer, shap.TreeExplainer):
            self.shap_values = self.explainer.shap_values(X)
        else:
            self.shap_values = self.explainer.shap_values(X)
        
        self.logger.info("✅ مقادیر SHAP محاسبه شد")
        
        return self.shap_values
    
    # ============================================
    # نمودارهای SHAP
    # ============================================
    
    def plot_summary(self, X: Optional[pd.DataFrame] = None, max_display: int = 15) -> Dict[str, Any]:
        """
        📈 نمودار خلاصه SHAP
        
        این نمودار نشان می‌دهد:
        - کدام ویژگی‌ها مهم‌تر هستند
        - تاثیر هر ویژگی (مثبت/منفی)
        - توزیع مقادیر SHAP
        
        بازگشت:
            summary_data: داده‌های نمودار خلاصه
        """
        if self.shap_values is None:
            self.compute_shap_values(X)
        
        # محاسبه میانگین قدر مطلق مقادیر SHAP
        shap_importance = np.abs(self.shap_values).mean(axis=0)
        
        # مرتب‌سازی بر اساس اهمیت
        feature_importance = pd.DataFrame({
            'feature': self.feature_names,
            'importance': shap_importance
        }).sort_values('importance', ascending=False).head(max_display)
        
        # تشخیص جهت تاثیر
        shap_direction = []
        for i, feature in enumerate(feature_importance['feature']):
            idx = self.feature_names.index(feature)
            mean_shap = np.mean(self.shap_values[:, idx])
            direction = 'مثبت' if mean_shap > 0 else 'منفی'
            shap_direction.append(direction)
        
        feature_importance['direction'] = shap_direction
        
        summary_data = {
            'features': feature_importance['feature'].tolist(),
            'importance': feature_importance['importance'].tolist(),
            'direction': feature_importance['direction'].tolist()
        }
        
        return summary_data
    
    def plot_waterfall(self, instance_idx: int, X: pd.DataFrame, max_display: int = 10) -> Dict[str, Any]:
        """
        💧 نمودار Waterfall برای یک نمونه خاص
        
        این نمودار نشان می‌دهد:
        - مقدار پایه (Expected Value)
        - سهم هر ویژگی در پیش‌بینی نهایی
        - چرا مدل این پیش‌بینی را کرده است
        
        پارامترها:
            instance_idx: ایندکس نمونه
            X: داده‌ها
            max_display: تعداد ویژگی‌های نمایش داده شده
        
        بازگشت:
            waterfall_data: داده‌های نمودار waterfall
        """
        if self.shap_values is None:
            self.compute_shap_values(X)
        
        # مقدار پایه
        expected_value = self.explainer.expected_value
        if isinstance(expected_value, np.ndarray):
            expected_value = expected_value[0]
        
        # مقادیر SHAP برای نمونه مورد نظر
        shap_instance = self.shap_values[instance_idx]
        
        # مرتب‌سازی بر اساس قدر مطلق
        importance_idx = np.argsort(np.abs(shap_instance))[::-1][:max_display]
        
        # ساخت داده‌های waterfall
        waterfall_data = {
            'expected_value': float(expected_value),
            'prediction': float(self.model.predict(X.iloc[[instance_idx]])[0]),
            'features': [],
            'shap_values': [],
            'feature_values': []
        }
        
        for idx in importance_idx:
            waterfall_data['features'].append(self.feature_names[idx])
            waterfall_data['shap_values'].append(float(shap_instance[idx]))
            waterfall_data['feature_values'].append(str(X.iloc[instance_idx, idx]))
        
        return waterfall_data
    
    def plot_dependence(self, feature: str, X: pd.DataFrame, interaction_feature: Optional[str] = None) -> Dict[str, Any]:
        """
        🔗 نمودار وابستگی SHAP
        
        این نمودار نشان می‌دهد:
        - چگونه مقدار یک ویژگی بر پیش‌بینی تاثیر می‌گذارد
        - تعامل با ویژگی‌های دیگر
        
        پارامترها:
            feature: ویژگی مورد نظر
            X: داده‌ها
            interaction_feature: ویژگی تعاملی
        
        بازگشت:
            dependence_data: داده‌های نمودار وابستگی
        """
        if self.shap_values is None:
            self.compute_shap_values(X)
        
        feature_idx = self.feature_names.index(feature)
        
        dependence_data = {
            'feature': feature,
            'feature_values': X[feature].tolist(),
            'shap_values': self.shap_values[:, feature_idx].tolist()
        }
        
        if interaction_feature and interaction_feature in self.feature_names:
            interaction_idx = self.feature_names.index(interaction_feature)
            dependence_data['interaction_values'] = X[interaction_feature].tolist()
            dependence_data['interaction_feature'] = interaction_feature
        
        return dependence_data
    
    # ============================================
    # تحلیل تعاملات
    # ============================================
    
    def get_feature_interactions(self, top_n: int = 10) -> pd.DataFrame:
        """
        🤝 شناسایی تعاملات بین ویژگی‌ها
        
        بازگشت:
            interactions: دیتافریم تعاملات
        """
        if self.shap_values is None:
            self.compute_shap_values()
        
        # محاسبه ماتریس تعاملات
        if isinstance(self.explainer, shap.TreeExplainer):
            shap_interaction = self.explainer.shap_interaction_values(self.X_train[:100])
            
            if isinstance(shap_interaction, list):
                shap_interaction = shap_interaction[0]
            
            # محاسبه میانگین قدر مطلق تعاملات
            interaction_matrix = np.abs(shap_interaction).mean(axis=0)
            
            # یافتن بزرگترین تعاملات
            interactions = []
            for i in range(len(self.feature_names)):
                for j in range(i+1, len(self.feature_names)):
                    if interaction_matrix[i, j] > 0:
                        interactions.append({
                            'feature1': self.feature_names[i],
                            'feature2': self.feature_names[j],
                            'interaction_strength': interaction_matrix[i, j]
                        })
            
            interactions_df = pd.DataFrame(interactions)
            interactions_df = interactions_df.sort_values('interaction_strength', ascending=False).head(top_n)
            
            return interactions_df
        
        return pd.DataFrame()
    
    # ============================================
    # تفسیر محلی
    # ============================================
    
    def explain_prediction(self, instance: pd.DataFrame) -> Dict[str, Any]:
        """
        🎯 توضیح یک پیش‌بینی خاص
        
        پارامترها:
            instance: یک نمونه داده
        
        بازگشت:
            explanation: توضیح کامل پیش‌بینی
        """
        if self.shap_values is None:
            self.compute_shap_values(instance)
        
        # مقدار پایه
        expected_value = self.explainer.expected_value
        if isinstance(expected_value, np.ndarray):
            expected_value = expected_value[0]
        
        # پیش‌بینی
        prediction = self.model.predict(instance)[0]
        
        # محاسبه SHAP برای نمونه
        if isinstance(self.explainer, shap.TreeExplainer):
            shap_instance = self.explainer.shap_values(instance)
        else:
            shap_instance = self.explainer.shap_values(instance)
        
        if isinstance(shap_instance, list):
            shap_instance = shap_instance[0]
        
        shap_instance = shap_instance.flatten()
        
        # ویژگی‌های موثر
        contributing_features = []
        feature_idx = np.argsort(np.abs(shap_instance))[::-1]
        
        for idx in feature_idx[:10]:
            if abs(shap_instance[idx]) > 0.01 * abs(prediction - expected_value):
                contributing_features.append({
                    'feature': self.feature_names[idx],
                    'value': instance.iloc[0, idx],
                    'shap_value': float(shap_instance[idx]),
                    'impact': float(shap_instance[idx]),
                    'contribution': 'افزایش' if shap_instance[idx] > 0 else 'کاهش'
                })
        
        explanation = {
            'expected_value': float(expected_value),
            'prediction': float(prediction),
            'difference': float(prediction - expected_value),
            'contributing_features': contributing_features,
            'summary': self._generate_explanation_text(expected_value, prediction, contributing_features)
        }
        
        return explanation
    
    def _generate_explanation_text(self, expected_value: float, prediction: float, features: List[Dict]) -> str:
        """
        📝 تولید متن توضیح برای پیش‌بینی
        """
        text = []
        text.append(f"💰 پیش‌بینی حقوق: ${prediction:,.0f}")
        text.append(f"📊 مقدار پایه: ${expected_value:,.0f}")
        text.append(f"📈 تفاوت: ${prediction - expected_value:,.0f}")
        
        if features:
            text.append("\n🔍 دلایل اصلی این پیش‌بینی:")
            
            for i, f in enumerate(features[:5], 1):
                if f['contribution'] == 'افزایش':
                    text.append(f"  {i}. {f['feature']} = {f['value']} (حقوق را {f['impact']:,.0f} دلار افزایش داده)")
                else:
                    text.append(f"  {i}. {f['feature']} = {f['value']} (حقوق را {abs(f['impact']):,.0f} دلار کاهش داده)")
        
        return "\n".join(text)