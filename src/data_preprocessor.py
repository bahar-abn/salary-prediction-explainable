"""
🛠 ماژول پیش‌پردازش داده و مهندسی ویژگی
این ماژول شامل توابع تبدیل، مقیاس‌سازی و ایجاد ویژگی‌های جدید است
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from typing import Dict, List, Tuple, Optional, Any
from sklearn.base import BaseEstimator, TransformerMixin
import logging

from src.utils import setup_logger, load_config

# ============================================
# ترانسفورمرهای سفارشی برای مهندسی ویژگی
# ============================================

class ExperienceLevelTransformer(BaseEstimator, TransformerMixin):
    """
    📊 تبدیل سال‌ها تجربه به سطح تجربه
    
    - Junior: 0-2 سال
    - Mid-Level: 2-5 سال
    - Senior: 5-10 سال
    - Lead: 10-15 سال
    - Principal: 15+ سال
    """
    
    def __init__(self):
        self.bins = [0, 2, 5, 10, 15, 50]
        self.labels = ['Junior', 'Mid-Level', 'Senior', 'Lead', 'Principal']
    
    def fit(self, X, y=None):
        return self
    
    def transform(self, X):
        X_copy = X.copy()
        X_copy['experience_level'] = pd.cut(
            X_copy['years_experience'],
            bins=self.bins,
            labels=self.labels,
            right=False
        )
        return X_copy


class SalaryPerExperienceTransformer(BaseEstimator, TransformerMixin):
    """
    💰 محاسبه حقوق به ازای هر سال تجربه
    """
    
    def fit(self, X, y=None):
        return self
    
    def transform(self, X):
        X_copy = X.copy()
        X_copy['salary_per_experience'] = X_copy['salary'] / (X_copy['years_experience'] + 1)
        return X_copy


class EducationValueTransformer(BaseEstimator, TransformerMixin):
    """
    🎓 تبدیل سطح تحصیلات به ارزش عددی
    """
    
    def __init__(self):
        self.education_values = {
            'High School': 1,
            'Associate': 2,
            'Bachelor': 3,
            'Master': 4,
            'PhD': 5,
            'PostDoc': 6
        }
    
    def fit(self, X, y=None):
        return self
    
    def transform(self, X):
        X_copy = X.copy()
        X_copy['education_value'] = X_copy['education_level'].map(self.education_values)
        return X_copy


class AgeGroupTransformer(BaseEstimator, TransformerMixin):
    """
    👥 گروه‌بندی سنی
    """
    
    def __init__(self):
        self.bins = [18, 25, 35, 45, 55, 70]
        self.labels = ['18-25', '25-35', '35-45', '45-55', '55+']
    
    def fit(self, X, y=None):
        return self
    
    def transform(self, X):
        X_copy = X.copy()
        X_copy['age_group'] = pd.cut(
            X_copy['age'],
            bins=self.bins,
            labels=self.labels,
            right=False
        )
        return X_copy


class CompanySizeValueTransformer(BaseEstimator, TransformerMixin):
    """
    🏢 تبدیل اندازه شرکت به ارزش عددی
    """
    
    def __init__(self):
        self.company_values = {
            'Startup (1-50)': 1,
            'Small (51-200)': 2,
            'Medium (201-500)': 3,
            'Large (501-1000)': 4,
            'Enterprise (1000+)': 5,
            'Tech Giant': 6
        }
    
    def fit(self, X, y=None):
        return self
    
    def transform(self, X):
        X_copy = X.copy()
        X_copy['company_size_value'] = X_copy['company_size'].map(self.company_values)
        return X_copy


class InteractionFeaturesTransformer(BaseEstimator, TransformerMixin):
    """
    🔗 ایجاد ویژگی‌های تعاملی
    """
    
    def fit(self, X, y=None):
        return self
    
    def transform(self, X):
        X_copy = X.copy()
        
        # تعامل تجربه و تحصیلات
        if 'years_experience' in X_copy.columns and 'education_value' in X_copy.columns:
            X_copy['experience_education_interaction'] = (
                X_copy['years_experience'] * X_copy['education_value']
            )
        
        # تعامل گواهینامه و تجربه
        if 'certifications_count' in X_copy.columns and 'years_experience' in X_copy.columns:
            X_copy['certs_experience_ratio'] = (
                X_copy['certifications_count'] / (X_copy['years_experience'] + 1)
            )
        
        # تعامل پروژه و تجربه
        if 'projects_completed' in X_copy.columns and 'years_experience' in X_copy.columns:
            X_copy['projects_per_year'] = (
                X_copy['projects_completed'] / (X_copy['years_experience'] + 1)
            )
        
        return X_copy


class PolynomialFeaturesTransformer(BaseEstimator, TransformerMixin):
    """
    📈 ایجاد ویژگی‌های چندجمله‌ای
    """
    
    def __init__(self, degree: int = 2):
        self.degree = degree
    
    def fit(self, X, y=None):
        return self
    
    def transform(self, X):
        X_copy = X.copy()
        
        # مربع تجربه
        if 'years_experience' in X_copy.columns:
            X_copy['experience_squared'] = X_copy['years_experience'] ** 2
        
        # مربع سن
        if 'age' in X_copy.columns:
            X_copy['age_squared'] = X_copy['age'] ** 2
        
        # جذر تجربه
        if 'years_experience' in X_copy.columns:
            X_copy['experience_sqrt'] = np.sqrt(X_copy['years_experience'] + 1)
        
        return X_copy


# ============================================
# کلاس اصلی پیش‌پردازش
# ============================================

class DataPreprocessor:
    """
    🎯 کلاس پیش‌پردازش داده و مهندسی ویژگی
    """
    
    def __init__(self, config_path: Optional[str] = None):
        """
        🏗 سازنده کلاس
        """
        self.config = load_config(config_path) if config_path else load_config()
        self.logger = setup_logger(
            'data_preprocessor',
            log_file='outputs/logs/data_preprocessor.log'
        )
        
        # ذخیره تنظیمات
        self.feat_eng_config = self.config.get('feature_engineering', {})
        
        # انکودرها و اسکیلرها
        self.label_encoders = {}
        self.onehot_encoder = None
        self.scaler = None
        self.column_transformer = None
        
        self.logger.info("✅ DataPreprocessor initialized")
    
    # ============================================
    # توابع پاکسازی داده
    # ============================================
    
    def handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        🧹 مدیریت مقادیر گمشده
        """
        df_clean = df.copy()
        
        for col in df_clean.columns:
            missing_count = df_clean[col].isnull().sum()
            if missing_count > 0:
                if df_clean[col].dtype in ['int64', 'float64']:
                    # پر کردن با میانه برای ستون‌های عددی
                    median_val = df_clean[col].median()
                    df_clean[col].fillna(median_val, inplace=True)
                    self.logger.info(f"📊 ستون {col}: {missing_count} مقدار گمشده با میانه {median_val:.2f} پر شد")
                else:
                    # پر کردن با مد برای ستون‌های دسته‌بندی
                    mode_val = df_clean[col].mode()[0] if not df_clean[col].mode().empty else 'Unknown'
                    df_clean[col].fillna(mode_val, inplace=True)
                    self.logger.info(f"📊 ستون {col}: {missing_count} مقدار گمشده با {mode_val} پر شد")
        
        return df_clean
    
    def remove_outliers(self, df: pd.DataFrame, columns: List[str], method: str = 'iqr') -> pd.DataFrame:
        """
        📉 حذف داده‌های پرت
        """
        df_clean = df.copy()
        outlier_count = 0
        
        for col in columns:
            if col in df_clean.columns and df_clean[col].dtype in ['int64', 'float64']:
                if method == 'iqr':
                    Q1 = df_clean[col].quantile(0.25)
                    Q3 = df_clean[col].quantile(0.75)
                    IQR = Q3 - Q1
                    lower_bound = Q1 - 1.5 * IQR
                    upper_bound = Q3 + 1.5 * IQR
                    
                    outliers = (df_clean[col] < lower_bound) | (df_clean[col] > upper_bound)
                    outlier_count += outliers.sum()
                    
                    # محدود کردن به کران‌ها (capping)
                    df_clean.loc[df_clean[col] < lower_bound, col] = lower_bound
                    df_clean.loc[df_clean[col] > upper_bound, col] = upper_bound
        
        self.logger.info(f"📉 {outlier_count} داده پرت مدیریت شد")
        return df_clean
    
    # ============================================
    # توابع مهندسی ویژگی
    # ============================================
    
    def create_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        🔨 ایجاد ویژگی‌های جدید
        """
        self.logger.info("🚀 شروع مهندسی ویژگی...")
        df_feat = df.copy()
        
        # 1. سطح تجربه
        exp_transformer = ExperienceLevelTransformer()
        df_feat = exp_transformer.transform(df_feat)
        self.logger.info("✅ سطح تجربه ایجاد شد")
        
        # 2. ارزش تحصیلات
        edu_transformer = EducationValueTransformer()
        df_feat = edu_transformer.transform(df_feat)
        self.logger.info("✅ ارزش تحصیلات ایجاد شد")
        
        # 3. گروه سنی
        age_transformer = AgeGroupTransformer()
        df_feat = age_transformer.transform(df_feat)
        self.logger.info("✅ گروه سنی ایجاد شد")
        
        # 4. ارزش اندازه شرکت
        company_transformer = CompanySizeValueTransformer()
        df_feat = company_transformer.transform(df_feat)
        self.logger.info("✅ ارزش اندازه شرکت ایجاد شد")
        
        # 5. ویژگی‌های تعاملی
        interaction_transformer = InteractionFeaturesTransformer()
        df_feat = interaction_transformer.transform(df_feat)
        self.logger.info("✅ ویژگی‌های تعاملی ایجاد شد")
        
        # 6. ویژگی‌های چندجمله‌ای
        poly_transformer = PolynomialFeaturesTransformer(degree=2)
        df_feat = poly_transformer.transform(df_feat)
        self.logger.info("✅ ویژگی‌های چندجمله‌ای ایجاد شد")
        
        self.logger.info(f"✅ {len(df_feat.columns) - len(df.columns)} ویژگی جدید ایجاد شد")
        return df_feat
    
    # ============================================
    # توابع انکدینگ و مقیاس‌سازی
    # ============================================
    
    def encode_categorical(self, df: pd.DataFrame, method: str = 'onehot') -> pd.DataFrame:
        """
        🔢 انکدینگ ویژگی‌های دسته‌بندی
        """
        df_encoded = df.copy()
        categorical_cols = df.select_dtypes(include=['object', 'category']).columns
        
        if method == 'label':
            for col in categorical_cols:
                self.label_encoders[col] = LabelEncoder()
                df_encoded[f'{col}_encoded'] = self.label_encoders[col].fit_transform(df_encoded[col])
                self.logger.info(f"✅ Label encoding برای {col} انجام شد")
        
        elif method == 'onehot':
            # انتخاب ستون‌های دسته‌بندی با تنوع کمتر از 20
            onehot_cols = [col for col in categorical_cols if df[col].nunique() < 20]
            
            for col in onehot_cols:
                dummies = pd.get_dummies(df_encoded[col], prefix=col, drop_first=True)
                df_encoded = pd.concat([df_encoded, dummies], axis=1)
                self.logger.info(f"✅ One-hot encoding برای {col} انجام شد ({df[col].nunique()} دسته)")
        
        return df_encoded
    
    def scale_features(self, df: pd.DataFrame, target_col: str = 'salary') -> pd.DataFrame:
        """
        📏 مقیاس‌سازی ویژگی‌های عددی
        """
        df_scaled = df.copy()
        
        # انتخاب ستون‌های عددی (به جز target)
        numeric_cols = df.select_dtypes(include=['int64', 'float64']).columns
        numeric_cols = [col for col in numeric_cols if col != target_col]
        
        # حذف ستون‌های انکد شده از مقیاس‌سازی
        encoded_cols = [col for col in numeric_cols if col.startswith(('job_title_', 'education_', 'country_', 'city_', 'company_size_', 'employment_type_'))]
        cols_to_scale = [col for col in numeric_cols if col not in encoded_cols]
        
        if cols_to_scale:
            self.scaler = StandardScaler()
            df_scaled[cols_to_scale] = self.scaler.fit_transform(df_scaled[cols_to_scale])
            self.logger.info(f"✅ {len(cols_to_scale)} ویژگی عددی مقیاس‌سازی شد")
        
        return df_scaled
    
    # ============================================
    # تابع اصلی پیش‌پردازش
    # ============================================
    
    def preprocess(self, 
                   df: pd.DataFrame,
                   target_col: str = 'salary',
                   test_size: float = 0.2,
                   val_size: float = 0.1) -> Dict[str, Any]:
        """
        🔄 پایپلاین کامل پیش‌پردازش
        """
        self.logger.info("🚀 شروع پایپلاین پیش‌پردازش...")
        
        # 1. کپی داده
        df_processed = df.copy()
        
        # 2. مدیریت مقادیر گمشده
        df_processed = self.handle_missing_values(df_processed)
        
        # 3. حذف داده‌های پرت (اختیاری)
        # df_processed = self.remove_outliers(df_processed, ['salary', 'years_experience', 'age'])
        
        # 4. مهندسی ویژگی
        df_processed = self.create_features(df_processed)
        
        # 5. جدا کردن هدف
        X = df_processed.drop(columns=[target_col])
        y = df_processed[target_col]
        
        # 6. انکدینگ ویژگی‌های دسته‌بندی
        X = self.encode_categorical(X, method='onehot')
        
        # 7. حذف ستون‌های اضافی
        cols_to_drop = ['education_level', 'job_title', 'country', 'city', 
                       'company_size', 'employment_type', 'experience_level', 
                       'age_group']
        X = X.drop(columns=[col for col in cols_to_drop if col in X.columns])
        
        # 8. مقیاس‌سازی
        X = self.scale_features(X, target_col)
        
        # 9. تقسیم داده
        X_train, X_temp, y_train, y_temp = train_test_split(
            X, y, test_size=test_size, random_state=42
        )
        
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp, test_size=val_size/(test_size+val_size), 
            random_state=42
        )
        
        self.logger.info(f"✅ تقسیم داده: Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
        
        return {
            'X_train': X_train,
            'X_val': X_val,
            'X_test': X_test,
            'y_train': y_train,
            'y_val': y_val,
            'y_test': y_test,
            'feature_names': X.columns.tolist(),
            'preprocessor': self
        }
    
    def get_feature_importance_names(self) -> Dict[str, str]:
        """
        📋 دریافت نام ویژگی‌ها برای نمایش
        """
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
            'company_size_value': 'ارزش اندازه شرکت',
            'education_value': 'ارزش تحصیلات',
            'salary_per_experience': 'حقوق به ازای هر سال تجربه',
            'experience_level': 'سطح تجربه',
            'age_group': 'گروه سنی',
            'job_title_': 'عنوان شغلی',
            'country_': 'کشور',
            'city_': 'شهر',
            'employment_type_': 'نوع استخدام'
        }
        
        return feature_names_mapping
    