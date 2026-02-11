"""
📁 ماژول توابع کمکی
این ماژول شامل توابع کاربردی برای کل پروژه است
"""

import os
import yaml
import json
import logging
import joblib
import pandas as pd
import numpy as np
from datetime import datetime
from typing import Dict, Any, Optional, Tuple
from pathlib import Path

# ============================================
# توابع مدیریت لاگ
# ============================================

def setup_logger(name: str, log_file: Optional[str] = None, level=logging.INFO) -> logging.Logger:
    """
    🎯 تنظیم سیستم لاگ‌گیری
    
    پارامترها:
        name: نام logger
        log_file: مسیر فایل لاگ
        level: سطح لاگ‌گیری
    
    بازگشت:
        logger: شیء logger پیکربندی شده
    """
    # ایجاد فرمت لاگ
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # ایجاد logger
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    if not logger.handlers:
        # هندلر کنسول
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)
        
        # هندلر فایل
        if log_file:
            os.makedirs(os.path.dirname(log_file), exist_ok=True)
            file_handler = logging.FileHandler(log_file, encoding='utf-8')
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)
    
    return logger

# ============================================
# توابع بارگذاری تنظیمات
# ============================================

def load_config(config_path: str = 'config/config.yaml') -> Dict[str, Any]:
    """
    📋 بارگذاری فایل تنظیمات
    
    پارامترها:
        config_path: مسیر فایل تنظیمات
    
    بازگشت:
        config: دیکشنری تنظیمات
    """
    try:
        with open(config_path, 'r', encoding='utf-8') as file:
            config = yaml.safe_load(file)
        return config
    except FileNotFoundError:
        print(f"⚠️ فایل تنظیمات یافت نشد. استفاده از تنظیمات پیش‌فرض...")
        return get_default_config()
    except Exception as e:
        print(f"⚠️ خطا در بارگذاری تنظیمات: {e}")
        return get_default_config()

def get_default_config() -> Dict[str, Any]:
    """
    🔧 تنظیمات پیش‌فرض
    
    بازگشت:
        config: دیکشنری تنظیمات پیش‌فرض
    """
    return {
        'data': {
            'synthetic': {
                'n_samples': 10000,
                'random_state': 42,
                'test_size': 0.2
            }
        },
        'models': {
            'linear_regression': {'enabled': True},
            'random_forest': {'enabled': True},
            'xgboost': {'enabled': True}
        },
        'evaluation': {
            'metrics': ['rmse', 'mae', 'r2']
        }
    }

# ============================================
# توابع ذخیره و بارگذاری مدل
# ============================================

def save_model(model, model_name: str, metadata: Optional[Dict] = None) -> str:
    """
    💾 ذخیره مدل آموزش دیده
    
    پارامترها:
        model: مدل آموزش دیده
        model_name: نام مدل
        metadata: ابرداده مدل
    
    بازگشت:
        model_path: مسیر فایل ذخیره شده
    """
    # ایجاد پوشه مدل‌ها
    model_dir = Path('models/saved_models')
    model_dir.mkdir(parents=True, exist_ok=True)
    
    # ایجاد نام فایل با timestamp
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    model_path = model_dir / f"{model_name}_{timestamp}.joblib"
    
    # ذخیره مدل
    joblib.dump(model, model_path)
    
    # ذخیره metadata
    if metadata:
        metadata_path = model_dir / f"{model_name}_{timestamp}_metadata.json"
        with open(metadata_path, 'w', encoding='utf-8') as f:
            # تبدیل numpy types به types معمولی
            def convert_types(obj):
                if isinstance(obj, np.integer):
                    return int(obj)
                elif isinstance(obj, np.floating):
                    return float(obj)
                elif isinstance(obj, np.ndarray):
                    return obj.tolist()
                return obj
            
            json.dump(metadata, f, default=convert_types, indent=4)
    
    return str(model_path)

def load_model(model_path: str):
    """
    📂 بارگذاری مدل ذخیره شده
    
    پارامترها:
        model_path: مسیر فایل مدل
    
    بازگشت:
        model: مدل بارگذاری شده
    """
    return joblib.load(model_path)

# ============================================
# توابع متریک‌ها و ارزیابی
# ============================================

def calculate_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    📊 محاسبه RMSE (ریشه میانگین مربعات خطا)
    
    پارامترها:
        y_true: مقادیر واقعی
        y_pred: مقادیر پیش‌بینی شده
    
    بازگشت:
        rmse: مقدار خطا
    """
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))

def calculate_mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    📊 محاسبه MAE (میانگین قدر مطلق خطا)
    
    پارامترها:
        y_true: مقادیر واقعی
        y_pred: مقادیر پیش‌بینی شده
    
    بازگشت:
        mae: مقدار خطا
    """
    return float(np.mean(np.abs(y_true - y_pred)))

def calculate_mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    📊 محاسبه MAPE (درصد میانگین قدر مطلق خطا)
    
    پارامترها:
        y_true: مقادیر واقعی
        y_pred: مقادیر پیش‌بینی شده
    
    بازگشت:
        mape: درصد خطا
    """
    return float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100)

# ============================================
# توابع کمکی برای Streamlit
# ============================================

def format_currency(amount: float, currency: str = '$') -> str:
    """
    💰 فرمت کردن مقادیر پولی
    
    پارامترها:
        amount: مقدار پول
        currency: نماد ارز
    
    بازگشت:
        formatted: رشته فرمت شده
    """
    if amount >= 1_000_000:
        return f"{currency}{amount/1_000_000:.1f}M"
    elif amount >= 1_000:
        return f"{currency}{amount/1_000:.1f}K"
    else:
        return f"{currency}{amount:.0f}"

def format_percentage(value: float) -> str:
    """
    📈 فرمت کردن درصد
    
    پارامترها:
        value: مقدار اعشاری
    
    بازگشت:
        formatted: رشته درصد فرمت شده
    """
    return f"{value:.1f}%"

def create_download_link(content: str, filename: str, text: str) -> str:
    """
    🔗 ایجاد لینک دانلود
    
    پارامترها:
        content: محتوای فایل
        filename: نام فایل
        text: متن لینک
    
    بازگشت:
        html_link: تگ HTML لینک
    """
    import base64
    b64 = base64.b64encode(content.encode()).decode()
    return f'<a href="data:file/txt;base64,{b64}" download="{filename}">{text}</a>'