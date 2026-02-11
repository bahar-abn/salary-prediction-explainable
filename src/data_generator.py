"""
📊 ماژول تولید داده‌های مصنوعی حقوق
این ماژول یک دیتاست واقع‌گرایانه از حقوق افراد با ویژگی‌های مختلف تولید می‌کند
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from sklearn.model_selection import train_test_split
import logging
from pathlib import Path

from src.utils import setup_logger, load_config

class SalaryDataGenerator:
    """
    🎯 کلاس تولید داده‌های مصنوعی حقوق
    
    این کلاس داده‌های واقع‌گرایانه از حقوق افراد را بر اساس:
    - سن
    - سال‌ها تجربه
    - سطح تحصیلات
    - موقعیت شغلی
    - کشور و شهر
    - و سایر ویژگی‌ها
    تولید می‌کند
    """
    
    def __init__(self, config_path: Optional[str] = None):
        """
        🏗 سازنده کلاس
        
        پارامترها:
            config_path: مسیر فایل تنظیمات
        """
        # بارگذاری تنظیمات
        self.config = load_config(config_path) if config_path else load_config()
        self.data_config = self.config.get('data', {}).get('synthetic', {})
        
        # تنظیم logger
        self.logger = setup_logger(
            'data_generator',
            log_file='outputs/logs/data_generator.log'
        )
        
        # پارامترهای تولید داده
        self.n_samples = self.data_config.get('n_samples', 10000)
        self.random_state = self.data_config.get('random_state', 42)
        np.random.seed(self.random_state)
        
        self.logger.info(f"✅ SalaryDataGenerator initialized with {self.n_samples} samples")
        
        # ============================================
        # تعریف مقادیر احتمالی برای ویژگی‌ها
        # ============================================
        
        # سطوح تحصیلات و ضریب تاثیر بر حقوق
        self.education_levels = {
            'High School': {'base': 1.0, 'years': 0},
            'Associate': {'base': 1.2, 'years': 2},
            'Bachelor': {'base': 1.5, 'years': 4},
            'Master': {'base': 1.8, 'years': 6},
            'PhD': {'base': 2.2, 'years': 8},
            'PostDoc': {'base': 2.5, 'years': 10}
        }
        
        # موقعیت‌های شغلی و ضریب پایه
        self.job_titles = {
            'Data Scientist': {'base': 1.8, 'demand': 1.2},
            'Data Engineer': {'base': 1.7, 'demand': 1.3},
            'Machine Learning Engineer': {'base': 1.9, 'demand': 1.4},
            'Software Engineer': {'base': 1.5, 'demand': 1.2},
            'Senior Software Engineer': {'base': 2.0, 'demand': 1.3},
            'Tech Lead': {'base': 2.3, 'demand': 1.1},
            'Engineering Manager': {'base': 2.5, 'demand': 1.0},
            'Product Manager': {'base': 2.1, 'demand': 1.1},
            'UX Designer': {'base': 1.4, 'demand': 1.0},
            'DevOps Engineer': {'base': 1.8, 'demand': 1.3},
            'Security Engineer': {'base': 1.9, 'demand': 1.2},
            'QA Engineer': {'base': 1.3, 'demand': 0.9},
            'Business Analyst': {'base': 1.4, 'demand': 1.0},
            'Project Manager': {'base': 1.8, 'demand': 1.0},
            'Database Administrator': {'base': 1.5, 'demand': 0.9}
        }
        
        # کشورها و شهرها با ضرایب هزینه زندگی
        self.locations = {
            'USA': {
                'base': 1.5,
                'cities': {
                    'San Francisco': 1.8,
                    'New York': 1.7,
                    'Seattle': 1.5,
                    'Austin': 1.3,
                    'Boston': 1.5,
                    'Chicago': 1.4,
                    'Los Angeles': 1.6,
                    'Denver': 1.3
                }
            },
            'Canada': {
                'base': 1.3,
                'cities': {
                    'Toronto': 1.3,
                    'Vancouver': 1.4,
                    'Montreal': 1.1,
                    'Calgary': 1.2,
                    'Ottawa': 1.2
                }
            },
            'UK': {
                'base': 1.3,
                'cities': {
                    'London': 1.6,
                    'Manchester': 1.1,
                    'Birmingham': 1.0,
                    'Edinburgh': 1.1,
                    'Glasgow': 1.0
                }
            },
            'Germany': {
                'base': 1.3,
                'cities': {
                    'Berlin': 1.2,
                    'Munich': 1.4,
                    'Hamburg': 1.2,
                    'Frankfurt': 1.3,
                    'Cologne': 1.1
                }
            },
            'Iran': {
                'base': 0.4,
                'cities': {
                    'Tehran': 0.5,
                    'Isfahan': 0.35,
                    'Shiraz': 0.35,
                    'Mashhad': 0.3,
                    'Tabriz': 0.3,
                    'Kish': 0.45
                }
            },
            'UAE': {
                'base': 1.4,
                'cities': {
                    'Dubai': 1.6,
                    'Abu Dhabi': 1.5,
                    'Sharjah': 1.2
                }
            }
        }
        
        # اندازه شرکت و ضریب
        self.company_sizes = {
            'Startup (1-50)': 0.8,
            'Small (51-200)': 0.9,
            'Medium (201-500)': 1.0,
            'Large (501-1000)': 1.1,
            'Enterprise (1000+)': 1.2,
            'Tech Giant': 1.4
        }
        
        # نوع استخدام
        self.employment_types = {
            'Full-time': 1.0,
            'Part-time': 0.5,
            'Contract': 1.1,
            'Freelance': 0.9,
            'Intern': 0.3
        }
        
        # گواهینامه‌های حرفه‌ای
        self.certifications = [
            'AWS Certified',
            'Google Cloud Certified',
            'Azure Certified',
            'Databricks Certified',
            'TensorFlow Developer',
            'PyTorch Developer',
            'Kubernetes Certified',
            'Scrum Master',
            'PMP',
            'CISSP',
            'Tableau Desktop',
            'Power BI',
            'Snowflake Pro',
            'MongoDB Certified',
            'Oracle Certified'
        ]
        
    # ============================================
    # توابع تولید ویژگی‌ها
    # ============================================
    
    def _generate_age(self, n: int) -> np.ndarray:
        """
        🎂 تولید سن افراد
        
        توزیع سنی: نرمال با میانگین 35 و انحراف 10
        محدوده: 18 تا 70
        """
        age = np.random.normal(35, 10, n)
        age = np.clip(age, 18, 70)
        return np.round(age).astype(int)
    
    def _generate_experience(self, age: np.ndarray, education_years: np.ndarray) -> np.ndarray:
        """
        💼 تولید سال‌ها تجربه
        
        تجربه = سن - (سال‌های تحصیل + 6) ± نویز
        """
        base_experience = age - (education_years + 6)
        noise = np.random.normal(0, 2, len(age))
        experience = base_experience + noise
        experience = np.clip(experience, 0, 50)
        return np.round(np.maximum(experience, 0)).astype(int)
    
    def _generate_education(self, n: int) -> List[str]:
        """
        🎓 تولید سطح تحصیلات
        
        توزیع:
        - High School: 10%
        - Associate: 15%
        - Bachelor: 40%
        - Master: 25%
        - PhD: 8%
        - PostDoc: 2%
        """
        probs = [0.1, 0.15, 0.4, 0.25, 0.08, 0.02]
        return np.random.choice(
            list(self.education_levels.keys()),
            size=n,
            p=probs
        )
    
    def _generate_job_title(self, n: int, experience: np.ndarray) -> List[str]:
        """
        💻 تولید موقعیت شغلی بر اساس تجربه
        
        افراد با تجربه بیشتر، موقعیت‌های ارشدتر می‌گیرند
        """
        job_titles = []
        for exp in experience:
            if exp < 2:
                probs = [0.3, 0.2, 0.1, 0.3, 0.01, 0.01, 0.01, 0.02, 0.05, 0.02, 0.01, 0.03, 0.02, 0.01, 0.01]
            elif exp < 5:
                probs = [0.25, 0.2, 0.15, 0.25, 0.05, 0.02, 0.01, 0.03, 0.04, 0.05, 0.02, 0.03, 0.03, 0.02, 0.02]
            elif exp < 10:
                probs = [0.15, 0.15, 0.2, 0.15, 0.1, 0.05, 0.03, 0.05, 0.02, 0.08, 0.03, 0.02, 0.04, 0.03, 0.02]
            else:
                probs = [0.05, 0.05, 0.1, 0.05, 0.15, 0.15, 0.1, 0.1, 0.01, 0.05, 0.02, 0.01, 0.03, 0.02, 0.01]
            
            # نرمال‌سازی احتمال‌ها
            probs = np.array(probs) / sum(probs)
            job_titles.append(np.random.choice(list(self.job_titles.keys()), p=probs))
        
        return job_titles
    
    def _generate_location(self, n: int) -> Tuple[List[str], List[str]]:
        """
        🌍 تولید کشور و شهر
        
        توزیع:
        - USA: 40%
        - Canada: 15%
        - UK: 15%
        - Germany: 10%
        - Iran: 15%
        - UAE: 5%
        """
        countries = list(self.locations.keys())
        probs = [0.4, 0.15, 0.15, 0.1, 0.15, 0.05]
        
        selected_countries = np.random.choice(countries, size=n, p=probs)
        selected_cities = []
        
        for country in selected_countries:
            cities = list(self.locations[country]['cities'].keys())
            city_probs = [1/len(cities)] * len(cities)  # احتمال مساوی
            selected_cities.append(np.random.choice(cities, p=city_probs))
        
        return list(selected_countries), selected_cities
    
    def _generate_certifications(self, n: int, experience: np.ndarray, job_level: str) -> np.ndarray:
        """
        📜 تولید تعداد گواهینامه‌ها
        
        افراد با تجربه بیشتر و موقعیت بهتر، گواهینامه‌های بیشتری دارند
        """
        base_certs = np.random.poisson(2, n)
        
        # افزایش بر اساس تجربه
        exp_factor = experience / 20
        # افزایش بر اساس موقعیت شغلی
        job_factor = 1.0
        if 'Senior' in job_level or 'Lead' in job_level or 'Manager' in job_level:
            job_factor = 1.5
        
        certs = (base_certs * (1 + exp_factor) * job_factor).astype(int)
        return np.clip(certs, 0, 15)
    
    def _generate_projects(self, n: int, experience: np.ndarray) -> np.ndarray:
        """
        🚀 تولید تعداد پروژه‌های انجام شده
        
        رابطه خطی با تجربه + نویز پواسون
        """
        base_projects = experience * 0.8
        noise = np.random.poisson(3, n)
        projects = base_projects + noise
        return np.clip(np.round(projects).astype(int), 0, 100)
    
    def _generate_company_size(self, n: int, job_title: List[str]) -> List[str]:
        """
        🏢 تولید اندازه شرکت
        
        شرکت‌های بزرگتر تمایل به استخدام موقعیت‌های خاص دارند
        """
        sizes = []
        for title in job_title:
            if 'Manager' in title or 'Lead' in title:
                probs = [0.05, 0.1, 0.15, 0.2, 0.25, 0.25]
            elif 'Senior' in title:
                probs = [0.1, 0.15, 0.2, 0.2, 0.2, 0.15]
            else:
                probs = [0.2, 0.2, 0.2, 0.15, 0.15, 0.1]
            
            sizes.append(np.random.choice(list(self.company_sizes.keys()), p=probs))
        
        return sizes
    
    def _generate_employment_type(self, n: int) -> List[str]:
        """
        📋 تولید نوع استخدام
        
        اکثریت تمام‌وقت
        """
        types = list(self.employment_types.keys())
        probs = [0.8, 0.05, 0.1, 0.03, 0.02]
        return list(np.random.choice(types, size=n, p=probs))
    
    def _generate_remote_status(self, n: int) -> np.ndarray:
        """
        🏠 تولید وضعیت دورکاری
        
        40% دورکار، 60% حضوری
        """
        return np.random.choice([0, 1], size=n, p=[0.6, 0.4])
    
    # ============================================
    # تابع اصلی محاسبه حقوق
    # ============================================
    
    def _calculate_salary(self, 
                          age: np.ndarray,
                          experience: np.ndarray,
                          education: List[str],
                          job_title: List[str],
                          country: List[str],
                          city: List[str],
                          company_size: List[str],
                          employment_type: List[str],
                          certifications: np.ndarray,
                          projects: np.ndarray,
                          is_remote: np.ndarray) -> np.ndarray:
        """
        💰 محاسبه حقوق بر اساس تمام ویژگی‌ها
        
        فرمول: 
        حقوق پایه = 30000
        × ضریب تحصیلات
        × ضریب موقعیت شغلی
        × ضریب کشور
        × ضریب شهر
        × ضریب اندازه شرکت
        × ضریب نوع استخدام
        × (1 + 0.05 × تجربه)
        × (1 + 0.03 × گواهینامه‌ها)
        × (1 + 0.01 × پروژه‌ها)
        + نویز
        """
        
        base_salary = 30000  # حقوق پایه
        
        salaries = []
        
        for i in range(len(age)):
            # ضریب تحصیلات
            edu_factor = self.education_levels[education[i]]['base']
            
            # ضریب موقعیت شغلی
            job_factor = self.job_titles[job_title[i]]['base'] * \
                        self.job_titles[job_title[i]]['demand']
            
            # ضریب کشور
            country_factor = self.locations[country[i]]['base']
            
            # ضریب شهر
            city_factor = self.locations[country[i]]['cities'][city[i]]
            
            # ضریب اندازه شرکت
            company_factor = self.company_sizes[company_size[i]]
            
            # ضریب نوع استخدام
            employment_factor = self.employment_types[employment_type[i]]
            
            # ضریب دورکاری (کمی کمتر به دلیل عدم پرداخت هزینه رفت و آمد)
            remote_factor = 0.95 if is_remote[i] else 1.0
            
            # محاسبه حقوق
            salary = base_salary
            salary *= edu_factor
            salary *= job_factor
            salary *= country_factor
            salary *= city_factor
            salary *= company_factor
            salary *= employment_factor
            salary *= remote_factor
            
            # افزایش بر اساس تجربه
            salary *= (1 + 0.05 * experience[i])
            
            # افزایش بر اساس گواهینامه‌ها
            salary *= (1 + 0.03 * certifications[i])
            
            # افزایش بر اساس پروژه‌ها
            salary *= (1 + 0.01 * projects[i])
            
            # اضافه کردن نویز (±10%)
            noise = np.random.uniform(0.9, 1.1)
            salary *= noise
            
            salaries.append(salary)
        
        return np.array(salaries)
    
    # ============================================
    # تابع اصلی تولید دیتاست
    # ============================================
    
    def generate_dataset(self, save: bool = True) -> pd.DataFrame:
        """
        📊 تولید دیتاست کامل حقوق
        
        پارامترها:
            save: ذخیره فایل CSV
        
        بازگشت:
            df: دیتافریم حاوی داده‌های تولید شده
        """
        self.logger.info("🚀 شروع تولید دیتاست مصنوعی...")
        
        n = self.n_samples
        
        # ============================================
        # 1. تولید ویژگی‌های پایه
        # ============================================
        self.logger.info("📊 مرحله 1/7: تولید سن...")
        age = self._generate_age(n)
        
        self.logger.info("📊 مرحله 2/7: تولید تحصیلات...")
        education = self._generate_education(n)
        education_years = np.array([self.education_levels[edu]['years'] for edu in education])
        
        self.logger.info("📊 مرحله 3/7: تولید تجربه...")
        experience = self._generate_experience(age, education_years)
        
        # ============================================
        # 2. تولید ویژگی‌های شغلی
        # ============================================
        self.logger.info("📊 مرحله 4/7: تولید موقعیت شغلی...")
        job_title = self._generate_job_title(n, experience)
        
        self.logger.info("📊 مرحله 5/7: تولید مکان...")
        country, city = self._generate_location(n)
        
        self.logger.info("📊 مرحله 6/7: تولید ویژگی‌های شرکت...")
        company_size = self._generate_company_size(n, job_title)
        employment_type = self._generate_employment_type(n)
        is_remote = self._generate_remote_status(n)
        
        # ============================================
        # 3. تولید دستاوردها
        # ============================================
        self.logger.info("📊 مرحله 7/7: تولید گواهینامه‌ها و پروژه‌ها...")
        certifications = self._generate_certifications(n, experience, 'Junior')
        projects = self._generate_projects(n, experience)
        
        # ============================================
        # 4. محاسبه حقوق
        # ============================================
        self.logger.info("💰 محاسبه حقوق...")
        salary = self._calculate_salary(
            age, experience, education, job_title,
            country, city, company_size, employment_type,
            certifications, projects, is_remote
        )
        
        # ============================================
        # 5. ساخت دیتافریم
        # ============================================
        df = pd.DataFrame({
            'age': age,
            'years_experience': experience,
            'education_level': education,
            'years_education': education_years,
            'job_title': job_title,
            'country': country,
            'city': city,
            'company_size': company_size,
            'employment_type': employment_type,
            'is_remote': is_remote,
            'certifications_count': certifications,
            'projects_completed': projects,
            'salary': np.round(salary, 2)
        })
        
        # اضافه کردن نویز و مقادیر گمشده برای واقع‌گرایی بیشتر
        df = self._add_realistic_noise(df)
        
        self.logger.info(f"✅ دیتاست با {len(df)} رکورد و {len(df.columns)} ویژگی تولید شد")
        self.logger.info(f"💰 محدوده حقوق: {df['salary'].min():,.0f} - {df['salary'].max():,.0f}")
        self.logger.info(f"📊 میانگین حقوق: {df['salary'].mean():,.0f}")
        
        # ذخیره فایل
        if save:
            output_path = Path('data/raw/synthetic_salary_data.csv')
            output_path.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(output_path, index=False)
            self.logger.info(f"💾 دیتاست در {output_path} ذخیره شد")
        
        return df
    
    def _add_realistic_noise(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        🌪 اضافه کردن نویز واقع‌گرایانه به داده‌ها
        
        - مقادیر گمشده تصادفی
        - outlierهای واقعی
        """
        df_noisy = df.copy()
        
        # اضافه کردن 1% مقادیر گمشده در بعضی ستون‌ها
        for col in ['certifications_count', 'projects_completed']:
            mask = np.random.random(len(df)) < 0.01
            df_noisy.loc[mask, col] = np.nan
        
        # اضافه کردن outlierهای واقعی (مدیران با حقوق خیلی بالا)
        n_outliers = int(len(df) * 0.005)
        outlier_indices = np.random.choice(len(df), n_outliers, replace=False)
        df_noisy.loc[outlier_indices, 'salary'] *= np.random.uniform(1.5, 2.0, n_outliers)
        df_noisy.loc[outlier_indices, 'job_title'] = 'Executive Director'
        
        return df_noisy

# ============================================
# تابع کمکی برای بارگذاری سریع داده
# ============================================

def load_or_generate_data(force_generate: bool = False) -> pd.DataFrame:
    """
    📂 بارگذاری داده موجود یا تولید داده جدید
    
    پارامترها:
        force_generate: اجبار به تولید داده جدید
    
    بازگشت:
        df: دیتافریم داده‌ها
    """
    data_path = Path('data/raw/synthetic_salary_data.csv')
    
    if data_path.exists() and not force_generate:
        df = pd.read_csv(data_path)
        print(f"✅ داده از فایل موجود بارگذاری شد: {len(df)} رکورد")
        return df
    else:
        generator = SalaryDataGenerator()
        df = generator.generate_dataset(save=True)
        return df