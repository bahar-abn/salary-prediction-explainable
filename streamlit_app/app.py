"""
🚀 برنامه اصلی Streamlit برای پیش‌بینی حقوق با توضیح‌پذیری
این برنامه شامل صفحات مختلف برای تحلیل، آموزش و تفسیر مدل است
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import sys
import os
from pathlib import Path

# اضافه کردن مسیر پروژه
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_generator import SalaryDataGenerator, load_or_generate_data
from src.data_preprocessor import DataPreprocessor
from src.models.linear_model import LinearSalaryModel
from src.models.random_forest import RandomForestSalaryModel
from src.models.xgboost_model import XGBoostSalaryModel
from src.evaluator import ModelEvaluator
from src.explainability.shap_explainer import SHAPExplainer
from src.explainability.feature_importance import FeatureImportanceAnalyzer
from src.visualizer import Visualizer
from src.utils import format_currency, format_percentage

# ============================================
# تنظیمات صفحه
# ============================================

st.set_page_config(
    page_title="پیش‌بینی حقوق با توضیح‌پذیری",
    page_icon="💰",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================
# استایل CSS
# ============================================

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Vazirmatn:wght@300;400;700&display=swap');
    
    * {
        font-family: 'Vazirmatn', sans-serif;
    }
    
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 2rem;
        border-radius: 1rem;
        margin-bottom: 2rem;
        text-align: center;
        box-shadow: 0 10px 15px -3px rgba(0,0,0,0.1);
    }
    
    .card {
        background: white;
        padding: 1.5rem;
        border-radius: 1rem;
        box-shadow: 0 4px 6px -1px rgba(0,0,0,0.1);
        margin-bottom: 1rem;
    }
    
    .metric-card {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        color: white;
        padding: 1.5rem;
        border-radius: 0.75rem;
        text-align: center;
        box-shadow: 0 10px 15px -3px rgba(0,0,0,0.1);
    }
    
    .insight-box {
        background: #ebf4ff;
        padding: 1rem;
        border-radius: 0.5rem;
        border-right: 4px solid #4299e1;
        margin: 1rem 0;
    }
    
    .shap-box {
        background: #f0fff4;
        padding: 1rem;
        border-radius: 0.5rem;
        border-right: 4px solid #48bb78;
        margin: 1rem 0;
    }
    
    .warning-box {
        background: #fffaf0;
        padding: 1rem;
        border-radius: 0.5rem;
        border-right: 4px solid #ed8936;
        margin: 1rem 0;
    }
    
    .stProgress > div > div {
        background: linear-gradient(90deg, #667eea, #764ba2);
    }
    
    .footer {
        text-align: center;
        padding: 2rem;
        color: #718096;
        font-size: 0.875rem;
        margin-top: 3rem;
        border-top: 1px solid #e2e8f0;
    }
</style>
""", unsafe_allow_html=True)

# ============================================
# مقداردهی اولیه Session State
# ============================================

def init_session_state():
    """
    🎯 مقداردهی اولیه متغیرهای session state
    """
    if 'df' not in st.session_state:
        st.session_state.df = None
    if 'X_train' not in st.session_state:
        st.session_state.X_train = None
    if 'X_test' not in st.session_state:
        st.session_state.X_test = None
    if 'y_train' not in st.session_state:
        st.session_state.y_train = None
    if 'y_test' not in st.session_state:
        st.session_state.y_test = None
    if 'models' not in st.session_state:
        st.session_state.models = {}
    if 'results' not in st.session_state:
        st.session_state.results = {}
    if 'preprocessor' not in st.session_state:
        st.session_state.preprocessor = None
    if 'visualizer' not in st.session_state:
        st.session_state.visualizer = Visualizer()
    if 'evaluator' not in st.session_state:
        st.session_state.evaluator = ModelEvaluator()

init_session_state()

# ============================================
# هدر اصلی
# ============================================

st.markdown("""
<div class="main-header">
    <h1>💰 پیش‌بینی حقوق با توضیح‌پذیری مدل</h1>
    <p style="font-size: 18px; margin-top: 10px;">
        آموزش مدل‌های پیشرفته یادگیری ماشین + تفسیر تصمیمات با SHAP
    </p>
</div>
""", unsafe_allow_html=True)

# ============================================
# سایدبار
# ============================================

with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/000000/salary-male.png", width=100)
    st.title("⚙️ کنترل پنل")
    st.markdown("---")
    
    # ========================================
    # بخش داده
    # ========================================
    
    st.subheader("📂 داده")
    
    data_option = st.radio(
        "منبع داده:",
        ["تولید داده مصنوعی", "آپلود فایل CSV"],
        help="انتخاب منبع داده برای آموزش مدل"
    )
    
    if data_option == "آپلود فایل CSV":
        uploaded_file = st.file_uploader(
            "فایل CSV را انتخاب کنید",
            type=['csv'],
            help="فرمت CSV - ستون هدف باید 'salary' باشد"
        )
        
        if uploaded_file is not None:
            try:
                df = pd.read_csv(uploaded_file)
                st.session_state.df = df
                st.success(f"✅ {len(df)} رکورد بارگذاری شد")
            except Exception as e:
                st.error(f"❌ خطا: {e}")
    
    else:
        # تولید داده مصنوعی
        n_samples = st.slider(
            "تعداد نمونه:",
            min_value=1000,
            max_value=50000,
            value=10000,
            step=1000,
            help="تعداد رکوردهای تولید شده"
        )
        
        if st.button("🚀 تولید داده جدید", type="primary", use_container_width=True):
            with st.spinner("در حال تولید داده..."):
                generator = SalaryDataGenerator()
                generator.n_samples = n_samples
                df = generator.generate_dataset(save=True)
                st.session_state.df = df
                st.success(f"✅ {len(df)} رکورد تولید شد")
                st.balloons()
    
    st.markdown("---")
    
    # ========================================
    # بخش مدل
    # ========================================
    
    st.subheader("🤖 مدل")
    
    selected_models = st.multiselect(
        "مدل‌های مورد نظر:",
        options=["رگرسیون خطی", "جنگل تصادفی", "XGBoost"],
        default=["رگرسیون خطی", "جنگل تصادفی", "XGBoost"],
        help="انتخاب مدل‌ها برای آموزش"
    )
    
    tune_hyperparams = st.checkbox(
        "🎛 تنظیم هایپرپارامترها",
        value=True,
        help="جستجوی خودکار بهترین پارامترها"
    )
    
    test_size = st.slider(
        "درصد داده‌های تست:",
        min_value=10,
        max_value=40,
        value=20,
        step=5,
        help="درصد داده‌ها برای ارزیابی"
    ) / 100
    
    st.markdown("---")
    
    # ========================================
    # دکمه آموزش
    # ========================================
    
    train_button = st.button(
        "🚀 آموزش همه مدل‌ها",
        type="primary",
        use_container_width=True,
        disabled=st.session_state.df is None
    )

# ============================================
# صفحه اصلی
# ============================================

if st.session_state.df is None:
    # صفحه خوش‌آمدگویی
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        <div class="card" style="text-align: center;">
            <h2 style="color: #667eea;">📊 1</h2>
            <h3>داده</h3>
            <p style="color: #718096;">تولید داده مصنوعی یا آپلود فایل CSV</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="card" style="text-align: center;">
            <h2 style="color: #667eea;">🤖 2</h2>
            <h3>مدل</h3>
            <p style="color: #718096;">آموزش رگرسیون خطی، جنگل تصادفی و XGBoost</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class="card" style="text-align: center;">
            <h2 style="color: #667eea;">🔍 3</h2>
            <h3>تفسیر</h3>
            <p style="color: #718096;">تحلیل SHAP و اهمیت ویژگی‌ها</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("""
    <div style="text-align: center; padding: 3rem;">
        <h3 style="color: #4a5568;">✨ برای شروع، از منوی کناری داده تولید یا آپلود کنید</h3>
    </div>
    """, unsafe_allow_html=True)

else:
    # ========================================
    # نمایش اطلاعات داده
    # ========================================
    
    df = st.session_state.df
    
    st.subheader("📋 پیش‌نمایش داده")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <h3 style="margin:0; font-size:16px;">تعداد رکوردها</h3>
            <p style="margin:10px 0; font-size:32px; font-weight:bold;">{len(df):,}</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <h3 style="margin:0; font-size:16px;">تعداد ویژگی‌ها</h3>
            <p style="margin:10px 0; font-size:32px; font-weight:bold;">{len(df.columns)}</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        salary_mean = df['salary'].mean()
        st.markdown(f"""
        <div class="metric-card">
            <h3 style="margin:0; font-size:16px;">میانگین حقوق</h3>
            <p style="margin:10px 0; font-size:32px; font-weight:bold;">{format_currency(salary_mean)}</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        salary_std = df['salary'].std()
        st.markdown(f"""
        <div class="metric-card">
            <h3 style="margin:0; font-size:16px;">انحراف معیار</h3>
            <p style="margin:10px 0; font-size:32px; font-weight:bold;">{format_currency(salary_std)}</p>
        </div>
        """, unsafe_allow_html=True)
    
    with st.expander("📊 مشاهده داده‌ها", expanded=False):
        st.dataframe(df.head(100), use_container_width=True)
    
    # ========================================
    # آموزش مدل‌ها
    # ========================================
    
    if train_button:
        with st.spinner("🚀 در حال پیش‌پردازش داده..."):
            # پیش‌پردازش
            preprocessor = DataPreprocessor()
            processed_data = preprocessor.preprocess(
                df,
                target_col='salary',
                test_size=test_size,
                val_size=0.1
            )
            
            st.session_state.X_train = processed_data['X_train']
            st.session_state.X_test = processed_data['X_test']
            st.session_state.y_train = processed_data['y_train']
            st.session_state.y_test = processed_data['y_test']
            st.session_state.preprocessor = preprocessor
            st.session_state.feature_names = processed_data['feature_names']
        
        # آموزش مدل‌ها
        progress_bar = st.progress(0, "در حال آموزش مدل‌ها...")
        
        for i, model_name in enumerate(selected_models):
            try:
                if model_name == "رگرسیون خطی":
                    model = LinearSalaryModel(model_type='ridge')
                    model.train(
                        st.session_state.X_train,
                        st.session_state.y_train,
                        tune_hyperparams=tune_hyperparams
                    )
                
                elif model_name == "جنگل تصادفی":
                    model = RandomForestSalaryModel()
                    model.train(
                        st.session_state.X_train,
                        st.session_state.y_train,
                        tune_hyperparams=tune_hyperparams
                    )
                
                elif model_name == "XGBoost":
                    model = XGBoostSalaryModel()
                    model.train(
                        st.session_state.X_train,
                        st.session_state.y_train,
                        st.session_state.X_train[:100],
                        st.session_state.y_train[:100],
                        tune_hyperparams=tune_hyperparams
                    )
                
                # ذخیره مدل
                st.session_state.models[model_name] = model
                
                # ارزیابی
                y_pred = model.predict(st.session_state.X_test)
                metrics = st.session_state.evaluator.calculate_metrics(
                    st.session_state.y_test,
                    y_pred
                )
                st.session_state.results[model_name] = metrics
                
            except Exception as e:
                st.error(f"❌ خطا در آموزش {model_name}: {e}")
            
            progress_bar.progress((i + 1) / len(selected_models))
        
        progress_bar.empty()
        st.success("✅ آموزش همه مدل‌ها با موفقیت انجام شد!")
        st.balloons()
    
    # ========================================
    # نمایش نتایج
    # ========================================
    
    if st.session_state.results:
        st.markdown("---")
        st.subheader("📊 نتایج ارزیابی مدل‌ها")
        
        # جدول مقایسه
        comparison_df = st.session_state.evaluator.compare_models(st.session_state.results)
        
        # رنگ‌بندی بر اساس رتبه
        def color_rank(val):
            if val == 1:
                return 'background-color: #FFD700'  # طلایی
            elif val == 2:
                return 'background-color: #C0C0C0'  # نقره‌ای
            elif val == 3:
                return 'background-color: #CD7F32'  # برنز
            return ''
        
        styled_df = comparison_df.style.applymap(color_rank, subset=['Rank'])
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.dataframe(styled_df, use_container_width=True)
        
        with col2:
            best_model = comparison_df.iloc[0]['Model']
            best_r2 = comparison_df.iloc[0]['R²']
            
            st.markdown(f"""
            <div class="insight-box">
                <h4 style="color: #2d3748; margin-top: 0;">🏆 بهترین مدل</h4>
                <p style="font-size: 20px; font-weight: bold; margin: 10px 0;">{best_model}</p>
                <p>R²: {best_r2:.4f}</p>
                <p>RMSE: {format_currency(comparison_df.iloc[0]['RMSE'])}</p>
                <p>MAPE: {comparison_df.iloc[0]['MAPE']:.1f}%</p>
            </div>
            """, unsafe_allow_html=True)
        
        # ========================================
        # تحلیل مدل برتر
        # ========================================
        
        st.markdown("---")
        st.subheader("🔍 تحلیل عمیق مدل برتر")
        
        best_model_name = comparison_df.iloc[0]['Model']
        best_model = st.session_state.models[best_model_name]
        
        # پیش‌بینی
        y_pred = best_model.predict(st.session_state.X_test)
        
        # اهمیت ویژگی‌ها
        if best_model_name == "رگرسیون خطی":
            importance_df = best_model.get_coefficients(top_n=15)
        else:
            importance_df = best_model.get_feature_importance(top_n=15)
        
        # SHAP Analysis
        with st.spinner("🔄 در حال محاسبه مقادیر SHAP..."):
            try:
                explainer = SHAPExplainer(
                    best_model.model,
                    st.session_state.X_train[:100],
                    st.session_state.feature_names
                )
                explainer.create_explainer(method='tree' if best_model_name != "رگرسیون خطی" else 'linear')
                shap_values = explainer.compute_shap_values(st.session_state.X_test[:100])
                
                # نمودار خلاصه SHAP
                shap_summary = explainer.plot_summary(st.session_state.X_test[:100])
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown("##### 📊 اهمیت ویژگی‌ها (Model-based)")
                    fig_importance = st.session_state.visualizer.plot_feature_importance(
                        importance_df,
                        f"اهمیت ویژگی‌ها - {best_model_name}"
                    )
                    st.plotly_chart(fig_importance, use_container_width=True)
                
                with col2:
                    st.markdown("##### 🔍 اهمیت ویژگی‌ها (SHAP)")
                    
                    # داده‌های SHAP
                    shap_df = pd.DataFrame({
                        'feature': shap_summary['features'],
                        'importance': shap_summary['importance'],
                        'direction': shap_summary['direction']
                    })
                    
                    fig_shap = px.bar(
                        shap_df,
                        x='importance',
                        y='feature',
                        orientation='h',
                        color='direction',
                        color_discrete_map={'مثبت': '#00CC96', 'منفی': '#EF553B'},
                        title="مقادیر میانگین |SHAP|"
                    )
                    
                    fig_shap.update_layout(
                        xaxis_title="میانگین |SHAP|",
                        yaxis_title="",
                        height=500
                    )
                    
                    st.plotly_chart(fig_shap, use_container_width=True)
                
                # تفسیر نمونه
                st.markdown("##### 🎯 تفسیر پیش‌بینی نمونه")
                
                sample_idx = st.slider(
                    "انتخاب نمونه:",
                    min_value=0,
                    max_value=min(99, len(st.session_state.X_test)-1),
                    value=0,
                    help="یک نمونه از داده‌های تست را برای تفسیر انتخاب کنید"
                )
                
                sample_df = st.session_state.X_test.iloc[[sample_idx]]
                explanation = explainer.explain_prediction(sample_df)
                
                st.markdown(f"""
                <div class="shap-box">
                    <h4 style="color: #2d3748; margin-top: 0;">📋 توضیح پیش‌بینی</h4>
                    <p style="font-size: 18px; margin: 10px 0;">
                        {explanation['summary']}
                    </p>
                </div>
                """, unsafe_allow_html=True)
                
                # نمایش تاثیر ویژگی‌ها
                if explanation['contributing_features']:
                    impact_df = pd.DataFrame(explanation['contributing_features'])
                    
                    fig_impact = px.bar(
                        impact_df.head(10),
                        x='shap_value',
                        y='feature',
                        orientation='h',
                        color='contribution',
                        color_discrete_map={'افزایش': '#00CC96', 'کاهش': '#EF553B'},
                        title="تاثیر ویژگی‌ها در این پیش‌بینی"
                    )
                    
                    fig_impact.update_layout(
                        xaxis_title="مقدار SHAP (تاثیر بر حقوق)",
                        yaxis_title="",
                        height=400
                    )
                    
                    st.plotly_chart(fig_impact, use_container_width=True)
                
            except Exception as e:
                st.warning(f"⚠️ محاسبه SHAP با خطا مواجه شد: {e}")
                
                # نمایش فقط اهمیت ویژگی
                fig_importance = st.session_state.visualizer.plot_feature_importance(
                    importance_df,
                    f"اهمیت ویژگی‌ها - {best_model_name}"
                )
                st.plotly_chart(fig_importance, use_container_width=True)
        
        # ========================================
        # نمودارهای ارزیابی
        # ========================================
        
        st.markdown("---")
        st.subheader("📈 نمودارهای ارزیابی")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # پیش‌بینی vs واقعی
            fig_pred = st.session_state.visualizer.plot_prediction_vs_actual(
                st.session_state.y_test,
                y_pred,
                f"{best_model_name} - پیش‌بینی vs واقعی"
            )
            st.plotly_chart(fig_pred, use_container_width=True)
        
        with col2:
            # Residuals
            fig_resid = st.session_state.visualizer.plot_residuals(
                st.session_state.y_test,
                y_pred
            )
            st.plotly_chart(fig_resid, use_container_width=True)
        
        # ========================================
        # تحلیل خطا
        # ========================================
        
        with st.expander("🔍 تحلیل دقیق خطاها", expanded=False):
            error_analysis = st.session_state.evaluator.error_analysis(
                st.session_state.y_test,
                y_pred,
                st.session_state.X_test
            )
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric(
                    "میانگین خطا",
                    format_currency(error_analysis['error_stats']['mean_error']),
                    delta=None
                )
            
            with col2:
                st.metric(
                    "میانه خطا",
                    format_currency(error_analysis['error_stats']['median_error']),
                    delta=None
                )
            
            with col3:
                st.metric(
                    "انحراف معیار خطا",
                    format_currency(error_analysis['error_stats']['std_error']),
                    delta=None
                )
            
            # توزیع خطاها
            error_dist = pd.DataFrame({
                'محدوده خطا': error_analysis['error_distribution']['bins'],
                'تعداد': error_analysis['error_distribution']['counts'],
                'درصد': error_analysis['error_distribution']['percentages']
            })
            
            st.dataframe(error_dist, use_container_width=True)
    
    # ========================================
    # پیش‌بینی با مدل
    # ========================================
    
    st.markdown("---")
    st.subheader("🎯 پیش‌بینی حقوق با مدل آموزش دیده")
    
    if st.session_state.models:
        col1, col2 = st.columns([1, 1])
        
        with col1:
            selected_model_pred = st.selectbox(
                "انتخاب مدل برای پیش‌بینی:",
                options=list(st.session_state.models.keys()),
                key="pred_model"
            )
        
        with col2:
            st.markdown("<br>", unsafe_allow_html=True)
            use_sample = st.checkbox("استفاده از نمونه تصادفی", value=True)
        
        if use_sample and st.session_state.X_test is not None:
            sample_idx = np.random.randint(0, len(st.session_state.X_test))
            sample_features = st.session_state.X_test.iloc[[sample_idx]]
            sample_actual = st.session_state.y_test.iloc[sample_idx]
            
            model = st.session_state.models[selected_model_pred]
            sample_pred = model.predict(sample_features)[0]
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.markdown("##### 📊 ویژگی‌های نمونه")
                features_df = pd.DataFrame({
                    'ویژگی': sample_features.columns,
                    'مقدار': sample_features.values[0]
                })
                st.dataframe(features_df, use_container_width=True, height=300)
            
            with col2:
                st.markdown("##### 💰 حقوق واقعی")
                st.markdown(f"""
                <div style="background: #48bb78; color: white; padding: 2rem; border-radius: 1rem; text-align: center;">
                    <p style="font-size: 48px; font-weight: bold; margin: 0;">{format_currency(sample_actual)}</p>
                    <p style="font-size: 16px; margin: 0;">حقوق واقعی</p>
                </div>
                """, unsafe_allow_html=True)
            
            with col3:
                st.markdown("##### 🤖 حقوق پیش‌بینی شده")
                error = sample_pred - sample_actual
                error_pct = (error / sample_actual) * 100
                
                st.markdown(f"""
                <div style="background: #4299e1; color: white; padding: 2rem; border-radius: 1rem; text-align: center;">
                    <p style="font-size: 48px; font-weight: bold; margin: 0;">{format_currency(sample_pred)}</p>
                    <p style="font-size: 16px; margin: 0;">خطا: {format_currency(error)} ({error_pct:.1f}%)</p>
                </div>
                """, unsafe_allow_html=True)
        
        else:
            st.info("برای پیش‌بینی، ابتدا مدل‌ها را آموزش دهید")

# ============================================
# فوتر
# ============================================

st.markdown("""
<div class="footer">
    <p>🚀 پروژه پیش‌بینی حقوق با توضیح‌پذیری مدل</p>
    <p>توسعه داده شده با ❤️ برای جامعه داده کاوی ایران</p>
    <p style="font-size: 12px; margin-top: 1rem;">نسخه ۱.۰.۰</p>
</div>
""", unsafe_allow_html=True)