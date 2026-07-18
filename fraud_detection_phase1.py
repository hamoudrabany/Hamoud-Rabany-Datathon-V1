#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
نموذج كشف الاحتيال في Mobile Money - BAMIS Datathon 2026
المرحلة 1: استكشاف وتنظيف البيانات
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

print("=" * 120)
print("🚀 نموذج كشف الاحتيال في Mobile Money - BAMIS")
print("=" * 120)

# ==================== المرحلة 1: قراءة البيانات ====================
print("\n📖 المرحلة 1: قراءة البيانات...")

# بدلاً من قراءة الملف الضخم كاملاً، نقرأه بـ chunks
DATA_PATH = '/mnt/user-data/uploads/DATASET_ESP-2026.csv'

# قراءة عينة من البيانات (أول 100,000 صف)
print("  ✓ قراءة عينة من البيانات (100,000 صف)...")

data_rows = []
headers = None
sample_size = 100000

with open(DATA_PATH, 'r', encoding='utf-8') as f:
    # قراءة رأس الأعمدة
    header_line = f.readline().strip()
    header_line = header_line.replace('""', '__QUOTE__')
    header_line = header_line.strip('"')
    header_line = header_line.replace('__QUOTE__', '"')
    
    parts = header_line.split(',')
    headers = [p.strip('"').strip() for p in parts]
    
    # قراءة البيانات
    for line_num, line in enumerate(f, 1):
        if line_num > sample_size:
            break
        
        line = line.strip()
        line = line.replace('""', '__QUOTE__')
        line = line.strip('"')
        line = line.replace('__QUOTE__', '"')
        
        parts = line.split(',')
        row = [p.strip('"').strip() for p in parts]
        
        if len(row) >= len(headers):
            row = row[:len(headers)]
            data_rows.append(row)

df = pd.DataFrame(data_rows, columns=headers)
print(f"  ✅ تم قراءة {len(df):,} صف و {len(headers)} عمود")

# ==================== المرحلة 2: تنظيف البيانات ====================
print("\n🧹 المرحلة 2: تنظيف البيانات...")

# تحويل أنواع البيانات
df['TRANSACTION_AMOUNT'] = pd.to_numeric(df['TRANSACTION_AMOUNT'], errors='coerce')
df['TRANSACTION_FEES'] = pd.to_numeric(df['TRANSACTION_FEES'], errors='coerce')
df['TRANSACTION_DATE'] = pd.to_datetime(df['TRANSACTION_DATE'], format='%d/%m/%y %H:%M:%S', errors='coerce')
df['REQUEST_DATE'] = pd.to_datetime(df['REQUEST_DATE'], format='%d/%m/%y %H:%M:%S', errors='coerce', utc=True)
df['RESPONSE_DATE'] = pd.to_datetime(df['RESPONSE_DATE'], format='%d/%m/%y %H:%M:%S', errors='coerce', utc=True)

# إزالة الصفوف مع قيم مفقودة في الأعمدة المهمة
df_clean = df.dropna(subset=['TRANSACTION_AMOUNT', 'TRANSACTION_DATE', 'SOURCE_CUSTOMER', 'SERVICE_CODE'])

print(f"  ✓ تم حذف {len(df) - len(df_clean):,} صف مع قيم مفقودة")
print(f"  ✅ البيانات النظيفة: {len(df_clean):,} صف")

# ==================== المرحلة 3: الإحصائيات الأساسية ====================
print("\n" + "=" * 120)
print("📊 الإحصائيات الأساسية")
print("=" * 120)

print(f"\n💰 المبالغ:")
print(f"  • الحد الأدنى: {df_clean['TRANSACTION_AMOUNT'].min():,.0f} MRU")
print(f"  • الحد الأقصى: {df_clean['TRANSACTION_AMOUNT'].max():,.0f} MRU")
print(f"  • المتوسط: {df_clean['TRANSACTION_AMOUNT'].mean():,.0f} MRU")
print(f"  • الوسيط: {df_clean['TRANSACTION_AMOUNT'].median():,.0f} MRU")

print(f"\n🔧 الخدمات ({df_clean['SERVICE_CODE'].nunique()}):")
service_stats = df_clean.groupby('SERVICE_CODE').agg({
    'TRANSACTION_CODE': 'count',
    'TRANSACTION_AMOUNT': ['sum', 'mean']
}).round(0)
for service in sorted(df_clean['SERVICE_CODE'].unique()):
    count = len(df_clean[df_clean['SERVICE_CODE'] == service])
    total = df_clean[df_clean['SERVICE_CODE'] == service]['TRANSACTION_AMOUNT'].sum()
    avg = df_clean[df_clean['SERVICE_CODE'] == service]['TRANSACTION_AMOUNT'].mean()
    print(f"  • {service}: {count:,} معاملة | {total:,.0f} MRU | متوسط {avg:,.0f}")

print(f"\n👥 العملاء:")
print(f"  • المرسلون الفريدون: {df_clean['SOURCE_CUSTOMER'].nunique():,}")
print(f"  • المستقبلون الفريدون: {df_clean['DESTINATION_CUSTOMER'].nunique():,}")

print(f"\n📱 القنوات:")
channels = df_clean['CHANNEL_TYPE'].value_counts()
for channel, count in channels.items():
    if channel:
        pct = (count / len(df_clean)) * 100
        print(f"  • {channel}: {count:,} ({pct:.1f}%)")

print(f"\n📊 حالة التحويلات:")
statuses = df_clean['TRANSACTION_STATUS'].value_counts()
for status, count in statuses.items():
    pct = (count / len(df_clean)) * 100
    print(f"  • {status}: {count:,} ({pct:.1f}%)")

print(f"\n🕐 الفترة الزمنية:")
print(f"  • من: {df_clean['TRANSACTION_DATE'].min()}")
print(f"  • إلى: {df_clean['TRANSACTION_DATE'].max()}")
print(f"  • عدد الأيام: {(df_clean['TRANSACTION_DATE'].max() - df_clean['TRANSACTION_DATE'].min()).days}")

# ==================== المرحلة 4: المتغيرات الأساسية ====================
print("\n" + "=" * 120)
print("🔨 المرحلة 3: بناء المتغيرات الذكية")
print("=" * 120)

print("\n📈 بناء المتغيرات...")

# 1. نسبة التجاوز (المبلغ / الحد)
# استخدام حدود خدمات مفترضة
thresholds = {
    'SERVICE_01': 50000, 'SERVICE_02': 50000, 'SERVICE_03': 100000, 'SERVICE_04': 100000,
    'SERVICE_05': 100000, 'SERVICE_06': 20000, 'SERVICE_07': 100000, 'SERVICE_08': 100000,
    'SERVICE_09': 100000, 'SERVICE_10': 50000, 'SERVICE_11': 100000, 'SERVICE_12': 100000,
}

df_clean['THRESHOLD'] = df_clean['SERVICE_CODE'].map(thresholds)
df_clean['RATIO_TO_THRESHOLD'] = df_clean['TRANSACTION_AMOUNT'] / df_clean['THRESHOLD']

# 2. كثافة العمليات لكل عميل في الـ 24 ساعة
df_clean['CUSTOMER_24H_OPS'] = df_clean.groupby('SOURCE_CUSTOMER')['TRANSACTION_CODE'].transform('count')

# 3. المبلغ الكلي للعميل في 24 ساعة
df_clean['CUSTOMER_24H_AMOUNT'] = df_clean.groupby('SOURCE_CUSTOMER')['TRANSACTION_AMOUNT'].transform('sum')

# 4. الانحراف عن العادة (المبلغ الحالي vs الوسيط التاريخي)
customer_median = df_clean.groupby('SOURCE_CUSTOMER')['TRANSACTION_AMOUNT'].median()
df_clean['CUSTOMER_MEDIAN'] = df_clean['SOURCE_CUSTOMER'].map(customer_median)
df_clean['DEVIATION_FROM_MEDIAN'] = (df_clean['TRANSACTION_AMOUNT'] - df_clean['CUSTOMER_MEDIAN']).abs() / (df_clean['CUSTOMER_MEDIAN'] + 1)

# 5. عدد المستقبلين المختلفين للعميل
df_clean['UNIQUE_RECIPIENTS'] = df_clean.groupby('SOURCE_CUSTOMER')['DESTINATION_CUSTOMER'].transform('nunique')

# 6. معدل الدخول والخروج (مؤشر الحساب الوسيط)
inbound = df_clean[df_clean['TRANSACTION_DIRECTION'] == 'IN'].groupby('SOURCE_CUSTOMER')['TRANSACTION_CODE'].count()
outbound = df_clean[df_clean['TRANSACTION_DIRECTION'] == 'OUT'].groupby('SOURCE_CUSTOMER')['TRANSACTION_CODE'].count()
df_clean['INOUT_RATIO'] = (df_clean['SOURCE_CUSTOMER'].map(inbound) / (df_clean['SOURCE_CUSTOMER'].map(outbound) + 1)).fillna(0)

# 7. هل يستخدم GIMTEL (خارج الشبكة)؟
df_clean['USES_GIMTEL'] = df_clean['DESTINATION_CUSTOMER'].notna().astype(int)

# 8. وقت المعالجة (المدة بين REQUEST و RESPONSE)
df_clean['PROCESSING_TIME'] = (df_clean['RESPONSE_DATE'] - df_clean['REQUEST_DATE']).dt.total_seconds()

print("\n✅ تم بناء المتغيرات التالية:")
print(f"  1. RATIO_TO_THRESHOLD - نسبة التجاوز للحد")
print(f"  2. CUSTOMER_24H_OPS - عدد العمليات في 24 ساعة")
print(f"  3. CUSTOMER_24H_AMOUNT - المبلغ الكلي في 24 ساعة")
print(f"  4. DEVIATION_FROM_MEDIAN - الانحراف عن العادة")
print(f"  5. UNIQUE_RECIPIENTS - عدد المستقبلين المختلفين")
print(f"  6. INOUT_RATIO - معدل الدخول/الخروج")
print(f"  7. USES_GIMTEL - استخدام البنوك الأخرى")
print(f"  8. PROCESSING_TIME - وقت المعالجة")

# ==================== المرحلة 5: القواعس الأولية ====================
print("\n" + "=" * 120)
print("⚙️  المرحلة 4: القواعس الأولية (Level 1)")
print("=" * 120)

print("\n📏 تطبيق القواعس...")

def calculate_fraud_score_v1(row):
    """
    نسخة أولية من نموذج كشف الاحتيال
    درجة من 0 (آمن) إلى 1 (احتيال)
    """
    score = 0
    
    # القاعدة 1: تجاوز الحد (وزن: 0.3)
    if row['RATIO_TO_THRESHOLD'] > 1.0:
        score += 0.3
    
    # القاعدة 2: تجزئة مريبة (وزن: 0.2)
    # تحويلات متعددة قريبة جداً من الحد
    if 0.9 < row['RATIO_TO_THRESHOLD'] < 1.0 and row['CUSTOMER_24H_OPS'] > 5:
        score += 0.2
    
    # القاعدة 3: حساب وسيط (وزن: 0.25)
    # يدخل تقريباً كل ما يخرج
    if row['INOUT_RATIO'] > 0.8 and row['INOUT_RATIO'] < 1.1:
        score += 0.15
    
    # القاعدة 4: عمليات متعددة في فترة قصيرة (وزن: 0.15)
    if row['CUSTOMER_24H_OPS'] > 50:
        score += 0.15
    
    # القاعدة 5: انحراف كبير عن العادة (وزن: 0.1)
    if row['DEVIATION_FROM_MEDIAN'] > 5:
        score += 0.1
    
    # القاعدة 6: استخدام GIMTEL بشكل مريب (وزن: 0.05)
    if row['USES_GIMTEL'] == 1 and row['CUSTOMER_24H_OPS'] > 20:
        score += 0.05
    
    return min(score, 1.0)

df_clean['FRAUD_SCORE_V1'] = df_clean.apply(calculate_fraud_score_v1, axis=1)

print("\n✅ تم حساب درجات الاحتيال")

# ==================== النتائج ====================
print("\n" + "=" * 120)
print("📊 النتائج الأولية")
print("=" * 120)

print("\n🎯 توزيع درجات الاحتيال:")
print(f"  • متوسط الدرجة: {df_clean['FRAUD_SCORE_V1'].mean():.3f}")
print(f"  • الوسيط: {df_clean['FRAUD_SCORE_V1'].median():.3f}")
print(f"  • الحد الأقصى: {df_clean['FRAUD_SCORE_V1'].max():.3f}")

# تقسيم إلى فئات
high_risk = len(df_clean[df_clean['FRAUD_SCORE_V1'] >= 0.7])
medium_risk = len(df_clean[(df_clean['FRAUD_SCORE_V1'] >= 0.4) & (df_clean['FRAUD_SCORE_V1'] < 0.7)])
low_risk = len(df_clean[df_clean['FRAUD_SCORE_V1'] < 0.4])

print(f"\n📊 توزيع المخاطر:")
print(f"  • عالية الخطر (≥0.7): {high_risk:,} ({100*high_risk/len(df_clean):.1f}%)")
print(f"  • متوسطة الخطر (0.4-0.7): {medium_risk:,} ({100*medium_risk/len(df_clean):.1f}%)")
print(f"  • منخفضة الخطر (<0.4): {low_risk:,} ({100*low_risk/len(df_clean):.1f}%)")

# أعلى 10 تحويلات خطر
print(f"\n⚠️  أعلى 10 تحويلات خطر:")
top_risky = df_clean.nlargest(10, 'FRAUD_SCORE_V1')[
    ['TRANSACTION_CODE', 'SOURCE_CUSTOMER', 'TRANSACTION_AMOUNT', 'SERVICE_CODE', 
     'RATIO_TO_THRESHOLD', 'CUSTOMER_24H_OPS', 'FRAUD_SCORE_V1']
]

for idx, row in top_risky.iterrows():
    print(f"  • {row['TRANSACTION_CODE']}: {row['FRAUD_SCORE_V1']:.2f} - "
          f"العميل {row['SOURCE_CUSTOMER'][:10]}... | "
          f"{row['TRANSACTION_AMOUNT']:,.0f} MRU | "
          f"{row['RATIO_TO_THRESHOLD']:.1f}x الحد")

# حفظ البيانات
print(f"\n💾 حفظ البيانات...")
df_clean.to_parquet('/home/claude/fraud_detection_sample.parquet', index=False)
print(f"✅ تم الحفظ في: /home/claude/fraud_detection_sample.parquet")

print("\n" + "=" * 120)
print("✨ انتهت المرحلة الأولى بنجاح!")
print("=" * 120)
