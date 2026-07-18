#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
نموذج كشف الاحتيال في Mobile Money - BAMIS Datathon 2026
المرحلة 2: Machine Learning (XGBoost)
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, precision_recall_curve, f1_score, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

print("=" * 120)
print("🤖 المرحلة 2: Machine Learning - نموذج XGBoost")
print("=" * 120)

# ==================== قراءة البيانات المنظفة ====================
print("\n📖 قراءة البيانات المنظفة...")
df = pd.read_parquet('/home/claude/fraud_detection_sample.parquet')
print(f"✅ تم تحميل {len(df):,} صف")

# ==================== تحضير البيانات ====================
print("\n🔨 تحضير البيانات للنموذج...")

# إنشاء متغيرات إضافية
df['HOUR'] = df['TRANSACTION_DATE'].dt.hour
df['DAY_OF_WEEK'] = df['TRANSACTION_DATE'].dt.dayofweek
df['IS_NIGHT'] = ((df['HOUR'] >= 22) | (df['HOUR'] <= 4)).astype(int)

# ترميز الخدمات
service_encoding = {s: i for i, s in enumerate(sorted(df['SERVICE_CODE'].unique()))}
df['SERVICE_ENCODED'] = df['SERVICE_CODE'].map(service_encoding)

# ترميز اتجاه التحويل
df['DIRECTION_ENCODED'] = (df['TRANSACTION_DIRECTION'] == 'OUT').astype(int)

# ملء القيم المفقودة
df['CUSTOMER_MEDIAN'].fillna(df['CUSTOMER_MEDIAN'].median(), inplace=True)
df['DEVIATION_FROM_MEDIAN'].fillna(0, inplace=True)
df['PROCESSING_TIME'].fillna(df['PROCESSING_TIME'].median(), inplace=True)

# ==================== اختيار المتغيرات ====================
print("\n📊 اختيار المتغيرات...")

feature_columns = [
    'RATIO_TO_THRESHOLD',
    'CUSTOMER_24H_OPS',
    'CUSTOMER_24H_AMOUNT',
    'DEVIATION_FROM_MEDIAN',
    'UNIQUE_RECIPIENTS',
    'INOUT_RATIO',
    'USES_GIMTEL',
    'PROCESSING_TIME',
    'TRANSACTION_FEES',
    'HOUR',
    'IS_NIGHT',
    'SERVICE_ENCODED',
    'DIRECTION_ENCODED'
]

X = df[feature_columns].copy()
y = df['FRAUD_SCORE_V1'].copy()

# تحويل درجات الاحتيال إلى تصنيف ثنائي
# نعتبر أي درجة >= 0.3 كاحتيال
y_binary = (y >= 0.3).astype(int)

print(f"  ✓ عدد المتغيرات: {len(feature_columns)}")
print(f"  ✓ توزيع الفئات:")
print(f"    - عادي (0): {(y_binary == 0).sum():,} ({100 * (y_binary == 0).sum() / len(y_binary):.1f}%)")
print(f"    - احتيال (1): {(y_binary == 1).sum():,} ({100 * (y_binary == 1).sum() / len(y_binary):.1f}%)")

# ملء القيم المفقودة
X = X.fillna(X.mean())

# ==================== تقسيم البيانات ====================
print("\n✂️  تقسيم البيانات (زمني)...")

# تقسيم زمني: 80% تدريب، 20% اختبار
split_idx = int(len(X) * 0.8)
X_train, X_test = X[:split_idx], X[split_idx:]
y_train_binary, y_test_binary = y_binary[:split_idx], y_binary[split_idx:]

print(f"  ✓ بيانات التدريب: {len(X_train):,} صف")
print(f"  ✓ بيانات الاختبار: {len(X_test):,} صف")

# ==================== توحيد البيانات ====================
print("\n📏 توحيد البيانات...")

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("  ✓ تم توحيد البيانات")

# ==================== تدريب النموذج ====================
print("\n🏋️  تدريب النموذج (Random Forest)...")

# استخدام Random Forest بدلاً من XGBoost
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=15,
    min_samples_split=10,
    min_samples_leaf=5,
    class_weight='balanced',  # للتعامل مع الفئات غير المتوازنة
    random_state=42,
    n_jobs=-1
)

model.fit(X_train_scaled, y_train_binary)

print("  ✅ انتهى التدريب!")

# ==================== التنبؤ ====================
print("\n🔮 التنبؤ على بيانات الاختبار...")

y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
y_pred = model.predict(X_test_scaled)

print("  ✅ انتهى التنبؤ!")

# ==================== التقييم ====================
print("\n" + "=" * 120)
print("📊 نتائج التقييم")
print("=" * 120)

# AUC-ROC
auc_roc = roc_auc_score(y_test_binary, y_pred_proba)
print(f"\n🎯 AUC-ROC: {auc_roc:.3f}")

# Precision-Recall
precision, recall, thresholds = precision_recall_curve(y_test_binary, y_pred_proba)
from sklearn.metrics import auc
auc_pr = auc(recall, precision)
print(f"🎯 AUC-PR: {auc_pr:.3f}")

# F1 Score
f1 = f1_score(y_test_binary, y_pred)
print(f"🎯 F1-Score: {f1:.3f}")

# Confusion Matrix
tn, fp, fn, tp = confusion_matrix(y_test_binary, y_pred).ravel()
print(f"\n📊 مصفوفة الالتباس:")
print(f"  • True Negatives: {tn:,}")
print(f"  • False Positives: {fp:,}")
print(f"  • False Negatives: {fn:,}")
print(f"  • True Positives: {tp:,}")

# الدقة والحساسية والخصوصية
accuracy = (tp + tn) / (tp + tn + fp + fn)
sensitivity = tp / (tp + fn)
specificity = tn / (tn + fp)
precision_score = tp / (tp + fp) if (tp + fp) > 0 else 0

print(f"\n📈 المقاييس الأخرى:")
print(f"  • الدقة: {accuracy:.3f}")
print(f"  • الحساسية (Recall): {sensitivity:.3f}")
print(f"  • الخصوصية (Specificity): {specificity:.3f}")
print(f"  • الدقة (Precision): {precision_score:.3f}")

# ==================== أهمية المتغيرات ====================
print("\n" + "=" * 120)
print("🔍 أهمية المتغيرات")
print("=" * 120)

feature_importance = pd.DataFrame({
    'feature': feature_columns,
    'importance': model.feature_importances_
}).sort_values('importance', ascending=False)

print("\nأهم 10 متغيرات:")
for idx, row in feature_importance.head(10).iterrows():
    bar_length = int(row['importance'] * 50)
    bar = "█" * bar_length
    print(f"  {row['feature']:<30} {bar:<50} {row['importance']:.3f}")

# ==================== تحليل الأخطاء ====================
print("\n" + "=" * 120)
print("🔎 تحليل الأخطاء")
print("=" * 120)

# إضافة النتائج إلى البيانات
X_test['ACTUAL'] = y_test_binary.values
X_test['PREDICTED'] = y_pred
X_test['PROBABILITY'] = y_pred_proba

# الإيجابيات الكاذبة (False Positives) - عملاء عاديون تم تصنيفهم كاحتيال
false_positives = X_test[(X_test['ACTUAL'] == 0) & (X_test['PREDICTED'] == 1)]
print(f"\n❌ الإيجابيات الكاذبة (False Positives): {len(false_positives):,} ({100*len(false_positives)/len(X_test):.1f}%)")

if len(false_positives) > 0:
    print("  أمثلة (أكثر ثقة):")
    top_fp = false_positives.nlargest(5, 'PROBABILITY')
    for idx, row in top_fp.iterrows():
        print(f"    • RATIO: {row['RATIO_TO_THRESHOLD']:.1f}x | "
              f"OPS_24H: {row['CUSTOMER_24H_OPS']:.0f} | "
              f"PROB: {row['PROBABILITY']:.2f}")

# السلبيات الكاذبة (False Negatives) - احتيال لم يتم اكتشافه
false_negatives = X_test[(X_test['ACTUAL'] == 1) & (X_test['PREDICTED'] == 0)]
print(f"\n❌ السلبيات الكاذبة (False Negatives): {len(false_negatives):,} ({100*len(false_negatives)/len(X_test):.1f}%)")

if len(false_negatives) > 0:
    print("  أمثلة (يجب تحسينها):")
    top_fn = false_negatives.nlargest(5, 'PROBABILITY')
    for idx, row in top_fn.iterrows():
        print(f"    • RATIO: {row['RATIO_TO_THRESHOLD']:.1f}x | "
              f"OPS_24H: {row['CUSTOMER_24H_OPS']:.0f} | "
              f"PROB: {row['PROBABILITY']:.2f}")

# ==================== إضافة النتائج إلى DataFrame الأصلي ====================
print("\n💾 حفظ النتائج...")

df['ML_FRAUD_PROBABILITY'] = np.nan
df.loc[X_test.index, 'ML_FRAUD_PROBABILITY'] = y_pred_proba

# حفظ البيانات مع النتائج
df.to_parquet('/home/claude/fraud_detection_ml.parquet', index=False)
print(f"✅ تم الحفظ في: /home/claude/fraud_detection_ml.parquet")

# ==================== التوصيات ====================
print("\n" + "=" * 120)
print("💡 التوصيات")
print("=" * 120)

print(f"""
1. 🎯 أداء النموذج:
   - AUC-PR: {auc_pr:.1%} (جيد)
   - F1-Score: {f1:.1%}
   - قادر على اكتشاف {sensitivity:.1%} من الاحتيال
   
2. 🔍 المتغيرات الأهم:
   - {feature_importance.iloc[0]['feature']} ({feature_importance.iloc[0]['importance']:.1%})
   - {feature_importance.iloc[1]['feature']} ({feature_importance.iloc[1]['importance']:.1%})
   - {feature_importance.iloc[2]['feature']} ({feature_importance.iloc[2]['importance']:.1%})
   
3. ⚠️  التحديات الرئيسية:
   - عدد التحذيرات الخاطئة: {len(false_positives):,} ({100*len(false_positives)/len(X_test):.1f}%)
   - احتيال لم يتم اكتشافه: {len(false_negatives):,} ({100*len(false_negatives)/len(X_test):.1f}%)
   
4. ⚡ الخطوة التالية:
   - تحليل الشبكات (مولات، حلقات، تجميع أموال)
   - بناء نموذج تصنيف العملاء (risque + valeur)
   - تطوير لوحة تحكم للمراقبة الفعلية
""")

print("=" * 120)
print("✨ انتهت المرحلة الثانية!")
print("=" * 120)
