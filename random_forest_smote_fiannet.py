
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    roc_curve,
    roc_auc_score
)
from imblearn.over_sampling import SMOTE

# =====================================================
# 1. LOAD DATA
# =====================================================
FILE_NAME = "Data_FianNet_Clean_Dataset_RF(1).xlsx"

df = pd.read_excel(FILE_NAME)

print("="*60)
print("DATASET FIAN NET")
print("="*60)
print(df.head())
print("\nJumlah Data :", len(df))

# =====================================================
# 2. ENCODING
# =====================================================
le = LabelEncoder()
df["Tipe_Pembayaran_enc"] = le.fit_transform(df["Tipe_Pembayaran"])

features = [
    "Paket_Mbps (Feature)",
    "Jumlah Keluhan (Feature)",
    "Lama_Berlangganan_Hari",
    "Tipe_Pembayaran_enc"
]

X = df[features]
y = df["Churn_Label"]

print("\nDistribusi Awal")
print(y.value_counts())

plt.figure(figsize=(5,4))
y.value_counts().sort_index().plot(kind="bar")
plt.xticks([0,1],["Tidak Churn","Churn"],rotation=0)
plt.title("Distribusi Data Sebelum SMOTE")
plt.tight_layout()
plt.savefig("distribusi_sebelum_smote.png",dpi=300)
plt.close()

# =====================================================
# 3. SPLIT DATA
# =====================================================
X_train,X_test,y_train,y_test=train_test_split(
    X,y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nData Train :",len(X_train))
print("Data Test  :",len(X_test))

# =====================================================
# 4. SMOTE
# =====================================================
smote=SMOTE(random_state=42)
X_train_smote,y_train_smote=smote.fit_resample(X_train,y_train)

print("\nDistribusi Setelah SMOTE")
print(pd.Series(y_train_smote).value_counts())

plt.figure(figsize=(5,4))
pd.Series(y_train_smote).value_counts().sort_index().plot(kind="bar")
plt.xticks([0,1],["Tidak Churn","Churn"],rotation=0)
plt.title("Distribusi Data Setelah SMOTE")
plt.tight_layout()
plt.savefig("distribusi_setelah_smote.png",dpi=300)
plt.close()

# =====================================================
# 5. RANDOM FOREST
# =====================================================
rf=RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

rf.fit(X_train_smote,y_train_smote)

y_pred=rf.predict(X_test)
y_prob=rf.predict_proba(X_test)[:,1]

# =====================================================
# 6. EVALUASI
# =====================================================
cm=confusion_matrix(y_test,y_pred)

accuracy=accuracy_score(y_test,y_pred)
precision=precision_score(y_test,y_pred,zero_division=0)
recall=recall_score(y_test,y_pred,zero_division=0)
f1=f1_score(y_test,y_pred,zero_division=0)
auc=roc_auc_score(y_test,y_prob)

print("\n"+"="*60)
print("HASIL RANDOM FOREST + SMOTE")
print("="*60)
print(f"Accuracy : {accuracy:.4f} ({accuracy*100:.2f}%)")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"F1 Score : {f1:.4f}")
print(f"AUC      : {auc:.4f}")

print("\nConfusion Matrix")
print(cm)

print("\nClassification Report")
print(classification_report(
    y_test,
    y_pred,
    target_names=["Tidak Churn","Churn"]
))

# =====================================================
# 7. CONFUSION MATRIX
# =====================================================
plt.figure(figsize=(6,5))
plt.imshow(cm,cmap="Blues")
plt.title("Confusion Matrix")
plt.colorbar()

labels=["Tidak Churn","Churn"]
plt.xticks([0,1],labels)
plt.yticks([0,1],labels)

for i in range(2):
    for j in range(2):
        plt.text(j,i,str(cm[i,j]),ha="center",va="center")

plt.xlabel("Prediksi")
plt.ylabel("Aktual")
plt.tight_layout()
plt.savefig("confusion_matrix_rf_smote.png",dpi=300)
plt.close()

# =====================================================
# 8. METRIK
# =====================================================
metrics=["Accuracy","Precision","Recall","F1-Score"]
values=[accuracy,precision,recall,f1]

plt.figure(figsize=(6,4))
bars=plt.bar(metrics,values)
for b,v in zip(bars,values):
    plt.text(b.get_x()+b.get_width()/2,v+0.01,f"{v:.3f}",ha="center")
plt.ylim(0,1.1)
plt.tight_layout()
plt.savefig("evaluasi_rf_smote.png",dpi=300)
plt.close()

# =====================================================
# 9. FEATURE IMPORTANCE
# =====================================================
importance=rf.feature_importances_

idx=np.argsort(importance)

plt.figure(figsize=(7,4))
plt.barh(np.array(features)[idx],importance[idx])
plt.xlabel("Importance")
plt.tight_layout()
plt.savefig("feature_importance_rf_smote.png",dpi=300)
plt.close()

# =====================================================
# 10. ROC CURVE
# =====================================================
fpr,tpr,_=roc_curve(y_test,y_prob)

plt.figure(figsize=(6,5))
plt.plot(fpr,tpr,label=f"AUC={auc:.3f}")
plt.plot([0,1],[0,1],'--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.tight_layout()
plt.savefig("roc_curve_rf_smote.png",dpi=300)
plt.close()

print("\nSemua gambar berhasil disimpan:")
print("- distribusi_sebelum_smote.png")
print("- distribusi_setelah_smote.png")
print("- confusion_matrix_rf_smote.png")
print("- evaluasi_rf_smote.png")
print("- feature_importance_rf_smote.png")
print("- roc_curve_rf_smote.png")
