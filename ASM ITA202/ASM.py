# =====================================================================
# ASSIGNMENT ITA202 - GIAI ĐOẠN 1
# Chuẩn bị dữ liệu và Xây dựng mô hình cơ sở
# Bài toán: Dự đoán chất lượng rượu vang đỏ (Wine Quality - WineQT.csv)
#   -> Phân loại nhị phân: rượu "ngon" (quality >= 6) / "không ngon" (quality <= 5)
#   -> Mô hình cơ sở: Logistic Regression
# =====================================================================
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report,
                             ConfusionMatrixDisplay)

# Thư mục chứa file code -> đọc/ghi file theo đường dẫn tương đối, chạy máy nào cũng được
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IMG_DIR = os.path.join(BASE_DIR, "images")
os.makedirs(IMG_DIR, exist_ok=True)

# ---------------------------------------------------------------------
# 1. CHỌN VÀ KHÁM PHÁ DỮ LIỆU
# ---------------------------------------------------------------------
df = pd.read_csv(os.path.join(BASE_DIR, "WineQT.csv"))
print("Kích thước:", df.shape)
print("\n5 dòng đầu của dữ liệu:")
print(df.head())
print("\nThông tin dataset:")
df.info()
print("\nMô tả dataset:")
print(df.describe().T)
print("\nPhân bố nhãn quality:")
print(df["quality"].value_counts().sort_index())

# ---------------------------------------------------------------------
# 2. LÀM SẠCH DỮ LIỆU
# ---------------------------------------------------------------------
# 2.1 Bỏ cột Id (chỉ là số thứ tự, không mang thông tin dự đoán)
df = df.drop(columns=["Id"])

# 2.2 Giá trị khuyết thiếu (NaN): nếu có thì điền bằng trung vị (median) của cột
print("\nSố giá trị NaN mỗi cột:")
print(df.isnull().sum())
df = df.fillna(df.median(numeric_only=True))

# 2.3 Dòng trùng lặp
print("\nSố dòng trùng lặp:", df.duplicated().sum())
df = df.drop_duplicates().reset_index(drop=True)
print("Kích thước sau khi bỏ trùng:", df.shape)

# 2.4 Giá trị ngoại lệ (Outliers) - phương pháp IQR
# Không xóa dòng (dữ liệu ít, xóa sẽ mất thông tin) mà "cắt" (clip) giá trị
# về ngưỡng [Q1 - 1.5*IQR, Q3 + 1.5*IQR] cho các cột đặc trưng.
features = [c for c in df.columns if c != "quality"]

# Vẽ boxplot TRƯỚC khi xử lý ngoại lệ
plt.figure(figsize=(14, 6))
sns.boxplot(data=(df[features] - df[features].mean()) / df[features].std())
plt.xticks(rotation=45, ha="right")
plt.title("Boxplot các đặc trưng (đã chuẩn hóa z-score) - trước khi xử lý outlier")
plt.tight_layout()
plt.savefig(os.path.join(IMG_DIR, "1_boxplot_truoc_xu_ly.png"))
plt.close()

print("\nSố giá trị ngoại lệ (IQR) mỗi cột:")
for col in features:
    q1, q3 = df[col].quantile([0.25, 0.75])
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    n_out = ((df[col] < lower) | (df[col] > upper)).sum()
    print(f"  {col:<22}: {n_out}")
    df[col] = df[col].clip(lower, upper)

# Lưu dữ liệu đã làm sạch (dùng lại cho Giai đoạn 2)
df.to_csv(os.path.join(BASE_DIR, "WineQT_cleaned.csv"), index=False)
print("\nĐã lưu dữ liệu sạch: WineQT_cleaned.csv -", df.shape)

# ---------------------------------------------------------------------
# TRỰC QUAN HÓA DỮ LIỆU
# ---------------------------------------------------------------------
# Phân bố điểm quality
plt.figure(figsize=(6, 4))
sns.countplot(x="quality", data=df, color="steelblue")
plt.title("Phân bố điểm chất lượng rượu (quality)")
plt.tight_layout()
plt.savefig(os.path.join(IMG_DIR, "2_phan_bo_quality.png"))
plt.close()

# Ma trận tương quan
plt.figure(figsize=(10, 8))
sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Ma trận tương quan giữa các đặc trưng")
plt.tight_layout()
plt.savefig(os.path.join(IMG_DIR, "3_tuong_quan.png"))
plt.close()

print("\nTương quan của các đặc trưng với quality:")
print(df.corr()["quality"].drop("quality").sort_values(ascending=False))

# ---------------------------------------------------------------------
# 3. TIỀN XỬ LÝ: tạo nhãn, chia Train/Test 80/20, chuẩn hóa
# ---------------------------------------------------------------------
# Nhãn nhị phân: 1 = ngon (quality >= 6), 0 = không ngon (quality <= 5)
X = df[features]
y = (df["quality"] >= 6).astype(int)
print("\nPhân bố nhãn nhị phân (0 = không ngon, 1 = ngon):")
print(y.value_counts())

# stratify=y để tỉ lệ 2 lớp trong train/test giống nhau
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print("Train:", X_train.shape, "| Test:", X_test.shape)

# Chuẩn hóa: fit trên tập train, chỉ transform tập test (tránh rò rỉ dữ liệu)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ---------------------------------------------------------------------
# 4. HUẤN LUYỆN MÔ HÌNH CƠ SỞ: LOGISTIC REGRESSION
# ---------------------------------------------------------------------
model = LogisticRegression(max_iter=1000, random_state=42)
model.fit(X_train_scaled, y_train)
y_pred = model.predict(X_test_scaled)

# ---------------------------------------------------------------------
# 5. ĐÁNH GIÁ BAN ĐẦU
# ---------------------------------------------------------------------
print("\n===== KẾT QUẢ MÔ HÌNH CƠ SỞ (Logistic Regression) =====")
print(f"Accuracy  (train): {accuracy_score(y_train, model.predict(X_train_scaled)):.4f}")
print(f"Accuracy  (test) : {accuracy_score(y_test, y_pred):.4f}")
print(f"Precision (test) : {precision_score(y_test, y_pred):.4f}")
print(f"Recall    (test) : {recall_score(y_test, y_pred):.4f}")
print(f"F1-score  (test) : {f1_score(y_test, y_pred):.4f}")
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("\nClassification report:")
print(classification_report(y_test, y_pred, target_names=["Không ngon", "Ngon"]))

# Vẽ confusion matrix
ConfusionMatrixDisplay.from_predictions(
    y_test, y_pred, display_labels=["Không ngon", "Ngon"], cmap="Blues"
)
plt.title("Confusion Matrix - Logistic Regression")
plt.tight_layout()
plt.savefig(os.path.join(IMG_DIR, "4_confusion_matrix_logreg.png"))
plt.close()

# Hệ số của Logistic Regression: đặc trưng nào ảnh hưởng mạnh tới việc rượu "ngon"
coef = pd.Series(model.coef_[0], index=features).sort_values()
plt.figure(figsize=(8, 5))
coef.plot(kind="barh", color=["tomato" if v < 0 else "seagreen" for v in coef])
plt.title("Hệ số Logistic Regression (dương = tăng khả năng rượu ngon)")
plt.tight_layout()
plt.savefig(os.path.join(IMG_DIR, "5_he_so_logreg.png"))
plt.close()

print("Đã lưu các biểu đồ vào thư mục images/")
