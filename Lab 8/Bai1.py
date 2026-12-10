# Bài 1: Nắm bắt dữ liệu và Tiền xử lý
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)

# Tạo dữ liệu giả lập theo cấu trúc bài toán Churn Prediction (Phân loại nhị phân):
# 1000 khách hàng, 8 đặc trưng, nhãn 1 = rời bỏ (churn), 0 = ở lại
feature_names = ["tenure", "monthly_charges", "total_charges", "num_products",
                 "support_calls", "contract_length", "late_payments", "usage_hours"]
X, y = make_classification(n_samples=1000, n_features=8, n_informative=5,
                           n_redundant=2, weights=[0.7, 0.3], random_state=42)

# Gom vào DataFrame để quan sát (EDA cơ bản)
df = pd.DataFrame(X, columns=feature_names)
df["churn"] = y
print("5 dòng đầu tiên:")
print(df.head().round(3))
print("\nKích thước dữ liệu:", df.shape)
print("Số giá trị khuyết thiếu:", df.isnull().sum().sum())
print("\nPhân bố nhãn (churn):")
print(df["churn"].value_counts().rename({0: "0 - Ở lại", 1: "1 - Rời bỏ"}))

# Tách đặc trưng (X) và nhãn (y)
X = df.drop(columns="churn")
y = df["churn"]
print(f"\nX: {X.shape} | y: {y.shape}")

# Chia Train/Test theo tỉ lệ 75% - 25%, stratify để giữ tỉ lệ nhãn
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)
print(f"Train: {X_train.shape[0]} mẫu | Test: {X_test.shape[0]} mẫu")
print(f"Tỉ lệ churn - Train: {y_train.mean():.2%} | Test: {y_test.mean():.2%}")
