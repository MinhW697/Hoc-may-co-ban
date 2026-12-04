# Bài 2: Đánh giá mô hình với Cross-Validation
from sklearn.datasets import load_digits
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import cross_val_score

# Tải dữ liệu digits: 1797 ảnh chữ số 8x8 (64 đặc trưng), 10 lớp
digits = load_digits()
X, y = digits.data, digits.target
print(f"Kích thước dữ liệu: {X.shape}")

# Khởi tạo mô hình Decision Tree
model = DecisionTreeClassifier(random_state=42)

# 5-fold cross-validation
scores = cross_val_score(model, X, y, cv=5, scoring="accuracy")

print("Accuracy của 5 lần chạy:", scores.round(4))
print(f"Accuracy trung bình: {scores.mean():.4f}")
print(f"Độ lệch chuẩn:       {scores.std():.4f}")
