# Bài 1: Sử dụng Random Forest Classifier
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Tải dữ liệu wine: 178 mẫu, 13 đặc trưng, 3 lớp
wine = load_wine()
X, y = wine.data, wine.target

# Chia Train/Test (80/20)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Train: {X_train.shape[0]} mẫu | Test: {X_test.shape[0]} mẫu")

# Khởi tạo và huấn luyện hai mô hình
dt = DecisionTreeClassifier(random_state=42)
rf = RandomForestClassifier(n_estimators=100, random_state=42)
dt.fit(X_train, y_train)
rf.fit(X_train, y_train)

# Dự đoán và tính accuracy trên tập Test
acc_dt = accuracy_score(y_test, dt.predict(X_test))
acc_rf = accuracy_score(y_test, rf.predict(X_test))
print(f"Accuracy Decision Tree: {acc_dt:.4f}")
print(f"Accuracy Random Forest: {acc_rf:.4f}")

# So sánh kết quả
if acc_rf > acc_dt:
    print(f"=> Random Forest tốt hơn Decision Tree {(acc_rf - acc_dt) * 100:.2f} điểm %")
elif acc_rf < acc_dt:
    print(f"=> Decision Tree tốt hơn Random Forest {(acc_dt - acc_rf) * 100:.2f} điểm %")
else:
    print("=> Hai mô hình có độ chính xác bằng nhau")

print("""
Giải thích:
- Decision Tree: chỉ một cây, dễ học thuộc dữ liệu train (variance cao).
- Random Forest: gồm 100 cây, mỗi cây học trên một mẫu bootstrap và chỉ xét
  một phần đặc trưng ngẫu nhiên ở mỗi nút. Kết hợp dự đoán của nhiều cây khác
  nhau giúp giảm variance -> ít overfitting và thường chính xác hơn.
""")
