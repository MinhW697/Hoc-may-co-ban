# Bài 3: Phân loại với Cây quyết định (Decision Tree)
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report

# Dùng lại dữ liệu iris và cách chia 7:3 như Bài 1
iris = load_iris()
X, y = iris.data, iris.target
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# Mô hình KNN (Bài 1)
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)
acc_knn = accuracy_score(y_test, knn.predict(X_test))

# Mô hình Cây quyết định
tree = DecisionTreeClassifier(random_state=42)
tree.fit(X_train, y_train)
y_pred_tree = tree.predict(X_test)
acc_tree = accuracy_score(y_test, y_pred_tree)

# So sánh độ chính xác
print(f"Độ chính xác KNN (k=5)      : {acc_knn:.4f}")
print(f"Độ chính xác Decision Tree  : {acc_tree:.4f}")
if acc_tree > acc_knn:
    print("=> Decision Tree cho kết quả tốt hơn trên tập kiểm tra này.")
elif acc_tree < acc_knn:
    print("=> KNN cho kết quả tốt hơn trên tập kiểm tra này.")
else:
    print("=> Hai mô hình có độ chính xác bằng nhau.")

# Báo cáo phân loại của Cây quyết định
print("\nClassification report - Decision Tree:")
print(classification_report(y_test, y_pred_tree, target_names=iris.target_names))

# Độ quan trọng của từng đặc trưng (ưu điểm: cây quyết định dễ giải thích)
print("Độ quan trọng của đặc trưng (feature importance):")
for name, imp in zip(iris.feature_names, tree.feature_importances_):
    print(f"  {name:<20}: {imp:.4f}")

# NHẬN XÉT: So sánh KNN và Cây quyết định trong ứng dụng thực tế
# 1. Tính dễ hiểu:
#    - Decision Tree: rất dễ giải thích, có thể vẽ cây thành các luật "nếu ... thì ...",
#      biết được đặc trưng nào quan trọng (ví dụ petal length/width ở iris).
#    - KNN: khó giải thích hơn, chỉ biết "mẫu này giống k mẫu gần nhất", không ra luật cụ thể.
# 2. Tốc độ huấn luyện / dự đoán:
#    - KNN: huấn luyện gần như tức thì (chỉ lưu dữ liệu) nhưng dự đoán CHẬM vì phải tính
#      khoảng cách tới toàn bộ dữ liệu huấn luyện -> không phù hợp với dữ liệu rất lớn.
#    - Decision Tree: huấn luyện tốn thời gian hơn nhưng dự đoán RẤT NHANH (chỉ đi từ gốc
#      xuống lá, độ phức tạp ~ độ sâu cây).
# 3. Tiền xử lý dữ liệu:
#    - KNN: nhạy với thang đo, BẮT BUỘC chuẩn hóa (StandardScaler/MinMaxScaler); bị ảnh hưởng
#      bởi đặc trưng nhiễu và "lời nguyền số chiều" khi có nhiều đặc trưng.
#    - Decision Tree: không cần chuẩn hóa, xử lý được cả dữ liệu số lẫn phân loại.
# 4. Nhược điểm:
#    - KNN: tốn bộ nhớ (lưu toàn bộ dữ liệu), cần chọn k phù hợp.
#    - Decision Tree: dễ overfitting nếu cây quá sâu (cần giới hạn max_depth, min_samples_leaf),
#      không ổn định - dữ liệu thay đổi nhỏ có thể sinh ra cây khác hẳn.
# => Cần giải thích được quyết định / dự đoán nhanh: chọn Decision Tree.
#    Dữ liệu nhỏ, ít chiều, ranh giới phức tạp: KNN là lựa chọn đơn giản và hiệu quả.
