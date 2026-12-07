# Bài 3: Chuẩn bị dữ liệu cho Mini Project (Titanic)
import pandas as pd

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)

# Tải dữ liệu từ URL công khai
url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
df = pd.read_csv(url)

print("5 dòng đầu tiên:")
print(df.head())

print("\nThông tin dữ liệu:")
df.info()

print("\nTóm tắt thống kê:")
print(df.describe())

# Nhận diện các cột có giá trị khuyết thiếu
missing = df.isnull().sum()
missing = missing[missing > 0].sort_values(ascending=False)
print("\nCác cột có giá trị khuyết thiếu:")
print(pd.DataFrame({
    "Số lượng": missing,
    "Tỷ lệ (%)": (missing / len(df) * 100).round(2),
}))

print("""
Hướng xử lý cho Mini Project:
- Cabin: thiếu quá nhiều -> bỏ cột (hoặc tạo cột mới: có/không có Cabin).
- Age: điền bằng trung vị (median).
- Embarked: thiếu rất ít -> điền bằng giá trị xuất hiện nhiều nhất (mode).
""")
