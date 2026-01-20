import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
import warnings

# Tắt các cảnh báo không cần thiết để output sạch hơn
warnings.filterwarnings('ignore')

# ---------------------------------------------------------
# BƯỚC 1: TẢI DỮ LIỆU
# ---------------------------------------------------------
try:
    # Đảm bảo file csv nằm cùng thư mục với file code này
    df = pd.read_csv('Restaurants_Train_v2.csv')
    print("Đã tải dữ liệu thành công!")
    print(f"Tổng số dòng: {len(df)}")
except FileNotFoundError:
    print("Lỗi: Không tìm thấy file 'Restaurants_Train_v2.csv'. Vui lòng kiểm tra lại đường dẫn.")
    exit()

# ---------------------------------------------------------
# BƯỚC 2: TIỀN XỬ LÝ DỮ LIỆU (PREPROCESSING)
# ---------------------------------------------------------

# Loại bỏ nhãn 'conflict' vì nó gây nhiễu và khó phân loại hơn các nhãn cơ bản
df = df[df['polarity'] != 'conflict']

# Kỹ thuật đặc trưng (Feature Engineering):
# Bài toán là Aspect-Based Sentiment Analysis, nên cảm xúc phụ thuộc vào cả câu VÀ khía cạnh.
# Ta ghép cột 'Sentence' và 'Aspect Term' lại để mô hình biết ngữ cảnh cụ thể.
df['combined_text'] = df['Sentence'] + " " + df['Aspect Term']

# Xác định biến đầu vào (X) và biến mục tiêu (y)
X = df['combined_text']
y = df['polarity']

# Chia tập dữ liệu: 80% để huấn luyện (Train), 20% để kiểm thử (Test)
# stratify=y đảm bảo tỉ lệ các nhãn positive/negative/neutral trong tập train và test là như nhau
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# ---------------------------------------------------------
# BƯỚC 3: VECTOR HÓA VĂN BẢN (TF-IDF)
# ---------------------------------------------------------

# Khởi tạo TF-IDF Vectorizer
# stop_words='english': loại bỏ các từ dừng tiếng Anh thông dụng (the, is, at, which...)
# max_features=5000: chỉ giữ lại 5000 từ quan trọng nhất để giảm chiều dữ liệu
tfidf = TfidfVectorizer(stop_words='english', max_features=5000)

# Học từ vựng trên tập train và chuyển đổi thành số
X_train_tfidf = tfidf.fit_transform(X_train)

# Chuyển đổi tập test dựa trên bộ từ vựng đã học (không fit lại)
X_test_tfidf = tfidf.transform(X_test)

# ---------------------------------------------------------
# BƯỚC 4: KHỞI TẠO VÀ HUẤN LUYỆN MÔ HÌNH
# ---------------------------------------------------------

models = {
    "Naive Bayes": MultinomialNB(),
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "SVM": SVC(kernel='linear'), # Kernel linear thường hiệu quả cho văn bản
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42)
}

results = []

print("\n=== KẾT QUẢ ĐÁNH GIÁ CHI TIẾT ===")

for name, model in models.items():
    print(f"\nĐang huấn luyện mô hình: {name}...")
    
    # Huấn luyện mô hình
    model.fit(X_train_tfidf, y_train)
    
    # Dự đoán trên tập test
    y_pred = model.predict(X_test_tfidf)
    
    # Tính toán độ chính xác
    acc = accuracy_score(y_test, y_pred)
    results.append({"Model": name, "Accuracy": acc})
    
    # In kết quả
    print(f"--- {name} ---")
    print(f"Độ chính xác (Accuracy): {acc:.4f}")
    print("Báo cáo chi tiết:")
    print(classification_report(y_test, y_pred))
    print("-" * 50)

# ---------------------------------------------------------
# BƯỚC 5: TRỰC QUAN HÓA KẾT QUẢ
# ---------------------------------------------------------

# Tạo DataFrame từ kết quả để dễ vẽ biểu đồ
results_df = pd.DataFrame(results).sort_values(by="Accuracy", ascending=False)

# Vẽ biểu đồ cột
plt.figure(figsize=(10, 6))
sns.barplot(x="Accuracy", y="Model", data=results_df, palette="viridis")

# Trang trí biểu đồ
plt.title("So sánh độ chính xác các mô hình (SemEval 2014 Restaurant)")
plt.xlabel("Độ chính xác")
plt.xlim(0, 1.0) # Giới hạn trục x từ 0 đến 1

# Hiển thị con số cụ thể trên từng cột
for index, row in results_df.iterrows():
    plt.text(row['Accuracy'], index, f"{row['Accuracy']:.3f}", color='black', ha="left", va="center")

plt.tight_layout()
plt.show()

print("\nĐã hoàn tất quá trình huấn luyện và đánh giá.")