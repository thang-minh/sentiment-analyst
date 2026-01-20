import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Các thư viện Scikit-learn cần thiết
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

import warnings
warnings.filterwarnings('ignore') # Tắt cảnh báo để output sạch hơn

# =============================================================================
# BƯỚC 1: TẢI VÀ TIỀN XỬ LÝ DỮ LIỆU
# =============================================================================
print("--- Đang tải dữ liệu ---")
df = pd.read_csv('Restaurants_Train_v2.csv')

# Kiểm tra dữ liệu
print(f"Tổng số dòng: {len(df)}")
print("Các nhãn cảm xúc:", df['polarity'].unique())

# 1. Loại bỏ nhãn 'conflict' (mâu thuẫn) vì nó gây nhiễu cho các model cơ bản
df = df[df['polarity'] != 'conflict']

# 2. Feature Engineering (Quan trọng nhất):
# Bài toán là ABSA, cảm xúc phụ thuộc vào Aspect Term.
# Ví dụ: "Food is good, price is bad". Nếu chỉ đưa câu vào, máy ko biết đang khen hay chê cái gì.
# Giải pháp: Ghép "Sentence" + "Aspect Term" làm đầu vào.
df['combined_text'] = df['Sentence'] + " " + df['Aspect Term']

X = df['combined_text'] # Đặc trưng đầu vào
y = df['polarity']      # Nhãn cần dự đoán

# 3. Chia tập Train (Huấn luyện) và Test (Kiểm thử) theo tỷ lệ 80-20
# stratify=y giúp đảm bảo tỷ lệ nhãn positive/negative ở 2 tập là như nhau
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# =============================================================================
# BƯỚC 2: VECTOR HÓA VĂN BẢN (TF-IDF)
# =============================================================================
print("\n--- Đang trích xuất đặc trưng (TF-IDF) ---")
tfidf = TfidfVectorizer(stop_words='english', max_features=3000)

# Học từ vựng từ tập train và biến đổi
X_train_tfidf = tfidf.fit_transform(X_train)
# Chỉ biến đổi tập test (không học lại)
X_test_tfidf = tfidf.transform(X_test)

# =============================================================================
# BƯỚC 3 & 4: HUẤN LUYỆN VÀ ĐÁNH GIÁ CÁC MÔ HÌNH
# =============================================================================
models = {
    "Naive Bayes": MultinomialNB(),
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "SVM": SVC(kernel='linear'), # Kernel linear thường tốt cho văn bản
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42)
}

results = []

print("\n--- KẾT QUẢ ĐÁNH GIÁ ---")

for name, model in models.items():
    print(f"\nĐang chạy mô hình: {name}...")
    
    # Huấn luyện
    model.fit(X_train_tfidf, y_train)
    
    # Dự đoán
    y_pred = model.predict(X_test_tfidf)
    
    # Đánh giá
    acc = accuracy_score(y_test, y_pred)
    results.append({"Model": name, "Accuracy": acc})
    
    print(f"Độ chính xác (Accuracy): {acc:.4f}")
    # In báo cáo chi tiết (Precision, Recall, F1)
    print(classification_report(y_test, y_pred))

# =============================================================================
# BƯỚC 5: TRỰC QUAN HÓA SO SÁNH (Vẽ biểu đồ)
# =============================================================================
results_df = pd.DataFrame(results).sort_values(by="Accuracy", ascending=False)

plt.figure(figsize=(10, 6))
sns.barplot(x="Accuracy", y="Model", data=results_df, palette="viridis")
plt.title("So sánh độ chính xác các mô hình trên SemEval 2014")
plt.xlim(0, 1.0)
for index, row in results_df.iterrows():
    plt.text(row['Accuracy'], index, f"{row['Accuracy']:.3f}", color='black', ha="left", va="center")
plt.tight_layout()
plt.show()