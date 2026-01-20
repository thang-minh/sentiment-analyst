import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report
import matplotlib.pyplot as plt

# 1. TẢI VÀ XỬ LÝ DỮ LIỆU
print("Đang tải dữ liệu...")
df = pd.read_csv('Restaurants_Train_v2.csv')

# Loại bỏ nhãn 'conflict'
df = df[df['polarity'] != 'conflict']

# Ghép câu và khía cạnh (Feature Engineering)
df['combined_text'] = df['Sentence'] + " " + df['Aspect Term']

# Chuẩn bị dữ liệu đầu vào (X) và nhãn (y)
X = df['combined_text'].values
y_text = df['polarity'].values

# Chuyển đổi nhãn từ chữ (positive, negative...) sang số (0, 1, 2)
le = LabelEncoder()
y = le.fit_transform(y_text)
# Lưu lại thứ tự class để dùng cho app sau này (VD: 0=negative, 1=neutral, 2=positive)
class_names = le.classes_
print(f"Các nhãn đã mã hóa: {list(zip(range(len(class_names)), class_names))}")

# Chia tập Train/Test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# 2. XÂY DỰNG MODEL VỚI KERAS
# Tạo lớp xử lý văn bản ngay trong model
VOCAB_SIZE = 5000  # Số lượng từ vựng tối đa
MAX_SEQUENCE_LENGTH = 50  # Độ dài tối đa của một câu

# TextVectorization: Biến đổi text thành các số nguyên
vectorize_layer = tf.keras.layers.TextVectorization(
    max_tokens=VOCAB_SIZE,
    output_mode='int',
    output_sequence_length=MAX_SEQUENCE_LENGTH
)

# "Học" từ vựng từ tập train (Adapt)
print("Đang học từ vựng (Adapt)...")
vectorize_layer.adapt(X_train)

# Định nghĩa kiến trúc Model
model = tf.keras.Sequential([
    # Lớp đầu vào nhận chuỗi ký tự (String)
    tf.keras.Input(shape=(1,), dtype=tf.string),
    
    # Lớp vector hóa (đã adapt ở trên)
    vectorize_layer,
    
    # Lớp Embedding: Biến mỗi từ thành vector đặc trưng (dimension=16)
    tf.keras.layers.Embedding(input_dim=VOCAB_SIZE, output_dim=16),
    
    # Lớp Pooling: Cộng gộp các đặc trưng (giống như tính trung bình)
    tf.keras.layers.GlobalAveragePooling1D(),
    
    # Lớp Dense ẩn: Học các mẫu phi tuyến tính
    tf.keras.layers.Dense(16, activation='relu'),
    
    # Dropout để tránh học vẹt (overfitting)
    tf.keras.layers.Dropout(0.2),
    
    # Lớp đầu ra: 3 units (tương ứng 3 lớp: neg, neu, pos) + Softmax
    tf.keras.layers.Dense(3, activation='softmax')
])

# Biên dịch model
model.compile(loss='sparse_categorical_crossentropy',
              optimizer='adam',
              metrics=['accuracy'])

model.summary()

# 3. HUẤN LUYỆN MODEL
print("Bắt đầu huấn luyện...")
history = model.fit(
    X_train, y_train,
    epochs=15,          # Chạy 15 vòng (có thể tăng lên nếu cần)
    batch_size=32,      # Mỗi lần học 32 dòng
    validation_data=(X_test, y_test),
    verbose=1
)

# 4. ĐÁNH GIÁ
print("\n=== ĐÁNH GIÁ TRÊN TẬP TEST ===")
y_prob = model.predict(X_test)
y_pred = np.argmax(y_prob, axis=1)

print(classification_report(y_test, y_pred, target_names=class_names))

# 5. LƯU MODEL DẠNG .KERAS
# Model này đã bao gồm cả bộ xử lý text bên trong!
model.save('sentiment_model.keras')
print("✅ Đã lưu model thành công: sentiment_model.keras")

# Lưu thêm danh sách class name để app biết giải mã (0 là gì, 1 là gì)
np.save('class_names.npy', class_names)
print("✅ Đã lưu danh sách nhãn: class_names.npy")