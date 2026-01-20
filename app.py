# import streamlit as st
# import tensorflow as tf
# import numpy as np
# import pandas as pd

# # 1. Cấu hình trang
# st.set_page_config(page_title="Deep Learning Sentiment", page_icon="🧠")
# st.title("🧠 Neural Sentiment Analyzer")
# st.caption("Chạy bằng TensorFlow/Keras Model (.keras)")

# # 2. Load Model và Class Names
# @st.cache_resource
# def load_model_resources():
#     try:
#         # Load model Keras
#         model = tf.keras.models.load_model('sentiment_model.keras')
#         # Load tên nhãn (negative, neutral, positive)
#         class_names = np.load('class_names.npy', allow_pickle=True)
#         return model, class_names
#     except Exception as e:
#         st.error(f"Lỗi khi load model: {e}")
#         return None, None

# model, class_names = load_model_resources()

# # 3. Giao diện nhập liệu
# col1, col2 = st.columns(2)

# with col1:
#     review_text = st.text_area("Nhập nhận xét (Review):", 
#                                value="The pizza was delicious but the wait was too long.",
#                                height=150)
# with col2:
#     aspect_text = st.text_input("Khía cạnh (Aspect):", value="wait")
#     st.markdown("""
#     *Ví dụ:*
#     * Review: "Great food, bad service"
#     * Aspect: "food" -> Positive
#     * Aspect: "service" -> Negative
#     """)

# # 4. Dự đoán
# if st.button("🚀 Phân tích (Analyze)", type="primary"):
#     if model is not None and review_text and aspect_text:
#         # Preprocessing: Ghép chuỗi giống lúc train
#         input_text = review_text + " " + aspect_text
        
#         # Keras Model nhận đầu vào là list các chuỗi
#         # Model tự động vector hóa bên trong layer đầu tiên
#         input_data = np.array([input_text])  # <--- Chuyển list thành numpy array
#         prediction_prob = model.predict(input_data)    # <--- ĐÚNG: Truyền Numpy Array đã tạo ở trên
        
#         # Lấy nhãn có xác suất cao nhất
#         predicted_index = np.argmax(prediction_prob)
#         predicted_label = class_names[predicted_index]
#         confidence = np.max(prediction_prob) * 100
        
#         # Hiển thị kết quả
#         st.divider()
#         st.subheader(f"Kết quả: {predicted_label.upper()}")
#         st.progress(int(confidence))
#         st.write(f"Độ tin cậy: **{confidence:.2f}%**")
        
#         # Hiển thị xác suất chi tiết cho từng lớp
#         st.write("---")
#         st.write("Chi tiết xác suất:")
#         prob_df = pd.DataFrame(prediction_prob, columns=class_names)
#         st.bar_chart(prob_df.T)
        
#     elif model is None:
#         st.error("Chưa load được model.")
#     else:
#         st.warning("Vui lòng nhập đủ thông tin.")

import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd

# 1. Cấu hình trang
st.set_page_config(page_title="Deep Learning Sentiment", page_icon="🧠")
st.title("🧠 Neural Sentiment Analyzer")
st.caption("Chạy bằng TensorFlow/Keras Model (.keras)")

# 2. Load Model và Class Names
@st.cache_resource
def load_model_resources():
    try:
        # Load model Keras
        model = tf.keras.models.load_model('sentiment_model.keras')
        # Load tên nhãn (negative, neutral, positive)
        class_names = np.load('class_names.npy', allow_pickle=True)
        return model, class_names
    except Exception as e:
        st.error(f"Lỗi khi load model: {e}")
        return None, None

model, class_names = load_model_resources()

# 3. Giao diện nhập liệu
col1, col2 = st.columns(2)

with col1:
    review_text = st.text_area("Nhập nhận xét (Review):", 
                               value="The pizza was delicious but the wait was too long.",
                               height=150)
with col2:
    aspect_text = st.text_input("Khía cạnh (Aspect):", value="wait")
    st.markdown("""
    *Ví dụ:*
    * Review: "Great food, bad service"
    * Aspect: "food" -> Positive
    * Aspect: "service" -> Negative
    """)

# 4. Dự đoán
if st.button("🚀 Phân tích (Analyze)", type="primary"):
    if model is not None and review_text and aspect_text:
        # Preprocessing: Ghép chuỗi giống lúc train
        input_text = review_text + " " + aspect_text
        
        # --- SỬA LỖI TẠI ĐÂY (QUAN TRỌNG) ---
        # Thay vì dùng np.array, ta dùng tf.constant để tạo Tensor chuẩn cho TensorFlow
        # Điều này tránh lỗi 'Invalid dtype: str...'
        input_data = tf.constant([input_text])
        
        # Dự đoán
        prediction_prob = model.predict(input_data)
        
        # Lấy nhãn có xác suất cao nhất
        predicted_index = np.argmax(prediction_prob)
        predicted_label = class_names[predicted_index]
        confidence = np.max(prediction_prob) * 100
        
        # Hiển thị kết quả
        st.divider()
        st.subheader(f"Kết quả: {predicted_label.upper()}")
        st.progress(int(confidence))
        st.write(f"Độ tin cậy: **{confidence:.2f}%**")
        
        # Hiển thị xác suất chi tiết cho từng lớp
        st.write("---")
        st.write("Chi tiết xác suất:")
        prob_df = pd.DataFrame(prediction_prob, columns=class_names)
        st.bar_chart(prob_df.T)
        
    elif model is None:
        st.error("Chưa load được model.")
    else:
        st.warning("Vui lòng nhập đủ thông tin.")