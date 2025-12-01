import streamlit as st
import joblib
import numpy as np

st.title("Aplikasi Prediksi KNN")

# load model
model = joblib.load("modelKNN1.pkl")  # atau knn_model.sav

st.write("Masukkan nilai fitur:")

# ==== GANTI sesuai jumlah fitur model kamu ====
f1 = st.number_input("Fitur 1")
f2 = st.number_input("Fitur 2")
f3 = st.number_input("Fitur 3")

if st.button("Prediksi"):
    data = np.array([[f1, f2, f3]])
    pred = model.predict(data)
    st.success(f"Hasil prediksi: {pred[0]}")
