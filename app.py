# -*- coding: utf-8 -*-
"""Aplikasi Streamlit — Analisis Sentimen Komentar Kasus Korupsi Pertamina.
Tugas Besar NLP Kelompok 6, STT Cipasung.

Model: TF-IDF (ngram 1-2, max_features 5000) + LinearSVC (C=1,0),
dilatih pada seluruh 939 komentar (setelah dedup) dengan label VADER.
File model: model_svm.pkl, tfidf_vectorizer.pkl (dibuat oleh train_model.py).

Jalankan lokal: streamlit run app.py
"""
import os
import re

import joblib
import pandas as pd
import streamlit as st

BASE = os.path.dirname(os.path.abspath(__file__))
LABELS = ["Positif", "Netral", "Negative"]

CONTOH = [
    {
        "label": "Positif",
        "teks": "Ini yg dulu sering berteriak soal AHKLAK ke bawahannya, ternyata mreka yg ngk ada AHKLAK",
        "sumber": "YouTube",
    },
    {
        "label": "Netral",
        "teks": "Kasusnya dah sampe mana neh,,,,,",
        "sumber": "YouTube",
    },
    {
        "label": "Negative",
        "teks": "Gua gak kebayang, Gaji elu berapa... Tapi keserakahan lu... Luar biasa...",
        "sumber": "YouTube",
    },
]


def bersihkan_teks(teks: str) -> str:
    """Pembersihan ringan agar teks ketikan mirip dengan cleaned_comment
    yang dipakai saat pelatihan: huruf kecil, hapus URL/mention,
    hapus tanda baca berlebih, rapikan spasi."""
    teks = teks.lower()
    teks = re.sub(r"https?://\S+|www\.\S+", " ", teks)
    teks = re.sub(r"@\w+", " ", teks)
    teks = re.sub(r"[^a-z0-9\s]", " ", teks)
    teks = re.sub(r"\s+", " ", teks).strip()
    return teks


@st.cache_resource
def muat_model():
    model = joblib.load(os.path.join(BASE, "model_svm.pkl"))
    vec = joblib.load(os.path.join(BASE, "tfidf_vectorizer.pkl"))
    return model, vec


st.set_page_config(page_title="Analisis Sentimen Pertamina", page_icon="💬")
st.title("💬 Analisis Sentimen Komentar Kasus Korupsi Pertamina")
st.write(
    "Aplikasi ini mengklasifikasikan sentimen komentar netizen tentang kasus "
    "korupsi Pertamina menjadi **Positif**, **Netral**, atau **Negatif**. "
    "Model dilatih pada 939 komentar YouTube, Instagram, dan Reddit "
    "(Tugas Besar NLP Kelompok 6, STT Cipasung)."
)

if "teks_input" not in st.session_state:
    st.session_state.teks_input = ""

teks = st.text_area(
    "Tulis komentar di sini:",
    key="teks_input",
    height=100,
    placeholder="Contoh: kasusnya sudah sampai mana ya",
)

if st.button("Analisis Sentimen", type="primary"):
    if not teks.strip():
        st.warning("Tulis dulu komentarnya.")
    else:
        model, vec = muat_model()
        bersih = bersihkan_teks(teks)
        if not bersih:
            st.warning("Setelah dibersihkan, teksnya kosong. Coba tulis komentar lain.")
        else:
            X = vec.transform([bersih])
            prediksi = model.predict(X)[0]
            skor = model.decision_function(X)[0]
            warna = {"Positif": "green", "Netral": "gray", "Negative": "red"}[prediksi]
            st.markdown(f"### Hasil: :{warna}[{prediksi}]")
            st.write("Skor model per kelas (bukan probabilitas — makin besar makin yakin):")
            st.bar_chart(
                pd.DataFrame({"skor": skor}, index=model.classes_),
                horizontal=True,
            )
            with st.expander("Lihat teks setelah dibersihkan"):
                st.code(bersih)

st.subheader("Coba contoh")
st.write("Klik salah satu komentar asli dari dataset untuk mengisi kolom input:")
for c in CONTOH:
    if st.button(f"[{c['label']}] {c['teks']}", key=f"contoh_{c['label']}"):
        st.session_state.teks_input = c["teks"]
        st.rerun()

st.subheader("Statistik Dataset")
st.write(
    "Dataset: **952 komentar** (YouTube 546, Instagram 217, Reddit 189). "
    "Setelah buang 13 duplikat: **939 komentar** dipakai untuk melatih model."
)
st.write("Distribusi label VADER (data mentah 952):")
st.bar_chart(
    pd.DataFrame(
        {"jumlah": [362, 351, 239]},
        index=["Positif", "Negative", "Netral"],
    )
)

st.subheader("Catatan jujur")
st.write(
    "- Model dilatih pada **label VADER** (pelabel otomatis), bukan label manusia. "
    "VADER dan GEMMA hanya sepakat 45,6% pada dataset ini.\n"
    "- Evaluasi yang jujur berasal dari eksperimen E04 dengan split acak 80:20 "
    "(test 188 komentar): **Logistic Regression macro-F1 0,4873** (terbaik), "
    "Naive Bayes 0,4812, dan SVM 0,4732. Angka itu milik eksperimen, bukan "
    "model final di aplikasi ini.\n"
    "- Kelas **Netral paling sulit** dikenali: pada test set, model SVM hanya "
    "benar mengenali 10 dari 48 komentar Netral.\n"
    "- VADER bekerja pada teks terjemahan Inggris, jadi nuansa bahasa Indonesia "
    "bisa hilang.\n"
    "- Teks ketikan di aplikasi ini hanya dibersihkan ringan (huruf kecil, hapus "
    "URL/mention/tanda baca). Saat pelatihan, teks sudah dinormalisasi penuh "
    "(termasuk normalisasi slang), jadi hasil prediksi pada teks baru bisa "
    "sedikit berbeda dari teks latih."
)
