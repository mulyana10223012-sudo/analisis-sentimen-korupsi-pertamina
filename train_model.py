# -*- coding: utf-8 -*-
"""Latih model FINAL analisis sentimen Pertamina untuk aplikasi Streamlit.

Model terbaik adalah Logistic Regression dengan class_weight balanced
(macro-F1 test 0,5471, akurasi 0,5585, Netral benar 21 dari 48).
Model ini adalah model terbaik dari Anggota 2 yang di-deploy Anggota 3.
Model dilatih pada 749 data latih penuh dari split stratified 80:20
(seed 42) atas 937 komentar bersih, dengan konfigurasi terpilih:
TF-IDF ngram (1,1), max_features 5000 + Logistic Regression C=1,0,
class_weight="balanced".

Teks bersih diambil dari kolom cleaned_comment_anggota1, yaitu hasil
preprocessing Anggota 1 (cleaning, normalisasi slang, stopword removal,
stemming Sastrawi) yang sama dengan preprocessing.py.

Evaluasi pada 188 data uji: macro-F1 0,5471, akurasi 0,5585,
Netral benar 21 dari 48.

Jalankan: python train_model.py
Hasil: model_lr_terbaik.pkl dan tfidf_vectorizer.pkl di folder yang sama.
Aplikasi Streamlit melatih pasangan yang sama saat mulai, jadi file .pkl
ini untuk pemakaian lokal di luar aplikasi.
"""
import os

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split

from preprocessing import LABEL_MAP

BASE = os.path.dirname(os.path.abspath(__file__))
CSV = os.path.join(BASE, "dataset_sentimen_korupsi_pertamina.csv")

df = pd.read_csv(CSV)
print(f"Baris awal: {len(df)}")
df = df.drop_duplicates(subset=["cleaned_comment"], keep="first")
df = df[df["cleaned_comment"].notna()].copy()
df["sentiment_vader"] = (
    df["sentiment_vader"].astype(str).str.strip().str.lower().map(LABEL_MAP)
)
df = df.dropna(subset=["sentiment_vader"])
df = df[df["cleaned_comment_anggota1"].fillna("").str.strip() != ""]
df = df.drop_duplicates(subset=["cleaned_comment_anggota1"], keep="first")
df = df.reset_index(drop=True)
print(f"Setelah preprocessing Anggota 1 dan dedup: N = {len(df)}")
print("Distribusi label VADER:\n", df["sentiment_vader"].value_counts().to_string())

data_latih, data_uji = train_test_split(
    df, test_size=0.2, random_state=42, stratify=df["sentiment_vader"]
)
print(f"Data latih penuh: {len(data_latih)}, data uji: {len(data_uji)}")

vec = TfidfVectorizer(ngram_range=(1, 1), max_features=5000, min_df=1)
X_latih = vec.fit_transform(data_latih["cleaned_comment_anggota1"].astype(str))
model = LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced")
model.fit(X_latih, data_latih["sentiment_vader"])

prediksi = model.predict(vec.transform(data_uji["cleaned_comment_anggota1"].astype(str)))
print(f"\nEvaluasi data uji: macro-F1 {f1_score(data_uji['sentiment_vader'], prediksi, average='macro'):.4f}, "
      f"akurasi {accuracy_score(data_uji['sentiment_vader'], prediksi):.4f}")
print("Confusion matrix [Positif, Netral, Negative]:")
print(confusion_matrix(data_uji["sentiment_vader"], prediksi,
                       labels=["Positif", "Netral", "Negative"]))

joblib.dump(model, os.path.join(BASE, "model_lr_terbaik.pkl"))
joblib.dump(vec, os.path.join(BASE, "tfidf_vectorizer.pkl"))
print("\nTersimpan: model_lr_terbaik.pkl, tfidf_vectorizer.pkl")
