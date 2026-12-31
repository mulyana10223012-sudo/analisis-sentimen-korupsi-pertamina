# -*- coding: utf-8 -*-
"""Latih model FINAL analisis sentimen Pertamina untuk aplikasi Streamlit.

Model terbaik adalah Logistic Regression dengan class_weight balanced
(macro-F1 test 0,5471, akurasi 0,5585, Netral benar 21 dari 48).
Model final dilatih pada SELURUH 937 komentar bersih, bukan split
train/test, dengan konfigurasi terpilih dari validasi:
TF-IDF ngram (1,1), max_features 5000 + Logistic Regression C=1,0,
class_weight="balanced".

Teks bersih diambil dari kolom cleaned_comment_anggota1, yaitu hasil
preprocessing Anggota 1 (cleaning, normalisasi slang, stopword removal,
stemming Sastrawi) yang sama dengan preprocessing.py.

PENTING: angka "training accuracy" di bawah BUKAN hasil evaluasi.
Evaluasi jujurnya dari split 80:20, test 188 komentar.

Jalankan: python train_model.py
Hasil: model_terbaik.pkl dan tfidf_vectorizer.pkl di folder yang sama.
Aplikasi Streamlit melatih pasangan yang sama saat mulai, jadi file .pkl
ini untuk pemakaian lokal di luar aplikasi.
"""
import os

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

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

X = df["cleaned_comment_anggota1"].astype(str)
y = df["sentiment_vader"]

vec = TfidfVectorizer(ngram_range=(1, 1), max_features=5000, min_df=1)
X_vec = vec.fit_transform(X)
model = LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced")
model.fit(X_vec, y)

acc = accuracy_score(y, model.predict(X_vec))
print(f"\nTraining accuracy (bukan evaluasi): {acc:.4f}")
print("Evaluasi 80:20: LR balanced macro-F1 0,5471, akurasi 0,5585.")

joblib.dump(model, os.path.join(BASE, "model_terbaik.pkl"))
joblib.dump(vec, os.path.join(BASE, "tfidf_vectorizer.pkl"))
print("\nTersimpan: model_terbaik.pkl, tfidf_vectorizer.pkl")
