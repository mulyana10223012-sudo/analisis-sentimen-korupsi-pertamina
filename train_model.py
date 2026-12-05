# -*- coding: utf-8 -*-
"""Latih model FINAL analisis sentimen Pertamina untuk aplikasi Streamlit.

Model dilatih pada SELURUH 939 baris (setelah dedup), bukan split train/test.
Konfigurasi: TF-IDF ngram (1,2), max_features 5000 + LinearSVC C=1,0
(konfigurasi final yang dipertahankan dari eksperimen sebelumnya).

PENTING: angka "training accuracy" yang dicetak di bawah ini BUKAN hasil
evaluasi — model diuji pada data yang sama dengan data latihnya, jadi angkanya
terlihat bagus. Hasil evaluasi yang jujur adalah dari eksperimen E04 (split acak 80:20,
test 188 komentar): Logistic Regression macro-F1 0,4873, Naive Bayes 0,4812,
dan SVM 0,4732.

Jalankan: ~/workspace/venvs/nlp-svm/bin/python train_model.py
Hasil: model_svm.pkl dan tfidf_vectorizer.pkl di folder yang sama.
"""
import os

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score
from sklearn.svm import LinearSVC

CSV = "dataset_sentimen_korupsi_pertamina.csv"
if not os.path.exists(CSV):
    CSV = "/home/hatch/workspace/user/files/dataset_sentimen_korupsi_pertamina.csv"

BASE = os.path.dirname(os.path.abspath(__file__))

df = pd.read_csv(CSV)
print(f"Baris awal: {len(df)}")
df = df[df["cleaned_comment"].notna() & (df["cleaned_comment"].astype(str).str.strip() != "")]
df = df.drop_duplicates(subset=["cleaned_comment"], keep="first").reset_index(drop=True)
print(f"Setelah buang duplikat cleaned_comment: N = {len(df)}")
print("Distribusi label VADER:\n", df["sentiment_vader"].value_counts().to_string())
print("Per platform:\n", df.groupby("platform").size().to_string())

X = df["cleaned_comment"].astype(str)
y = df["sentiment_vader"]

vec = TfidfVectorizer(ngram_range=(1, 2), max_features=5000, min_df=1)
X_vec = vec.fit_transform(X)
model = LinearSVC(C=1.0)
model.fit(X_vec, y)

acc = accuracy_score(y, model.predict(X_vec))
print(f"\nTraining accuracy (bukan evaluasi): {acc:.4f}")
print("CATATAN: angka di atas dihitung pada data latih yang sama — JANGAN dipakai")
print("sebagai hasil evaluasi. Evaluasi jujur E04 (80:20): LR 0,4873; SVM 0,4732.")

joblib.dump(model, os.path.join(BASE, "model_svm.pkl"))
joblib.dump(vec, os.path.join(BASE, "tfidf_vectorizer.pkl"))
print("\nTersimpan: model_svm.pkl, tfidf_vectorizer.pkl")
