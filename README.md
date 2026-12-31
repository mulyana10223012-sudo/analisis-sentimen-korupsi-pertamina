# Analisis Sentimen Komentar tentang Kasus Korupsi Pertamina

Tugas Besar NLP Kelompok 6 (STT Cipasung) — membandingkan kinerja **VADER**
(leksikon) dan **Machine Learning (TF-IDF + Logistic Regression)** dalam mengklasifikasikan
sentimen komentar netizen tentang kasus korupsi Pertamina menjadi **Positif**,
**Netral**, atau **Negatif**.

- **Repo:** https://github.com/mulyana10223012-sudo/analisis-sentimen-korupsi-pertamina
- **Aplikasi online (Streamlit):** https://zpdsz547fhdukubqxv93tx.streamlit.app/

## Isi repo

| File | Keterangan |
| --- | --- |
| `app.py` | Aplikasi Streamlit — ketik komentar atau import dataset CSV untuk prediksi massal, dapat label sentimen |
| `train_model.py` | Latih model terbaik Anggota 2 untuk deployment Anggota 3, menghasilkan `model_lr_terbaik.pkl` + `tfidf_vectorizer.pkl` |
| `preprocessing.py` | Preprocessing Anggota 1: cleaning, normalisasi slang, stopword removal, stemming Sastrawi |
| `requirements.txt` | Dependensi Python aplikasi |
| `Anggota1_Dataset_Preprocessing.ipynb` | Notebook Anggota 1: dataset, EDA, preprocessing, dan penyimpanan `data_bersih.csv` |
| `Anggota2_Model_Evaluasi_1.ipynb` | Notebook Anggota 2: TF-IDF, perbandingan Naive Bayes, Logistic Regression, dan SVM, evaluasi, error analysis, dan perbaikan kelas Netral dengan class_weight balanced (macro-F1 0,5471) |
| `dataset_sentimen_korupsi_pertamina.csv` | Dataset: 952 komentar (YouTube 546, Instagram 217, Reddit 189), termasuk kolom `cleaned_comment_anggota1` hasil preprocessing Anggota 1 |

Catatan: Anggota 3 men-deploy model terbaik dari Anggota 2. Aplikasi
melatih ulang pasangan model dan vectorizer yang sama saat mulai dari
749 data latih penuh, jadi aplikasi tidak bergantung pada file `.pkl`.

## Model

- **TF-IDF** (ngram 1, max_features 5000) + **Logistic Regression (C=1,0, class_weight balanced)**
- Dataset bersih berisi **937 komentar**: 952 komentar awal, buang
  duplikat teks bersih lama menjadi 939, lalu preprocessing Anggota 1
  (normalisasi slang, stopword removal, stemming Sastrawi) dan buang
  duplikat lagi menjadi 937 (Positif 358, Negative 340, Netral 239),
  dengan label **VADER**.
- Model terbaik Anggota 2 dilatih pada **749 data latih penuh** dari split
  stratified 80:20 (seed 42), lalu di-deploy Anggota 3 di Streamlit.
- `train_model.py` membuat `model_lr_terbaik.pkl` + `tfidf_vectorizer.pkl`
  yang sama untuk pemakaian lokal.

## Fitur aplikasi

- **Import dataset untuk prediksi massal** (bagian pertama aplikasi, alur
  bertahap sesuai judul) — Tahap 1 import dataset: upload file CSV berisi
  banyak komentar (pemisah koma/titik koma/tab ditebak otomatis) atau pakai
  dataset contoh bawaan 952 komentar, pilih kolom yang berisi komentar.
  Tahap 2 preprocessing: contoh teks sebelum/sesudah dibersihkan + statistik
  singkat. Tahap 3 VADER (leksikon): skor compound + label VADER dari kolom
  terjemahan Inggris (`translated_comment` bila ada). Tahap 4 representasi
  TF-IDF: fitur berbobot terbesar pada dataset. Tahap 5 prediksi Machine
  Learning (TF-IDF + Logistic Regression) dan perbandingan kesepakatan VADER vs ML:
  ringkasan jumlah + persen Positif/Netral/Negative, kata yang paling sering
  muncul, tabel hasil (termasuk label VADER) yang bisa difilter per sentimen,
  dan download hasil sebagai CSV. Template CSV bisa di-download dari
  aplikasi. Maksimal 5.000 baris pertama yang diprediksi; baris berkomentar
  kosong dilewati.
- **Prediksi satu komentar** — ketik komentar, dapat label sentimen Machine
  Learning (TF-IDF + Logistic Regression) beserta probabilitas per kelas, plus label VADER
  (leksikon; dirancang untuk teks bahasa Inggris). Ada 3 tombol contoh
  komentar asli dari dataset.

## Evaluasi (jujur)

Angka evaluasi berasal dari eksperimen split 80:20 (stratified, seed 42;
test n=188) untuk model terbaik yang di-deploy:

- **Logistic Regression balanced macro-F1: 0,5471** (terbaik), akurasi 0,5585, Netral benar 21 dari 48
- Sebelum perbaikan balanced: Logistic Regression 0,4974; Naive Bayes 0,4927; SVM 0,4569

Hasil ini mengikuti preprocessing Anggota 1 dan pemodelan Anggota 2.

## Keterbatasan

- Model dilatih pada **label VADER** (pelabel otomatis), bukan label manusia.
  VADER dan GEMMA hanya sepakat 45,6% pada dataset ini — belum ada jawaban
  benar (ground truth) independen; pilihannya: pakai label GEMMA atau anotasi
  manual 100–200 komentar.
- Kelas **Netral paling sulit**: pada test set 80:20, dari 48 komentar Netral,
  Logistic Regression balanced benar mengenali 21.
- VADER bekerja pada teks terjemahan Inggris, jadi nuansa bahasa Indonesia
  bisa hilang.
- Teks ketikan di aplikasi dibersihkan dengan preprocessing yang sama
  seperti pelatihan, termasuk normalisasi slang, stopword removal, dan
  stemming Sastrawi.

## Cara jalan lokal

```bash
# 1. (Opsional) latih model lokal — menghasilkan model_lr_terbaik.pkl + tfidf_vectorizer.pkl
python train_model.py

# 2. Install dependensi
pip install -r requirements.txt

# 3. Jalankan aplikasi
streamlit run app.py
```

Buka `http://localhost:8501` di browser.

## Cara deploy ke Streamlit Cloud dari GitHub

1. Pastikan semua file sudah ada di repo ini.
2. Buka [share.streamlit.io](https://share.streamlit.io) → **Create app** →
   pilih repo `mulyana10223012-sudo/analisis-sentimen-korupsi-pertamina`,
   branch `main`, dan file utama `app.py` → **Deploy**.
3. Salin tautan aplikasi yang aktif ke bagian atas README ini dan ke Bab VI laporan.

## Langkah berikutnya

- [x] Samakan aplikasi dengan notebook Anggota 1 dan 2 + model Logistic Regression balanced
- [x] Deploy ke Streamlit Cloud: https://zpdsz547fhdukubqxv93tx.streamlit.app/
- [ ] Keputusan ground truth (label GEMMA vs anotasi manual) — bila berubah,
      latih ulang model dan perbarui angka evaluasi di laporan.
- [ ] Tangkapan layar aplikasi untuk Gambar 13–14 laporan.
