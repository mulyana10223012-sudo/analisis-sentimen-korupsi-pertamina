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
| `train_model.py` | Latih model final, menghasilkan `model_terbaik.pkl` + `tfidf_vectorizer.pkl` |
| `preprocessing.py` | Preprocessing Anggota 1: cleaning, normalisasi slang, stopword removal, stemming Sastrawi |
| `requirements.txt` | Dependensi Python aplikasi |
| `Eksperimen_SVM_LOPO_Sentimen_Korupsi_Pertamina.ipynb` | Notebook eksperimen LOPO (percobaan awal, tidak lagi dipakai laporan) |
| `Eksperimen_SVM_80_20_Sentimen_Korupsi_Pertamina.ipynb` | Notebook eksperimen 80:20 versi lama |
| `Eksperimen_Lengkap_VADER_vs_ML_80_20_Sentimen_Korupsi_Pertamina.ipynb` | Notebook lengkap preprocessing baru + perbandingan 3 model (hasil terbaru) |
| `dataset_sentimen_korupsi_pertamina.csv` | Dataset: 952 komentar (YouTube 546, Instagram 217, Reddit 189), termasuk kolom `cleaned_comment_baru` hasil preprocessing baru |
| `model_terbaik.pkl` | Model Logistic Regression final hasil `train_model.py` (aplikasi melatih pasangan yang sama saat mulai) |
| `tfidf_vectorizer.pkl` | Vectorizer TF-IDF final hasil `train_model.py` |

Catatan: aplikasi melatih model dan vectorizer saat mulai dari kolom
`cleaned_comment_baru` pada dataset, jadi pasangan model dan vectorizer
selalu cocok dan aplikasi tidak bergantung pada file `.pkl` di repo.

## Model

- **TF-IDF** (ngram 1, max_features 5000) + **Logistic Regression (C=1,0)**
- Dilatih pada **seluruh 937 komentar bersih**: 952 komentar awal, buang
  duplikat teks bersih lama menjadi 939, lalu preprocessing baru
  (normalisasi slang, stopword removal, stemming Sastrawi) dan buang
  duplikat lagi menjadi 937 (Positif 358, Negative 340, Netral 239),
  dengan label **VADER**.
- `train_model.py` membuat `model_terbaik.pkl` + `tfidf_vectorizer.pkl`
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
test n=188), **bukan** dari model final aplikasi ini:

- **Logistic Regression macro-F1: 0,4974** (terbaik), akurasi 0,5426
- Naive Bayes: 0,4927; SVM: 0,4569
- Training accuracy model final **bukan** hasil evaluasi — model diuji
  pada data latihnya sendiri.

Hasil ini dari preprocessing baru. Hasil preprocessing lama: Logistic
Regression 0,4873, Naive Bayes 0,4812, SVM 0,4732.

## Keterbatasan

- Model dilatih pada **label VADER** (pelabel otomatis), bukan label manusia.
  VADER dan GEMMA hanya sepakat 45,6% pada dataset ini — belum ada jawaban
  benar (ground truth) independen; pilihannya: pakai label GEMMA atau anotasi
  manual 100–200 komentar.
- Kelas **Netral paling sulit**: pada test set 80:20, dari 48 komentar Netral,
  Logistic Regression hanya benar mengenali 10.
- VADER bekerja pada teks terjemahan Inggris, jadi nuansa bahasa Indonesia
  bisa hilang.
- Teks ketikan di aplikasi dibersihkan dengan preprocessing yang sama
  seperti pelatihan, termasuk normalisasi slang, stopword removal, dan
  stemming Sastrawi.

## Cara jalan lokal

```bash
# 1. (Opsional) latih model lokal — menghasilkan model_terbaik.pkl + tfidf_vectorizer.pkl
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

- [x] Update preprocessing baru + model Logistic Regression
- [x] Deploy ke Streamlit Cloud: https://zpdsz547fhdukubqxv93tx.streamlit.app/
- [ ] Keputusan ground truth (label GEMMA vs anotasi manual) — bila berubah,
      latih ulang model dan perbarui angka evaluasi di laporan.
- [ ] Tangkapan layar aplikasi untuk Gambar 13–14 laporan.
