# Analisis Sentimen Komentar tentang Kasus Korupsi Pertamina

Tugas Besar NLP Kelompok 6 (STT Cipasung) — membandingkan kinerja **VADER**
(leksikon) dan **Machine Learning (TF-IDF + SVM)** dalam mengklasifikasikan
sentimen komentar netizen tentang kasus korupsi Pertamina menjadi **Positif**,
**Netral**, atau **Negatif**.

- **Repo:** https://github.com/mulyana10223012-sudo/analisis-sentimen-korupsi-pertamina
- **Aplikasi online (Streamlit):** https://zpdsz547fhdukubqxv93tx.streamlit.app/

## Isi repo

| File | Keterangan |
| --- | --- |
| `app.py` | Aplikasi Streamlit — ketik komentar atau import dataset CSV untuk prediksi massal, dapat label sentimen |
| `train_model.py` | Latih model final, menghasilkan `model_svm.pkl` + `tfidf_vectorizer.pkl` |
| `requirements.txt` | Dependensi Python aplikasi |
| `Eksperimen_SVM_LOPO_Sentimen_Korupsi_Pertamina.ipynb` | Notebook eksperimen LOPO (percobaan awal, tidak lagi dipakai laporan) |
| `Eksperimen_SVM_80_20_Sentimen_Korupsi_Pertamina.ipynb` | Notebook eksperimen 80:20 (E04 — yang dipakai laporan) |
| `dataset_sentimen_korupsi_pertamina.csv` | Dataset: 952 komentar (YouTube 546, Instagram 217, Reddit 189) |
| `model_svm.pkl` (~118 KB) | Model SVM final — upload via web GitHub (lihat catatan) |
| `tfidf_vectorizer.pkl` (~197 KB) | Vectorizer TF-IDF final — upload via web GitHub (lihat catatan) |

Catatan: kedua file `.pkl` tidak ikut commit pertama karena format biner —
upload manual lewat tombol **Add file → Upload files** di halaman repo
(drag-and-drop, langsung jadi).

## Model

- **TF-IDF** (ngram 1–2, max_features 5000) + **LinearSVC (C=1,0)**
- Dilatih pada **seluruh 939 komentar** (setelah buang 13 duplikat dari 952 komentar
  YouTube 546, Instagram 217, Reddit 189) dengan label **VADER**.
- File model: `model_svm.pkl` (~118 KB), `tfidf_vectorizer.pkl` (~197 KB) —
  keduanya di bawah batas 25 MB GitHub. Dibuat oleh `train_model.py`.

## Fitur aplikasi

- **Import dataset untuk prediksi massal** (bagian pertama aplikasi, alur
  bertahap sesuai judul) — Tahap 1 import dataset: upload file CSV berisi
  banyak komentar (pemisah koma/titik koma/tab ditebak otomatis) atau pakai
  dataset contoh bawaan 952 komentar, pilih kolom yang berisi komentar.
  Tahap 2 preprocessing: contoh teks sebelum/sesudah dibersihkan + statistik
  singkat. Tahap 3 VADER (leksikon): skor compound + label VADER dari kolom
  terjemahan Inggris (`translated_comment` bila ada). Tahap 4 representasi
  TF-IDF: fitur berbobot terbesar pada dataset. Tahap 5 prediksi Machine
  Learning (TF-IDF + SVM) dan perbandingan kesepakatan VADER vs ML:
  ringkasan jumlah + persen Positif/Netral/Negative, kata yang paling sering
  muncul, tabel hasil (termasuk label VADER) yang bisa difilter per sentimen,
  dan download hasil sebagai CSV. Template CSV bisa di-download dari
  aplikasi. Maksimal 5.000 baris pertama yang diprediksi; baris berkomentar
  kosong dilewati.
- **Prediksi satu komentar** — ketik komentar, dapat label sentimen Machine
  Learning (TF-IDF + SVM) beserta skor per kelas, plus label VADER
  (leksikon; dirancang untuk teks bahasa Inggris). Ada 3 tombol contoh
  komentar asli dari dataset.

## Evaluasi (jujur)

Angka evaluasi berasal dari eksperimen split 80:20 (stratified, seed 42;
test n=188), **bukan** dari model final aplikasi ini:

- **Logistic Regression macro-F1: 0,4873** (terbaik)
- Naive Bayes: 0,4812; SVM: 0,4732
- Training accuracy model final (0,9979) **bukan** hasil evaluasi — model diuji
  pada data latihnya sendiri.

Eksperimen sebelumnya (LOPO) memberi SVM 0,4966 — sudah tidak dipakai di
laporan.

## Keterbatasan

- Model dilatih pada **label VADER** (pelabel otomatis), bukan label manusia.
  VADER dan GEMMA hanya sepakat 45,6% pada dataset ini — belum ada jawaban
  benar (ground truth) independen; pilihannya: pakai label GEMMA atau anotasi
  manual 100–200 komentar.
- Kelas **Netral paling sulit**: pada test set 80:20, dari 48 komentar Netral,
  SVM hanya benar mengenali 10.
- VADER bekerja pada teks terjemahan Inggris, jadi nuansa bahasa Indonesia
  bisa hilang.
- Teks ketikan di aplikasi hanya dibersihkan ringan (huruf kecil, hapus
  URL/mention/tanda baca). Saat pelatihan, teks sudah dinormalisasi penuh
  (termasuk normalisasi slang), jadi prediksi pada teks baru bisa sedikit
  berbeda dari teks latih.

## Cara jalan lokal

```bash
# 1. (Sekali saja) latih model — menghasilkan model_svm.pkl + tfidf_vectorizer.pkl
python train_model.py

# 2. Install dependensi
pip install -r requirements.txt

# 3. Jalankan aplikasi
streamlit run app.py
```

Buka `http://localhost:8501` di browser.

## Cara deploy ke Streamlit Cloud dari GitHub

1. Pastikan semua file sudah ada di repo ini, termasuk kedua file `.pkl`.
2. Buka [share.streamlit.io](https://share.streamlit.io) → **Create app** →
   pilih repo `mulyana10223012-sudo/analisis-sentimen-korupsi-pertamina`,
   branch `main`, dan file utama `app.py` → **Deploy**.
3. Salin tautan aplikasi yang aktif ke bagian atas README ini dan ke Bab VI laporan.

## Langkah berikutnya

- [x] Upload `model_svm.pkl` + `tfidf_vectorizer.pkl` lewat web GitHub
- [x] Deploy ke Streamlit Cloud: https://zpdsz547fhdukubqxv93tx.streamlit.app/
- [ ] Keputusan ground truth (label GEMMA vs anotasi manual) — bila berubah,
      latih ulang model dan perbarui angka evaluasi di laporan.
- [ ] Tangkapan layar aplikasi untuk Gambar 13–14 laporan.
