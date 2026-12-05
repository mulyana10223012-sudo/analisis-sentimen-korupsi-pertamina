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
from collections import Counter

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

BASE = os.path.dirname(os.path.abspath(__file__))
LABELS = ["Positif", "Netral", "Negative"]
MAKS_BARIS_MASSAL = 5000
KOLOM_TEKS_UMUM = [
    "komentar",
    "comment",
    "teks",
    "text",
    "cleaned_comment",
    "isi",
    "ulasan",
    "review",
    "kalimat",
]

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


def baca_csv_dataset(sumber):
    """Baca file CSV yang di-upload. Pemisah kolom ditebak otomatis
    (koma, titik koma, atau tab) dan encoding dicoba UTF-8 dulu,
    lalu Latin-1 untuk file hasil ekspor Excel lama."""
    for encoding in ("utf-8-sig", "latin-1"):
        try:
            if hasattr(sumber, "seek"):
                sumber.seek(0)
            return pd.read_csv(sumber, sep=None, engine="python", encoding=encoding)
        except UnicodeDecodeError:
            continue
    raise ValueError("File tidak bisa dibaca sebagai CSV.")


def tebak_kolom_teks(df):
    """Tebak kolom yang berisi komentar dari nama kolom yang umum dipakai.
    Bila tidak ada yang cocok, pakai kolom non-angka pertama."""
    if len(df.columns) == 0:
        return None
    peta = {str(kolom).strip().lower(): kolom for kolom in df.columns}
    for nama in KOLOM_TEKS_UMUM:
        if nama in peta:
            return peta[nama]
    for kolom in df.columns:
        if not pd.api.types.is_numeric_dtype(df[kolom]):
            return kolom
    return df.columns[0]


def label_dari_compound(compound: float) -> str:
    """Label sentimen VADER dari skor compound (ambang baku VADER)."""
    if compound >= 0.05:
        return "Positif"
    if compound <= -0.05:
        return "Negative"
    return "Netral"


def prediksi_massal(df, kolom_teks, model, vec, analyzer_vader=None, kolom_vader=None):
    """Prediksi sentimen semua komentar pada satu kolom dataset.

    Mengembalikan (hasil, ringkasan, jumlah_dilewati): hasil adalah
    DataFrame berisi teks asli, prediksi, dan skor per kelas;
    ringkasan adalah jumlah prediksi per label; baris yang komentarnya
    kosong dilewati dan dihitung di jumlah_dilewati."""
    teks_asli = df[kolom_teks].fillna("").astype(str)
    mask_isi = teks_asli.str.strip() != ""
    dilewati = int((~mask_isi).sum())
    teks_isi = teks_asli[mask_isi].reset_index(drop=True)
    bersih = teks_isi.apply(bersihkan_teks)

    hasil = pd.DataFrame({kolom_teks: teks_isi})
    prediksi = ["(teks kosong setelah dibersihkan)"] * len(hasil)
    skor = {f"skor_{label}": [None] * len(hasil) for label in model.classes_}

    mask_bersih = bersih.str.strip() != ""
    if mask_bersih.any():
        X = vec.transform(bersih[mask_bersih])
        pred = model.predict(X)
        keputusan = model.decision_function(X)
        posisi = [i for i, ok in enumerate(mask_bersih) if ok]
        for j, i in enumerate(posisi):
            prediksi[i] = pred[j]
            for k, label in enumerate(model.classes_):
                skor[f"skor_{label}"][i] = round(float(keputusan[j][k]), 3)

    hasil["prediksi_sentimen"] = prediksi
    for nama, nilai in skor.items():
        hasil[nama] = nilai
    if analyzer_vader is not None:
        kolom_sumber_vader = kolom_vader or kolom_teks
        teks_vader = (
            df[kolom_sumber_vader].fillna("").astype(str)[mask_isi]
            .reset_index(drop=True)
        )
        compound = [
            analyzer_vader.polarity_scores(teks)["compound"]
            for teks in teks_vader
        ]
        hasil["label_vader"] = [label_dari_compound(c) for c in compound]
        hasil["skor_vader_compound"] = [round(float(c), 3) for c in compound]
    ringkasan = hasil["prediksi_sentimen"].value_counts().reindex(
        LABELS, fill_value=0
    )
    return hasil, ringkasan, dilewati


STOPWORDS = {
    "yang", "dan", "di", "ke", "dari", "ini", "itu", "ya", "yg", "gak",
    "nggak", "tidak", "ada", "untuk", "dengan", "sudah", "udah", "juga",
    "aja", "saja", "kok", "sih", "dong", "lah", "kan", "nya", "aku",
    "saya", "kita", "mereka", "dia", "pada", "dalam", "akan", "bisa",
    "harus", "jadi", "kalau", "kalo", "tapi", "atau", "karena", "buat",
}


def kata_terbanyak(daftar_teks, n=10):
    """Hitung kata yang paling sering muncul pada daftar komentar
    (setelah pembersihan ringan, tanpa stopword umum)."""
    hitungan = Counter()
    for teks in daftar_teks:
        for kata in bersihkan_teks(str(teks)).split():
            if len(kata) > 2 and kata not in STOPWORDS:
                hitungan[kata] += 1
    return pd.DataFrame(
        hitungan.most_common(n), columns=["kata", "jumlah"]
    )


def fitur_tfidf_teratas(daftar_teks, vec, n=10):
    """Fitur TF-IDF dengan bobot total terbesar pada daftar komentar,
    memakai vectorizer model yang sudah dilatih."""
    bersih = [bersihkan_teks(str(teks)) for teks in daftar_teks]
    bersih = [teks for teks in bersih if teks]
    if not bersih:
        return pd.DataFrame(columns=["fitur", "bobot_tfidf"])
    X = vec.transform(bersih)
    total = np.asarray(X.sum(axis=0)).ravel()
    fitur = vec.get_feature_names_out()
    urutan = total.argsort()[::-1][:n]
    return pd.DataFrame(
        {
            "fitur": [fitur[i] for i in urutan],
            "bobot_tfidf": [round(float(total[i]), 3) for i in urutan],
        }
    )


@st.cache_resource
def muat_model():
    model = joblib.load(os.path.join(BASE, "model_svm.pkl"))
    vec = joblib.load(os.path.join(BASE, "tfidf_vectorizer.pkl"))
    return model, vec


@st.cache_resource
def muat_vader():
    return SentimentIntensityAnalyzer()


@st.cache_data
def hitung_vader(daftar_teks):
    """Skor compound + label VADER untuk daftar teks (bahasa Inggris)."""
    analyzer = muat_vader()
    hasil = []
    for teks in daftar_teks:
        compound = analyzer.polarity_scores(str(teks))["compound"]
        hasil.append((round(float(compound), 3), label_dari_compound(compound)))
    return hasil


st.set_page_config(page_title="Analisis Sentimen Pertamina", page_icon="💬")
st.title("💬 Analisis Sentimen Komentar Kasus Korupsi Pertamina")
st.write(
    "Aplikasi ini membandingkan dua pendekatan sesuai judul penelitian: "
    "**VADER** (leksikon) dan **Machine Learning (TF-IDF + SVM)** untuk "
    "mengklasifikasikan sentimen komentar netizen tentang kasus korupsi "
    "Pertamina menjadi **Positif**, **Netral**, atau **Negatif**. "
    "Data: 939 komentar YouTube, Instagram, dan Reddit "
    "(Tugas Besar NLP Kelompok 6, STT Cipasung)."
)

st.subheader("Tahap 1: Import Dataset")
st.caption("Penanggung jawab: Anggota 1 — Data & Preprocessing (Sinta Nur Fauziah)")
st.write(
    "Alurnya mengikuti judul penelitian: import dataset, preprocessing, "
    "VADER (leksikon), representasi TF-IDF, lalu prediksi Machine "
    "Learning dan perbandingan keduanya. Upload file CSV berisi "
    "banyak komentar — file cukup punya satu kolom berisi komentar, "
    "misalnya kolom bernama `komentar` atau `text`. "
    "Tidak punya file? Pakai dataset contoh bawaan (952 komentar)."
)
kolom_tombol1, kolom_tombol2 = st.columns(2)
with kolom_tombol1:
    st.download_button(
        "Download template CSV",
        data=(
            "komentar\n"
            "Kasusnya sudah sampai mana ya\n"
            "Semoga kasus ini segera tuntas dan pelakunya dihukum\n"
        ),
        file_name="template_dataset_komentar.csv",
        mime="text/csv",
    )
with kolom_tombol2:
    if st.button("Gunakan dataset contoh (952 komentar)"):
        st.session_state["pakai_dataset_contoh"] = True
berkas = st.file_uploader("Unggah file CSV berisi komentar:", type=["csv"])

df_dataset = None
kunci_sumber = None
if berkas is not None:
    kunci_sumber = (berkas.name, berkas.size)
    try:
        df_dataset = baca_csv_dataset(berkas)
    except Exception:
        st.error(
            "File tidak bisa dibaca sebagai CSV. Pastikan file-nya CSV "
            "dengan baris pertama berisi nama kolom, misalnya `komentar`."
        )
elif st.session_state.get("pakai_dataset_contoh"):
    kunci_sumber = ("dataset_contoh", 952)
    try:
        df_dataset = pd.read_csv(
            os.path.join(BASE, "dataset_sentimen_korupsi_pertamina.csv")
        )
    except Exception:
        st.error("Dataset contoh tidak ditemukan di aplikasi ini.")

if df_dataset is not None:
    if df_dataset.empty or len(df_dataset.columns) == 0:
        st.warning("Dataset-nya kosong atau tidak punya kolom.")
    else:
        st.write(
            f"Dataset terbaca: **{len(df_dataset)} baris**, "
            f"**{len(df_dataset.columns)} kolom**. Pratinjau 10 baris pertama:"
        )
        st.dataframe(df_dataset.head(10))
        tebakan = tebak_kolom_teks(df_dataset)
        kolom_teks = st.selectbox(
            "Pilih kolom yang berisi komentar:",
            options=list(df_dataset.columns),
            index=list(df_dataset.columns).index(tebakan),
        )
        st.subheader("Tahap 2: Preprocessing")
        st.caption("Penanggung jawab: Anggota 1 — Data & Preprocessing (Sinta Nur Fauziah)")
        st.write(
            "Komentar dibersihkan dulu: huruf kecil, URL dan mention "
            "dihapus, tanda baca berlebih dibuang, spasi dirapikan. "
            "Hasil bersih inilah yang masuk ke tahap berikutnya."
        )
        teks_kolom = df_dataset[kolom_teks].fillna("").astype(str)
        teks_bersih = teks_kolom.apply(bersihkan_teks)
        st.write(
            f"Komentar kosong: **{int((teks_kolom.str.strip() == '').sum())}** "
            f"dari {len(df_dataset)} baris. Rata-rata kata per komentar: "
            f"**{teks_kolom.str.split().str.len().mean():.1f}** sebelum, "
            f"**{teks_bersih.str.split().str.len().mean():.1f}** sesudah dibersihkan."
        )
        st.dataframe(
            pd.DataFrame(
                {
                    "sebelum": teks_kolom.head(5).values,
                    "sesudah": teks_bersih.head(5).values,
                }
            )
        )
        st.subheader("Tahap 3: VADER (Leksikon)")
        st.caption("Penanggung jawab: Anggota 2 — Modeling & Evaluasi (M. Sabqi Darul Alifi)")
        kolom_vader = (
            "translated_comment"
            if "translated_comment" in df_dataset.columns
            else kolom_teks
        )
        if kolom_vader == "translated_comment":
            st.write(
                "VADER menilai sentimen dari kamus kata (leksikon) bahasa "
                "Inggris, jadi yang dinilai adalah kolom terjemahan "
                "`translated_comment`. Skor compound ≥ 0,05 berarti "
                "Positif, ≤ −0,05 Negative, di antaranya Netral."
            )
        else:
            st.write(
                "VADER menilai sentimen dari kamus kata (leksikon) bahasa "
                "Inggris. Dataset ini tidak punya kolom terjemahan, jadi "
                "VADER menilai kolom komentar apa adanya — hasilnya paling "
                "akurat untuk komentar berbahasa Inggris. Skor compound "
                "≥ 0,05 berarti Positif, ≤ −0,05 Negative, di antaranya Netral."
            )
        teks_vader = (
            df_dataset[kolom_vader].fillna("").astype(str)
            .head(MAKS_BARIS_MASSAL)
        )
        skor_vader = hitung_vader(tuple(teks_vader))
        label_vader = pd.Series([label for _, label in skor_vader])
        ringkasan_vader = label_vader.value_counts().reindex(
            LABELS, fill_value=0
        )
        st.bar_chart(pd.DataFrame({"jumlah": ringkasan_vader}))
        st.dataframe(
            pd.DataFrame(
                {
                    kolom_vader: teks_vader.head(5).values,
                    "skor_compound": [c for c, _ in skor_vader[:5]],
                    "label_vader": [label for _, label in skor_vader[:5]],
                }
            )
        )
        st.subheader("Tahap 4: Representasi TF-IDF")
        st.caption("Penanggung jawab: Anggota 2 — Modeling & Evaluasi (M. Sabqi Darul Alifi)")
        st.write(
            "Teks bersih diubah menjadi angka dengan TF-IDF "
            "(ngram 1–2, maksimal 5.000 fitur) memakai vectorizer yang "
            "sama dengan saat model dilatih. Fitur dengan bobot terbesar "
            "pada dataset ini:"
        )
        model, vec = muat_model()
        fitur = fitur_tfidf_teratas(
            teks_kolom.head(MAKS_BARIS_MASSAL), vec
        )
        if not fitur.empty:
            st.bar_chart(fitur.set_index("fitur"))
        st.subheader("Tahap 5: Prediksi Machine Learning & Perbandingan")
        st.caption("Penanggung jawab: Anggota 2 — Modeling & Evaluasi (M. Sabqi Darul Alifi)")
        st.write(
            "Terakhir, model SVM membaca representasi TF-IDF tiap komentar "
            "dan memprediksi sentimennya sekaligus, lalu hasilnya "
            "dibandingkan dengan label VADER dari Tahap 3."
        )
        df_proses = df_dataset
        if len(df_dataset) > MAKS_BARIS_MASSAL:
            st.warning(
                f"Dataset lebih dari {MAKS_BARIS_MASSAL} baris — hanya "
                f"{MAKS_BARIS_MASSAL} baris pertama yang diprediksi."
            )
            df_proses = df_dataset.head(MAKS_BARIS_MASSAL)
        if st.button("Prediksi Semua Komentar", type="primary"):
            model, vec = muat_model()
            hasil, ringkasan, dilewati = prediksi_massal(
                df_proses,
                kolom_teks,
                model,
                vec,
                analyzer_vader=muat_vader(),
                kolom_vader=kolom_vader,
            )
            st.session_state["hasil_massal"] = {
                "sumber": kunci_sumber,
                "kolom_teks": kolom_teks,
                "hasil": hasil,
                "ringkasan": ringkasan,
                "dilewati": dilewati,
            }
        tersimpan = st.session_state.get("hasil_massal")
        if tersimpan and tersimpan["sumber"] == kunci_sumber:
            hasil = tersimpan["hasil"]
            ringkasan = tersimpan["ringkasan"]
            total_berlabel = int(ringkasan.sum())
            st.write(
                "Ringkasan hasil prediksi (prediksi model, bukan label pasti):"
            )
            st.bar_chart(pd.DataFrame({"jumlah": ringkasan}))
            st.dataframe(
                pd.DataFrame(
                    {
                        "jumlah": ringkasan,
                        "persen": (
                            (ringkasan / total_berlabel * 100).round(1)
                            if total_berlabel
                            else ringkasan * 0
                        ),
                    }
                )
            )
            if "label_vader" in hasil.columns:
                banding = hasil[
                    hasil["prediksi_sentimen"].isin(LABELS)
                    & hasil["label_vader"].isin(LABELS)
                ]
                if not banding.empty:
                    sepakat = (
                        banding["prediksi_sentimen"] == banding["label_vader"]
                    ).mean()
                    st.write(
                        "**Perbandingan VADER vs Machine Learning:** keduanya "
                        f"sepakat pada **{sepakat * 100:.1f}%** dari "
                        f"{len(banding)} komentar berlabel. Ini tingkat "
                        "kesepakatan dua metode, bukan akurasi — belum ada "
                        "label manusia sebagai jawaban benar."
                    )
                    st.dataframe(
                        pd.crosstab(
                            banding["label_vader"],
                            banding["prediksi_sentimen"],
                        ).reindex(index=LABELS, columns=LABELS, fill_value=0)
                    )
            if tersimpan["dilewati"]:
                st.write(
                    f"{tersimpan['dilewati']} baris berkomentar kosong dilewati."
                )
            kata = kata_terbanyak(hasil[tersimpan["kolom_teks"]])
            if not kata.empty:
                st.write("Kata yang paling sering muncul di komentar:")
                st.bar_chart(kata.set_index("kata"))
            pilihan_filter = ["Semua"] + LABELS
            filter_sentimen = st.selectbox(
                "Tampilkan hasil dengan sentimen:", options=pilihan_filter
            )
            hasil_tampil = hasil
            if filter_sentimen != "Semua":
                hasil_tampil = hasil[
                    hasil["prediksi_sentimen"] == filter_sentimen
                ]
            st.write(f"Menampilkan {len(hasil_tampil)} dari {len(hasil)} baris hasil:")
            st.dataframe(hasil_tampil)
            st.download_button(
                "Download hasil prediksi (CSV)",
                data=hasil.to_csv(index=False).encode("utf-8-sig"),
                file_name="hasil_prediksi_sentimen.csv",
                mime="text/csv",
            )

st.subheader("Coba Sendiri: Prediksi Satu Komentar")
st.caption("Aplikasi & deployment: Anggota 3 — Deployment (Mulyana)")
st.write(
    "Tahapan yang sama dalam versi singkat: tulis satu komentar, "
    "aplikasi membersihkannya, mengubahnya ke TF-IDF, lalu memprediksi "
    "sentimennya."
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
            st.markdown(f"### Hasil Machine Learning (TF-IDF + SVM): :{warna}[{prediksi}]")
            compound = muat_vader().polarity_scores(teks)["compound"]
            label_vader = label_dari_compound(compound)
            warna_vader = {"Positif": "green", "Netral": "gray", "Negative": "red"}[
                label_vader
            ]
            st.markdown(
                f"### Hasil VADER (leksikon): :{warna_vader}[{label_vader}] "
                f"(skor compound {compound:.3f})"
            )
            st.write(
                "Catatan: VADER dirancang untuk teks bahasa Inggris, jadi "
                "untuk komentar bahasa Indonesia hasilnya bisa kurang tepat."
            )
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
