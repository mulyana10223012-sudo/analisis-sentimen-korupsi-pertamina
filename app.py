# -*- coding: utf-8 -*-
"""Aplikasi Streamlit — Analisis Sentimen Komentar Kasus Korupsi Pertamina.
Tugas Besar NLP Kelompok 6, STT Cipasung.

Model terbaik hasil perbandingan notebook Anggota 1 dan 2: TF-IDF (ngram 1,
max_features 5000) + Logistic Regression (C=1,0, class_weight balanced).
Anggota 3 men-deploy model terbaik dari Anggota 2: model dilatih pada
749 data latih penuh (split stratified 80:20, seed 42) dari 937 komentar
bersih berlabel VADER. Aplikasi melatih ulang pasangan model dan vectorizer
yang sama saat mulai dari kolom cleaned_comment_anggota1, supaya tidak
bergantung pada file .pkl. train_model.py membuat model_lr_terbaik.pkl +
tfidf_vectorizer.pkl yang sama untuk pemakaian lokal.

Jalankan lokal: streamlit run app.py
"""
import os
import re
from collections import Counter

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from preprocessing import LABEL_MAP, bersihkan_teks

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


def prediksi_massal(df, kolom_teks, model, vec, analyzer_vader=None, kolom_vader=None, kolom_bersih=None):
    """Prediksi sentimen semua komentar pada satu kolom dataset.

    Mengembalikan (hasil, ringkasan, jumlah_dilewati): hasil adalah
    DataFrame berisi teks asli, prediksi, dan skor per kelas;
    ringkasan adalah jumlah prediksi per label; baris yang komentarnya
    kosong dilewati dan dihitung di jumlah_dilewati."""
    teks_asli = df[kolom_teks].fillna("").astype(str)
    mask_isi = teks_asli.str.strip() != ""
    dilewati = int((~mask_isi).sum())
    teks_isi = teks_asli[mask_isi].reset_index(drop=True)
    if kolom_bersih is not None and kolom_bersih in df.columns:
        bersih = (
            df[kolom_bersih].fillna("").astype(str)[mask_isi]
            .reset_index(drop=True)
        )
    else:
        bersih = teks_isi.apply(bersihkan_teks)

    hasil = pd.DataFrame({kolom_teks: teks_isi})
    prediksi = ["(teks kosong setelah dibersihkan)"] * len(hasil)
    skor = {f"skor_{label}": [None] * len(hasil) for label in model.classes_}

    mask_bersih = bersih.str.strip() != ""
    if mask_bersih.any():
        X = vec.transform(bersih[mask_bersih])
        pred = model.predict(X)
        keputusan = model.predict_proba(X)
        posisi = [i for i, ok in enumerate(mask_bersih) if ok]
        for j, i in enumerate(posisi):
            prediksi[i] = pred[j]
            for k, label in enumerate(model.classes_):
                skor[f"skor_{label}"][i] = round(float(keputusan[j][k]), 3)

    hasil["teks_bersih"] = bersih.values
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


def kata_terbanyak(daftar_teks, n=10, sudah_bersih=False):
    """Hitung kata yang paling sering muncul pada komentar yang sudah
    dibersihkan dengan preprocessing Anggota 1."""
    hitungan = Counter()
    for teks in daftar_teks:
        bersih = str(teks) if sudah_bersih else bersihkan_teks(str(teks))
        for kata in bersih.split():
            if len(kata) > 2:
                hitungan[kata] += 1
    return pd.DataFrame(
        hitungan.most_common(n), columns=["kata", "jumlah"]
    )


def fitur_tfidf_teratas(daftar_teks, vec, n=10, sudah_bersih=False):
    """Fitur TF-IDF dengan bobot total terbesar pada daftar komentar,
    memakai vectorizer model yang sudah dilatih."""
    if sudah_bersih:
        bersih = [str(teks) for teks in daftar_teks]
    else:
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
    """Latih model final Logistic Regression dari dataset bawaan.

    Urutannya sama seperti notebook: buang duplikat cleaned_comment lama
    (952 menjadi 939), lalu buang duplikat cleaned_comment_anggota1 hasil
    preprocessing Anggota 1, tersisa 937 komentar. Data dibagi stratified
    80:20 (seed 42); TF-IDF dan Logistic Regression balanced dilatih pada
    749 data latih penuh, sama seperti model_lr_terbaik.pkl dari Anggota 2
    yang di-deploy Anggota 3.
    """
    df = pd.read_csv(os.path.join(BASE, "dataset_sentimen_korupsi_pertamina.csv"))
    df = df.drop_duplicates(subset=["cleaned_comment"], keep="first")
    df = df[df["cleaned_comment"].notna()]
    df = df.copy()
    df["sentiment_vader"] = (
        df["sentiment_vader"].astype(str).str.strip().str.lower().map(LABEL_MAP)
    )
    df = df.dropna(subset=["sentiment_vader"])
    df = df[df["cleaned_comment_anggota1"].fillna("").str.strip() != ""]
    df = df.drop_duplicates(subset=["cleaned_comment_anggota1"], keep="first")
    data_latih, _ = train_test_split(
        df, test_size=0.2, random_state=42, stratify=df["sentiment_vader"]
    )
    vec = TfidfVectorizer(ngram_range=(1, 1), max_features=5000, min_df=1)
    X = vec.fit_transform(data_latih["cleaned_comment_anggota1"].astype(str))
    model = LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced").fit(
        X, data_latih["sentiment_vader"]
    )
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
st.write("VADER vs TF-IDF + Logistic Regression — 937 komentar bersih.")

st.subheader("Tahap 1: Import Dataset")
st.write("Upload CSV berisi komentar, atau pakai dataset contoh.")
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
        kolom_tampil = st.multiselect(
            "Pilih kolom yang ditampilkan:",
            options=list(df_dataset.columns),
            default=list(df_dataset.columns),
            key=f"kolom_dataset_{kunci_sumber}",
        )
        if kolom_tampil:
            st.dataframe(df_dataset[kolom_tampil].head(10))
        else:
            st.warning("Pilih minimal satu kolom untuk ditampilkan.")
        tebakan = tebak_kolom_teks(df_dataset)
        kolom_teks = st.selectbox(
            "Pilih kolom yang berisi komentar:",
            options=list(df_dataset.columns),
            index=list(df_dataset.columns).index(tebakan),
        )
        st.subheader("Tahap 2: Preprocessing")
        st.write("Cleaning, normalisasi slang, stopword removal, stemming Sastrawi.")
        teks_kolom = df_dataset[kolom_teks].fillna("").astype(str)
        kolom_bersih = (
            "cleaned_comment_anggota1"
            if kolom_teks == "komentar"
            and "cleaned_comment_anggota1" in df_dataset.columns
            else None
        )
        if kolom_bersih is not None:
            teks_bersih = df_dataset[kolom_bersih].fillna("").astype(str)
        else:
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
        kolom_vader = (
            "translated_comment"
            if "translated_comment" in df_dataset.columns
            else kolom_teks
        )
        if kolom_vader == "translated_comment":
            st.write("Dinilai dari kolom `translated_comment`.")
        else:
            st.write("Tidak ada kolom terjemahan, VADER menilai komentar apa adanya.")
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
        st.write("Fitur TF-IDF dengan bobot terbesar:")
        model, vec = muat_model()
        fitur = fitur_tfidf_teratas(
            teks_bersih.head(MAKS_BARIS_MASSAL), vec, sudah_bersih=True
        )
        if not fitur.empty:
            st.bar_chart(fitur.set_index("fitur"))
        st.subheader("Tahap 5: Prediksi Machine Learning & Perbandingan")
        st.write("Prediksi Logistic Regression, dibandingkan dengan VADER.")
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
                kolom_bersih=kolom_bersih,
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
            st.write("Hasil prediksi:")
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
                        f"VADER dan Machine Learning sepakat **{sepakat * 100:.1f}%** "
                        f"dari {len(banding)} komentar."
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
            kata = kata_terbanyak(hasil["teks_bersih"], sudah_bersih=True)
            if not kata.empty:
                st.write("Kata terbanyak:")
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
            kolom_hasil_tampil = st.multiselect(
                "Pilih kolom hasil yang ditampilkan:",
                options=list(hasil_tampil.columns),
                default=list(hasil_tampil.columns),
                key=f"kolom_hasil_{kunci_sumber}_{filter_sentimen}",
            )
            if kolom_hasil_tampil:
                st.dataframe(hasil_tampil[kolom_hasil_tampil])
            else:
                st.warning("Pilih minimal satu kolom hasil untuk ditampilkan.")
            st.download_button(
                "Download hasil prediksi (CSV)",
                data=hasil.to_csv(index=False).encode("utf-8-sig"),
                file_name="hasil_prediksi_sentimen.csv",
                mime="text/csv",
            )

st.subheader("Coba Sendiri: Prediksi Satu Komentar")
st.caption("Aplikasi & deployment: Anggota 3 — Deployment (M. Sabqi Darul Alifi)")
st.write("Tulis satu komentar, lalu klik Analisis Sentimen.")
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
            skor = model.predict_proba(X)[0]
            warna = {"Positif": "green", "Netral": "gray", "Negative": "red"}[prediksi]
            st.markdown(f"### Hasil Machine Learning (TF-IDF + Logistic Regression): :{warna}[{prediksi}]")
            compound = muat_vader().polarity_scores(teks)["compound"]
            label_vader = label_dari_compound(compound)
            warna_vader = {"Positif": "green", "Netral": "gray", "Negative": "red"}[
                label_vader
            ]
            st.markdown(
                f"### Hasil VADER (leksikon): :{warna_vader}[{label_vader}] "
                f"(skor compound {compound:.3f})"
            )
            st.write("Probabilitas per kelas:")
            st.bar_chart(
                pd.DataFrame({"skor": skor}, index=model.classes_),
                horizontal=True,
            )
            with st.expander("Lihat teks setelah dibersihkan"):
                st.code(bersih)

st.subheader("Coba contoh")
st.write("Klik untuk mengisi kolom komentar.")


def isi_contoh(teks_contoh):
    # Callback berjalan sebelum widget teks dibuat ulang, jadi
    # session_state aman diubah di sini.
    st.session_state.teks_input = teks_contoh


for c in CONTOH:
    st.button(
        f"[{c['label']}] {c['teks']}",
        key=f"contoh_{c['label']}",
        on_click=isi_contoh,
        args=(c["teks"],),
    )

st.subheader("Hasil Evaluasi")
st.write(
    "Split 80:20, test 188 komentar. Logistic Regression dengan "
    "class_weight balanced: macro-F1 **0,5471**, akurasi 0,5585, "
    "Netral benar 21 dari 48. Label acuan: VADER."
)
