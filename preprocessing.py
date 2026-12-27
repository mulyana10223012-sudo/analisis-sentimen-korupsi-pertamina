# -*- coding: utf-8 -*-
"""Preprocessing Anggota 1 (diperbaiki) — dipakai aplikasi Streamlit dan
train_model.py supaya teks baru dibersihkan dengan cara yang sama persis
seperti saat pelatihan: cleaning, normalisasi slang, tokenisasi,
stopword removal (kata negasi/penguat dipertahankan), dan stemming Sastrawi.
"""
import re
from functools import lru_cache

LABEL_MAP = {
    "positif": "Positif", "positive": "Positif",
    "netral": "Netral", "neutral": "Netral",
    "negatif": "Negative", "negative": "Negative",
}

SLANG = {
    "gak": "tidak", "ga": "tidak", "gk": "tidak", "tdk": "tidak",
    "nggak": "tidak", "enggak": "tidak", "kagak": "tidak",
    "gua": "saya", "gue": "saya", "gw": "saya", "sy": "saya", "sya": "saya",
    "lu": "kamu", "elu": "kamu", "lo": "kamu",
    "kalo": "kalau", "klo": "kalau", "sampek": "sampai",
    "bumn": "badan usaha milik negara", "bener": "benar", "bener2": "benar benar",
    "udah": "sudah", "udh": "sudah", "aja": "saja", "bgt": "banget",
    "dr": "dari", "dgn": "dengan", "yg": "yang", "krn": "karena",
    "blm": "belum", "sdh": "sudah", "jg": "juga", "sm": "sama",
    "jdi": "jadi", "jd": "jadi", "smpe": "sampai", "sampe": "sampai", "denger": "dengar",
    "masi": "masih", "gmn": "bagaimana", "gimana": "bagaimana", "knp": "kenapa",
}

# Stopword umum dibuang, tetapi kata negasi/penguat dipertahankan
STOPWORDS = {
    "yang", "dan", "di", "ke", "dari", "ini", "itu", "dengan", "untuk",
    "pada", "adalah", "akan", "juga", "sudah", "saya", "kamu", "dia",
    "mereka", "kita", "kami", "ada", "atau", "karena", "kalau", "tapi",
    "tetapi", "jadi", "saja", "lagi", "pun", "lah", "kah", "nya",
}
KATA_PENTING = {"tidak", "bukan", "jangan", "belum", "kurang",
                "sangat", "banget", "sekali", "cukup", "lumayan"}
STOPWORDS -= KATA_PENTING

EMOJI_POSITIF = "😀😁😂🤣😊😍👍❤🔥"
EMOJI_NEGATIF = "😡😠😤😢😭👎💩"

_stemmer = None


def _ambil_stemmer():
    global _stemmer
    if _stemmer is None:
        from Sastrawi.Stemmer.StemmerFactory import StemmerFactory

        _stemmer = StemmerFactory().create_stemmer()
    return _stemmer


@lru_cache(maxsize=None)
def stem_kata(kata):
    return _ambil_stemmer().stem(kata)

def bersihkan_teks(teks):
    if not isinstance(teks, str):
        return ""
    teks = teks.replace("\ufe0f", "")
    # emoji diubah jadi kata supaya makna sentimennya tidak hilang
    teks = "".join(" emojipositif " if ch in EMOJI_POSITIF else
                   " emojinegatif " if ch in EMOJI_NEGATIF else ch
                   for ch in teks)
    teks = teks.lower()
    teks = re.sub(r"http\S+|www\.\S+", " ", teks)      # hapus link
    teks = re.sub(r"@\w+|#\w+", " ", teks)              # hapus mention & hashtag
    teks = re.sub(r"\d+", " ", teks)                     # hapus angka
    teks = re.sub(r"([a-z])\1{2,}", r"\1", teks)        # bangettt -> banget
    teks = re.sub(r"[^a-z\s]", " ", teks)                # hapus tanda baca/emoji lain
    token = teks.split()                                 # tokenisasi
    token = [SLANG.get(k, k) for k in token]             # normalisasi slang
    token = [k for k in token if k not in STOPWORDS]     # stopword removal
    token = [k for k in token if len(k) > 2 or k in KATA_PENTING]
    token = [stem_kata(k) for k in token]                # stemming
    return " ".join(token)
