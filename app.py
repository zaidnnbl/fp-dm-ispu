import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Klasifikasi ISPU DKI Jakarta", layout="wide")

@st.cache_data
def muat():
    df = pd.read_csv("data_ispu_bersih.csv", parse_dates=["tanggal"])
    ev = pd.read_csv("tabel_evaluasi.csv", index_col=0)
    tun = pd.read_csv("tabel_tuning.csv")
    imp = pd.read_csv("feature_importance.csv", index_col=0)
    return df, ev, tun, imp

df, ev, tun, imp = muat()
hal = st.sidebar.radio("Halaman", ["Ringkasan", "EDA", "Hasil Model", "Coba Prediksi"])

if hal == "Ringkasan":
    st.title("Klasifikasi Kategori ISPU DKI Jakarta")
    st.write("Data ISPU lima stasiun, Desember 2022 sampai November 2023.")
    c1, c2, c3 = st.columns(3)
    c1.metric("Jumlah baris (bersih)", len(df))
    c2.metric("Stasiun", df["stasiun"].nunique())
    c3.metric("Kategori", df["kategori_model"].nunique())

elif hal == "EDA":
    st.header("Exploratory Data Analysis")
    st.bar_chart(df["kategori_model"].value_counts())
    for f in ["eda_missing_value", "eda_histogram_polutan", "eda_boxplot_polutan",
              "eda_korelasi", "eda_kategori_per_stasiun", "eda_tren_pm25"]:
        st.image(f + ".png")

elif hal == "Hasil Model":
    st.header("Hasil Modeling dan Evaluasi")
    st.dataframe(tun)
    st.dataframe(ev)
    st.image("eval_confusion_matrix.png")
    st.bar_chart(imp)

else:
    st.header("Coba Prediksi")
    model = joblib.load("model_ispu.joblib")
    kolom = ["pm_sepuluh", "pm_duakomalima", "sulfur_dioksida",
             "karbon_monoksida", "ozon", "nitrogen_dioksida"]
    nilai = {k: st.number_input(k, value=float(df[k].median())) for k in kolom}
    nilai["stasiun"] = st.selectbox("Stasiun", sorted(df["stasiun"].unique()))
    if st.button("Prediksi"):
        st.success(model.predict(pd.DataFrame([nilai]))[0])