import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import streamlit as st

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

st.set_page_config(
    page_title="Dashboard Prediksi Churn - Kelompok 1",
    layout="wide"
)

# cari lokasi file csv (di folder yang sama atau folder ../data)
def cari_csv():
    kandidat = [
        "WA_Fn-UseC_-Telco-Customer-Churn.csv",
        os.path.join("data", "WA_Fn-UseC_-Telco-Customer-Churn.csv"),
        os.path.join("..", "data", "WA_Fn-UseC_-Telco-Customer-Churn.csv"),
    ]
    for path in kandidat:
        if os.path.exists(path):
            return path
    return None

@st.cache_data
def load_data(path):
    df = pd.read_csv(path)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].astype(str).str.strip(), errors="coerce").fillna(0)
    df["Churn_Flag"] = df["Churn"].map({"Yes": 1, "No": 0})

    bins = [-1, 6, 12, 24, 48, 72]
    labels = ["0-6 bln", "7-12 bln", "13-24 bln", "25-48 bln", "49-72 bln"]
    df["tenure_group"] = pd.cut(df["tenure"], bins=bins, labels=labels)
    return df

@st.cache_resource
def load_atau_latih_model(df):
    # coba muat model hasil notebook jika tersedia
    for path in [
        "model_churn_kel1.joblib",
        os.path.join("notebook", "model_churn_kel1.joblib"),
        os.path.join("..", "notebook", "model_churn_kel1.joblib"),
    ]:
        if os.path.exists(path):
            try:
                return joblib.load(path)
            except Exception:
                pass

    # fallback: latih ulang pipeline logistic regression yang sama
    X = df.drop(columns=["customerID", "Churn", "Churn_Flag", "tenure_group"])
    y = df["Churn_Flag"]
    X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    num_cols = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
    cat_cols = [c for c in X.columns if c not in num_cols]

    prep = ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols)
    ])
    pipe = Pipeline([
        ("prep", prep),
        ("model", LogisticRegression(max_iter=1000, random_state=42))
    ])
    pipe.fit(X_train, y_train)
    return pipe

# judul utama
st.title("Dashboard Prediksi Risiko Churn Pelanggan Telekomunikasi")
st.caption("Mini Project Sains Data — Kelompok 1 | Model: Logistic Regression (Threshold Usulan: 0.35)")

csv_path = cari_csv()
if csv_path is None:
    st.error("File 'WA_Fn-UseC_-Telco-Customer-Churn.csv' belum ditemukan. Taruh file CSV di folder yang sama dengan app.py atau di folder /data.")
    st.stop()

df = load_data(csv_path)
model = load_atau_latih_model(df)

# hitung skor probabilitas churn untuk semua pelanggan
fitur_cols = [c for c in df.columns if c not in ["customerID", "Churn", "Churn_Flag", "tenure_group"]]
df["Prob_Churn"] = model.predict_proba(df[fitur_cols])[:, 1]

# sidebar filter & threshold
st.sidebar.header("Pengaturan & Filter")
threshold = st.sidebar.slider("Threshold Risiko Churn", 0.20, 0.70, 0.35, 0.05)

kontrak_opsi = st.sidebar.multiselect(
    "Filter Jenis Kontrak",
    options=df["Contract"].unique().tolist(),
    default=df["Contract"].unique().tolist()
)
internet_opsi = st.sidebar.multiselect(
    "Filter Layanan Internet",
    options=df["InternetService"].unique().tolist(),
    default=df["InternetService"].unique().tolist()
)

df_f = df[df["Contract"].isin(kontrak_opsi) & df["InternetService"].isin(internet_opsi)].copy()

if df_f.empty:
    st.warning("Tidak ada data sesuai filter yang dipilih.")
    st.stop()

# kategorikan profil risiko sesuai threshold
def label_risiko(p, th):
    if p >= max(th + 0.20, 0.55):
        return "Tinggi"
    elif p >= th:
        return "Sedang (Target Promo)"
    return "Rendah"

df_f["Profil_Risiko"] = df_f["Prob_Churn"].apply(lambda p: label_risiko(p, threshold))

# ringkasan KPI
k1, k2, k3, k4 = st.columns(4)
churn_rate = df_f["Churn_Flag"].mean() * 100
df_baru = df_f[df_f["tenure"] <= 6]
churn_baru = df_baru["Churn_Flag"].mean() * 100 if len(df_baru) > 0 else 0
target_promo = (df_f["Prob_Churn"] >= threshold).sum()

k1.metric("Total Pelanggan", f"{len(df_f):,}")
k2.metric("Churn Rate Keseluruhan", f"{churn_rate:.2f}%")
k3.metric("Churn Pelanggan 0-6 Bln", f"{churn_baru:.2f}%")
k4.metric(f"Target Promo (Prob >= {threshold:.2f})", f"{target_promo:,} org")

st.divider()

tab1, tab2 = st.tabs(["Visualisasi & Profil Risiko", "Simulasi Prediksi Pelanggan"])

with tab1:
    # baris 1: chart kontrak & tenure
    col_a, col_b = st.columns(2)

    with col_a:
        st.subheader("1. Churn Rate berdasarkan Jenis Kontrak")
        c_sum = df_f.groupby("Contract")["Churn_Flag"].mean() * 100
        fig1, ax1 = plt.subplots(figsize=(6, 4))
        bars = ax1.bar(c_sum.index, c_sum.values, color=["#d9534f", "#f0ad4e", "#5cb85c"][:len(c_sum)])
        ax1.set_ylabel("Churn Rate (%)")
        ax1.set_ylim(0, max(c_sum.values.max() + 10, 50))
        ax1.grid(axis="y", alpha=0.25)
        for b in bars:
            ax1.text(b.get_x() + b.get_width()/2, b.get_height() + 1, f"{b.get_height():.1f}%", ha="center", fontsize=9)
        st.pyplot(fig1)

    with col_b:
        st.subheader("2. Churn Rate berdasarkan Lama Langganan (Tenure)")
        t_sum = df_f.groupby("tenure_group", observed=False)["Churn_Flag"].mean() * 100
        fig2, ax2 = plt.subplots(figsize=(6, 4))
        bars2 = ax2.bar(t_sum.index.astype(str), t_sum.values, color="#3b7ddd")
        ax2.set_ylabel("Churn Rate (%)")
        ax2.set_ylim(0, max(np.nanmax(t_sum.values) + 10, 60))
        ax2.grid(axis="y", alpha=0.25)
        for b in bars2:
            if not np.isnan(b.get_height()):
                ax2.text(b.get_x() + b.get_width()/2, b.get_height() + 1, f"{b.get_height():.1f}%", ha="center", fontsize=9)
        st.pyplot(fig2)

    # baris 2: chart profil risiko & rekomendasi
    col_c, col_d = st.columns(2)

    with col_c:
        st.subheader("3. Profil Risiko Pelanggan")
        urutan = ["Rendah", "Sedang (Target Promo)", "Tinggi"]
        r_sum = df_f["Profil_Risiko"].value_counts().reindex(urutan, fill_value=0)
        fig3, ax3 = plt.subplots(figsize=(6, 4))
        bars3 = ax3.bar(r_sum.index, r_sum.values, color=["#5cb85c", "#f0ad4e", "#d9534f"])
        ax3.set_ylabel("Jumlah Pelanggan")
        ax3.set_ylim(0, r_sum.values.max() * 1.15 if r_sum.values.max() > 0 else 10)
        ax3.grid(axis="y", alpha=0.25)
        for b in bars3:
            ax3.text(b.get_x() + b.get_width()/2, b.get_height() + (r_sum.values.max()*0.02), f"{int(b.get_height()):,}", ha="center", fontsize=9)
        st.pyplot(fig3)

    with col_d:
        st.subheader("Rekomendasi Strategi Retensi")
        st.info(
            "**1. Fokus Pelanggan Baru (0-6 Bulan):** Tingkat churn di 6 bulan pertama mencapai ~53%. "
            "Berikan program *onboarding* proaktif dan promo loyalitas bulan ke-2 & ke-3.\n\n"
            "**2. Migrasi Kontrak Bulanan:** Pelanggan *Month-to-month* (42,7% churn) disarankan "
            "ditawari diskon pindah ke kontrak 1 tahun.\n\n"
            f"**3. Gunakan Threshold {threshold:.2f}:** Menurunkan threshold dari 0.50 ke 0.35 "
            "mengurangi pelanggan churn yang kecolongan (FN) dari 165 menjadi 110 orang di data uji.\n\n"
            "**4. Bundling Layanan Tambahan:** Tawarkan gratis sementara *TechSupport* atau "
            "*OnlineSecurity* bagi pengguna Fiber Optic berbiaya bulanan tinggi."
        )

with tab2:
    st.subheader("Simulasi Prediksi Risiko Churn (1 Pelanggan)")
    st.write("Isi profil pelanggan di bawah ini untuk melihat estimasi peluang churn dan saran promo.")

    with st.form("form_prediksi"):
        c1, c2, c3 = st.columns(3)

        with c1:
            tenure_in = st.slider("Lama Langganan (bulan)", 0, 72, 3)
            contract_in = st.selectbox("Jenis Kontrak", ["Month-to-month", "One year", "Two year"])
            monthly_in = st.number_input("Biaya Bulanan (USD)", min_value=15.0, max_value=130.0, value=80.0, step=1.0)
            total_in = st.number_input("Total Tagihan (USD)", min_value=0.0, max_value=10000.0, value=float(tenure_in * monthly_in), step=10.0)
            internet_in = st.selectbox("Layanan Internet", ["Fiber optic", "DSL", "No"])

        with c2:
            payment_in = st.selectbox(
                "Metode Pembayaran",
                ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"]
            )
            paperless_in = st.selectbox("Paperless Billing", ["Yes", "No"])
            tech_in = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
            sec_in = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
            backup_in = st.selectbox("Online Backup", ["No", "Yes", "No internet service"])

        with c3:
            gender_in = st.selectbox("Gender", ["Female", "Male"])
            senior_in = st.selectbox("Senior Citizen (Lansia)", [0, 1], format_func=lambda x: "Ya (1)" if x == 1 else "Tidak (0)")
            partner_in = st.selectbox("Partner", ["No", "Yes"])
            dep_in = st.selectbox("Dependents", ["No", "Yes"])
            phone_in = st.selectbox("Phone Service", ["Yes", "No"])

        # fitur pelengkap dengan nilai default wajar
        with st.expander("Opsi Layanan Tambahan Lainnya (Opsional)"):
            e1, e2, e3, e4 = st.columns(4)
            multi_in = e1.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
            dev_in = e2.selectbox("Device Protection", ["No", "Yes", "No internet service"])
            tv_in = e3.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
            mov_in = e4.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])

        submit = st.form_submit_button("Prediksi Risiko Churn")

    if submit:
        input_df = pd.DataFrame([{
            "gender": gender_in,
            "SeniorCitizen": senior_in,
            "Partner": partner_in,
            "Dependents": dep_in,
            "tenure": tenure_in,
            "PhoneService": phone_in,
            "MultipleLines": multi_in,
            "InternetService": internet_in,
            "OnlineSecurity": sec_in,
            "OnlineBackup": backup_in,
            "DeviceProtection": dev_in,
            "TechSupport": tech_in,
            "StreamingTV": tv_in,
            "StreamingMovies": mov_in,
            "Contract": contract_in,
            "PaperlessBilling": paperless_in,
            "PaymentMethod": payment_in,
            "MonthlyCharges": monthly_in,
            "TotalCharges": total_in,
        }])

        prob = model.predict_proba(input_df)[0, 1]
        st.divider()
        r1, r2 = st.columns(2)
        r1.metric("Probabilitas Churn", f"{prob * 100:.1f}%")

        if prob >= threshold:
            r2.error(f"BERISIKO CHURN (di atas threshold {threshold:.2f})")
            saran = []
            if contract_in == "Month-to-month":
                saran.append("Tawarkan diskon migrasi ke kontrak 1 tahun.")
            if tenure_in <= 6:
                saran.append("Hubungi tim CS untuk pendampingan onboarding pelanggan baru.")
            if tech_in == "No" or sec_in == "No":
                saran.append("Berikan gratis 1-2 bulan layanan TechSupport / OnlineSecurity.")
            if not saran:
                saran.append("Berikan voucher potongan tagihan bulan depan untuk menjaga retensi.")
            st.write("**Saran Aksi Retensi:**")
            for item in saran:
                st.write(f"- {item}")
        else:
            r2.success(f"RISIKO RENDAH (di bawah threshold {threshold:.2f})")
            st.write("Pelanggan diprediksi bertahan. Tidak perlu promo khusus saat ini, cukup jaga kualitas layanan.")
