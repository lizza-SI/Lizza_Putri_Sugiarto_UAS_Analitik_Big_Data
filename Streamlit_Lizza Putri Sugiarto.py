import os
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import requests
import streamlit as st

st.set_page_config(
    page_title="Dashboard PM2.5 Pontianak",
    page_icon="🌫️",
    layout="wide",
)

# Direktori absolut tempat file aplikasi berada (aman untuk lokal & deploy)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Semua tanggal mengikuti waktu Pontianak (WIB), bukan waktu server
WIB = ZoneInfo("Asia/Pontianak")

# --- Custom CSS ringan agar tampilan lebih rapi ---
st.markdown(
    """
    <style>
    .status-box {
        padding: 16px;
        border-radius: 10px;
        margin-bottom: 12px;
    }
    .status-aman {
        background-color: #e8f5e9;
        border-left: 6px solid #2e7d32;
        color: #1b5e20;
    }
    .status-bahaya {
        background-color: #ffebee;
        border-left: 6px solid #c62828;
        color: #b71c1c;
    }
    .status-waspada {
        background-color: #fff8e1;
        border-left: 6px solid #f9a825;
        color: #5d4300;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# --- Load Model & Scaler ---
@st.cache_resource
def load_artifacts():
    svm_model = joblib.load(os.path.join(BASE_DIR, "svm_pm25_model.joblib"))
    dt_model = joblib.load(os.path.join(BASE_DIR, "dt_pm25_model.joblib"))
    scaler = joblib.load(os.path.join(BASE_DIR, "scaler_pm25.joblib"))
    return svm_model, dt_model, scaler

try:
    svm_model, dt_model, scaler = load_artifacts()
except FileNotFoundError as e:
    st.error(
        f"File model/scaler tidak ditemukan: `{e.filename}`. "
        "Pastikan `svm_pm25_model.joblib`, `dt_pm25_model.joblib`, dan `scaler_pm25.joblib` "
        "berada di folder yang sama dengan file aplikasi ini."
    )
    st.stop()

FEATURE_COLS = ["pm2_5_lag1", "pm10_lag1", "aqi_lag1", "month", "day_of_week"]
HARI_MAP = {
    "Senin": 0, "Selasa": 1, "Rabu": 2, "Kamis": 3,
    "Jumat": 4, "Sabtu": 5, "Minggu": 6
}

# --- Fungsi Ambil Data Real-Time API Open-Meteo ---
@st.cache_data(ttl=1800)  # Cache 30 menit agar tidak spam API
def fetch_realtime_pontianak(hari_prediksi):
    """Mengambil rata-rata PM2.5, PM10, dan US AQI kemarin (lag-1) untuk Kota Pontianak via Open-Meteo."""
    url = "https://air-quality-api.open-meteo.com/v1/air-quality"
    params = {
        "latitude": -0.0263,
        "longitude": 109.3425,
        "hourly": "pm10,pm2_5,us_aqi",
        "timezone": "Asia/Pontianak",
        "past_days": 1,
        "forecast_days": 1,
    }
    resp = requests.get(url, params=params, timeout=10)
    resp.raise_for_status()
    data = resp.json()["hourly"]

    df_api = pd.DataFrame(data)
    df_api["time"] = pd.to_datetime(df_api["time"])
    yesterday = hari_prediksi - timedelta(days=1)
    df_yest = df_api[df_api["time"].dt.date == yesterday].dropna(subset=["pm2_5", "pm10", "us_aqi"])

    if df_yest.empty:
        raise LookupError(f"Data tanggal {yesterday} belum tersedia di API Open-Meteo.")

    return {
        "pm2_5_lag1": round(float(df_yest["pm2_5"].mean()), 2),
        "pm10_lag1": round(float(df_yest["pm10"].mean()), 2),
        "aqi_lag1": round(float(df_yest["us_aqi"].mean()), 0),
        "month": hari_prediksi.month,
        "day_of_week": hari_prediksi.weekday(),
        "tanggal_data": str(yesterday),
    }

def get_kategori_pm25(pm25_input):
    """Memberi konteks tingkat keparahan berdasarkan nilai PM2.5 kemarin."""
    if pm25_input <= 15:
        return "Baik", "Udara tergolong baik dan memenuhi standar harian WHO (≤ 15 µg/m³)."
    elif pm25_input <= 35:
        return "Sedang", "Melebihi ambang ketat WHO (15 µg/m³), namun belum darurat. Kelompok sensitif (anak, lansia, penderita asma/ISPA) tetap perlu waspada."
    else:
        return "Tidak Sehat", "Konsentrasi partikel halus tinggi (> 35 µg/m³). Wajib masker N95/KN95 dan kurangi aktivitas luar ruangan."

def warna_status(pred, proba):
    """Warna kotak hasil. Hanya untuk tampilan, tidak mengubah prediksi."""
    if pred == 0 or proba < 0.50:
        return "aman", "Hijau"
    if proba <= 0.75:
        return "waspada", "Kuning"
    return "bahaya", "Merah"


def render_kartu_model(pred, proba):
    """Menampilkan kartu status, probabilitas, dan progress bar per model."""
    proba_safe = min(max(float(proba), 0.0), 1.0)
    kelas = warna_status(pred, proba_safe)[0]
    catatan = "Waspada: probabilitas sedang (50–75%)<br>" if kelas == "waspada" else ""
    if pred == 1:
        html = (
            f'<div class="status-box status-{kelas}">'
            f'<strong>⚠️ Prediksi: Melebihi Batas WHO (1)</strong><br>'
            f'{catatan}'
            f'Probabilitas: <b>{proba_safe * 100:.2f}%</b>'
            f'</div>'
        )
    else:
        html = (
            f'<div class="status-box status-{kelas}">'
            f'<strong>✅ Prediksi: Aman (0)</strong><br>'
            f'Probabilitas Melebihi WHO: <b>{proba_safe * 100:.2f}%</b>'
            f'</div>'
        )
    st.markdown(html, unsafe_allow_html=True)
    st.progress(proba_safe)


# --- Header Utama ---
st.title("🌫️ Sistem Prediksi Kualitas Udara (PM2.5) Kota Pontianak")
st.caption(
    "Implementasi perbandingan algoritma **Decision Tree (max_depth=5, entropy)** dan **SVM (Kernel RBF, C=1.0)** "
    "berbasis data historis deret waktu Pontianak (**1.593 baris bersih**: 1.274 train / 319 test, fitur lag-1). "
    "Deploy: [prediksi-pm25-pontianak.streamlit.app](https://prediksi-pm25-pontianak.streamlit.app/)"
)

# --- 4 Tab Utama ---
tab1, tab2, tab3, tab4 = st.tabs([
    "🔮 Prediksi Interaktif",
    "📈 Eksplorasi Data (EDA)",
    "📊 Evaluasi Model",
    "📂 Prediksi Massal (CSV)",
])

# ==========================================================
# TAB 1: PREDIKSI INTERAKTIF + API REAL-TIME OTOMATIS
# ==========================================================
with tab1:
    st.subheader("Simulasi Prediksi untuk Hari yang Diprediksi")
    mode = st.radio(
        "Pilih Sumber Data Input (Lag-1):",
        ["✍️ Input Manual (Simulasi)", "🌐 Data Real-Time Pontianak (API Open-Meteo)"],
        horizontal=True,
    )

    def_pm25, def_pm10, def_aqi = 14.5, 22.0, 60.0
    hari_ini_wib = datetime.now(WIB).date()
    def_month = hari_ini_wib.month
    def_day_idx = hari_ini_wib.weekday()
    nama_hari_list = list(HARI_MAP.keys())
    is_realtime = (mode == "🌐 Data Real-Time Pontianak (API Open-Meteo)")
    api_berhasil = False

    if is_realtime:
        with st.spinner("Mengambil data kualitas udara terbaru Kota Pontianak..."):
            try:
                rt = fetch_realtime_pontianak(hari_ini_wib)
                def_pm25 = rt["pm2_5_lag1"]
                def_pm10 = rt["pm10_lag1"]
                def_aqi = rt["aqi_lag1"]
                def_month = rt["month"]
                def_day_idx = rt["day_of_week"]
                api_berhasil = True
                st.success(
                    f"✅ Data otomatis berhasil dimuat! (Rata-rata kemarin: **{rt['tanggal_data']}** "
                    f"→ PM2.5: **{def_pm25} µg/m³**, PM10: **{def_pm10} µg/m³**, US AQI: **{def_aqi:.0f}**)"
                )
            except LookupError as e:
                st.warning(f"⚠️ {e} Silakan gunakan Input Manual atau coba lagi nanti.")
            except Exception as e:
                st.warning(
                    f"⚠️ Gagal mengambil data API (cek koneksi internet). "
                    f"Silakan beralih ke Input Manual. ({e})"
                )
    else:
        st.write("Masukkan kondisi udara rata-rata hari sebelumnya (Lag-1) untuk memprediksi status PM2.5 pada hari yang diprediksi.")

    col_in1, col_in2, col_in3 = st.columns(3)
    with col_in1:
        pm2_5_lag1 = st.number_input("PM2.5 Kemarin (µg/m³)", min_value=0.0, max_value=500.0, value=def_pm25, step=0.1, disabled=api_berhasil)
    with col_in2:
        pm10_lag1 = st.number_input("PM10 Kemarin (µg/m³)", min_value=0.0, max_value=600.0, value=def_pm10, step=0.1, disabled=api_berhasil)
    with col_in3:
        aqi_lag1 = st.number_input("US AQI Kemarin", min_value=0.0, max_value=500.0, value=def_aqi, step=1.0, disabled=api_berhasil)

    col_in4, col_in5 = st.columns(2)
    with col_in4:
        month = st.slider("Bulan", min_value=1, max_value=12, value=def_month, disabled=api_berhasil)
    with col_in5:
        nama_hari = st.selectbox("Hari yang Diprediksi", nama_hari_list, index=def_day_idx, disabled=api_berhasil)
        day_of_week = HARI_MAP[nama_hari]

    # Mode Real-Time langsung prediksi otomatis; Mode Manual pakai tombol
    if api_berhasil:
        run_pred = True
    else:
        run_pred = st.button("🚀 Jalankan Prediksi", type="primary", use_container_width=True)

    if run_pred:
        input_df = pd.DataFrame([{
            "pm2_5_lag1": pm2_5_lag1,
            "pm10_lag1": pm10_lag1,
            "aqi_lag1": aqi_lag1,
            "month": month,
            "day_of_week": day_of_week,
        }])

        # Decision Tree (tanpa scaling)
        dt_pred = int(dt_model.predict(input_df)[0])
        dt_proba = float(dt_model.predict_proba(input_df)[0][1])

        # SVM (pakai scaling)
        input_scaled = scaler.transform(input_df)
        svm_pred = int(svm_model.predict(input_scaled)[0])
        svm_proba = float(svm_model.predict_proba(input_scaled)[0][1])

        st.divider()
        res_col1, res_col2 = st.columns(2)

        with res_col1:
            st.markdown("### 🌳 Decision Tree *(Rekomendasi Utama)*")
            render_kartu_model(dt_pred, dt_proba)

        with res_col2:
            st.markdown("### 🔵 SVM (Kernel RBF)")
            render_kartu_model(svm_pred, svm_proba)

        # --- Ringkasan Kesimpulan Singkat (Konsisten ke Decision Tree) ---
        avg_prob = ((dt_proba + svm_proba) / 2) * 100
        keyakinan = avg_prob if dt_pred == 1 else 100 - avg_prob
        if dt_pred == svm_pred:
            status_teks = "berisiko melebihi batas WHO" if dt_pred == 1 else "aman (di bawah batas WHO)"
            st.info(
                f"💡 **Kesimpulan:** Kedua model sepakat memprediksi udara pada hari yang diprediksi **{status_teks}** "
                f"(rata-rata keyakinan: **{keyakinan:.2f}%**)."
            )
        else:
            st.warning(
                "💡 **Kesimpulan:** Model memberikan prediksi berbeda — disarankan mengikuti rekomendasi utama "
                "**Decision Tree** dan tetap waspada."
            )

        warna_dt = warna_status(dt_pred, dt_proba)[1]
        warna_svm = warna_status(svm_pred, svm_proba)[1]
        if warna_dt != warna_svm:
            st.caption(
                f"ℹ️ Warna kotak berbeda (Decision Tree: {warna_dt}, SVM: {warna_svm}). "
                "Klasifikasinya tetap biner (0/1). Warna menunjukkan tingkat probabilitas "
                "melebihi batas WHO, dan kuning berarti probabilitas sedang (50–75%)."
            )

        # --- 1 Kotak Rekomendasi Terpadu (3 Tingkat sesuai Kategori PM2.5 Kemarin) ---
        kat_nama, kat_info = get_kategori_pm25(pm2_5_lag1)

        if kat_nama == "Baik":
            rec_kelas = "aman"
            rec_ikon = "🟢"
            rec_judul = "Aman untuk Aktivitas Luar Ruang"
            rec_poin = (
                "<li>Aktivitas luar ruangan dapat dilakukan seperti biasa.</li>"
                "<li>Tetap jaga sirkulasi dan kebersihan udara di dalam ruangan.</li>"
                "<li>Pantau perubahan cuaca/angin di Kota Pontianak secara berkala.</li>"
            )
        elif kat_nama == "Sedang":
            rec_kelas = "waspada"
            rec_ikon = "🟡"
            rec_judul = "Waspada untuk Kelompok Sensitif"
            rec_poin = (
                "<li>Masyarakat umum masih dapat beraktivitas di luar ruang seperti biasa.</li>"
                "<li><b>Kelompok sensitif</b> (anak-anak, lansia, penderita asma/ISPA) disarankan mengurangi aktivitas berat di luar ruangan.</li>"
                "<li>Gunakan masker bila berada di area padat kendaraan, berdebu, atau terasa bau asap.</li>"
                "<li>Tetap pantau pembaruan kualitas udara harian secara berkala.</li>"
            )
        else:  # Tidak Sehat (> 35 µg/m³)
            rec_kelas = "bahaya"
            rec_ikon = "🔴"
            rec_judul = "Perlu Perlindungan Ekstra"
            rec_poin = (
                "<li>Gunakan <b>masker N95/KN95</b> saat beraktivitas di luar ruangan.</li>"
                "<li>Kurangi atau tunda aktivitas fisik berat di luar ruang.</li>"
                "<li>Tutup pintu dan jendela rumah agar partikel asap tidak masuk.</li>"
                "<li>Segera istirahat dan pantau kondisi kesehatan, terutama bagi kelompok sensitif.</li>"
            )

        with st.expander(f"🩺 Rekomendasi & Konteks Kualitas Udara — Kategori: {kat_nama}", expanded=True):
            html_rec = (
                f'<div class="status-box status-{rec_kelas}" style="margin-top: 6px; margin-bottom: 4px;">'
                f'<strong>{rec_ikon} {rec_judul}</strong><br>'
                f'<span><b>Konteks PM2.5 Kemarin ({pm2_5_lag1:.1f} µg/m³):</b> {kat_info}</span>'
                f'<ul style="margin-top: 8px; margin-bottom: 2px; padding-left: 20px;">{rec_poin}</ul>'
                f'</div>'
            )
            st.markdown(html_rec, unsafe_allow_html=True)

        # Mini bar chart perbandingan probabilitas
        st.markdown("#### Perbandingan Probabilitas Melebihi WHO")
        prob_df = pd.DataFrame({
            "Model": ["Decision Tree", "SVM (RBF)"],
            "Probabilitas (%)": [dt_proba * 100, svm_proba * 100],
        }).set_index("Model")
        st.bar_chart(prob_df, height=220)

# ==========================================================
# TAB 2: EKSPLORASI DATA (EDA)
# ==========================================================
with tab2:
    st.subheader("Eksplorasi Dataset Historis PM2.5")
    st.write(
        "Unggah file CSV dataset PM2.5 Kota Pontianak untuk melihat tren dan distribusi data secara langsung."
    )

    eda_file = st.file_uploader("Upload Dataset PM2.5 (.csv)", type=["csv"], key="eda_uploader")

    df_eda = None
    if eda_file is not None:
        df_eda = pd.read_csv(eda_file)
    else:
        for candidate in [
            "idn_air_quality_pontianak_clean.csv",
            "idn_air_quality_daily.csv",
            "pm25_pontianak.csv",
            "data_pm25.csv",
            "dataset.csv",
        ]:
            candidate_path = os.path.join(BASE_DIR, candidate)
            if os.path.exists(candidate_path):
                df_eda = pd.read_csv(candidate_path)
                st.info(f"Memuat file lokal otomatis: `{candidate}`")
                break

    if df_eda is not None:
        # Filter otomatis khusus Kota Pontianak jika terdapat kolom 'city'
        if "city" in df_eda.columns:
            df_eda = df_eda[df_eda["city"].str.contains("Pontianak", case=False, na=False)].copy()
            st.caption("📍 Data otomatis difilter khusus untuk **Kota Pontianak**.")

        st.write(f"Total data: **{df_eda.shape[0]} baris** × **{df_eda.shape[1]} kolom**")

        pm_col = next(
            (c for c in ["pm2_5_mean", "pm2_5", "PM2.5", "pm2_5_lag1"] if c in df_eda.columns),
            None
        )
        if pm_col:
            m1, m2, m3 = st.columns(3)
            m1.metric("Rata-rata PM2.5", f"{df_eda[pm_col].mean():.2f} µg/m³")
            m2.metric("Nilai Maksimum", f"{df_eda[pm_col].max():.2f} µg/m³")
            m3.metric("Nilai Minimum", f"{df_eda[pm_col].min():.2f} µg/m³")

            st.markdown(f"#### Tren Historis `{pm_col}`")
            st.line_chart(df_eda[pm_col].dropna().reset_index(drop=True))
        else:
            st.warning(
                "Kolom PM2.5 tidak ditemukan. Pastikan file memiliki salah satu kolom: "
                "`pm2_5_mean`, `pm2_5`, `PM2.5`, atau `pm2_5_lag1`."
            )

        if pm_col:
            if "month" in df_eda.columns:
                st.markdown(f"#### Rata-rata `{pm_col}` per Bulan")
                monthly = df_eda.groupby("month")[pm_col].mean()
                st.bar_chart(monthly)
            else:
                date_col = next((c for c in ["date", "time", "datetime", "tanggal"] if c in df_eda.columns), None)
                if date_col:
                    temp_df = df_eda[[date_col, pm_col]].copy()
                    temp_df["month"] = pd.to_datetime(temp_df[date_col], errors="coerce").dt.month
                    monthly = temp_df.dropna(subset=["month"]).groupby("month")[pm_col].mean()
                    if not monthly.empty:
                        st.markdown(f"#### Rata-rata `{pm_col}` per Bulan")
                        st.bar_chart(monthly)

        with st.expander("Lihat Preview Data (10 baris pertama)"):
            st.dataframe(df_eda.head(10), use_container_width=True)
    else:
        st.info(
            "Belum ada file CSV yang dimuat. Silakan unggah file CSV dataset Anda di atas "
            "atau letakkan dengan nama `idn_air_quality_pontianak_clean.csv` di folder yang sama dengan file aplikasi ini."
        )

# ==========================================================
# TAB 3: EVALUASI MODEL VISUAL
# ==========================================================
with tab3:
    st.subheader("Perbandingan Performa Model (Data Uji: 319 baris)")

    metrics_df = pd.DataFrame({
        "Metrik": ["Accuracy", "Precision", "Recall", "F1-Score", "Cohen Kappa", "ROC-AUC"],
        "SVM (RBF)": [0.8558, 0.9253, 0.8299, 0.8750, 0.7058, 0.9247],
        "Decision Tree": [0.8683, 0.9000, 0.8814, 0.8906, 0.7253, 0.9154],
    })

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Accuracy Terbaik", "86.83%", "Decision Tree")
    k2.metric("Recall Terbaik", "88.14%", "Decision Tree")
    k3.metric("Precision Terbaik", "92.53%", "SVM (RBF)")
    k4.metric("Waktu Proses Tercepat", "0.0078 dtk", "Decision Tree (~23x)")
    st.caption("Waktu latih + prediksi (hasil notebook): SVM 0.1799 dtk, Decision Tree 0.0078 dtk. Nilai bergantung pada perangkat.")

    st.divider()
    col_ev1, col_ev2 = st.columns(2)

    with col_ev1:
        st.markdown("#### Grafik Perbandingan Metrik")
        fig, ax = plt.subplots(figsize=(6, 2.5))
        x = np.arange(len(metrics_df["Metrik"]))
        width = 0.35
        ax.bar(x - width/2, metrics_df["SVM (RBF)"], width, label="SVM (RBF)", color="#1f77b4")
        ax.bar(x + width/2, metrics_df["Decision Tree"], width, label="Decision Tree", color="#2ca02c")
        ax.set_xticks(x)
        ax.set_xticklabels(metrics_df["Metrik"], rotation=25, ha="right")
        ax.set_ylim(0.6, 1.0)
        ax.set_ylabel("Skor")
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, frameon=False)
        ax.grid(axis="y", linestyle="--", alpha=0.5)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with col_ev2:
        st.markdown("#### Feature Importance (Decision Tree)")
        if hasattr(dt_model, "feature_importances_"):
            fi_df = pd.DataFrame({
                "Fitur": FEATURE_COLS,
                "Importance": dt_model.feature_importances_,
            }).sort_values("Importance", ascending=True)

            fig2, ax2 = plt.subplots(figsize=(6, 2.5))
            ax2.barh(fi_df["Fitur"], fi_df["Importance"], color="#2ca02c")
            ax2.set_xlabel("Tingkat Kepentingan Fitur")
            ax2.grid(axis="x", linestyle="--", alpha=0.5)
            plt.tight_layout()
            st.pyplot(fig2)
            plt.close(fig2)
        else:
            st.info("Model tidak memiliki atribut `feature_importances_`.")

    st.markdown("#### Tabel Ringkasan Lengkap")
    st.dataframe(metrics_df.set_index("Metrik").T, use_container_width=True)

# ==========================================================
# TAB 4: PREDIKSI MASSAL (UPLOAD CSV)
# ==========================================================
with tab4:
    st.subheader("Prediksi Massal Menggunakan File CSV")
    st.write(
        "Unggah file CSV yang memiliki kolom fitur berikut untuk memprediksi banyak hari sekaligus: "
        f"`{', '.join(FEATURE_COLS)}`"
    )

    template_df = pd.DataFrame([
        {"pm2_5_lag1": 12.4, "pm10_lag1": 18.0, "aqi_lag1": 52, "month": 12, "day_of_week": 0},
        {"pm2_5_lag1": 28.7, "pm10_lag1": 42.5, "aqi_lag1": 86, "month": 12, "day_of_week": 1},
    ])
    st.download_button(
        label="📥 Download Template CSV",
        data=template_df.to_csv(index=False).encode("utf-8"),
        file_name="template_prediksi_pm25.csv",
        mime="text/csv",
    )

    batch_file = st.file_uploader("Upload CSV untuk Prediksi Massal", type=["csv"], key="batch_uploader")

    if batch_file is not None:
        df_batch = pd.read_csv(batch_file)
        missing_cols = [c for c in FEATURE_COLS if c not in df_batch.columns]

        if missing_cols:
            st.error(f"Kolom wajib berikut tidak ditemukan di file Anda: `{', '.join(missing_cols)}`")
        else:
            n_awal = len(df_batch)
            df_clean = df_batch.dropna(subset=FEATURE_COLS).copy()
            n_dropped = n_awal - len(df_clean)

            if df_clean.empty:
                st.error("Semua baris pada file CSV memiliki nilai kosong (NaN) pada kolom fitur wajib.")
            else:
                if n_dropped > 0:
                    st.warning(f"⚠️ Terdapat {n_dropped} baris dengan nilai kosong (NaN) yang otomatis dilewati.")

                X_batch = df_clean[FEATURE_COLS]
                X_batch_scaled = scaler.transform(X_batch)

                df_clean["Pred_DecisionTree"] = dt_model.predict(X_batch)
                df_clean["Prob_DT_WHO (%)"] = (dt_model.predict_proba(X_batch)[:, 1] * 100).round(2)
                df_clean["Pred_SVM"] = svm_model.predict(X_batch_scaled)
                df_clean["Prob_SVM_WHO (%)"] = (svm_model.predict_proba(X_batch_scaled)[:, 1] * 100).round(2)

                st.success(f"Berhasil memprediksi **{len(df_clean)} baris data**!")
                st.dataframe(df_clean, use_container_width=True)

                csv_out = df_clean.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="💾 Download Hasil Prediksi (CSV)",
                    data=csv_out,
                    file_name="hasil_prediksi_pm25.csv",
                    mime="text/csv",
                    type="primary",
                )