import pandas as pd
import io
import streamlit as st
import joblib
import sys
import __main__
import plotly.express as px
from pathlib import Path
from modules import naive_bayes
from modules.preprocessing import preprocess_text


# Menghubungkan kelas model untuk membaca file joblib
MultinomialNaiveBayes = naive_bayes.MultinomialNaiveBayes
__main__.MultinomialNaiveBayes = MultinomialNaiveBayes
sys.modules["naive_bayes"] = naive_bayes


# Pengaturan halaman
st.set_page_config(
    page_title="Sistem Analisis Sentimen dan Klasifikasi Topik MBG",
    page_icon="🍱",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
ARTIFACT_DIR = BASE_DIR / "artifacts"


# Memuat model dan TF-IDF
@st.cache_resource
def muat_model():
    model_sentimen = joblib.load(ARTIFACT_DIR / "sentiment_model.pkl")
    tfidf_sentimen = joblib.load(ARTIFACT_DIR / "sentiment_tfidf.pkl")
    model_topik = joblib.load(ARTIFACT_DIR / "topic_model_tanpa_smote.pkl")
    tfidf_topik = joblib.load(ARTIFACT_DIR / "topic_tfidf_tanpa_smote.pkl")

    return model_sentimen, tfidf_sentimen, model_topik, tfidf_topik


try:
    model_sentimen, tfidf_sentimen, model_topik, tfidf_topik = muat_model()
except Exception as e:
    st.error(f"Gagal memuat model: {e}")
    st.stop()


# Sidebar
with st.sidebar:
    st.markdown("""
    <div style="padding: 12px 0 22px 0;">
        <div style="font-size: 30px; font-weight: 750; line-height: 1.4;">
            🍱 Sistem Analisis Sentimen dan Klasifikasi Topik MBG
        </div>
        <div style="font-size: 16px;
                    letter-spacing: 1px; margin-top: 8px;">
            PROGRAM MAKAN BERGIZI GRATIS
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.divider()
    st.markdown("""
            <div style="font-size: 24px; font-weight: 750; line-height: 1.4;">
            Menu Utama
        </div>
        """, unsafe_allow_html=True)

    halaman = st.sidebar.selectbox(
        " ",
        ["Dashboard", "Analisis Komentar", "Analisis Dataset"]
    )


# Tampilan aplikasi
st.markdown("""
<style>
    .main-title {
        font-size: 30px;
        font-weight: 750;
        margin-bottom: 4px;
    }
    .main-subtitle {
        font-size: 15px;
        margin-bottom: 24px;
    }
    .hero {
        background: linear-gradient(120deg, #142C42, #315B69);
        padding: 30px;
        border-radius: 16px;
        margin-bottom: 24px;
    }
    .hero-title {
        color: white;
        font-size: 27px;
        font-weight: 700;
        margin-bottom: 10px;
    }
    .hero-text {
        color: white;
        font-size: 15px;
        line-height: 1.7;
    }
    .info-card {
        background: #FFFFFF;
        padding: 20px;
        border-radius: 13px;
        border: 1px solid #E2E8F0;
        min-height: 145px;
        color: #292929;
    }

    .info-card-title {
        font-size: 20px;
        font-weight: 650;
        margin-bottom: 8px;
        color: #292929;
    }

    .info-card-text {
        font-size: 16px;
        line-height: 1.6;
        color: #292929;
    }
</style>
""", unsafe_allow_html=True)


# Fungsi untuk menganalisis banyak komentar
def analisis_komentar(data, kolom_komentar):
    hasil = data.copy()

    hasil["teks_preprocessing"] = (
        hasil[kolom_komentar]
        .fillna("")
        .astype(str)
        .apply(preprocess_text)
    )

    indeks_valid = hasil.index[
        hasil["teks_preprocessing"].str.strip().ne("")
    ]

    hasil["sentimen"] = None
    hasil["topik"] = None

    if len(indeks_valid) > 0:
        teks = hasil.loc[indeks_valid, "teks_preprocessing"].tolist()

        # Mengubah teks menjadi fitur TF-IDF
        X_sentimen = tfidf_sentimen.transform(teks)
        X_topik = tfidf_topik.transform(teks)

        # Memprediksi sentimen dan topik
        hasil_sentimen = model_sentimen.predict(X_sentimen)
        prob_sentimen = model_sentimen.predict_proba(X_sentimen)
        hasil_topik = model_topik.predict(X_topik)
        prob_topik = model_topik.predict_proba(X_topik)

        hasil.loc[indeks_valid, "sentimen"] = hasil_sentimen
        hasil.loc[indeks_valid, "topik"] = hasil_topik

        # Menyimpan probabilitas setiap kelas
        for i, kelas in enumerate(model_sentimen.classes_):
            nama_kolom = f"probabilitas_sentimen_{kelas}"
            hasil[nama_kolom] = None
            hasil.loc[indeks_valid, nama_kolom] = prob_sentimen[:, i]

        for i, kelas in enumerate(model_topik.classes_):
            nama_kolom = f"probabilitas_topik_{kelas}"
            hasil[nama_kolom] = None
            hasil.loc[indeks_valid, nama_kolom] = prob_topik[:, i]

    return hasil

def reset_komentar():
    st.session_state["input_komentar"] = ""
    st.session_state.pop("hasil_analisis", None)

# Dashboard
if halaman == "Dashboard":
    st.markdown(
        '<div class="main-title">Dashboard Utama</div>',
        unsafe_allow_html=True
    )
    st.markdown(
        '<div class="main-subtitle">Sistem untuk menganalisis sentimen dan '
        'mengidentifikasi topik pembahasan masyarakat terhadap Program '
        'Makan Bergizi Gratis.</div>',
        unsafe_allow_html=True
    )

    st.markdown("""
    <div class="hero">
        <div class="hero-title">
            Memahami Persepsi Masyarakat terhadap Program MBG
        </div>
        <div class="hero-text">
            Sistem Analisis Sentimen dan Klasifikasi Topik MBG digunakan
            untuk menganalisis komentar masyarakat melalui klasifikasi
            sentimen dan topik. Hasil analisis memberikan gambaran awal
            mengenai tanggapan, isu, dan perhatian publik terhadap
            pelaksanaan Program Makan Bergizi Gratis.
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("Fitur Analisis")
    kolom1, kolom2 = st.columns(2)

    with kolom1:
        st.markdown("""
        <div class="info-card">
            <div class="info-card-title">💬 Analisis Komentar</div>
            <div class="info-card-text">
                Masukkan satu komentar untuk memperoleh hasil
                klasifikasi sentimen dan topik pembahasannya.
            </div>
        </div>
        """, unsafe_allow_html=True)

    with kolom2:
        st.markdown("""
        <div class="info-card">
            <div class="info-card-title">📁 Analisis Dataset</div>
            <div class="info-card-text">
                Unggah kumpulan komentar melalui file CSV atau Excel
                untuk memperoleh hasil analisis secara menyeluruh.
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.write("")
    kolom1, kolom2 = st.columns(2)

    with kolom1:
        st.markdown("""
        <div class="info-card">
            <div class="info-card-title">📊 Eksplorasi Hasil</div>
            <div class="info-card-text">
                Lihat distribusi sentimen, topik dominan, dan
                hasil klasifikasi setiap komentar.
            </div>
        </div>
        """, unsafe_allow_html=True)

    with kolom2:
        st.markdown("""
        <div class="info-card">
            <div class="info-card-title">💡 Ringkasan Temuan</div>
            <div class="info-card-text">
                Ketahui kategori sentimen dan topik yang paling
                banyak ditemukan dalam kumpulan komentar.
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.write("")
    st.info("Pilih menu pada sidebar untuk mulai melakukan analisis.")


# Analisis satu komentar
elif halaman == "Analisis Komentar":
    st.markdown(
        '<div class="main-title">Analisis Satu Komentar</div>',
        unsafe_allow_html=True
    )
    st.write(
        "Masukkan komentar YouTube mengenai Program Makan Bergizi Gratis "
        "untuk mengetahui sentimen dan topik pembahasannya."
    )

    teks_komentar = st.text_area(
        "Masukkan komentar YouTube:",
        placeholder="Contoh: Program MBG sangat membantu anak-anak sekolah...",
        height=120,
        key="input_komentar"
    )

    kolom1, kolom2 = st.columns(2)

    with kolom1:
        tombol_analisis = st.button("Analisis", use_container_width=True, type="primary")

    with kolom2:
        st.button(
            "Reset",
            use_container_width=True,
            on_click=reset_komentar
        )

    if tombol_analisis:
        if not teks_komentar.strip():
            st.warning("Silakan masukkan komentar terlebih dahulu.")
        else:
            teks_bersih = preprocess_text(teks_komentar)

            if not teks_bersih.strip():
                st.warning(
                    "Komentar tidak menghasilkan teks setelah preprocessing."
                )
            else:
                with st.spinner("Sedang menganalisis komentar..."):
                    X_sentimen = tfidf_sentimen.transform([teks_bersih])
                    X_topik = tfidf_topik.transform([teks_bersih])

                    hasil_sentimen = model_sentimen.predict(X_sentimen)
                    prob_sentimen = model_sentimen.predict_proba(X_sentimen)
                    hasil_topik = model_topik.predict(X_topik)
                    prob_topik = model_topik.predict_proba(X_topik)

                    st.session_state["hasil_analisis"] = {
                        "komentar": teks_komentar,
                        "teks_bersih": teks_bersih,
                        "sentimen": hasil_sentimen[0],
                        "prob_sentimen": prob_sentimen[0],
                        "topik": hasil_topik[0],
                        "prob_topik": prob_topik[0]
                    }

    if "hasil_analisis" in st.session_state:
        hasil = st.session_state["hasil_analisis"]

        st.divider()
        st.success("Analisis komentar berhasil dilakukan!")

        st.subheader("Komentar yang Dianalisis")
        st.info(hasil["komentar"])

        st.divider()
        st.subheader("Ringkasan Hasil Analisis")
        kolom1, kolom2 = st.columns(2)

        with kolom1:
            st.markdown("Hasil Prediksi Sentimen")
            st.info(str(hasil["sentimen"]).capitalize())
            
        with kolom2:
            st.markdown("Hasil Klasifikasi Topik")
            st.info(str(hasil["topik"]).capitalize())

        # Probabilitas sentimen
        st.divider()
        st.subheader("Analisis Sentimen")
        st.caption(
            "Probabilitas model dalam memprediksi setiap kategori sentimen."
        )

        data_prob_sentimen = pd.DataFrame({
            "Sentimen": [
                str(kelas).capitalize() for kelas in model_sentimen.classes_
            ],
            "Probabilitas": hasil["prob_sentimen"] * 100
        })

        fig_sentimen = px.bar(
            data_prob_sentimen,
            x="Sentimen",
            y="Probabilitas",
            color="Sentimen",
            text=data_prob_sentimen["Probabilitas"].map(lambda x: f"{x:.2f}%"),
            color_discrete_map={
                "Positif": "#16A36A",
                "Negatif": "#E05252",
                "Netral": "#E5A63B"
            },
            labels={
                "Sentimen": "Kategori Sentimen",
                "Probabilitas": "Probabilitas (%)"
            }
        )

        fig_sentimen.update_traces(textposition="outside")
        fig_sentimen.update_layout(
            yaxis=dict(title="Probabilitas (%)", range=[0, 110]),
            xaxis_title="Kategori Sentimen",
            showlegend=False,
            margin=dict(t=30, b=30, l=20, r=20)
        )
        st.plotly_chart(fig_sentimen, use_container_width=True)

        sentimen_tertinggi = data_prob_sentimen.loc[
            data_prob_sentimen["Probabilitas"].idxmax()
        ]

        st.info(
            f"Model paling kuat memprediksi sentimen "
            f"{sentimen_tertinggi['Sentimen'].lower()}, dengan probabilitas "
            f"{sentimen_tertinggi['Probabilitas']:.2f}%."
        )

        # Probabilitas topik
        st.divider()
        st.subheader("Klasifikasi Topik")
        st.caption(
            "Probabilitas model dalam mengklasifikasikan komentar "
            "ke setiap kategori topik."
        )

        data_prob_topik = pd.DataFrame({
            "Topik": model_topik.classes_,
            "Probabilitas": hasil["prob_topik"] * 100
        })

        fig_topik = px.bar(
            data_prob_topik,
            x="Probabilitas",
            y="Topik",
            orientation="h",
            text=data_prob_topik["Probabilitas"].map(lambda x: f"{x:.2f}%"),
            color="Probabilitas",
            color_continuous_scale="Blues",
            labels={
                "Topik": "Kategori Topik",
                "Probabilitas": "Probabilitas (%)"
            }
        )

        fig_topik.update_traces(textposition="outside")
        fig_topik.update_layout(
            xaxis=dict(
                title="Probabilitas (%)",
                range=[
                    0,
                    max(110, float(data_prob_topik["Probabilitas"].max()) + 10)
                ]
            ),
            yaxis_title="Kategori Topik",
            coloraxis_showscale=False,
            margin=dict(t=30, b=30, l=20, r=50)
        )
        st.plotly_chart(fig_topik, use_container_width=True)

        topik_tertinggi = data_prob_topik.loc[
            data_prob_topik["Probabilitas"].idxmax()
        ]

        st.info(
            f"Model paling kuat mengklasifikasikan komentar ke dalam topik "
            f"'{topik_tertinggi['Topik']}', dengan probabilitas "
            f"{topik_tertinggi['Probabilitas']:.2f}%."
        )

        with st.expander("Lihat Detail Preprocessing Komentar"):
            st.markdown("**Komentar sebelum preprocessing:**")
            st.write(hasil["komentar"])
            st.markdown("**Komentar setelah preprocessing:**")
            st.write(hasil["teks_bersih"])


# Analisis banyak komentar
elif halaman == "Analisis Dataset":
    st.markdown(
        '<div class="main-title">Analisis Banyak Komentar</div>',
        unsafe_allow_html=True
    )
    st.write(
        "Unggah file CSV atau Excel yang berisi kumpulan komentar YouTube "
        "untuk dianalisis menggunakan model."
    )

    file_upload = st.file_uploader(
        "Pilih file dataset",
        type=["csv", "xlsx"],
        key="upload_dataset"
    )

    if file_upload is not None:
        try:
            nama_file = file_upload.name

            if nama_file.lower().endswith(".csv"):
                data = pd.read_csv(
                    io.BytesIO(file_upload.getvalue()),
                    sep=None,
                    engine="python",
                    encoding="utf-8-sig"
                )
            else:
                data = pd.read_excel(
                    io.BytesIO(file_upload.getvalue())
                )

            if data.empty:
                st.warning("File tidak memiliki data.")
            else:
                st.success(f"File berhasil dibaca: {len(data)} baris data.")

                st.write("Pratinjau data:")
                st.dataframe(data.head(), use_container_width=True)

                kolom_komentar = st.selectbox(
                    "Pilih kolom yang berisi komentar:",
                    options=data.columns
                )

                if st.button("Analisis Seluruh Komentar", type="primary"):
                    with st.spinner("Sedang menganalisis komentar..."):
                        st.session_state["hasil_dataset"] = analisis_komentar(
                            data, kolom_komentar
                        )
                        st.session_state["nama_dataset"] = nama_file

                # Menampilkan hasil yang sudah dianalisis
                if (
                    "hasil_dataset" in st.session_state
                    and st.session_state.get("nama_dataset") == nama_file
                ):
                    hasil = st.session_state["hasil_dataset"]
                    data_valid = hasil.dropna(subset=["sentimen", "topik"])

                    jumlah_total = len(hasil)
                    jumlah_valid = len(data_valid)
                    jumlah_tidak_valid = jumlah_total - jumlah_valid

                    st.success("Analisis seluruh komentar selesai!")

                    st.divider()
                    st.subheader("Ringkasan Hasil Analisis")

                    kolom1, kolom2, kolom3 = st.columns(3)
                    kolom1.metric("Total Komentar", jumlah_total)
                    kolom2.metric("Berhasil Dianalisis", jumlah_valid)
                    kolom3.metric("Tidak Dapat Dianalisis", jumlah_tidak_valid)

                    if jumlah_valid > 0:
                        # Distribusi sentimen
                        st.divider()
                        st.subheader("Distribusi Sentimen")

                        data_sentimen = (
                            data_valid["sentimen"]
                            .value_counts()
                            .rename_axis("Sentimen")
                            .reset_index(name="Jumlah")
                        )
                        data_sentimen["Persentase"] = (
                            data_sentimen["Jumlah"] / jumlah_valid * 100
                        )

                        kolom1, kolom2 = st.columns(2)

                        with kolom1:
                            fig_sentimen = px.pie(
                                data_sentimen,
                                names="Sentimen",
                                values="Jumlah",
                                hole=0.55,
                                color="Sentimen",
                                color_discrete_map={
                                    "positif": "#16A36A",
                                    "negatif": "#E05252",
                                    "netral": "#E5A63B"
                                }
                            )
                            fig_sentimen.update_traces(
                                textinfo="percent+label"
                            )
                            fig_sentimen.update_layout(
                                margin=dict(t=20, b=20, l=20, r=20),
                                legend_title_text="Sentimen"
                            )
                            st.plotly_chart(
                                fig_sentimen, use_container_width=True
                            )

                        with kolom2:
                            for _, baris in data_sentimen.iterrows():
                                st.write(f"**{str(baris['Sentimen']).capitalize()}**")
                                st.progress(float(baris["Persentase"] / 100))
                                st.caption(
                                    f"{int(baris['Jumlah']):,} komentar "
                                    f"({baris['Persentase']:.2f}%)"
                                )

                            sentimen_terbanyak = data_sentimen.loc[
                                data_sentimen["Jumlah"].idxmax()
                            ]
                            sentimen_tersedikit = data_sentimen.loc[
                                data_sentimen["Jumlah"].idxmin()
                            ]

                            st.info(
                                f"Sentimen {sentimen_terbanyak['Sentimen']} merupakan kelas sentimen yang "
                                f"paling banyak ditemukan, yaitu sebesar "
                                f"{sentimen_terbanyak['Persentase']:.2f}%."
                            )
                            st.warning(
                                f"Sentimen {sentimen_tersedikit['Sentimen']} merupakan kelas sentimen yang "
                                f"paling sedikit ditemukan, yaitu sebesar "
                                f"{sentimen_tersedikit['Persentase']:.2f}%."
                            )

                        # Distribusi topik
                        st.divider()
                        st.subheader("Distribusi Topik")

                        data_topik = (
                            data_valid["topik"]
                            .value_counts()
                            .rename_axis("Topik")
                            .reset_index(name="Jumlah")
                        )
                        data_topik["Persentase"] = (
                            data_topik["Jumlah"] / jumlah_valid * 100
                        )

                        fig_topik = px.bar(
                            data_topik,
                            x="Topik",
                            y="Jumlah",
                            text="Jumlah",
                            color="Topik",
                            labels={
                                "Topik": "Kategori Topik",
                                "Jumlah": "Jumlah Komentar"
                            }
                        )
                        fig_topik.update_traces(textposition="outside")
                        fig_topik.update_layout(
                            showlegend=False,
                            xaxis_title="Kategori Topik",
                            yaxis_title="Jumlah Komentar",
                            margin=dict(t=50, b=50, l=20, r=20)
                        )
                        st.plotly_chart(fig_topik, use_container_width=True)

                        st.markdown("#### Rincian Distribusi Topik")
                        st.dataframe(
                            data_topik,
                            use_container_width=True,
                            hide_index=True
                        )

                        topik_terbanyak = data_topik.loc[
                            data_topik["Jumlah"].idxmax()
                        ]
                        topik_tersedikit = data_topik.loc[
                            data_topik["Jumlah"].idxmin()
                        ]

                        st.info(
                            f"Topik {topik_terbanyak['Topik']} merupakan kelas topik yang "
                            f"paling banyak ditemukan, yaitu sebesar {topik_terbanyak['Persentase']:.2f}%."
                        )
                        st.warning(
                            f"Topik {topik_tersedikit['Topik']} merupakan kelas topik yang "
                            f"paling sedikit ditemukan, yaitu sebesar {topik_tersedikit['Persentase']:.2f}%."
                        )

                        # Hasil seluruh komentar
                        st.divider()
                        st.subheader("Hasil Analisis Setiap Komentar")

                        st.dataframe(
                            hasil,
                            use_container_width=True,
                            hide_index=True
                        )

                        # Download CSV
                        csv_hasil = hasil.to_csv(index=False).encode("utf-8-sig")

                        # Download Excel
                        excel_hasil = io.BytesIO()
                        with pd.ExcelWriter(excel_hasil, engine="openpyxl") as writer:
                            hasil.to_excel(writer, index=False, sheet_name="Hasil Analisis")

                        # Tombol download
                        kolom1, kolom2 = st.columns(2)

                        with kolom1:
                            st.download_button(
                                "Unduh Hasil Analisis CSV",
                                data=csv_hasil,
                                file_name="hasil_analisis_mbg.csv",
                                mime="text/csv",
                                use_container_width=True
                            )

                        with kolom2:
                            st.download_button(
                                "Unduh Hasil Analisis Excel",
                                data=excel_hasil.getvalue(),
                                file_name="hasil_analisis_mbg.xlsx",
                                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                                use_container_width=True
                            )
                    else:
                        st.warning(
                            "Tidak ada komentar yang dapat dianalisis."
                        )

        except Exception as e:
            st.error(f"Terjadi kesalahan saat membaca file: {e}")


# Footer
st.markdown("""
<div style="text-align:center; padding:20px 0; color:#888888;
            border-top:1px solid rgba(128,128,128,0.25);
            margin-top:40px; font-size:12px;">
    🍱 <b>Sistem Analisis Sentimen dan Klasifikasi Topik MBG</b><br>
    Dikembangkan sebagai bagian dari penelitian tugas akhir<br>
    Ni Putu Alya Noviyanti - 2308561064
</div>
""", unsafe_allow_html=True)
