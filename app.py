import os
import pickle
from datetime import datetime
import cv2
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from PIL import Image
import torch
import torch.nn as nn
from torchvision import models, transforms
import streamlit as st

st.set_page_config(
    page_title="CornVision AI — Corn Leaf Disease Studio",
    page_icon="🌽",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Sesuaikan nama file .pkl Anda jika berbeda
ORIG_MODEL_PATH = "best_efficientnet_b0_original.pth"
CLAHE_MODEL_PATH = "best_efficientnet_b0_clahe.pth"

CLASSES = [
    "Common Rust",
    "Corn Leaf Blight",
    "Gray Leaf Spot",
    "Healthy",
    "Insects damage",
]

AGRONOMY_GUIDE = {
    "Common Rust": {
        "tag": "Penyakit Jamur • Karat Daun",
        "accent": "#d97706",
        "bg": "#fffbeb",
        "symptoms": "Pustula/bintik kecil menonjol berwarna cokelat kemerahan atau karat yang menyebar di permukaan atas dan bawah daun.",
        "notes": "Pantau intensitas serangan sejak fase vegetatif dan pertimbangkan aplikasi fungisida yang sesuai bila ambang ekonomi terlampaui.",
    },
    "Corn Leaf Blight": {
        "tag": "Penyakit Jamur • Hawar Daun",
        "accent": "#b45309",
        "bg": "#fef3c7",
        "symptoms": "Lesi memanjang berbentuk elips atau menyerupai perahu/cerutu berwarna abu-abu kehijauan hingga cokelat.",
        "notes": "Kelola sisa tanaman terinfeksi setelah panen, jaga jarak tanam/sirkulasi udara, dan terapkan pengendalian penyakit yang tepat.",
    },
    "Gray Leaf Spot": {
        "tag": "Penyakit Jamur • Bercak Daun Kelabu",
        "accent": "#475569",
        "bg": "#f1f5f9",
        "symptoms": "Bercak sempit memanjang sejajar tulang daun berwarna keabu-abuan hingga cokelat dengan batas yang cenderung persegi panjang.",
        "notes": "Perhatikan kelembapan tinggi pada tajuk tanaman dan kombinasikan rotasi tanaman serta fungisida bila diperlukan.",
    },
    "Healthy": {
        "tag": "Kondisi Normal • Daun Sehat",
        "accent": "#15803d",
        "bg": "#f0fdf4",
        "symptoms": "Warna hijau daun merata dengan struktur jaringan utuh, tanpa lesi penyakit maupun kerusakan gigitan serangga.",
        "notes": "Pertahankan pemupukan berimbang, pengairan terukur, serta inspeksi rutin di lapangan.",
    },
    "Insects damage": {
        "tag": "Kerusakan Hama • Serangan Serangga",
        "accent": "#be123c",
        "bg": "#fff1f2",
        "symptoms": "Terdapat lubang, gigitan, atau sobekan fisik pada helaian/tepi daun akibat aktivitas hama serangga.",
        "notes": "Identifikasi hama pengganggu di lapangan dan terapkan Pengendalian Hama Terpadu (PHT) secara bijak.",
    },
}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

if "history" not in st.session_state:
    st.session_state.history = []

st.markdown(
    """
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

        html, body, [class*="css"] {
            font-family: 'Plus Jakarta Sans', sans-serif;
        }
        .stApp {
            background: radial-gradient(circle at top right, #eef7f1 0%, #f8faf9 45%, #ffffff 100%);
        }
        .cv-hero {
            background: linear-gradient(125deg, #0b2419 0%, #16422d 52%, #2b6cb000 52%),
                        linear-gradient(125deg, #0b2419 0%, #1b4b34 60%, #2e7d5b 100%);
            border-radius: 22px;
            padding: 2rem 2.2rem;
            color: #ffffff;
            box-shadow: 0 16px 36px rgba(11, 36, 25, 0.14);
            border: 1px solid rgba(255, 255, 255, 0.12);
            margin-bottom: 1.3rem;
        }
        .cv-pill {
            display: inline-flex;
            align-items: center;
            gap: 6px;
            background: rgba(167, 243, 208, 0.16);
            color: #bbf7d0;
            border: 1px solid rgba(167, 243, 208, 0.35);
            padding: 0.28rem 0.85rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 700;
            letter-spacing: 0.03em;
            margin-bottom: 0.75rem;
        }
        .cv-hero h1 {
            font-size: 2.05rem;
            font-weight: 800;
            margin: 0 0 0.45rem 0;
            letter-spacing: -0.02em;
        }
        .cv-hero p {
            margin: 0;
            font-size: 0.98rem;
            color: rgba(255, 255, 255, 0.9);
            max-width: 860px;
            line-height: 1.55;
        }
        .kpi-card {
            background: #ffffff;
            border: 1px solid #e2ece6;
            border-radius: 16px;
            padding: 1.05rem 1.2rem;
            box-shadow: 0 4px 14px rgba(15, 23, 42, 0.04);
        }
        .kpi-label {
            font-size: 0.78rem;
            font-weight: 600;
            color: #64748b;
            text-transform: uppercase;
            letter-spacing: 0.04em;
        }
        .kpi-value {
            font-size: 1.55rem;
            font-weight: 800;
            color: #0f291e;
            margin: 0.15rem 0;
        }
        .kpi-sub {
            font-size: 0.82rem;
            font-weight: 600;
            color: #15803d;
        }
        .kpi-sub-warn {
            font-size: 0.82rem;
            font-weight: 600;
            color: #b45309;
        }
        .diag-box {
            border-radius: 18px;
            padding: 1.35rem 1.5rem;
            border: 1px solid #e2e8f0;
            box-shadow: 0 8px 22px rgba(15, 23, 42, 0.05);
            margin-bottom: 1rem;
        }
        .diag-title {
            font-size: 1.65rem;
            font-weight: 800;
            color: #0f172a;
            margin: 0.25rem 0 0.5rem 0;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


def apply_clahe_lab(image_rgb: np.ndarray, clip_limit: float = 2.0, tile_grid_size=(8, 8)) -> np.ndarray:
    lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    l_clahe = clahe.apply(l_ch)
    lab_clahe = cv2.merge((l_clahe, a_ch, b_ch))
    return cv2.cvtColor(lab_clahe, cv2.COLOR_LAB2RGB)


def build_efficientnet_b0(num_classes: int = 5) -> nn.Module:
    model = models.efficientnet_b0(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    return model


def _extract_state_dict(loaded_obj):
    if isinstance(loaded_obj, nn.Module):
        return loaded_obj.state_dict()
    if isinstance(loaded_obj, dict):
        for key in ("model_state_dict", "state_dict", "weights"):
            if key in loaded_obj and isinstance(loaded_obj[key], dict):
                return loaded_obj[key]
        return loaded_obj
    raise ValueError("Format isi file model tidak dikenali.")


@st.cache_resource
def load_pkl_model(weights_path: str):
    if not os.path.exists(weights_path):
        raise FileNotFoundError(f"File model `{weights_path}` tidak ditemukan di folder proyek.")

    try:
        loaded = torch.load(weights_path, map_location=device, weights_only=False)
    except Exception:
        with open(weights_path, "rb") as f:
            loaded = pickle.load(f)

    state_dict = _extract_state_dict(loaded)
    model = build_efficientnet_b0(len(CLASSES))
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model


preprocess = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)


def run_inference(model: nn.Module, rgb_image: np.ndarray):
    tensor = preprocess(Image.fromarray(rgb_image)).unsqueeze(0).to(device)
    with torch.inference_mode():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()
    pred_idx = int(np.argmax(probs))
    return pred_idx, probs


def make_prob_chart(probs: np.ndarray, title: str = "Probabilitas Prediksi per Kelas") -> go.Figure:
    df_prob = pd.DataFrame({"Kelas": CLASSES, "Probabilitas (%)": probs * 100}).sort_values(
        "Probabilitas (%)", ascending=True
    )
    colors = ["#1b4b34" if val == df_prob["Probabilitas (%)"].max() else "#94a3b8" for val in df_prob["Probabilitas (%)"]]

    fig = go.Figure(
        go.Bar(
            x=df_prob["Probabilitas (%)"],
            y=df_prob["Kelas"],
            orientation="h",
            marker=dict(color=colors, cornerradius=8),
            text=[f"{v:.2f}%" for v in df_prob["Probabilitas (%)"]],
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>Probabilitas: %{x:.2f}%<extra></extra>",
        )
    )
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color="#0f172a")),
        xaxis=dict(range=[0, 112], ticksuffix="%", gridcolor="#e2e8f0", zeroline=False),
        yaxis=dict(gridcolor="rgba(0,0,0,0)"),
        height=290,
        margin=dict(l=10, r=45, t=42, b=15),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


# Sidebar
with st.sidebar:
    st.markdown("### 🌿 Panel Kontrol Model")
    scenario = st.selectbox(
        "Mode Pra-pemrosesan",
        [
            "Original (Tanpa CLAHE)",
            "CLAHE LAB (Kanal L*)",
            "Bandingkan Keduanya",
        ],
    )
    st.markdown("#### Parameter CLAHE LAB")
    clip_limit = st.slider("Clip Limit", min_value=1.0, max_value=4.0, value=2.0, step=0.5)
    tile_size = st.selectbox("Tile Grid Size", [(8, 8), (4, 4), (16, 16)], index=0)

    st.divider()
    st.markdown("#### Status Bobot `.pkl`")
    st.caption(f"Original: {'🟢 Tersedia' if os.path.exists(ORIG_MODEL_PATH) else '🔴 Belum ada'}")
    st.caption(f"CLAHE LAB: {'🟢 Tersedia' if os.path.exists(CLAHE_MODEL_PATH) else '🔴 Belum ada'}")
    st.caption(f"Device: `{device}`")

    if st.session_state.history and st.button("🗑️ Hapus Riwayat Sesi", use_container_width=True):
        st.session_state.history = []
        st.rerun()

# Hero
st.markdown(
    """
    <div class="cv-hero">
        <div class="cv-pill">🌽 EFFICIENTNET-B0 • CLAHE LAB (L*) • 5 KELAS DAUN JAGUNG</div>
        <h1>CornVision AI Studio</h1>
        <p>
            Eksplorasi dan pengujian model klasifikasi penyakit serta kerusakan daun jagung
            (<em>Common Rust, Corn Leaf Blight, Gray Leaf Spot, Healthy, Insects damage</em>)
            dengan perbandingan citra asli dan kompensasi pencahayaan CLAHE pada ruang warna LAB.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# KPI Strip
k1, k2, k3, k4 = st.columns(4)
with k1:
    st.markdown(
        """
        <div class="kpi-card">
            <div class="kpi-label">Test Accuracy — Original</div>
            <div class="kpi-value">98,00%</div>
            <div class="kpi-sub">F1 Macro: 98,00% • AUC: 0,9963</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with k2:
    st.markdown(
        """
        <div class="kpi-card">
            <div class="kpi-label">Test Accuracy — CLAHE LAB</div>
            <div class="kpi-value">96,67%</div>
            <div class="kpi-sub-warn">Selisih -1,33 pp vs Original</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with k3:
    st.markdown(
        """
        <div class="kpi-card">
            <div class="kpi-label">Dataset & Split</div>
            <div class="kpi-value">2.994 Citra</div>
            <div class="kpi-sub">450 Citra Uji (90 / Kelas)</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with k4:
    st.markdown(
        """
        <div class="kpi-card">
            <div class="kpi-label">Konfigurasi Pelatihan</div>
            <div class="kpi-value">20 Epoch</div>
            <div class="kpi-sub">Input 224×224 • Adam (1e-4)</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.write("")

tab1, tab2, tab3 = st.tabs(["🔬 Live Uji Citra", "📈 Analisis Eksperimen", "📚 Panduan 5 Kelas"])

with tab1:
    uploaded = st.file_uploader(
        "Unggah foto daun jagung untuk dianalisis",
        type=["jpg", "jpeg", "png", "webp"],
    )

    if uploaded is not None:
        pil_img = Image.open(uploaded).convert("RGB")
        orig_rgb = np.array(pil_img)
        clahe_rgb = apply_clahe_lab(orig_rgb, clip_limit=float(clip_limit), tile_grid_size=tile_size)

        if scenario != "Bandingkan Keduanya":
            left_c, right_c = st.columns([1, 1.3], gap="large")

            with left_c:
                st.markdown("#### Pratinjau Citra")
                sub1, sub2 = st.columns(2)
                with sub1:
                    st.image(orig_rgb, caption="Original (RGB)", use_container_width=True)
                with sub2:
                    st.image(clahe_rgb, caption=f"CLAHE L* (clip={clip_limit})", use_container_width=True)

                predict_clicked = st.button("🚀 Analisis Citra Sekarang", type="primary", use_container_width=True)

            with right_c:
                st.markdown("#### Hasil Diagnosa")
                if predict_clicked:
                    use_clahe = scenario.startswith("CLAHE")
                    target_img = clahe_rgb if use_clahe else orig_rgb
                    weights_path = CLAHE_MODEL_PATH if use_clahe else ORIG_MODEL_PATH

                    try:
                        model = load_pkl_model(weights_path)
                        pred_idx, probs = run_inference(model, target_img)
                        pred_label = CLASSES[pred_idx]
                        guide = AGRONOMY_GUIDE[pred_label]
                        conf_pct = probs[pred_idx] * 100

                        st.markdown(
                            f"""
                            <div class="diag-box" style="background:{guide['bg']};border-left:6px solid {guide['accent']};">
                                <span style="font-size:0.78rem;font-weight:700;color:{guide['accent']};text-transform:uppercase;">
                                    {guide['tag']} • Keyakinan {conf_pct:.2f}%
                                </span>
                                <div class="diag-title">{pred_label}</div>
                                <p style="margin:0 0 0.55rem 0;color:#1e293b;font-size:0.93rem;">
                                    <strong>Karakteristik visual:</strong> {guide['symptoms']}
                                </p>
                                <p style="margin:0;color:#334155;font-size:0.9rem;">
                                    <strong>Catatan penanganan:</strong> {guide['notes']}
                                </p>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                        st.plotly_chart(make_prob_chart(probs), use_container_width=True)

                        st.session_state.history.insert(
                            0,
                            {
                                "Waktu": datetime.now().strftime("%H:%M:%S"),
                                "File": uploaded.name,
                                "Mode": "CLAHE LAB" if use_clahe else "Original",
                                "Prediksi": pred_label,
                                "Keyakinan": f"{conf_pct:.2f}%",
                            },
                        )
                    except Exception as e:
                        st.error(f"Terjadi kendala saat menjalankan model: {e}")
                else:
                    st.info("Klik **Analisis Citra Sekarang** untuk melihat hasil klasifikasi dan grafik probabilitas.")
        else:
            st.markdown("#### Komparasi Prediksi Langsung: Original vs. CLAHE LAB")
            v1, v2 = st.columns(2, gap="large")
            with v1:
                st.image(orig_rgb, caption="Skenario 1: Original", use_container_width=True)
            with v2:
                st.image(clahe_rgb, caption=f"Skenario 2: CLAHE L* (clip={clip_limit})", use_container_width=True)

            if st.button("⚡ Jalankan Perbandingan Kedua Model", type="primary", use_container_width=True):
                r1, r2 = st.columns(2, gap="large")
                with r1:
                    st.markdown("##### Skenario 1 — Original")
                    try:
                        m_orig = load_pkl_model(ORIG_MODEL_PATH)
                        idx_o, p_o = run_inference(m_orig, orig_rgb)
                        st.success(f"**{CLASSES[idx_o]}** ({p_o[idx_o]*100:.2f}%)")
                        st.plotly_chart(make_prob_chart(p_o, "Probabilitas — Original"), use_container_width=True)
                    except Exception as e:
                        st.warning(f"Model Original belum siap: {e}")

                with r2:
                    st.markdown("##### Skenario 2 — CLAHE LAB")
                    try:
                        m_clahe = load_pkl_model(CLAHE_MODEL_PATH)
                        idx_c, p_c = run_inference(m_clahe, clahe_rgb)
                        st.info(f"**{CLASSES[idx_c]}** ({p_c[idx_c]*100:.2f}%)")
                        st.plotly_chart(make_prob_chart(p_c, "Probabilitas — CLAHE LAB"), use_container_width=True)
                    except Exception as e:
                        st.warning(f"Model CLAHE belum siap: {e}")

        if st.session_state.history:
            st.divider()
            st.markdown("#### 🕒 Riwayat Prediksi Sesi Ini")
            st.dataframe(pd.DataFrame(st.session_state.history), use_container_width=True, hide_index=True)
    else:
        st.markdown(
            """
            <div style="background:#ffffff;border:1.5px dashed #cbd5e1;border-radius:18px;padding:2.2rem;text-align:center;">
                <div style="font-size:2rem;margin-bottom:0.4rem;">🍃</div>
                <div style="font-weight:700;font-size:1.05rem;color:#0f172a;">Belum ada citra daun jagung yang diunggah</div>
                <div style="color:#64748b;font-size:0.9rem;margin-top:0.25rem;">
                    Unggah gambar berformat JPG, JPEG, atau PNG di atas untuk menguji model EfficientNet-B0.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

with tab2:
    st.markdown("### Perbandingan F1-Score per Kelas pada 450 Data Uji")
    df_f1 = pd.DataFrame(
        {
            "Kelas": CLASSES,
            "Original (%)": [98.89, 95.51, 95.60, 100.00, 100.00],
            "CLAHE LAB (%)": [99.44, 92.22, 91.71, 100.00, 100.00],
        }
    )

    fig_cmp = go.Figure()
    fig_cmp.add_trace(
        go.Bar(
            name="Original (Tanpa CLAHE)",
            x=df_f1["Kelas"],
            y=df_f1["Original (%)"],
            marker_color="#1b4b34",
            text=[f"{v:.2f}%" for v in df_f1["Original (%)"]],
            textposition="outside",
        )
    )
    fig_cmp.add_trace(
        go.Bar(
            name="CLAHE LAB (Kanal L*)",
            x=df_f1["Kelas"],
            y=df_f1["CLAHE LAB (%)"],
            marker_color="#65a30d",
            text=[f"{v:.2f}%" for v in df_f1["CLAHE LAB (%)"]],
            textposition="outside",
        )
    )
    fig_cmp.update_layout(
        barmode="group",
        yaxis=dict(range=[80, 108], ticksuffix="%", gridcolor="#e2e8f0"),
        height=380,
        margin=dict(l=15, r=15, t=30, b=20),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(fig_cmp, use_container_width=True)

    st.markdown(
        """
        - **Kesimpulan empiris eksperimen:** Model **EfficientNet-B0** pada citra **Original** mencapai *Accuracy* **98,00%** (*F1 Macro* **98,00%**, *AUC-ROC* **0,9963**), lebih tinggi **1,33 poin persentase** dibanding **CLAHE LAB kanal $L^*$** (**96,67%**, *F1 Macro* **96,68%**, *AUC-ROC* **0,9945**).
        - Kelas *Healthy* dan *Insects damage* konsisten **100,00%** di kedua skenario, *Common Rust* meningkat tipis pada CLAHE (**99,44%**), sementara *Corn Leaf Blight* dan *Gray Leaf Spot* mengalami penurunan F1 pada skenario CLAHE.
        """
    )

with tab3:
    st.markdown("### Referensi 5 Kategori Klasifikasi Daun Jagung")
    for idx, cls_name in enumerate(CLASSES):
        info = AGRONOMY_GUIDE[cls_name]
        if idx % 2 == 0:
            c_a, c_b = st.columns(2, gap="medium")
        target_col = c_a if idx % 2 == 0 else c_b
        with target_col:
            st.markdown(
                f"""
                <div class="diag-box" style="background:{info['bg']};border-left:5px solid {info['accent']};">
                    <span style="font-size:0.75rem;font-weight:700;color:{info['accent']};">{info['tag']}</span>
                    <div style="font-size:1.2rem;font-weight:800;color:#0f172a;margin:0.2rem 0 0.45rem 0;">{cls_name}</div>
                    <p style="margin:0 0 0.45rem 0;font-size:0.9rem;color:#1e293b;">{info['symptoms']}</p>
                    <p style="margin:0;font-size:0.86rem;color:#475569;"><strong>Saran:</strong> {info['notes']}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )