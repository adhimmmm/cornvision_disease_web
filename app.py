import hashlib
import io
import os
import pickle
from datetime import datetime

import cv2
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

st.set_page_config(page_title="CornVision: Periksa Daun Jagung", layout="wide")

ORIG_MODEL_PATH = "best_efficientnet_b0_original.pth"
CLAHE_MODEL_PATH = "best_efficientnet_b0_clahe.pth"
EXAMPLES_DIR = "examples"

CLASSES = ["Common Rust", "Corn Leaf Blight", "Gray Leaf Spot", "Healthy", "Insects damage"]

EXAMPLE_FILES = {
    "Common Rust": "common_rust.jpeg",
    "Corn Leaf Blight": "corn_leaf_blight.jpg",
    "Gray Leaf Spot": "gray_leaf_spot.jpg",
    "Healthy": "healthy.JPG",
    "Insects damage": "insects_damage.jpg",
}

GUIDE = {
    "Common Rust": {
        "nama": "Karat daun (penyakit jamur)",
        "gejala": "Bintik kecil menonjol berwarna cokelat kemerahan seperti karat di permukaan atas dan bawah daun.",
        "saran": "Pantau intensitas serangan sejak fase vegetatif. Pertimbangkan fungisida yang sesuai bila ambang ekonomi terlampaui.",
    },
    "Corn Leaf Blight": {
        "nama": "Hawar daun (penyakit jamur)",
        "gejala": "Lesi memanjang berbentuk elips seperti cerutu, berwarna abu-abu kehijauan hingga cokelat.",
        "saran": "Kelola sisa tanaman terinfeksi setelah panen, jaga jarak tanam agar sirkulasi udara baik, dan kendalikan penyakit dengan tepat.",
    },
    "Gray Leaf Spot": {
        "nama": "Bercak daun kelabu (penyakit jamur)",
        "gejala": "Bercak sempit memanjang sejajar tulang daun, abu-abu hingga cokelat, dengan tepi cenderung persegi.",
        "saran": "Perhatikan kelembapan tinggi pada tajuk. Lakukan rotasi tanaman dan gunakan fungisida bila diperlukan.",
    },
    "Healthy": {
        "nama": "Daun sehat",
        "gejala": "Warna hijau merata, jaringan utuh, tanpa lesi maupun bekas gigitan.",
        "saran": "Pertahankan pemupukan berimbang, pengairan terukur, dan inspeksi rutin.",
    },
    "Insects damage": {
        "nama": "Kerusakan akibat serangga",
        "gejala": "Lubang, gigitan, atau sobekan pada helaian atau tepi daun.",
        "saran": "Identifikasi hama di lapangan dan terapkan Pengendalian Hama Terpadu (PHT).",
    },
}

CLASS_ACCENT = {
    "Common Rust": "#C97A16",
    "Corn Leaf Blight": "#2B6CB0",
    "Gray Leaf Spot": "#6B46C1",
    "Healthy": "#1F6B45",
    "Insects damage": "#C53030",
}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
st.session_state.setdefault("history", [])
st.session_state.setdefault("result", None)
st.session_state.setdefault("selected_example", None)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Figtree:wght@400;500;600;700&display=swap');
    html, body, .stApp, h1, h2, h3, h4, p, label, button, li { font-family: 'Figtree', sans-serif; }
    .block-container { padding-top: 2.2rem; }
    html { scroll-behavior: smooth; }
    .nav {
      display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px;
      padding: 14px 22px; border: 1px solid #DDE5E0; border-radius: 12px;
      background: linear-gradient(90deg, #FFFFFF 0%, #F4F8F5 65%, #FFF9EB 100%);
    }
    .nav b { font-size: 1.15rem; color: #1F6B45; }
    .nav .nav-links { display: flex; flex-wrap: wrap; align-items: center; gap: 22px; }
    .nav a { color: #17211B; text-decoration: none; margin-left: 0; font-weight: 500; white-space: nowrap; }
    .nav a:hover { color: #1F6B45; text-decoration: underline; }
    .hero {
      display: grid; grid-template-columns: 1.4fr 1fr; gap: 2.5rem; align-items: center;
      background: linear-gradient(135deg, #143D2A 0%, #1E5A3E 68%, #2C6E52 100%);
      color: #fff; border-radius: 20px; padding: 3.5rem 3rem; margin-top: 1rem;
      border-bottom: 4px solid #F2C14E;
    }
    .hero .judul { font-size: clamp(2rem, 4vw, 3rem); font-weight: 700; line-height: 1.12; margin-bottom: 1rem; }
    .hero p { color: #D5E5DC; font-size: 1.08rem; line-height: 1.65; margin-bottom: 1.6rem; }
    a.cta {
      display: inline-block; background: #F2C14E; color: #17211B !important;
      text-decoration: none; padding: 0.8rem 1.6rem; border-radius: 8px; font-weight: 700;
    }
    .panel { background: #fff; color: #17211B; border-radius: 14px; padding: 1.4rem 1.5rem; border-left: 4px solid #E09F1F; }
    .panel div { display: flex; justify-content: space-between; padding: 0.7rem 0; border-bottom: 1px solid #E5EAE7; }
    .panel div:last-child { border: 0; }
    .dot { width: 9px; height: 9px; border-radius: 999px; display: inline-block; margin-top: 6px; }
    .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(250px, 1fr)); gap: 16px; }
    .box { border: 1px solid #DDE5E0; border-radius: 14px; padding: 1.4rem; background: #fff; }
    .box h4 { margin: 0 0 0.3rem; padding: 0; font-size: 1.15rem; }
    .box p { margin: 0.5rem 0 0; color: #46534B; line-height: 1.6; }
    .box.saran p.s { background: #F3F6F4; border-radius: 8px; padding: 0.7rem 0.9rem; font-size: 0.92rem; }
    .num { display: inline-block; background: #1F6B45; color: #fff; border-radius: 8px; padding: 0.2rem 0.8rem; font-weight: 700; margin-bottom: 0.9rem; }
    .stat { font-size: 2.1rem; font-weight: 700; color: #1F6B45; }
    h2 { padding-top: 3.5rem !important; }
    .foot {
      margin-top: 4rem; padding: 2rem; border-radius: 14px;
      background: linear-gradient(90deg, #143D2A 0%, #1D523A 75%, #8A6213 100%);
      color: #D5E5DC;
    }
    .sample-caption { font-size: 0.82rem; font-weight: 600; color: #17211B; margin: 4px 0 6px; }

    /* Menu hamburger: tersembunyi di laptop/desktop */
    .mobile-menu { display: none; }

    /* Responsive untuk layar mobile & tablet */
    @media (max-width: 800px) {
      .block-container { padding-top: 3.5rem; padding-left: 0.9rem; padding-right: 0.9rem; }
      .nav { display: none; }
      .mobile-menu {
        display: block; border: 1px solid #DDE5E0; border-radius: 12px;
        background: linear-gradient(90deg, #FFFFFF 0%, #F4F8F5 65%, #FFF9EB 100%);
      }
      .mobile-menu summary {
        display: flex; justify-content: space-between; align-items: center;
        padding: 10px 16px; min-height: 48px; cursor: pointer; list-style: none;
      }
      .mobile-menu summary::-webkit-details-marker { display: none; }
      .mobile-menu summary b { font-size: 1.12rem; color: #1F6B45; }
      .mobile-menu summary span { font-size: 1.5rem; line-height: 1; color: #17211B; }
      .mobile-drawer { display: flex; flex-direction: column; gap: 8px; padding: 0 12px 12px; }
      .mobile-drawer a {
        padding: 10px 14px; border-radius: 8px; text-decoration: none;
        color: #17211B !important; background: #F3F6F4; font-weight: 600;
      }
      .hero { grid-template-columns: 1fr; padding: 1.8rem 1.25rem; gap: 1.4rem; border-radius: 16px; }
      .hero .judul { font-size: 1.7rem; }
      .hero p { font-size: 0.95rem; margin-bottom: 1.1rem; }
      a.cta { display: block; text-align: center; padding: 0.78rem 1.2rem; }
      .panel { padding: 1rem 1.1rem; }
      .grid { grid-template-columns: 1fr; gap: 12px; }
      .box { padding: 1.1rem; }
      h2 { padding-top: 2rem !important; font-size: 1.35rem !important; }
      .stat { font-size: 1.75rem; }
      .foot { margin-top: 2.2rem; padding: 1.25rem; font-size: 0.9rem; }
      .stButton > button { min-height: 44px; font-size: 0.92rem; }
      [data-testid="stRadio"] > div { flex-wrap: wrap; gap: 6px; }
    }

    .stButton > button { border-radius: 8px; font-weight: 600; }
    [data-testid="stImage"] img { border-radius: 8px; aspect-ratio: 3 / 2; object-fit: cover; }
    </style>
    """,
    unsafe_allow_html=True,
)


def apply_clahe_lab(image_rgb, clip_limit=2.0, tile_grid_size=(8, 8)):
    lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    merged = cv2.merge((clahe.apply(l_ch), a_ch, b_ch))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)


def make_synthetic_sample(label):
    rng = np.random.default_rng(sum(ord(c) for c in label) + 17)
    h, w = 240, 360
    yy, xx = np.mgrid[0:h, 0:w]
    bg = np.full((h, w, 3), [233, 239, 235], dtype=np.float32)

    nx = (xx - w * 0.5) / 145.0
    ny = (yy - h * 0.52) / 56.0
    leaf = (nx**2 + ny**2) <= 1.0
    shadow = (((xx - w * 0.5) / 145.0) ** 2 + ((yy - h * 0.59) / 58.0) ** 2) <= 1.05
    bg[shadow] *= 0.85

    img = bg.copy()
    img[leaf, 0] = 66 + 12 * np.sin(xx[leaf] / 22.0)
    img[leaf, 1] = 134 + 16 * np.cos(yy[leaf] / 16.0)
    img[leaf, 2] = 62
    vein = np.exp(-((yy - h * 0.52) ** 2) / (2 * 2.5**2)) * leaf
    img[vein > 0.35] = [145, 182, 118]

    if label == "Common Rust":
        for _ in range(110):
            cx, cy = int(rng.integers(75, 285)), int(rng.integers(85, 168))
            if ((cx - w * 0.5) / 145.0) ** 2 + ((cy - h * 0.52) / 56.0) ** 2 <= 0.9:
                img[(xx - cx) ** 2 + (yy - cy) ** 2 <= rng.integers(6, 18)] = [156, 72, 26]
    elif label == "Corn Leaf Blight":
        for _ in range(12):
            cx, cy = int(rng.integers(95, 270)), int(rng.integers(92, 162))
            ang = np.deg2rad(-15 + rng.uniform(-8, 8))
            dx, dy = xx - cx, yy - cy
            xr = dx * np.cos(ang) + dy * np.sin(ang)
            yr = -dx * np.sin(ang) + dy * np.cos(ang)
            img[(xr / 26.0) ** 2 + (yr / 7.2) ** 2 <= 1.0] = [126, 120, 92]
    elif label == "Gray Leaf Spot":
        for _ in range(22):
            cx, cy = int(rng.integers(90, 275)), int(rng.integers(90, 162))
            img[(np.abs(xx - cx) <= 10) & (np.abs(yy - cy) <= 3.5)] = [122, 126, 134]
    elif label == "Insects damage":
        for _ in range(9):
            cx, cy = int(rng.integers(95, 270)), int(rng.integers(92, 160))
            r = rng.uniform(5.5, 12.5)
            hole = (xx - cx) ** 2 + (yy - cy) ** 2 <= r**2
            rim = ((xx - cx) ** 2 + (yy - cy) ** 2 <= (r + 2.4) ** 2) & (~hole)
            img[rim] = [110, 86, 52]
            img[hole] = bg[hole]

    buf = io.BytesIO()
    Image.fromarray(np.clip(img + rng.normal(0, 2.5, img.shape), 0, 255).astype(np.uint8)).save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def load_example_bytes(label):
    filename = EXAMPLE_FILES.get(label)
    if filename:
        path = os.path.join(EXAMPLES_DIR, filename)
        if os.path.exists(path):
            with open(path, "rb") as f:
                return f.read(), filename, True
    return make_synthetic_sample(label), f"{label.lower().replace(' ', '_')}_contoh.jpg", False


@st.cache_resource
def load_model(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"File `{path}` belum ada. Letakkan di folder yang sama dengan app.py.")
    try:
        loaded = torch.load(path, map_location=device, weights_only=False)
    except Exception:
        with open(path, "rb") as f:
            loaded = pickle.load(f)

    if isinstance(loaded, nn.Module):
        state = loaded.state_dict()
    elif isinstance(loaded, dict):
        state = next(
            (loaded[k] for k in ("model_state_dict", "state_dict", "weights") if isinstance(loaded.get(k), dict)),
            loaded,
        )
    else:
        raise ValueError("Format isi file model tidak dikenali.")

    model = models.efficientnet_b0(weights=None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(CLASSES))
    incompatible = model.load_state_dict(state, strict=False)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        st.toast(
            f"Bobot {os.path.basename(path)} dimuat dengan strict=False "
            f"({len(incompatible.missing_keys)} missing, {len(incompatible.unexpected_keys)} unexpected).",
            icon="⚠️",
        )
    return model.to(device).eval()


preprocess = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)


def predict(path, rgb):
    tensor = preprocess(Image.fromarray(rgb)).unsqueeze(0).to(device)
    with torch.inference_mode():
        return torch.softmax(load_model(path)(tensor), dim=1)[0].cpu().numpy()


def style_chart(fig, height):
    fig.update_layout(
        height=height,
        margin=dict(l=0, r=10, t=10, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Figtree, sans-serif", color="#17211B"),
    )
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


def prob_chart(probs):
    order = np.argsort(probs)
    top_idx = order[-1]
    top_color = CLASS_ACCENT[CLASSES[top_idx]]
    fig = go.Figure(
        go.Bar(
            x=probs[order] * 100,
            y=[CLASSES[i] for i in order],
            orientation="h",
            marker_color=[top_color if i == top_idx else "#D2DDD7" for i in order],
            text=[f"{probs[i] * 100:.1f}%" for i in order],
            textposition="outside",
            hoverinfo="skip",
        )
    )
    fig.update_xaxes(range=[0, 118], visible=False)
    style_chart(fig, 230)


def show_result(mode, probs):
    idx = int(np.argmax(probs))
    label, conf = CLASSES[idx], probs[idx] * 100
    info = GUIDE[label]
    accent = CLASS_ACCENT[label]
    with st.container(border=True):
        st.markdown(
            f"<div style='border-left:4px solid {accent};padding-left:10px;'>"
            f"<span style='font-size:0.82rem;color:#46534B;'>Model {mode}</span>"
            f"<h3 style='margin:2px 0 0;color:{accent};'>{label}</h3></div>",
            unsafe_allow_html=True,
        )
        st.write(f"{info['nama']}. Tingkat keyakinan model **{conf:.1f}%**.")
        if conf < 70:
            st.warning("Keyakinan rendah. Coba foto yang lebih terang dan fokus, atau periksa langsung di lapangan.")
        prob_chart(probs)
        st.markdown(f"**Ciri yang terlihat**  \n{info['gejala']}")
        st.markdown(f"**Saran penanganan**  \n{info['saran']}")


panel_rows = "".join(
    f"<div><span>{n}</span><span class='dot' style='background:{CLASS_ACCENT[n]};'></span></div>"
    for n in CLASSES
)

nav_links = (
    '<a href="#tentang" target="_self">Tentang</a>'
    '<a href="#kondisi" target="_self">Kondisi daun</a>'
    '<a href="#cara-kerja" target="_self">Cara kerja</a>'
    '<a href="#uji-coba" target="_self">Uji coba</a>'
    '<a href="#performa" target="_self">Performa</a>'
)

# Menu mobile (☰) dan menu desktop; CSS menentukan mana yang tampil
st.markdown(
    '<details class="mobile-menu"><summary><b>CornVision</b><span>☰</span></summary>'
    f'<div class="mobile-drawer">{nav_links}</div></details>'
    f'<div class="nav"><b>CornVision</b><div class="nav-links">{nav_links}</div></div>'
    '<div class="hero"><div><div class="judul">Kenali masalah daun jagung dari sebuah foto</div>'
    '<p>CornVision membantu memperkirakan apakah daun jagung sehat, terkena penyakit, '
    'atau rusak oleh serangga, lengkap dengan saran penanganan.</p>'
    '<a class="cta" href="#uji-coba" target="_self">Coba periksa daun</a></div>'
    f'<div class="panel"><b>Yang bisa dikenali</b>{panel_rows}</div></div>',
    unsafe_allow_html=True,
)
if os.path.exists("hero.jpg"):
    st.image("hero.jpg", use_container_width=True)

st.header("Tentang CornVision", anchor="tentang")


def boxes(items, extra="", accents=None):
    cards = []
    for i, item in enumerate(items):
        border_style = f" style='border-top:4px solid {accents[i]};'" if accents and i < len(accents) else ""
        cards.append(f'<div class="box {extra}"{border_style}>{item}</div>')
    st.markdown('<div class="grid">' + "".join(cards) + "</div>", unsafe_allow_html=True)


boxes(
    [
        "<h4>Mengapa dibuat</h4><p>Gejala penyakit dan kerusakan daun jagung bisa terlihat mirip. Alat ini memberi perkiraan awal agar pemeriksaan di lapangan lebih terarah.</p>",
        "<h4>Model yang dipakai</h4><p>EfficientNet-B0 yang dilatih untuk mengenali lima kondisi daun jagung.</p>",
        "<h4>Dua cara membaca foto</h4><p>Foto asli, atau foto yang pencahayaannya diratakan lebih dulu dengan CLAHE.</p>",
    ],
    accents=["#1F6B45", "#2B6CB0", "#D9A21B"],
)

st.header("Kondisi daun yang dikenali", anchor="kondisi")
boxes(
    [
        f"<h4>{n}</h4><b>{GUIDE[n]['nama']}</b><p>{GUIDE[n]['gejala']}</p><p class='s'><b>Saran:</b> {GUIDE[n]['saran']}</p>"
        for n in CLASSES
    ],
    "saran",
    accents=[CLASS_ACCENT[n] for n in CLASSES],
)

st.header("Cara kerja", anchor="cara-kerja")
boxes(
    [
        "<span class='num'>1</span><h4>Unggah atau ambil foto</h4><p>Mulai dengan unggah file foto, pilih kartu contoh bergambar, atau pakai kamera perangkat.</p>",
        "<span class='num'>2</span><h4>Model menganalisis</h4><p>Foto diubah ke ukuran 224×224 lalu dinilai terhadap lima kondisi.</p>",
        "<span class='num'>3</span><h4>Baca hasilnya</h4><p>Anda melihat kondisi yang paling mungkin, tingkat keyakinan, dan saran.</p>",
    ],
    accents=["#1F6B45", "#2B6CB0", "#6B46C1"],
)

st.header("Uji coba model", anchor="uji-coba")
st.caption("Model hanya mengenali lima kondisi daun jagung. Foto lain tetap akan diberi salah satu label.")
with st.container(border=True):
    left, right = st.columns([1, 1.15], gap="large")

    with left:
        sumber = st.radio("Sumber foto", ["Unggah file", "Kamera perangkat"], horizontal=True)
        uploaded = None
        captured = None
        if sumber == "Unggah file":
            uploaded = st.file_uploader("Foto daun (JPG, PNG, atau WEBP)", type=["jpg", "jpeg", "png", "webp"])
            if uploaded is not None:
                st.session_state.selected_example = None
        else:
            captured = st.camera_input("Ambil foto daun jagung")
            st.caption("Kamera baru diminta setelah opsi kamera dipilih. Pastikan izin kamera aktif di browser.")
            if captured is not None:
                st.session_state.selected_example = None

        mode = st.radio(
            "Model yang dipakai",
            ["Original", "CLAHE", "Bandingkan keduanya"],
            horizontal=True,
            help="CLAHE meratakan pencahayaan foto sebelum dianalisis.",
        )
        with st.expander("Pengaturan CLAHE"):
            clip = st.slider("Clip limit", 1.0, 4.0, 2.0, 0.5)
            tile = st.selectbox("Tile grid size", [(8, 8), (4, 4), (16, 16)], format_func=lambda t: f"{t[0]} × {t[1]}")
            st.caption("Samakan dengan nilai yang dipakai saat melatih model.")

        raw_bytes = None
        source_label = ""
        origin_tag = "Upload"
        is_real_example = False

        if sumber == "Unggah file" and uploaded is not None:
            raw_bytes = uploaded.getvalue()
            source_label = uploaded.name
            origin_tag = "Upload"
        elif sumber == "Kamera perangkat" and captured is not None:
            raw_bytes = captured.getvalue()
            source_label = "kamera_daun.jpg"
            origin_tag = "Kamera"
        elif st.session_state.selected_example is not None:
            ex_label = st.session_state.selected_example
            raw_bytes, source_label, is_real_example = load_example_bytes(ex_label)
            origin_tag = f"Contoh ({ex_label})"

        clicked = False
        if raw_bytes is not None:
            original = np.array(Image.open(io.BytesIO(raw_bytes)).convert("RGB"))
            enhanced = apply_clahe_lab(original, clip, tile)
            a, b = st.columns(2)
            a.image(original, caption="Foto asli", use_container_width=True)
            b.image(enhanced, caption="Setelah CLAHE", use_container_width=True)
            if st.session_state.selected_example is not None and not is_real_example:
                st.caption("Contoh sintetis aktif (ganti isi folder `examples/` dengan 5 foto asli bila ingin uji contoh lapangan).")
            clicked = st.button("Periksa daun", type="primary", use_container_width=True)

    with right:
        st.markdown("**5 contoh siap uji dari google (klik kartu gambar):**")
        ex_cols = st.columns(3)
        for i, label in enumerate(CLASSES):
            ex_bytes, _, _ = load_example_bytes(label)
            ex_img = Image.open(io.BytesIO(ex_bytes)).convert("RGB").resize((240, 160), Image.Resampling.LANCZOS)
            accent = CLASS_ACCENT[label]
            is_active = st.session_state.selected_example == label
            with ex_cols[i % 3]:
                with st.container(border=True):
                    st.image(np.array(ex_img), use_container_width=True)
                    st.markdown(
                        f"<div class='sample-caption' style='border-left:3px solid {accent};padding-left:6px;'>{label}</div>",
                        unsafe_allow_html=True,
                    )
                    if st.button(
                        "✓ Dipilih" if is_active else "Pilih contoh",
                        key=f"ex_{label}",
                        use_container_width=True,
                    ):
                        st.session_state.selected_example = label
                        st.rerun()

    st.divider()
    st.subheader("Hasil uji")
    if raw_bytes is None:
        st.info("Unggah foto, pilih salah satu dari 5 contoh di kanan, atau aktifkan kamera lalu tekan **Periksa daun**.")
    else:
        key = (hashlib.md5(raw_bytes).hexdigest(), mode, clip, tile)
        if clicked:
            jobs = []
            if mode != "CLAHE":
                jobs.append(("Original", ORIG_MODEL_PATH, original))
            if mode != "Original":
                jobs.append(("CLAHE", CLAHE_MODEL_PATH, enhanced))

            outputs = []
            for name, path, image in jobs:
                try:
                    probs = predict(path, image)
                except Exception as e:
                    st.error(f"Model {name} gagal dijalankan. {e}")
                    continue
                outputs.append((name, probs))
                idx = int(np.argmax(probs))
                st.session_state.history.insert(
                    0,
                    {
                        "Waktu": datetime.now().strftime("%H:%M:%S"),
                        "Sumber": origin_tag,
                        "File": source_label,
                        "Model": name,
                        "Hasil": CLASSES[idx],
                        "Keyakinan": f"{probs[idx] * 100:.1f}%",
                    },
                )
            st.session_state.result = (key, outputs)

        saved = st.session_state.result
        if saved and saved[0] == key:
            res_cols = st.columns(len(saved[1])) if len(saved[1]) > 1 else [st.container()]
            for col_target, (name, probs) in zip(res_cols, saved[1]):
                with col_target:
                    show_result(name, probs)
        else:
            st.info("Tekan **Periksa daun** untuk melihat hasil.")

    if st.session_state.history:
        st.divider()
        st.subheader("Riwayat pemeriksaan")
        st.dataframe(pd.DataFrame(st.session_state.history), use_container_width=True, hide_index=True)
        if st.button("Hapus riwayat"):
            st.session_state.history = []
            st.session_state.result = None
            st.session_state.selected_example = None
            st.rerun()

st.header("Performa model", anchor="performa")
with st.container():
    st.markdown("**Model foto asli sedikit lebih akurat daripada CLAHE**")
    boxes(
        [
            "<div class='stat'>98,00%</div><h4>Akurasi foto asli</h4><p>F1 macro 98,00%, AUC-ROC 0,9963</p>",
            "<div class='stat' style='color:#C97A16;'>96,67%</div><h4>Akurasi CLAHE</h4><p>F1 macro 96,68%, AUC-ROC 0,9945</p>",
            "<div class='stat' style='color:#2B6CB0;'>2.994</div><h4>Total foto</h4><p>450 foto untuk pengujian, 90 per kelas</p>",
        ],
        accents=["#1F6B45", "#C97A16", "#2B6CB0"],
    )
    st.markdown("**F1-score per kelas**")
    fig = go.Figure()
    for name, color, values in [
        ("Original", "#1F6B45", [98.89, 95.51, 95.60, 100, 100]),
        ("CLAHE", "#D9A21B", [99.44, 92.22, 91.71, 100, 100]),
    ]:
        fig.add_bar(name=name, x=CLASSES, y=values, marker_color=color, hovertemplate="%{y:.2f}%")
    fig.update_yaxes(range=[0, 105], ticksuffix="%", gridcolor="#E5EAE7")
    fig.update_layout(barmode="group", legend=dict(orientation="h", y=1.15))
    style_chart(fig, 360)
    st.write(
        "Penurunan pada CLAHE terutama terjadi di Corn Leaf Blight dan Gray Leaf Spot. "
        "Common Rust naik tipis, sedangkan Healthy dan Insects damage tetap 100%."
    )
    st.caption(f"Pelatihan: EfficientNet-B0, 20 epoch, input 224×224, Adam (1e-4). Perangkat saat ini: {device}.")

st.markdown(
    '<div class="foot">CornVision. Hasil model adalah perkiraan awal, bukan pengganti pemeriksaan ahli pertanian.</div>',
    unsafe_allow_html=True,
)