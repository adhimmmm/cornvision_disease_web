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
from streamlit.components.v1 import html as st_html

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
    <style>        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

        :root {
            --cv-ink: #0f172a;
            --cv-muted: #64748b;
            --cv-green: #10b981;
            --cv-teal: #14b8a6;
            --cv-sky: #0ea5e9;
            --cv-indigo: #6366f1;
            --cv-amber: #f59e0b;
            --cv-rose: #f43f5e;
            --cv-line: #e6eef0;
        }

        html, body, [class*="css"] {
            font-family: 'Plus Jakarta Sans', sans-serif;
        }

        /* Latar gradien warna yang bergerak */
        .stApp {
            background: linear-gradient(125deg, #ecfdf5 0%, #e0f2fe 20%, #ede9fe 42%, #fce7f3 62%, #fef3c7 80%, #ecfdf5 100%);
            background-size: 320% 320%;
            animation: cvGradient 24s ease-in-out infinite;
            color: var(--cv-ink);
        }

        @keyframes cvGradient {
            0% { background-position: 0% 50%; }
            50% { background-position: 100% 50%; }
            100% { background-position: 0% 50%; }
        }

        /* Blob cahaya mengambang */
        .stApp::before,
        .stApp::after {
            content: "";
            position: fixed;
            border-radius: 50%;
            filter: blur(70px);
            pointer-events: none;
            z-index: 0;
        }

        .stApp::before {
            width: 460px;
            height: 460px;
            left: -160px;
            bottom: -160px;
            background: radial-gradient(circle at 35% 35%, rgba(20, 184, 166, 0.45), rgba(20, 184, 166, 0) 68%);
            animation: cvFloatA 16s ease-in-out infinite;
        }

        .stApp::after {
            width: 520px;
            height: 520px;
            right: -180px;
            top: -180px;
            background: radial-gradient(circle at 60% 40%, rgba(129, 140, 248, 0.42), rgba(244, 114, 182, 0.20) 45%, rgba(129, 140, 248, 0) 70%);
            animation: cvFloatB 20s ease-in-out infinite;
        }

        @keyframes cvFloatA {
            0%, 100% { transform: translate3d(0, 0, 0) scale(1); }
            50% { transform: translate3d(90px, -60px, 0) scale(1.12); }
        }

        @keyframes cvFloatB {
            0%, 100% { transform: translate3d(0, 0, 0) scale(1); }
            50% { transform: translate3d(-80px, 70px, 0) scale(1.1); }
        }

        @keyframes cvRise {
            from { opacity: 0; transform: translateY(18px) scale(0.985); }
            to { opacity: 1; transform: translateY(0) scale(1); }
        }

        @keyframes cvPulse {
            0%, 100% { opacity: 1; transform: scale(1); }
            50% { opacity: 0.4; transform: scale(0.8); }
        }

        @keyframes cvShine {
            0% { background-position: 0% 50%; }
            100% { background-position: 200% 50%; }
        }

        @keyframes cvSpin {
            to { transform: rotate(360deg); }
        }

        /* Header transparan agar gradien terlihat */
        [data-testid="stHeader"] {
            background: transparent;
        }

        /* Hero */
        .cv-hero {
            position: relative;
            overflow: hidden;
            background: linear-gradient(135deg, rgba(255, 255, 255, 0.92) 0%, rgba(236, 253, 245, 0.86) 40%, rgba(224, 242, 254, 0.86) 75%, rgba(237, 233, 254, 0.86) 100%);
            border: 1px solid rgba(255, 255, 255, 0.95);
            border-radius: 28px;
            padding: 2.2rem 2.4rem;
            box-shadow: 0 26px 60px -22px rgba(16, 185, 129, 0.35), 0 12px 30px rgba(99, 102, 241, 0.10);
            margin-bottom: 1.4rem;
            animation: cvRise 0.7s cubic-bezier(0.22, 1, 0.36, 1) both;
        }

        .cv-hero::before {
            content: "";
            position: absolute;
            inset: -70% -25%;
            background: conic-gradient(from 0deg, #a7f3d0, #bae6fd, #ddd6fe, #fbcfe8, #fde68a, #a7f3d0);
            filter: blur(55px);
            opacity: 0.5;
            animation: cvSpin 26s linear infinite;
        }

        .cv-hero::after {
            content: "🌽";
            position: absolute;
            right: 1.8rem;
            bottom: -1.1rem;
            font-size: 8rem;
            opacity: 0.16;
            transform: rotate(-14deg);
        }

        .cv-hero > * { position: relative; z-index: 1; }

        .cv-pill {
            display: inline-flex;
            align-items: center;
            gap: 8px;
            background: rgba(255, 255, 255, 0.8);
            color: #047857;
            border: 1px solid rgba(16, 185, 129, 0.35);
            padding: 0.3rem 0.9rem;
            border-radius: 999px;
            font-size: 0.76rem;
            font-weight: 700;
            letter-spacing: 0.04em;
            margin-bottom: 0.85rem;
            backdrop-filter: blur(8px);
            box-shadow: 0 6px 16px rgba(16, 185, 129, 0.12);
        }

        .cv-pill::before {
            content: "";
            width: 8px;
            height: 8px;
            border-radius: 50%;
            background: linear-gradient(135deg, #10b981, #0ea5e9);
            box-shadow: 0 0 0 4px rgba(16, 185, 129, 0.18);
            animation: cvPulse 1.8s ease-in-out infinite;
        }

        .cv-hero h1 {
            font-size: clamp(1.9rem, 3.2vw, 2.6rem);
            font-weight: 800;
            margin: 0 0 0.5rem 0;
            letter-spacing: -0.025em;
            line-height: 1.08;
            background: linear-gradient(90deg, #059669 0%, #0ea5e9 30%, #6366f1 55%, #db2777 80%, #059669 100%);
            background-size: 300% auto;
            -webkit-background-clip: text;
            background-clip: text;
            color: transparent;
            animation: cvShine 9s linear infinite;
        }

        .cv-hero p {
            margin: 0;
            font-size: 0.98rem;
            color: #334155;
            max-width: 880px;
            line-height: 1.6;
        }

        .cv-hero p em {
            color: #047857;
            font-style: normal;
            font-weight: 700;
        }

        /* Kartu KPI dengan aksen warna berbeda */
        .kpi-card {
            --a1: #10b981;
            --a2: #14b8a6;
            --aglow: rgba(16, 185, 129, 0.22);
            position: relative;
            overflow: hidden;
            background: rgba(255, 255, 255, 0.86);
            backdrop-filter: blur(12px);
            border: 1px solid rgba(255, 255, 255, 0.95);
            border-radius: 20px;
            padding: 1.15rem 1.25rem 1.2rem;
            box-shadow: 0 12px 28px -12px rgba(15, 23, 42, 0.14);
            transition: transform 0.28s ease, box-shadow 0.28s ease;
            animation: cvRise 0.65s cubic-bezier(0.22, 1, 0.36, 1) both;
            height: 100%;
        }

        .kpi-card.kpi-b { --a1: #0ea5e9; --a2: #6366f1; --aglow: rgba(99, 102, 241, 0.24); }
        .kpi-card.kpi-c { --a1: #8b5cf6; --a2: #ec4899; --aglow: rgba(236, 72, 153, 0.22); }
        .kpi-card.kpi-d { --a1: #f59e0b; --a2: #f43f5e; --aglow: rgba(245, 158, 11, 0.26); }

        .kpi-card::before {
            content: "";
            position: absolute;
            left: 0;
            top: 0;
            height: 4px;
            width: 100%;
            background: linear-gradient(90deg, var(--a1), var(--a2));
            transform: scaleX(0.25);
            transform-origin: left;
            transition: transform 0.45s ease;
        }

        .kpi-card:hover {
            transform: translateY(-6px);
            box-shadow: 0 24px 44px -14px var(--aglow);
        }

        .kpi-card:hover::before { transform: scaleX(1); }

        .kpi-chip {
            position: absolute;
            right: 0.85rem;
            top: 0.85rem;
            width: 36px;
            height: 36px;
            display: grid;
            place-items: center;
            font-size: 1rem;
            border-radius: 12px;
            background: linear-gradient(135deg, var(--a1), var(--a2));
            color: #ffffff;
            box-shadow: 0 8px 18px var(--aglow);
        }

        .kpi-label {
            font-size: 0.72rem;
            font-weight: 700;
            color: var(--cv-muted);
            text-transform: uppercase;
            letter-spacing: 0.05em;
            padding-right: 2.5rem;
        }

        .kpi-value {
            font-size: clamp(1.35rem, 1.9vw, 1.6rem);
            font-weight: 800;
            letter-spacing: -0.02em;
            margin: 0.22rem 0;
            background: linear-gradient(120deg, #0f172a 10%, var(--a1) 140%);
            -webkit-background-clip: text;
            background-clip: text;
            color: transparent;
            font-variant-numeric: tabular-nums;
            line-height: 1.2;
        }

        .kpi-sub,
        .kpi-sub-warn {
            font-size: 0.8rem;
            font-weight: 600;
            display: flex;
            align-items: center;
            gap: 6px;
        }

        .kpi-sub { color: #047857; }
        .kpi-sub-warn { color: #b45309; }

        .kpi-sub::before,
        .kpi-sub-warn::before {
            content: "";
            width: 7px;
            height: 7px;
            border-radius: 50%;
            flex: 0 0 auto;
        }

        .kpi-sub::before { background: linear-gradient(135deg, #10b981, #0ea5e9); }
        .kpi-sub-warn::before { background: linear-gradient(135deg, #f59e0b, #f43f5e); }

        /* Kotak diagnosa dan kartu panduan */
        .diag-box {
            border-radius: 20px;
            padding: 1.35rem 1.5rem;
            border: 1px solid rgba(255, 255, 255, 0.95);
            box-shadow: 0 14px 32px -14px rgba(15, 23, 42, 0.18);
            margin-bottom: 1rem;
            backdrop-filter: blur(10px);
            transition: transform 0.25s ease, box-shadow 0.25s ease;
            animation: cvRise 0.6s cubic-bezier(0.22, 1, 0.36, 1) both;
            position: relative;
            overflow: hidden;
        }

        .diag-box::after {
            content: "";
            position: absolute;
            right: -40px;
            top: -40px;
            width: 140px;
            height: 140px;
            border-radius: 50%;
            background: radial-gradient(circle, rgba(99, 102, 241, 0.14), transparent 68%);
            pointer-events: none;
        }

        .diag-box:hover {
            transform: translateY(-4px);
            box-shadow: 0 22px 44px -16px rgba(15, 23, 42, 0.22);
        }

        .diag-title {
            font-size: 1.65rem;
            font-weight: 800;
            color: var(--cv-ink);
            margin: 0.25rem 0 0.5rem 0;
            letter-spacing: -0.02em;
        }

        /* Tab */
        .stTabs [data-baseweb="tab-list"] {
            gap: 0.35rem;
            background: rgba(255, 255, 255, 0.75);
            border: 1px solid rgba(255, 255, 255, 0.95);
            padding: 0.38rem;
            border-radius: 16px;
            box-shadow: 0 10px 26px -12px rgba(15, 23, 42, 0.16);
            backdrop-filter: blur(10px);
            margin-bottom: 1rem;
        }

        .stTabs [data-baseweb="tab"] {
            height: 2.55rem;
            padding: 0 1rem;
            border-radius: 12px;
            font-weight: 700;
            font-size: 0.88rem;
            color: #475569;
            transition: background 0.25s ease, color 0.25s ease, transform 0.25s ease;
        }

        .stTabs [data-baseweb="tab"]:hover {
            background: rgba(16, 185, 129, 0.10);
            color: #047857;
            transform: translateY(-1px);
        }

        .stTabs [data-baseweb="tab"][aria-selected="true"] {
            background: linear-gradient(135deg, #10b981 0%, #0ea5e9 55%, #6366f1 100%);
            background-size: 200% auto;
            color: #ffffff !important;
            box-shadow: 0 10px 22px -6px rgba(14, 165, 233, 0.45);
            animation: cvShine 6s linear infinite;
        }

        .stTabs [data-baseweb="tab-highlight"] { display: none; }

        /* Tombol */
        .stButton > button {
            border-radius: 14px;
            font-weight: 700;
            letter-spacing: 0.01em;
            transition: transform 0.2s ease, box-shadow 0.2s ease, filter 0.2s ease;
        }

        .stButton > button[kind="primary"] {
            background: linear-gradient(120deg, #10b981 0%, #0ea5e9 50%, #6366f1 100%);
            background-size: 200% auto;
            border: none;
            color: #ffffff;
            box-shadow: 0 12px 26px -8px rgba(14, 165, 233, 0.55);
        }

        .stButton > button[kind="primary"]:hover {
            transform: translateY(-2px);
            background-position: 100% 50%;
            box-shadow: 0 18px 32px -8px rgba(99, 102, 241, 0.55);
            filter: brightness(1.04);
        }

        .stButton > button[kind="primary"]:active { transform: translateY(0); }

        /* Uploader */
        [data-testid="stFileUploaderDropzone"] {
            border-radius: 20px;
            border: 1.5px dashed rgba(14, 165, 233, 0.55);
            background: linear-gradient(135deg, rgba(236, 253, 245, 0.85) 0%, rgba(255, 255, 255, 0.9) 45%, rgba(237, 233, 254, 0.85) 100%);
            padding: 1.4rem 1.6rem;
            transition: border-color 0.25s ease, box-shadow 0.25s ease, transform 0.25s ease;
        }

        [data-testid="stFileUploaderDropzone"]:hover {
            border-color: #6366f1;
            box-shadow: 0 18px 36px -14px rgba(99, 102, 241, 0.35);
            transform: translateY(-2px);
        }

        /* Sidebar */
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, rgba(236, 253, 245, 0.92) 0%, rgba(239, 246, 255, 0.92) 50%, rgba(245, 243, 255, 0.92) 100%);
            border-right: 1px solid rgba(255, 255, 255, 0.95);
            backdrop-filter: blur(14px);
        }

        [data-testid="stSidebar"] h3,
        [data-testid="stSidebar"] h4 {
            color: var(--cv-ink);
            letter-spacing: -0.01em;
        }

        [data-testid="stSidebar"] .stButton > button {
            background: rgba(255, 255, 255, 0.9);
            border: 1px solid rgba(244, 63, 94, 0.3);
            color: #e11d48;
        }

        [data-testid="stSidebar"] .stButton > button:hover {
            background: #fff1f2;
            border-color: rgba(244, 63, 94, 0.55);
            box-shadow: 0 10px 20px -8px rgba(244, 63, 94, 0.35);
            transform: translateY(-1px);
        }

        /* Gambar */
        [data-testid="stImage"] img {
            border-radius: 18px;
            border: 2px solid rgba(255, 255, 255, 0.95);
            box-shadow: 0 16px 34px -14px rgba(15, 23, 42, 0.28);
            transition: transform 0.3s ease, box-shadow 0.3s ease;
        }

        [data-testid="stImage"] img:hover {
            transform: scale(1.015);
            box-shadow: 0 22px 44px -16px rgba(99, 102, 241, 0.35);
        }

        /* Tampilan kosong */
        .cv-empty {
            background: linear-gradient(135deg, rgba(255, 255, 255, 0.88) 0%, rgba(236, 253, 245, 0.8) 50%, rgba(224, 242, 254, 0.8) 100%);
            border: 1.5px dashed rgba(16, 185, 129, 0.5);
            border-radius: 22px;
            padding: 2.5rem 1.5rem;
            text-align: center;
            box-shadow: 0 16px 36px -18px rgba(16, 185, 129, 0.35);
            animation: cvRise 0.6s cubic-bezier(0.22, 1, 0.36, 1) both;
            transition: border-color 0.25s ease, transform 0.25s ease, box-shadow 0.25s ease;
        }

        .cv-empty:hover {
            border-color: #6366f1;
            transform: translateY(-3px);
            box-shadow: 0 20px 42px -18px rgba(99, 102, 241, 0.35);
        }

        .cv-empty-icon {
            font-size: 2.5rem;
            margin-bottom: 0.5rem;
            display: inline-block;
            animation: cvFloat 5s ease-in-out infinite;
        }

        @keyframes cvFloat {
            0%, 100% { transform: translateY(0) rotate(-4deg); }
            50% { transform: translateY(-8px) rotate(4deg); }
        }

        .cv-empty-title {
            font-weight: 800;
            font-size: 1.05rem;
            color: var(--cv-ink);
        }

        .cv-empty-sub {
            color: var(--cv-muted);
            font-size: 0.9rem;
            margin-top: 0.3rem;
        }

        .cv-footer {
            text-align: center;
            color: #7c8aa0;
            font-size: 0.78rem;
            padding: 1.8rem 0 0.5rem 0;
            letter-spacing: 0.02em;
            font-weight: 600;
        }

        @media (max-width: 900px) {
            .cv-hero { padding: 1.5rem 1.3rem; }
            .cv-hero::after { font-size: 4.8rem; right: 0.5rem; }
            .stTabs [data-baseweb="tab"] { padding: 0 0.65rem; font-size: 0.8rem; }
        }

        @media (prefers-reduced-motion: reduce) {
            * { animation: none !important; transition: none !important; }
        }
    
</style>
    """,
    unsafe_allow_html=True,
)

# --- JavaScript kecil untuk interaksi UI (animasi angka KPI) ---
st_html(
    """
    <script>
    (function () {
        try {
            var doc = window.parent.document;
            var win = window.parent;
            var reduced = win.matchMedia && win.matchMedia('(prefers-reduced-motion: reduce)').matches;

            function formatNum(v, dec, thousands) {
                var parts = v.toFixed(dec).split('.');
                if (thousands) {
                    parts[0] = parts[0].replace(/\\B(?=(\\d{3})+(?!\\d))/g, '.');
                }
                return parts.join(',');
            }

            function runCounter(el) {
                var target = parseFloat(el.getAttribute('data-count'));
                var dec = parseInt(el.getAttribute('data-decimals') || '0', 10);
                var suffix = el.getAttribute('data-suffix') || '';
                var thousands = el.getAttribute('data-thousands') === '1';
                if (isNaN(target)) { return; }
                if (reduced) {
                    el.textContent = formatNum(target, dec, thousands) + suffix;
                    return;
                }
                var start = null;
                var dur = 1300;
                function step(ts) {
                    if (!start) { start = ts; }
                    var p = Math.min((ts - start) / dur, 1);
                    var e = 1 - Math.pow(1 - p, 3);
                    el.textContent = formatNum(target * e, dec, thousands) + suffix;
                    if (p < 1) {
                        win.requestAnimationFrame(step);
                    } else {
                        el.textContent = formatNum(target, dec, thousands) + suffix;
                    }
                }
                win.requestAnimationFrame(step);
            }

            function enhance() {
                var cards = doc.querySelectorAll('.kpi-card');
                cards.forEach(function (c, i) {
                    c.style.animationDelay = (i * 90) + 'ms';
                });
                doc.querySelectorAll('.kpi-value[data-count]').forEach(function (el) {
                    if (el.dataset.cvAnimated === '1') { return; }
                    el.dataset.cvAnimated = '1';
                    runCounter(el);
                });
                doc.querySelectorAll('.diag-box').forEach(function (d, i) {
                    if (d.dataset.cvReady === '1') { return; }
                    d.dataset.cvReady = '1';
                    d.style.animationDelay = Math.min(i * 70, 420) + 'ms';
                });
            }

            enhance();
            var timer = null;
            var obs = new win.MutationObserver(function () {
                if (timer) { return; }
                timer = win.setTimeout(function () { timer = null; enhance(); }, 120);
            });
            obs.observe(doc.body, { childList: true, subtree: true });
        } catch (e) {}
    })();
    </script>
    """,
    height=0,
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
        font=dict(family="Plus Jakarta Sans, sans-serif", color="#334155"),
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
        <div class="cv-pill">EFFICIENTNET-B0 • CLAHE LAB (L*) • 5 KELAS DAUN JAGUNG</div>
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
            <div class="kpi-chip">🎯</div>
            <div class="kpi-label">Test Accuracy — Original</div>
            <div class="kpi-value" data-count="98.00" data-decimals="2" data-suffix="%">98,00%</div>
            <div class="kpi-sub">F1 Macro: 98,00% • AUC: 0,9963</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with k2:
    st.markdown(
        """
        <div class="kpi-card kpi-b">
            <div class="kpi-chip">🔆</div>
            <div class="kpi-label">Test Accuracy — CLAHE LAB</div>
            <div class="kpi-value" data-count="96.67" data-decimals="2" data-suffix="%">96,67%</div>
            <div class="kpi-sub-warn">Selisih -1,33 pp vs Original</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with k3:
    st.markdown(
        """
        <div class="kpi-card kpi-c">
            <div class="kpi-chip">🗂️</div>
            <div class="kpi-label">Dataset & Split</div>
            <div class="kpi-value" data-count="2994" data-decimals="0" data-thousands="1" data-suffix=" Citra">2.994 Citra</div>
            <div class="kpi-sub">450 Citra Uji (90 / Kelas)</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with k4:
    st.markdown(
        """
        <div class="kpi-card kpi-d">
            <div class="kpi-chip">⚙️</div>
            <div class="kpi-label">Konfigurasi Pelatihan</div>
            <div class="kpi-value" data-count="20" data-decimals="0" data-suffix=" Epoch">20 Epoch</div>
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
            <div class="cv-empty">
                <div class="cv-empty-icon">🍃</div>
                <div class="cv-empty-title">Belum ada citra daun jagung yang diunggah</div>
                <div class="cv-empty-sub">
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
        font=dict(family="Plus Jakarta Sans, sans-serif", color="#334155"),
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

st.markdown('<div class="cv-footer">CornVision AI Studio • EfficientNet-B0 • CLAHE LAB (L*)</div>', unsafe_allow_html=True)
