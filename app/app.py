"""
AI Based Plant Nutrients Deficiency Detection
Data Mining & Knowledge Discovery (KDD) Subject Presentation Platform
Department of Computer Science, University of Narowal (BSCS Semester 5)

Includes:
- Guest & Account Authentication (PBKDF2-SHA256)
- Live Hybrid Inference: MobileNetV2 Deep CNN + 5 Classical Data Mining Classifiers
- KDD Tab 1: Live Prediction, Feature Extraction, Grad-CAM XAI & Anomaly Score
- KDD Tab 2: Dataset Explorer (3,884 Records x 17 Attributes), Deduplication & Correlation
- KDD Tab 3: Supervised Classification Benchmark, Confusion Matrices & CART IF-THEN Rules
- KDD Tab 4: PCA 2D Projection, K-Means Clustering (Elbow & Purity), Association Rules & Isolation Forest
"""

import sys
from pathlib import Path
import base64
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
from PIL import Image

# Ensure project root is in python path
FILE_PATH = Path(__file__).resolve()
ROOT_DIR = FILE_PATH.parent if (FILE_PATH.parent / "src").exists() else FILE_PATH.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.inference import NutrientDeficiencyPredictor
from src.auth import authenticate_user, register_user, reset_password
from src.data_mining import (
    FEATURE_COLUMNS,
    load_tabular_dataset,
    load_cnn_benchmark,
    train_and_evaluate_dm_suite,
    run_kmeans_analysis,
    mine_association_rules,
    mine_single_image_profile,
)

UON_LOGO_PATH = ROOT_DIR / "app" / "assets" / "uon_logo.png"


def get_base64_image(image_path: Path) -> str:
    """Reads and encodes an image file to a base64 string for direct HTML embedding."""
    if image_path.exists():
        with open(image_path, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")
    return ""


ICONS = {
    "leaf": '<svg class="icon" viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M11 20A7 7 0 0 1 9.8 6.1C15.5 5 17 4.48 19 2c1 2 2 4.18 2 8 0 5.5-4.78 10-10 10Z"/><path d="M2 21c0-3 1.85-5.36 5.08-6C9.5 14.52 12 13 13 12"/></svg>',
    "check_circle": '<svg class="icon" viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><path d="m9 12 2 2 4-4"/></svg>',
    "alert_triangle": '<svg class="icon" viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3Z"/><line x1="12" x2="12" y1="9" y2="13"/><line x1="12" x2="12.01" y1="17" y2="17"/></svg>',
    "microscope": '<svg class="icon" viewBox="0 0 24 24" width="19" height="19" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M6 18h8"/><path d="M3 22h18"/><path d="m14 22 .75-3.01"/><path d="M10 22v-3"/><path d="M9 13.5 15.5 7"/><path d="m17 4.5 1.5 1.5"/><path d="m13 1.5 6 6"/><path d="m10 9-2.5 2.5"/><path d="m7.5 11.5-3 3a2.12 2.12 0 0 0 3 3l3-3"/></svg>',
    "scan": '<svg class="icon" viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 7V5a2 2 0 0 1 2-2h2"/><path d="M17 3h2a2 2 0 0 1 2 2v2"/><path d="M21 17v2a2 2 0 0 1-2 2h-2"/><path d="M7 21H5a2 2 0 0 1-2-2v-2"/><circle cx="12" cy="12" r="3"/><path d="m16 16-.9-.9"/></svg>',
    "clipboard": '<svg class="icon" viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect width="8" height="4" x="8" y="2" rx="1" ry="1"/><path d="M16 4h2a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2V6a2 2 0 0 1 2-2h2"/><path d="m9 14 2 2 4-4"/></svg>',
    "bar_chart": '<svg class="icon" viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><line x1="12" x2="12" y1="20" y2="10"/><line x1="18" x2="18" y1="20" y2="4"/><line x1="6" x2="6" y1="20" y2="16"/></svg>',
    "globe": '<svg class="icon" viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><line x1="2" x2="22" y1="12" y2="12"/><path d="M12 2a15.3 15.3 0 0 1 4 10 15.3 15.3 0 0 1-4 10 15.3 15.3 0 0 1-4-10 15.3 15.3 0 0 1 4-10z"/></svg>',
    "layers": '<svg class="icon" viewBox="0 0 24 24" width="17" height="17" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polygon points="12 2 2 7 12 12 22 7 12 2"/><polyline points="2 17 12 22 22 17"/><polyline points="2 12 12 17 22 12"/></svg>',
    "cpu": '<svg class="icon" viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect width="16" height="16" x="4" y="4" rx="2"/><rect width="6" height="6" x="9" y="9" rx="1"/><path d="M15 2v2"/><path d="M15 20v2"/><path d="M2 15h2"/><path d="M2 9h2"/><path d="M20 15h2"/><path d="M20 9h2"/><path d="M9 2v2"/><path d="M9 20v2"/></svg>',
    "upload": '<svg class="icon" viewBox="0 0 24 24" width="19" height="19" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="17 8 12 3 7 8"/><line x1="12" x2="12" y1="3" y2="15"/></svg>',
    "upload_large": '<svg class="icon" viewBox="0 0 24 24" width="42" height="42" fill="none" stroke="#94a3b8" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="17 8 12 3 7 8"/><line x1="12" x2="12" y1="3" y2="15"/></svg>',
    "shield": '<svg class="icon" viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/></svg>',
    "log_out": '<svg class="icon" viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M9 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h4"/><polyline points="16 17 21 12 16 7"/><line x1="21" x2="9" y1="12" y2="12"/></svg>',
    "user": '<svg class="icon" viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M19 21v-2a4 4 0 0 0-4-4H9a4 4 0 0 0-4 4v2"/><circle cx="12" cy="7" r="4"/></svg>',
    "database": '<svg class="icon" viewBox="0 0 24 24" width="17" height="17" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M3 5v14c0 1.66 4 3 9 3s9-1.34 9-3V5"/><path d="M3 12c0 1.66 4 3 9 3s9-1.34 9-3"/></svg>',
}

st.set_page_config(
    page_title="AI Based Plant Nutrients Deficiency Detection | Data Mining",
    page_icon=str(UON_LOGO_PATH) if UON_LOGO_PATH.exists() else "🌱",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Executive Deep Navy & Oceanic Teal Theme CSS
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@500;600;700;800&family=Inter:wght@400;500;600;700&family=Noto+Nastaliq+Urdu:wght@400;700&display=swap');

    :root {
        --primary: #0d9488;
        --primary-dark: #0f766e;
        --primary-soft: #f0fdfa;
        --primary-border: #99f6e4;
        --accent-blue: #0284c7;
        --bg-page: #f3f6fa;
        --bg-surface: #ffffff;
        --text-main: #0f172a;
        --text-muted: #64748b;
        --border-subtle: #e2e8f0;
    }

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        color: var(--text-main);
    }

    h1, h2, h3, h4, .hero-heading, .clean-dept-name, .metric-tile-val, .diag-title {
        font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
    }

    .stApp {
        background-color: var(--bg-page);
        background-image:
            radial-gradient(circle at 8% 0%, rgba(13, 148, 136, 0.08) 0%, transparent 42%),
            radial-gradient(circle at 92% 6%, rgba(2, 132, 199, 0.08) 0%, transparent 40%);
    }

    #MainMenu, footer, [data-testid="stDecoration"],
    .stAppDeployButton, [data-testid="stToolbarActions"], [data-testid="stToolbarActionButton"] {
        display: none !important;
        visibility: hidden !important;
    }

    [data-testid="stToolbar"], header[data-testid="stHeader"] {
        background: transparent !important;
        pointer-events: none !important;
        z-index: 99999 !important;
    }

    header[data-testid="stHeader"] button,
    header[data-testid="stHeader"] [data-testid="stExpandSidebarButton"],
    header[data-testid="stHeader"] [data-testid="stSidebarCollapsedControl"] {
        pointer-events: auto !important;
    }

    /* Top-Left Floating Hamburger Toggle */
    button[data-testid="stExpandSidebarButton"],
    [data-testid="stSidebarCollapsedControl"],
    [data-testid="collapsedControl"] {
        position: fixed !important;
        top: 12px !important;
        left: 14px !important;
        z-index: 9999999 !important;
        display: flex !important;
        align-items: center !important;
        justify-content: center !important;
        visibility: visible !important;
        opacity: 1 !important;
        pointer-events: auto !important;
    }

    button[data-testid="stExpandSidebarButton"],
    [data-testid="stSidebarCollapsedControl"] button,
    [data-testid="collapsedControl"] button {
        width: 40px !important;
        height: 40px !important;
        min-width: 40px !important;
        padding: 0 !important;
        background: rgba(255, 255, 255, 0.96) !important;
        backdrop-filter: blur(8px) !important;
        color: #0f172a !important;
        border: 1px solid #cbd5e1 !important;
        border-radius: 11px !important;
        box-shadow: 0 4px 12px rgba(15, 23, 42, 0.1) !important;
        cursor: pointer !important;
        transition: all 0.2s cubic-bezier(0.4, 0, 0.2, 1) !important;
        pointer-events: auto !important;
        visibility: visible !important;
    }

    button[data-testid="stExpandSidebarButton"]:hover,
    [data-testid="stSidebarCollapsedControl"] button:hover,
    [data-testid="collapsedControl"] button:hover {
        background: #f0fdfa !important;
        border-color: #0d9488 !important;
        box-shadow: 0 6px 16px rgba(13, 148, 136, 0.2) !important;
        transform: translateY(-1px) !important;
    }

    button[data-testid="stExpandSidebarButton"] > *,
    button[data-testid="stExpandSidebarButton"] svg,
    [data-testid="stSidebarCollapsedControl"] button svg,
    [data-testid="collapsedControl"] button svg {
        display: none !important;
    }

    button[data-testid="stExpandSidebarButton"]::before,
    [data-testid="stSidebarCollapsedControl"] button::before,
    [data-testid="collapsedControl"] button::before {
        content: "" !important;
        display: block !important;
        width: 17px !important;
        height: 2px !important;
        background-color: #0f172a !important;
        border-radius: 2px !important;
        box-shadow: 0 -5.5px 0 #0f172a, 0 5.5px 0 #0f172a !important;
    }

    [data-testid="stSidebarCollapseButton"] {
        display: block !important;
        visibility: visible !important;
        opacity: 1 !important;
        pointer-events: auto !important;
    }

    [data-testid="stSidebarCollapseButton"] button,
    section[data-testid="stSidebar"] button[kind="header"],
    section[data-testid="stSidebar"] button[aria-label="Collapse sidebar"] {
        display: flex !important;
        align-items: center !important;
        justify-content: center !important;
        width: 34px !important;
        height: 34px !important;
        background: #ffffff !important;
        color: #0f172a !important;
        border: 1px solid #e2e8f0 !important;
        border-radius: 9px !important;
        cursor: pointer !important;
        pointer-events: auto !important;
    }

    section[data-testid="stSidebar"] {
        background-color: #ffffff !important;
        border-right: 1px solid #e2e8f0 !important;
    }

    .block-container {
        padding-top: 3.35rem !important;
        padding-bottom: 2.5rem !important;
        max-width: 1260px !important;
    }

    /* Constrain uploaded leaf & Grad-CAM images */
    [data-testid="stImage"] {
        display: flex !important;
        flex-direction: column !important;
        align-items: center !important;
    }
    [data-testid="stImage"] img {
        max-height: 300px !important;
        width: auto !important;
        max-width: 100% !important;
        object-fit: contain !important;
        border-radius: 12px !important;
        border: 1px solid #e2e8f0 !important;
        background: #f8fafc !important;
        box-shadow: 0 4px 12px rgba(15, 23, 42, 0.06) !important;
    }

    /* Elevated White Card Container */
    [data-testid="stVerticalBlockBorderWrapper"] {
        background: #ffffff !important;
        border-radius: 18px !important;
        border: 1px solid rgba(203, 213, 225, 0.85) !important;
        border-top: 3px solid #0d9488 !important;
        box-shadow: 0 10px 30px -10px rgba(15, 23, 42, 0.08), 0 2px 6px rgba(15, 23, 42, 0.03) !important;
        padding: 0.75rem 0.9rem !important;
    }

    /* Styled Tabs for KDD Presentation */
    div[data-baseweb="tab-list"] {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 14px;
        padding: 6px;
        gap: 6px !important;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
        margin-bottom: 1.25rem;
        overflow-x: auto !important;
        flex-wrap: nowrap !important;
    }
    div[data-baseweb="tab"] {
        border-radius: 10px !important;
        padding: 8px 16px !important;
        font-weight: 600 !important;
        font-size: 0.86rem !important;
        color: #475569 !important;
        white-space: nowrap !important;
    }
    div[data-baseweb="tab"][aria-selected="true"] {
        background: linear-gradient(135deg, #0f766e 0%, #0d9488 100%) !important;
        color: #ffffff !important;
        box-shadow: 0 4px 12px rgba(13, 148, 136, 0.25) !important;
    }
    div[data-baseweb="tab-highlight"] {
        display: none !important;
    }

    /* Progress Bars */
    [data-testid="stProgress"] > div > div > div > div {
        background: linear-gradient(90deg, #0d9488 0%, #0284c7 100%) !important;
        border-radius: 9999px !important;
    }

    /* File Uploader Polish */
    [data-testid="stFileUploaderDropzone"] {
        background: #ffffff !important;
        border: 1.5px dashed #cbd5e1 !important;
        border-radius: 14px !important;
        transition: all 0.2s ease !important;
    }
    [data-testid="stFileUploaderDropzone"]:hover {
        border-color: #0d9488 !important;
        background: #f0fdfa !important;
    }

    .icon {
        display: inline-block;
        vertical-align: middle;
        flex-shrink: 0;
    }

    /* Executive Deep Navy Header Bar */
    .clean-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        background: linear-gradient(135deg, #0b132b 0%, #162a45 52%, #0f4c5c 100%);
        border: 1px solid rgba(94, 234, 212, 0.22);
        border-radius: 18px;
        padding: 1.05rem 1.55rem;
        margin-bottom: 1.5rem;
        box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.12), 0 16px 34px -10px rgba(11, 19, 43, 0.38);
        flex-wrap: wrap;
        gap: 12px;
    }
    .clean-brand-left {
        display: flex;
        align-items: center;
        gap: 15px;
    }
    .clean-uon-logo {
        height: 52px;
        width: auto;
        object-fit: contain;
        background: #ffffff;
        padding: 4px;
        border-radius: 11px;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.24);
    }
    .stMarkdown .clean-header h2.clean-dept-name,
    .clean-header .clean-dept-name {
        margin: 0 !important;
        padding: 0 !important;
        font-size: 1.28rem !important;
        font-weight: 800 !important;
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
        letter-spacing: -0.02em !important;
        line-height: 1.2 !important;
    }
    .stMarkdown .clean-header p.clean-uni-name,
    .clean-header .clean-uni-name {
        margin: 3px 0 0 0 !important;
        font-size: 0.88rem !important;
        font-weight: 600 !important;
        color: #5eead4 !important;
        letter-spacing: 0.01em !important;
    }
    .clean-header-right {
        display: flex;
        align-items: center;
        gap: 10px;
    }
    .clean-pill {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        background: rgba(255, 255, 255, 0.12);
        backdrop-filter: blur(8px);
        color: #f8fafc;
        border: 1px solid rgba(255, 255, 255, 0.22);
        padding: 6px 14px;
        border-radius: 9999px;
        font-size: 0.8rem;
        font-weight: 600;
    }
    .clean-logout-btn {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        background: rgba(255, 255, 255, 0.95);
        color: #0f172a !important;
        text-decoration: none !important;
        border: 1px solid transparent;
        padding: 6px 14px;
        border-radius: 9999px;
        font-size: 0.8rem;
        font-weight: 700;
        transition: all 0.2s ease;
    }
    .clean-logout-btn:hover {
        background: #ffe4e6;
        color: #be123c !important;
        transform: translateY(-1px);
    }

    /* Landing Typography & Cards */
    .hero-tag {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        background: #f0fdfa;
        color: #0f766e;
        border: 1px solid #99f6e4;
        padding: 5px 14px;
        border-radius: 9999px;
        font-size: 0.76rem;
        font-weight: 700;
        margin-bottom: 1rem;
        letter-spacing: 0.02em;
    }
    .hero-dot {
        width: 7px;
        height: 7px;
        border-radius: 50%;
        background: #0d9488;
        box-shadow: 0 0 8px rgba(13, 148, 136, 0.6);
    }
    .hero-heading {
        font-size: 2.42rem;
        font-weight: 800;
        color: #0f172a;
        line-height: 1.15;
        letter-spacing: -0.035em;
        margin: 0 0 1rem 0;
    }
    .hero-heading-accent {
        background: linear-gradient(120deg, #0f766e 0%, #0284c7 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .hero-subtext {
        font-size: 0.98rem;
        color: #475569;
        line-height: 1.65;
        margin-bottom: 1.5rem;
    }
    .clean-feature-stack {
        display: flex;
        flex-direction: column;
        gap: 12px;
        margin-bottom: 1.5rem;
    }
    .clean-feature-card {
        display: flex;
        align-items: flex-start;
        gap: 13px;
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 14px;
        padding: 14px 16px;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.03);
        transition: transform 0.2s ease, box-shadow 0.2s ease, border-color 0.2s ease;
    }
    .clean-feature-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 20px rgba(15, 23, 42, 0.06);
        border-color: #99f6e4;
    }
    .clean-feature-icon {
        width: 38px;
        height: 38px;
        border-radius: 10px;
        background: linear-gradient(135deg, #f0fdfa 0%, #e0f2fe 100%);
        color: #0f766e;
        border: 1px solid #ccfbf1;
        display: flex;
        align-items: center;
        justify-content: center;
        flex-shrink: 0;
    }
    .clean-feature-card h4 {
        margin: 0 0 3px 0;
        font-size: 0.92rem;
        font-weight: 700;
        color: #0f172a;
    }
    .clean-feature-card p {
        margin: 0;
        font-size: 0.81rem;
        color: #64748b;
        line-height: 1.48;
    }

    /* Metric Tiles */
    .metric-strip {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 14px;
        margin-bottom: 1.4rem;
    }
    .metric-tile {
        position: relative;
        overflow: hidden;
        background: #ffffff;
        border: 1px solid rgba(203, 213, 225, 0.85);
        border-radius: 15px;
        padding: 15px 17px;
        box-shadow: 0 4px 16px -4px rgba(15, 23, 42, 0.05);
        transition: transform 0.2s ease, box-shadow 0.2s ease, border-color 0.2s ease;
    }
    .metric-tile::before {
        content: "";
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        height: 3.5px;
        background: linear-gradient(90deg, #0d9488 0%, #0284c7 100%);
    }
    .metric-tile:hover {
        transform: translateY(-2px);
        box-shadow: 0 10px 24px -6px rgba(13, 148, 136, 0.14);
        border-color: #99f6e4;
    }
    .metric-tile-label {
        font-size: 0.69rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #64748b;
        display: block;
    }
    .metric-tile-val {
        font-size: 1.38rem;
        font-weight: 800;
        color: #0f172a;
        display: block;
        margin-top: 3px;
        font-variant-numeric: tabular-nums;
    }
    .metric-tile-sub {
        font-size: 0.72rem;
        color: #0f766e;
        font-weight: 600;
    }

    .auth-divider {
        display: flex;
        align-items: center;
        text-align: center;
        color: #94a3b8;
        font-size: 0.71rem;
        font-weight: 700;
        letter-spacing: 0.06em;
        margin: 1rem 0;
    }
    .auth-divider::before,
    .auth-divider::after {
        content: "";
        flex: 1;
        border-bottom: 1px solid #e2e8f0;
    }
    .auth-divider::before { margin-right: 10px; }
    .auth-divider::after { margin-left: 10px; }

    .panel-title {
        display: flex;
        align-items: center;
        gap: 9px;
        font-size: 1.08rem;
        font-weight: 800;
        color: #0f172a;
        margin-bottom: 0.85rem;
    }
    .panel-title svg { color: #0d9488; }

    .sub-heading {
        display: flex;
        align-items: center;
        gap: 8px;
        font-size: 0.96rem;
        font-weight: 700;
        color: #0f172a;
        margin: 1.15rem 0 0.6rem 0;
    }
    .sub-heading svg { color: #0d9488; }

    .diag-banner {
        border-radius: 14px;
        padding: 18px 22px;
        margin-bottom: 16px;
        color: #ffffff;
        box-shadow: 0 10px 24px -6px rgba(15, 23, 42, 0.18);
    }
    .diag-healthy {
        background: linear-gradient(135deg, #0f766e 0%, #0d9488 100%);
    }
    .diag-deficiency {
        background: linear-gradient(135deg, #9f1239 0%, #e11d48 100%);
    }
    .diag-banner-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 10px;
    }
    .stMarkdown .diag-banner h2.diag-title,
    .diag-banner .diag-title {
        font-size: 1.38rem !important;
        font-weight: 800 !important;
        margin: 3px 0 0 0 !important;
        padding: 0 !important;
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
        display: flex !important;
        align-items: center !important;
        gap: 9px !important;
    }
    .diag-conf-pill {
        background: rgba(255, 255, 255, 0.2);
        backdrop-filter: blur(8px);
        color: #ffffff;
        padding: 6px 14px;
        border-radius: 9999px;
        font-weight: 700;
        font-size: 0.86rem;
        border: 1px solid rgba(255, 255, 255, 0.3);
    }

    .warn-box {
        background: #fffbeb;
        border: 1px solid #fde68a;
        border-left: 4px solid #f59e0b;
        padding: 12px 15px;
        border-radius: 11px;
        margin-bottom: 14px;
        color: #92400e;
        font-size: 0.86rem;
        display: flex;
        align-items: flex-start;
        gap: 10px;
    }

    .note-box {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-left: 4px solid #0284c7;
        padding: 12px 15px;
        border-radius: 11px;
        font-size: 0.8rem;
        color: #475569;
        margin-top: 1rem;
        display: flex;
        align-items: flex-start;
        gap: 10px;
    }

    .stButton > button {
        border-radius: 10px !important;
        min-height: 42px !important;
        font-weight: 600 !important;
        font-size: 0.86rem !important;
        border-color: #cbd5e1 !important;
        transition: all 0.2s cubic-bezier(0.4, 0, 0.2, 1) !important;
    }
    .stButton > button:hover {
        border-color: #0d9488 !important;
        color: #0f766e !important;
        transform: translateY(-1px) !important;
    }
    .stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #0f766e 0%, #0d9488 100%) !important;
        border: none !important;
        color: #ffffff !important;
        box-shadow: 0 6px 16px -3px rgba(13, 148, 136, 0.35) !important;
    }
    .stButton > button[kind="primary"]:hover {
        background: linear-gradient(135deg, #115e59 0%, #0f766e 100%) !important;
        color: #ffffff !important;
        box-shadow: 0 8px 20px -3px rgba(13, 148, 136, 0.45) !important;
    }

    .simple-footer {
        margin-top: 2.5rem;
        padding: 1.15rem 1.4rem;
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 14px;
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 12px;
        font-size: 0.82rem;
        color: #64748b;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.03);
    }

    .sidebar-section-lbl {
        display: flex;
        align-items: center;
        gap: 7px;
        font-size: 0.84rem;
        font-weight: 700;
        color: #334155;
        margin: 0.75rem 0 0.4rem 0;
    }
    .sidebar-section-lbl svg { color: #0d9488; }

    .sidebar-logout-btn {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        gap: 6px;
        width: 100%;
        background: #fff1f2;
        color: #be123c !important;
        text-decoration: none !important;
        padding: 7px 12px;
        border-radius: 8px;
        font-size: 0.8rem;
        font-weight: 600;
        border: 1px solid #fecdd3;
        margin-top: 8px;
    }
    .sidebar-logout-btn:hover { background: #ffe4e6; }

    @media (max-width: 900px) {
        .metric-strip { grid-template-columns: repeat(2, 1fr); }
        .hero-heading { font-size: 1.9rem; }
    }
    @media (max-width: 640px) {
        .block-container { padding-left: 0.75rem !important; padding-right: 0.75rem !important; }
        .clean-header { padding: 0.9rem 1rem; }
        .hero-heading { font-size: 1.6rem; }
        .metric-strip { grid-template-columns: repeat(2, 1fr); gap: 8px; }
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def get_predictor():
    """Cached deep learning predictor instance."""
    return NutrientDeficiencyPredictor()


@st.cache_resource
def get_dm_suite():
    """Loads structured foliar dataset and fits all classical Data Mining algorithms once."""
    df = load_tabular_dataset()
    bundle = train_and_evaluate_dm_suite(df)
    cnn_bench = load_cnn_benchmark()
    return df, bundle, cnn_bench


@st.cache_data
def get_kmeans_bundle(_df: pd.DataFrame, _scaler, k: int):
    """Cached K-Means clustering result for a given cluster count k."""
    return run_kmeans_analysis(_df, _scaler, k=k)


def render_top_header(uon_logo_b64: str, right_html: str):
    """Renders the executive Deep Navy header bar with crisp white department title."""
    clean_right = " ".join(line.strip() for line in right_html.splitlines() if line.strip())
    header_html = (
        '<div class="clean-header">'
        '<div class="clean-brand-left">'
        f'<img src="data:image/png;base64,{uon_logo_b64}" class="clean-uon-logo" alt="University of Narowal Logo" />'
        '<div>'
        '<h2 class="clean-dept-name" style="color:#ffffff !important; margin:0;">Department Of Computer Science</h2>'
        '<p class="clean-uni-name" style="color:#5eead4 !important; margin:3px 0 0 0;">University Of Narowal • BSCS Semester 5 (Data Mining)</p>'
        '</div>'
        '</div>'
        f'<div class="clean-header-right">{clean_right}</div>'
        '</div>'
    )
    st.markdown(header_html, unsafe_allow_html=True)


def render_bottom_footer():
    """Renders a clean academic bottom footer."""
    footer_html = (
        '<div class="simple-footer">'
        '<div><b>AI Based Plant Nutrients Deficiency Detection</b> • Data Mining (KDD) Presentation</div>'
        '<div>Department of Computer Science • University of Narowal • Semester 5</div>'
        '</div>'
    )
    st.markdown(footer_html, unsafe_allow_html=True)


# =============================================================
# PUBLIC LANDING & LOGIN PAGE
# =============================================================
def render_landing_page(uon_logo_b64: str):
    """Renders the clean landing page with one-click Guest Login and account access."""
    render_top_header(
        uon_logo_b64,
        '<span class="clean-pill">📊 Data Mining &amp; KDD Platform</span>'
    )

    col_intro, col_auth = st.columns([1.2, 1], gap="large")

    with col_intro:
        intro_html = f"""<div class="hero-tag"><span class="hero-dot"></span><span>Knowledge Discovery in Databases (KDD)</span></div>
<h1 class="hero-heading">AI Based Plant Nutrients <span class="hero-heading-accent">Deficiency Detection</span></h1>
<p class="hero-subtext">An end-to-end Data Mining &amp; Computer Vision pipeline that extracts 17 spectral, color, and texture attributes from leaf imagery—combining Classical Data Mining Classifiers, Clustering, Association Rules, Outlier Detection, and Deep Learning.</p>
<div class="clean-feature-stack">
<div class="clean-feature-card">
<div class="clean-feature-icon">{ICONS['database']}</div>
<div><h4>Structured Feature Mining &amp; Preprocessing</h4><p>Extracts 17 tabular features across 3,884 deduplicated leaf records (SHA-256 audited, zero leakage) for 10 target classes.</p></div>
</div>
<div class="clean-feature-card">
<div class="clean-feature-icon">{ICONS['layers']}</div>
<div><h4>6 Supervised Algorithms + Unsupervised Discovery</h4><p>Benchmarks Decision Tree (CART), Random Forest, KNN, SVM, Naive Bayes &amp; MobileNetV2 alongside PCA, K-Means, Apriori Rules &amp; Isolation Forest.</p></div>
</div>
</div>
<div class="metric-strip">
<div class="metric-tile"><span class="metric-tile-label">Records</span><span class="metric-tile-val">3,884</span><span class="metric-tile-sub">SHA-256 Audited</span></div>
<div class="metric-tile"><span class="metric-tile-label">Features</span><span class="metric-tile-val">17</span><span class="metric-tile-sub">Color &amp; Texture</span></div>
<div class="metric-tile"><span class="metric-tile-label">Algorithms</span><span class="metric-tile-val">6</span><span class="metric-tile-sub">DM + Deep CNN</span></div>
<div class="metric-tile"><span class="metric-tile-label">OOD Filter</span><span class="metric-tile-val">96.0%</span><span class="metric-tile-sub">Isolation Forest</span></div>
</div>"""
        st.markdown(intro_html, unsafe_allow_html=True)

    with col_auth:
        with st.container(border=True):
            st.markdown("""
<h3 style="margin:0 0 4px 0; font-size:1.22rem; font-weight:800; color:#0f172a;">Access Data Mining Workstation</h3>
<p style="margin:0 0 14px 0; font-size:0.84rem; color:#64748b;">Enter directly as a guest for live presentation or sign in.</p>
""", unsafe_allow_html=True)

            if st.button("Continue as Guest (No Login Required)", type="primary", width="stretch", key="guest_login_btn"):
                st.session_state["authenticated"] = True
                st.session_state["user"] = {
                    "username": "guest",
                    "email": "guest@uon.edu.pk",
                    "full_name": "Guest Presenter",
                    "role": "guest"
                }
                st.rerun()

            st.markdown('<div class="auth-divider">OR USE ACCOUNT CREDENTIALS</div>', unsafe_allow_html=True)

            auth_mode = st.radio(
                "Auth Mode",
                ["Sign In", "Create Account", "Forgot Password"],
                horizontal=True,
                label_visibility="collapsed"
            )

            if auth_mode == "Sign In":
                with st.form("form_signin", clear_on_submit=False):
                    username_or_email = st.text_input("Username or Email", placeholder="Enter username or email", value="")
                    password = st.text_input("Password", type="password", placeholder="Enter password", value="")
                    submit_login = st.form_submit_button("Sign In", width="stretch")

                    if submit_login:
                        success, user_data, message = authenticate_user(username_or_email, password)
                        if success:
                            st.session_state["authenticated"] = True
                            st.session_state["user"] = user_data
                            st.rerun()
                        else:
                            st.error(message)

            elif auth_mode == "Create Account":
                with st.form("form_register", clear_on_submit=False):
                    reg_name = st.text_input("Full Name", placeholder="Your full name")
                    reg_username = st.text_input("Username", placeholder="Choose a username")
                    reg_email = st.text_input("Email Address", placeholder="you@example.com")
                    reg_password = st.text_input("Password", type="password", placeholder="Minimum 6 characters")
                    submit_reg = st.form_submit_button("Create Account", width="stretch")

                    if submit_reg:
                        success, message = register_user(reg_username, reg_email, reg_name, reg_password)
                        if success:
                            st.success(message)
                        else:
                            st.error(message)

            elif auth_mode == "Forgot Password":
                with st.form("form_reset", clear_on_submit=False):
                    reset_email = st.text_input("Registered Email", placeholder="you@example.com")
                    new_pwd = st.text_input("New Password", type="password", placeholder="Minimum 6 characters")
                    submit_reset = st.form_submit_button("Update Password", width="stretch")

                    if submit_reset:
                        success, message = reset_password(reset_email, new_pwd)
                        if success:
                            st.success(message)
                        else:
                            st.error(message)

    render_bottom_footer()


# =============================================================
# MAIN DATA MINING PRESENTATION WORKSTATION
# =============================================================
def render_protected_dashboard(uon_logo_b64: str, user: dict):
    """Renders the complete 4-tab Data Mining presentation workstation."""
    predictor = get_predictor()
    df, dm_bundle, cnn_bench = get_dm_suite()
    is_urdu = st.session_state.get("lang_choice", "English") == "اردو (Urdu)"

    # Sidebar Controls
    with st.sidebar:
        st.markdown(f"""
<div style="display:flex; align-items:center; gap:10px; margin-bottom:12px;">
<img src="data:image/png;base64,{uon_logo_b64}" style="height:40px; width:auto; object-fit:contain; border-radius:4px;" alt="UON Logo" />
<div>
<h4 style="margin:0; font-size:0.95rem; font-weight:800; color:#0f172a; line-height:1.2;">Department Of Computer Science</h4>
<p style="margin:2px 0 0 0; font-size:0.76rem; font-weight:700; color:#0f766e;">University Of Narowal</p>
</div>
</div>
""", unsafe_allow_html=True)

        st.markdown(f"""
<div style="background:#f8fafc; border:1px solid #e2e8f0; border-radius:10px; padding:10px 12px; margin-bottom:12px;">
<div style="font-size:0.68rem; text-transform:uppercase; color:#64748b; font-weight:700;">Active Session</div>
<div style="font-size:0.88rem; font-weight:700; color:#0f172a; margin-top:2px;">{user.get('full_name', 'Guest Presenter')}</div>
<div style="font-size:0.74rem; font-weight:600; color:#0f766e;">Group: 1. Zohaib • 2. Sehar • 3. Alisha</div>
<a href="?logout=true" target="_self" class="sidebar-logout-btn">{ICONS['log_out']} <span>{'لاگ آؤٹ' if is_urdu else 'Exit / Switch User'}</span></a>
</div>
""", unsafe_allow_html=True)

        st.divider()

        st.markdown(f'<div class="sidebar-section-lbl">{ICONS["globe"]}<span>Advisory Language</span></div>', unsafe_allow_html=True)
        lang = st.radio("Language", ["English", "اردو (Urdu)"], index=0, key="lang_choice", label_visibility="collapsed")
        is_urdu = lang == "اردو (Urdu)"

        st.markdown(f'<div class="sidebar-section-lbl">{ICONS["layers"]}<span>K-Means Cluster Count (k)</span></div>', unsafe_allow_html=True)
        k_clusters = st.slider("K-Means k", min_value=2, max_value=10, value=5, label_visibility="collapsed")

        st.divider()

        st.markdown(f'<div class="sidebar-section-lbl">{ICONS["cpu"]}<span>KDD Pipeline Status</span></div>', unsafe_allow_html=True)
        st.caption(f"**Tabular Records:** {len(df):,} images")
        st.caption(f"**Mined Features:** {len(FEATURE_COLUMNS)} attributes")
        st.caption(f"**Deep Backbone:** {predictor.architecture.upper() if predictor.is_ready() else 'Offline'}")
        if cnn_bench:
            st.caption(f"**CNN Test Acc:** {cnn_bench.get('test_accuracy', 0):.2f}%")
        top_dm_row = dm_bundle["metrics_df"].iloc[0]
        st.caption(f"**Best Classical DM:** {top_dm_row['Algorithm']} ({top_dm_row['Test Accuracy']}%)")

    km_bundle = get_kmeans_bundle(df, dm_bundle["scaler"], k_clusters)

    # Top Header Bar
    user_label = user.get("full_name", "Guest Presenter")
    logout_lbl = "لاگ آؤٹ" if is_urdu else "Log Out"
    right_header_html = (
        f'<span class="clean-pill">{ICONS["user"]} {user_label}</span>'
        f'<a href="?logout=true" target="_self" class="clean-logout-btn">{ICONS["log_out"]} <span>{logout_lbl}</span></a>'
    )
    render_top_header(uon_logo_b64, right_header_html)

    # Verified Data Mining KPI Strip
    cnn_acc_str = f"{cnn_bench.get('test_accuracy', 70.22):.2f}%" if cnn_bench else "70.22%"
    rf_acc_str = f"{dm_bundle['metrics_df'].iloc[0]['Test Accuracy']:.2f}%"
    st.markdown(
        '<div class="metric-strip">'
        f'<div class="metric-tile"><span class="metric-tile-label">Structured Dataset</span><span class="metric-tile-val">{len(df):,}</span><span class="metric-tile-sub">Train 2,739 • Val 564 • Test 581</span></div>'
        f'<div class="metric-tile"><span class="metric-tile-label">Mined Attributes</span><span class="metric-tile-val">{len(FEATURE_COLUMNS)}</span><span class="metric-tile-sub">Color, Spectral &amp; Texture</span></div>'
        f'<div class="metric-tile"><span class="metric-tile-label">Best Classical DM</span><span class="metric-tile-val">{rf_acc_str}</span><span class="metric-tile-sub">Random Forest (581 Test)</span></div>'
        f'<div class="metric-tile"><span class="metric-tile-label">MobileNetV2 CNN</span><span class="metric-tile-val">{cnn_acc_str}</span><span class="metric-tile-sub">Anomaly Filter: {dm_bundle["outlier_stats"]["non_plant_flagged_rate"]}%</span></div>'
        '</div>',
        unsafe_allow_html=True
    )

    # 4 Clean KDD / Data Mining Presentation Tabs
    tab_live, tab_data, tab_clf, tab_unsup = st.tabs([
        "1. Live Prediction & Feature Mining",
        "2. KDD Data & Preprocessing",
        "3. Classification & Decision Rules",
        "4. Clustering, PCA & Association Rules",
    ])

    # =========================================================
    # TAB 1: LIVE PREDICTION & DATA MINING FEATURE PROFILER
    # =========================================================
    with tab_live:
        col_left, col_right = st.columns([1, 1.35], gap="large")

        with col_left:
            with st.container(border=True):
                st.markdown(
                    f'<div class="panel-title">{ICONS["upload"]}<span>{"پتے کی تصویر فراہم کریں" if is_urdu else "Upload Leaf Image"}</span></div>',
                    unsafe_allow_html=True
                )

                input_mode = st.radio(
                    "Source",
                    ["Upload File", "Camera Capture"],
                    horizontal=True,
                    label_visibility="collapsed"
                )

                image_file = None
                if input_mode == "Upload File":
                    image_file = st.file_uploader("Drop leaf photo here", type=["jpg", "jpeg", "png"])
                else:
                    image_file = st.camera_input("Capture leaf photo")

                st.markdown("**Quick Test Samples (Held-Out Set):**")
                p_col1, p_col2 = st.columns(2)
                p_col3, p_col4 = st.columns(2)

                presets = [
                    (ROOT_DIR / "app/assets/samples/healthy_sample.jpg" if (ROOT_DIR / "app/assets/samples/healthy_sample.jpg").exists() else ROOT_DIR / "data/processed/test/Healthy/Healthy_0000.jpg", "Healthy Leaf"),
                    (ROOT_DIR / "app/assets/samples/nitrogen_sample.jpg" if (ROOT_DIR / "app/assets/samples/nitrogen_sample.jpg").exists() else ROOT_DIR / "data/processed/test/Nitrogen_N/Nitrogen_N_0000.jpg", "Nitrogen (N)"),
                    (ROOT_DIR / "app/assets/samples/potassium_sample.jpg" if (ROOT_DIR / "app/assets/samples/potassium_sample.jpg").exists() else ROOT_DIR / "data/processed/test/Potassium_K/Potassium_K_0000.jpg", "Potassium (K)"),
                    (ROOT_DIR / "app/assets/samples/irrelevant_sample.jpg" if (ROOT_DIR / "app/assets/samples/irrelevant_sample.jpg").exists() else ROOT_DIR / "data/processed/test/Irrelevant_Non_Plant/Irrelevant_Non_Plant_test_0000.jpg", "Non-Plant Outlier"),
                ]

                for idx, (p_path, display_name) in enumerate(presets):
                    target_col = [p_col1, p_col2, p_col3, p_col4][idx]
                    with target_col:
                        if st.button(display_name, key=f"btn_preset_{idx}", width="stretch"):
                            st.session_state["active_sample_path"] = str(p_path)

                if "active_sample_path" in st.session_state and not image_file:
                    sample_p = Path(st.session_state["active_sample_path"])
                    if sample_p.exists():
                        image_file = sample_p

                uploaded_img = None
                is_valid_format = True
                if image_file:
                    try:
                        if hasattr(image_file, "seek"):
                            image_file.seek(0)
                        uploaded_img = Image.open(image_file).convert("RGB")
                        st.image(uploaded_img, caption="Selected Input Image", width="stretch")
                    except Exception:
                        uploaded_img = None
                        is_valid_format = False
                        st.error("Invalid or corrupted image file (JPEG, PNG, or WEBP required).")

        with col_right:
            with st.container(border=True):
                st.markdown(
                    f'<div class="panel-title">{ICONS["microscope"]}<span>Live KDD Prediction &amp; Feature Mining</span></div>',
                    unsafe_allow_html=True
                )

                if image_file and is_valid_format and uploaded_img is not None:
                    # Always mine live 17 Data Mining attributes + unsupervised placement
                    dm_profile = mine_single_image_profile(uploaded_img, dm_bundle, km_bundle["kmeans_model"])

                    if predictor.is_ready():
                        with st.spinner("Running MobileNetV2 + Data Mining Pipeline..."):
                            res = predictor.predict(uploaded_img, generate_cam=True)
                    else:
                        res = {"status": "error"}

                    if res.get("status") == "rejected":
                        rej_msg = res.get("rejection_message_ur" if is_urdu else "rejection_message")
                        st.markdown(
                            f'<div class="warn-box">{ICONS["shield"]}<div><b>Outlier / Non-Plant Input Rejected</b><br>{rej_msg}</div></div>',
                            unsafe_allow_html=True
                        )
                    elif res.get("status") == "success":
                        top_class = res["predicted_class"]
                        confidence = res["confidence"]
                        is_confident = res["is_confident"]
                        guidance = res["guidance"]
                        is_healthy = "healthy" in top_class.lower()

                        hero_cls = "diag-healthy" if is_healthy else "diag-deficiency"
                        status_icon = ICONS["check_circle"] if is_healthy else ICONS["alert_triangle"]
                        class_title = guidance.get("title_ur" if is_urdu else "title", top_class)

                        st.markdown(
                            f'<div class="diag-banner {hero_cls}"><div class="diag-banner-row">'
                            f'<div><span style="font-size:0.72rem; text-transform:uppercase; letter-spacing:0.05em; font-weight:700; opacity:0.9; color:#ffffff;">MobileNetV2 Primary Diagnosis</span>'
                            f'<h2 class="diag-title" style="color:#ffffff !important; margin:3px 0 0 0;">{status_icon} <span>{class_title}</span></h2></div>'
                            f'<div class="diag-conf-pill">Confidence: {confidence:.1%}</div>'
                            '</div></div>',
                            unsafe_allow_html=True
                        )

                        if not is_confident:
                            st.markdown(
                                f'<div class="warn-box">{ICONS["alert_triangle"]}<div><b>Low Confidence / Blur Notice</b><br>Prediction confidence is below 55% or image blur was detected. Verify with Grad-CAM &amp; Classical DM consensus below.</div></div>',
                                unsafe_allow_html=True
                            )

                        # Unsupervised Data Mining Placement & Anomaly Metrics
                        m1, m2, m3 = st.columns(3)
                        m1.metric("K-Means Cluster", f"Cluster #{dm_profile['cluster_id']}")
                        m2.metric("PCA Projection", f"({dm_profile['pca_x']}, {dm_profile['pca_y']})")
                        m3.metric(
                            "Isolation Forest",
                            "Normal Leaf" if dm_profile["is_inlier"] else "Outlier Flagged",
                            delta=f"Score: {dm_profile['anomaly_score']:+.3f}"
                        )

                        # Multi-Classifier Consensus (Classical Data Mining vs Deep Learning)
                        st.markdown(f'<div class="sub-heading">{ICONS["bar_chart"]}<span>Multi-Model Consensus (5 Data Mining Classifiers)</span></div>', unsafe_allow_html=True)
                        st.dataframe(dm_profile["classifier_votes_df"], width="stretch", hide_index=True)

                        # Live 17-Attribute Mined Vector
                        with st.expander("View Live Extracted 17 Tabular Features (Image -> Structured Record)", expanded=False):
                            feat_df = pd.DataFrame([
                                {"Feature": k, "Extracted Value": v}
                                for k, v in dm_profile["features"].items()
                            ])
                            st.dataframe(feat_df, width="stretch", hide_index=True)

                        # Grad-CAM Saliency Map
                        if res.get("gradcam_overlay") is not None:
                            st.markdown(f'<div class="sub-heading">{ICONS["scan"]}<span>Explainable AI: Grad-CAM Saliency Map</span></div>', unsafe_allow_html=True)
                            cam_col1, cam_col2 = st.columns(2)
                            with cam_col1:
                                st.image(uploaded_img, caption="Original Leaf", width="stretch")
                            with cam_col2:
                                st.image(res["gradcam_overlay"], caption="Model Focus Heatmap", width="stretch")

                        # Concise Bilingual Advisory Action Plan
                        with st.expander("Agronomic Action Plan & Fertilizer Prescription (EN / UR)", expanded=False):
                            symptoms_list = guidance.get("symptoms_ur" if is_urdu else "symptoms", [])
                            for sym in symptoms_list:
                                st.markdown(f"• {sym}")
                            st.markdown(f"**Fertilizer:** `{guidance.get('fertilizer_recommendation', 'N/A')}`")
                            st.markdown(f"**Soil Management:** {guidance.get('soil_factors', 'N/A')}")
                            for rem in guidance.get("remedies", []):
                                st.markdown(f"- {rem}")
                    else:
                        # Still show Classical Data Mining profile even if CNN failed
                        st.dataframe(dm_profile["classifier_votes_df"], width="stretch", hide_index=True)

                    # If image was rejected by CNN/HSV gate, still display its Outlier/Feature profile!
                    if res.get("status") == "rejected":
                        st.markdown(f'<div class="sub-heading">{ICONS["database"]}<span>Outlier &amp; Feature Mining Profile</span></div>', unsafe_allow_html=True)
                        o1, o2, o3 = st.columns(3)
                        o1.metric("K-Means Cluster", f"Cluster #{dm_profile['cluster_id']}")
                        o2.metric("Isolation Forest", "Anomaly" if not dm_profile["is_inlier"] else "Inlier", delta=f"{dm_profile['anomaly_score']:+.3f}")
                        o3.metric("Excess Green Index", f"{dm_profile['features']['excess_green_index']:.4f}")
                        st.dataframe(dm_profile["classifier_votes_df"], width="stretch", hide_index=True)
                else:
                    st.markdown(
                        f'<div style="background:#f8fafc; border:1.5px dashed #cbd5e1; border-radius:14px; padding:48px 20px; text-align:center; color:#64748b;">'
                        f'<div style="margin-bottom:10px;">{ICONS["upload_large"]}</div>'
                        '<h4 style="margin:0 0 6px 0; color:#1e293b; font-size:1.05rem;">No Leaf Image Selected</h4>'
                        '<p style="margin:0; font-size:0.86rem;">Upload a leaf image or choose a quick test sample on the left to inspect its Data Mining feature vector, classifier consensus, cluster ID, and Grad-CAM heatmap.</p>'
                        '</div>',
                        unsafe_allow_html=True
                    )

    # =========================================================
    # TAB 2: KDD DATA EXPLORATION & PREPROCESSING
    # =========================================================
    with tab_data:
        with st.container(border=True):
            st.markdown(f'<div class="panel-title">{ICONS["database"]}<span>KDD Stage 1 &amp; 2: Data Collection, Cleaning &amp; Feature Extraction</span></div>', unsafe_allow_html=True)
            st.markdown(
                "Raw foliar photography is transformed into a clean, deduplicated structured dataset of **3,884 records × 17 numerical attributes** "
                "(RGB/HSV statistics, Excess Green Index, Chlorosis %, Necrosis %, Laplacian Sharpness, Sobel Edge Density, and Intensity Entropy)."
            )

            d1, d2, d3, d4 = st.columns(4)
            d1.metric("Total Curated Records", f"{len(df):,}")
            d2.metric("Missing / Null Values", f"{int(df.isnull().sum().sum())}")
            d3.metric("Cross-Split Leakage", "0%", delta="SHA-256 Audited")
            d4.metric("Normalization", "Z-Score", delta="StandardScaler")

            f_col1, f_col2, f_col3 = st.columns([1, 1, 1])
            with f_col1:
                split_filter = st.selectbox("Filter Split", ["All Splits", "train", "val", "test"])
            with f_col2:
                cls_options = ["All Classes"] + sorted(df["target_class"].unique().tolist())
                cls_filter = st.selectbox("Filter Target Class", cls_options)
            with f_col3:
                st.write("")
                st.download_button(
                    "Download Structured CSV (3,884 rows)",
                    data=df.to_csv(index=False).encode("utf-8"),
                    file_name="foliar_data_mining_dataset.csv",
                    mime="text/csv",
                    width="stretch",
                )

            view_df = df.copy()
            if split_filter != "All Splits":
                view_df = view_df[view_df["split"] == split_filter]
            if cls_filter != "All Classes":
                view_df = view_df[view_df["target_class"] == cls_filter]

            st.dataframe(view_df.head(100), width="stretch", hide_index=True)

            with st.expander("Descriptive Statistics Summary (.describe())", expanded=False):
                st.dataframe(view_df[FEATURE_COLUMNS].describe().T.round(3), width="stretch")

        c_left, c_right = st.columns(2, gap="large")
        with c_left:
            with st.container(border=True):
                st.markdown(f'<div class="panel-title">{ICONS["bar_chart"]}<span>Gini Feature Importance (Random Forest)</span></div>', unsafe_allow_html=True)
                imp_df = dm_bundle["feature_importance_df"].head(12).sort_values("Gini Importance", ascending=True)
                fig_imp, ax_imp = plt.subplots(figsize=(6.2, 4.4), dpi=130)
                ax_imp.barh(imp_df["Feature"], imp_df["Gini Importance"], color="#0d9488", edgecolor="#0f766e")
                ax_imp.set_xlabel("Mean Decrease in Impurity (Gini)")
                ax_imp.set_title("Top 12 Predictive Foliar Attributes", fontsize=11, fontweight="bold")
                ax_imp.grid(axis="x", linestyle="--", alpha=0.4)
                plt.tight_layout()
                st.pyplot(fig_imp)
                plt.close(fig_imp)

        with c_right:
            with st.container(border=True):
                st.markdown(f'<div class="panel-title">{ICONS["layers"]}<span>Feature Correlation Matrix (Top 10 Features)</span></div>', unsafe_allow_html=True)
                top10_cols = dm_bundle["feature_importance_df"].head(10)["Feature"].tolist()
                corr = df[top10_cols].corr()
                fig_corr, ax_corr = plt.subplots(figsize=(6.2, 4.4), dpi=130)
                _ = sns.heatmap(corr, cmap="YlGnBu", center=0, annot=False, linewidths=0.4, ax=ax_corr)
                ax_corr.set_title("Pearson Correlation Among Top Attributes", fontsize=11, fontweight="bold")
                plt.xticks(rotation=40, ha="right", fontsize=8)
                plt.yticks(fontsize=8)
                plt.tight_layout()
                st.pyplot(fig_corr)
                plt.close(fig_corr)

    # =========================================================
    # TAB 3: SUPERVISED CLASSIFICATION BENCHMARK & CART RULES
    # =========================================================
    with tab_clf:
        with st.container(border=True):
            st.markdown(f'<div class="panel-title">{ICONS["bar_chart"]}<span>Supervised Classification Benchmark (581 Held-Out Test Records)</span></div>', unsafe_allow_html=True)

            bench_df = dm_bundle["metrics_df"].copy()
            bench_df["Train Time (s)"] = bench_df["Train Time (s)"].map(lambda x: f"{x:.3f}s")
            if cnn_bench:
                cnn_row = pd.DataFrame([{
                    "Algorithm": "MobileNetV2 (Deep CNN)",
                    "Category": "Deep Learning",
                    "Test Accuracy": cnn_bench.get("test_accuracy", 70.22),
                    "Macro Precision": cnn_bench.get("macro_precision", 71.15),
                    "Macro Recall": cnn_bench.get("macro_recall", 71.08),
                    "Macro F1-Score": cnn_bench.get("macro_f1", 70.93),
                    "Train Time (s)": "Pretrained",
                }])
                bench_df = pd.concat([cnn_row, bench_df], ignore_index=True)

            st.dataframe(bench_df, width="stretch", hide_index=True)

            fig_b, ax_b = plt.subplots(figsize=(9.5, 3.6), dpi=130)
            plot_df = bench_df.sort_values("Test Accuracy", ascending=True)
            colors = ["#0f4c5c" if "MobileNetV2" in a else "#0d9488" for a in plot_df["Algorithm"]]
            bars = ax_b.barh(plot_df["Algorithm"], plot_df["Test Accuracy"], color=colors)
            ax_b.set_xlim(0, 100)
            ax_b.set_xlabel("Held-Out Test Accuracy (%)")
            ax_b.set_title("Classical Data Mining Algorithms vs. Deep CNN on Identical 581 Test Leaves", fontsize=11, fontweight="bold")
            ax_b.grid(axis="x", linestyle="--", alpha=0.4)
            for bar in bars:
                w = bar.get_width()
                ax_b.text(w + 1.2, bar.get_y() + bar.get_height() / 2, f"{w:.2f}%", va="center", fontsize=9, fontweight="bold")
            plt.tight_layout()
            st.pyplot(fig_b)
            plt.close(fig_b)

        cm_col, rules_col = st.columns([1.15, 0.85], gap="large")
        with cm_col:
            with st.container(border=True):
                st.markdown(f'<div class="panel-title">{ICONS["microscope"]}<span>Confusion Matrix Inspector</span></div>', unsafe_allow_html=True)
                cm_options = list(dm_bundle["confusion_matrices"].keys())
                if cnn_bench and "confusion_matrix" in cnn_bench:
                    cm_options = ["MobileNetV2 (Deep CNN)"] + cm_options
                selected_cm_model = st.selectbox("Select Model Confusion Matrix", cm_options)

                if selected_cm_model == "MobileNetV2 (Deep CNN)":
                    cm_mat = np.array(cnn_bench["confusion_matrix"])
                    labels_short = [c.replace("_", " ") for c in cnn_bench["class_names"]]
                else:
                    cm_mat = dm_bundle["confusion_matrices"][selected_cm_model]
                    labels_short = [c.replace("_", " ") for c in dm_bundle["class_names"]]

                fig_cm, ax_cm = plt.subplots(figsize=(6.8, 5.2), dpi=130)
                sns.heatmap(cm_mat, annot=True, fmt="d", cmap="YlGnBu", xticklabels=labels_short, yticklabels=labels_short, cbar=False, ax=ax_cm)
                ax_cm.set_xlabel("Predicted Class", fontsize=9, fontweight="bold")
                ax_cm.set_ylabel("Actual Class", fontsize=9, fontweight="bold")
                ax_cm.set_title(f"{selected_cm_model} — Confusion Matrix", fontsize=10.5, fontweight="bold")
                plt.xticks(rotation=40, ha="right", fontsize=7.5)
                plt.yticks(fontsize=7.5)
                plt.tight_layout()
                st.pyplot(fig_cm)
                plt.close(fig_cm)

        with rules_col:
            with st.container(border=True):
                st.markdown(f'<div class="panel-title">{ICONS["clipboard"]}<span>Mined Decision Tree (CART) IF-THEN Rules</span></div>', unsafe_allow_html=True)
                st.caption("Human-readable decision boundaries extracted directly from the top 4 levels of the trained Decision Tree:")
                st.code(dm_bundle["decision_tree_rules"], language="text")

    # =========================================================
    # TAB 4: CLUSTERING, PCA, ASSOCIATION RULES & ANOMALY DETECTION
    # =========================================================
    with tab_unsup:
        pca_col, km_col = st.columns(2, gap="large")

        with pca_col:
            with st.container(border=True):
                st.markdown(f'<div class="panel-title">{ICONS["scan"]}<span>PCA Dimensionality Reduction (17D → 2D)</span></div>', unsafe_allow_html=True)
                pca_obj = dm_bundle["pca"]
                var_ratio = pca_obj.explained_variance_ratio_
                st.caption(f"PC1 Variance: **{var_ratio[0]:.1%}** | PC2 Variance: **{var_ratio[1]:.1%}** | Cumulative: **{sum(var_ratio):.1%}**")

                pca_df = pd.DataFrame({
                    "PC1": dm_bundle["pca_coords"][:, 0],
                    "PC2": dm_bundle["pca_coords"][:, 1],
                    "Class": df["target_class"].str.replace("_", " "),
                })
                # Sample up to 1,200 points cleanly for crisp scatter visualization
                plot_pca_df = pca_df.sample(n=min(1200, len(pca_df)), random_state=42)
                fig_pca, ax_pca = plt.subplots(figsize=(6.4, 4.6), dpi=130)
                sns.scatterplot(data=plot_pca_df, x="PC1", y="PC2", hue="Class", s=24, alpha=0.72, ax=ax_pca)
                ax_pca.set_title("2D Principal Component Projection", fontsize=11, fontweight="bold")
                ax_pca.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=7)
                ax_pca.grid(linestyle="--", alpha=0.35)
                plt.tight_layout()
                st.pyplot(fig_pca)
                plt.close(fig_pca)

        with km_col:
            with st.container(border=True):
                st.markdown(f'<div class="panel-title">{ICONS["layers"]}<span>K-Means Clustering (k = {k_clusters}) &amp; Elbow Curve</span></div>', unsafe_allow_html=True)
                km1, km2 = st.columns(2)
                km1.metric("Silhouette Score", f"{km_bundle['silhouette_score']:.4f}")
                km2.metric("Cluster Purity", f"{km_bundle['cluster_purity']:.2f}%")

                elbow_df = km_bundle["elbow_df"]
                fig_elb, ax_elb = plt.subplots(figsize=(6.0, 3.6), dpi=130)
                ax_elb.plot(elbow_df["k"], elbow_df["Inertia (SSE)"], marker="o", color="#0d9488", linewidth=2.2)
                ax_elb.axvline(x=k_clusters, color="#e11d48", linestyle="--", linewidth=1.4, label=f"Active k={k_clusters}")
                ax_elb.set_xlabel("Number of Clusters (k)")
                ax_elb.set_ylabel("Inertia (SSE)")
                ax_elb.set_title("Elbow Method for Optimal k", fontsize=10.5, fontweight="bold")
                ax_elb.legend(fontsize=8)
                ax_elb.grid(linestyle="--", alpha=0.4)
                plt.tight_layout()
                st.pyplot(fig_elb)
                plt.close(fig_elb)

        with st.container(border=True):
            st.markdown(f'<div class="panel-title">{ICONS["bar_chart"]}<span>Association Rule Mining (Apriori-Style Itemsets)</span></div>', unsafe_allow_html=True)
            st.caption("Discovers frequent co-occurrence patterns between discretized foliar attributes and deficiency classes ranked by **Lift** and **Confidence**.")
            ar1, ar2 = st.columns(2)
            with ar1:
                min_sup = st.slider("Minimum Support", min_value=0.01, max_value=0.10, value=0.02, step=0.005)
            with ar2:
                min_conf = st.slider("Minimum Confidence (%)", min_value=20, max_value=80, value=35, step=5)

            rules_df = mine_association_rules(df, min_support=min_sup, min_confidence=min_conf / 100.0, top_n=15)
            if rules_df.empty:
                st.info("No rules matched the selected Support/Confidence thresholds. Try lowering Minimum Confidence or Support.")
            else:
                st.dataframe(rules_df, width="stretch", hide_index=True)

        with st.container(border=True):
            st.markdown(f'<div class="panel-title">{ICONS["shield"]}<span>Unsupervised Anomaly Detection (Isolation Forest) &amp; Cluster Contingency</span></div>', unsafe_allow_html=True)
            o_stats = dm_bundle["outlier_stats"]
            iso1, iso2, iso3, iso4 = st.columns(4)
            iso1.metric("Non-Plant Outliers Caught", f"{o_stats['non_plant_flagged_rate']}%")
            iso2.metric("Valid Leaves Accepted", f"{o_stats['plant_inlier_rate']}%")
            iso3.metric("Mean Inlier Score", f"{o_stats['mean_plant_score']:+.4f}")
            iso4.metric("Mean Outlier Score", f"{o_stats['mean_non_plant_score']:+.4f}")

            with st.expander(f"View Cluster-to-Class Contingency Table (k = {k_clusters})", expanded=False):
                st.dataframe(km_bundle["contingency_df"], width="stretch")

    render_bottom_footer()


# =============================================================
# MAIN CONTROLLER
# =============================================================
def main():
    uon_logo_b64 = get_base64_image(UON_LOGO_PATH)

    if st.query_params.get("logout") == "true":
        st.session_state["authenticated"] = False
        st.session_state["user"] = None
        st.query_params.clear()
        st.rerun()

    if "authenticated" not in st.session_state:
        st.session_state["authenticated"] = False
    if "user" not in st.session_state:
        st.session_state["user"] = None

    if not st.session_state["authenticated"]:
        render_landing_page(uon_logo_b64)
    else:
        render_protected_dashboard(uon_logo_b64, st.session_state["user"])


if __name__ == "__main__":
    main()
