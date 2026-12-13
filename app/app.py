"""
AI Based Plant Nutrients Deficiency Detection - AgriVision AI Platform
Department of Computer Science, University of Narowal

Clean, Minimalist Slate & Royal Indigo Web Application:
- Public Landing & Auth: One-click Guest Login + Secure Account Authentication (PBKDF2-SHA256)
- Diagnostic Workstation: Multi-Tier Foliar Validation, 10-Class MobileNetV2 Inference,
  Grad-CAM Explainable AI Saliency Heatmaps, and Bilingual (English / Urdu) Prescriptions.
"""

import sys
from pathlib import Path
import base64
import streamlit as st
from PIL import Image

# Ensure project root is in python path
FILE_PATH = Path(__file__).resolve()
ROOT_DIR = FILE_PATH.parent if (FILE_PATH.parent / "src").exists() else FILE_PATH.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

# Institution Constants
UON_LOGO_PATH = ROOT_DIR / "app" / "assets" / "uon_logo.png"


def get_base64_image(image_path: Path) -> str:
    """Reads and encodes an image file to a base64 string for direct HTML embedding."""
    if image_path.exists():
        with open(image_path, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")
    return ""


from src.inference import NutrientDeficiencyPredictor
from src.auth import authenticate_user, register_user, reset_password
from src.config import METRICS_PATH
import json

# Minimal SVG Icon Set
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
    "user": '<svg class="icon" viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M19 21v-2a4 4 0 0 0-4-4H9a4 4 0 0 0-4 4v2"/><circle cx="12" cy="7" r="4"/></svg>'
}

# Page Configuration
st.set_page_config(
    page_title="AI Based Plant Nutrients Deficiency Detection",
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

    /* Hide Streamlit chrome */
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
        background: rgba(255, 255, 255, 0.95) !important;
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

    /* Sidebar Close Button */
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
        max-width: 1240px !important;
    }

    /* Constrain all leaf and heatmap images */
    [data-testid="stImage"] {
        display: flex !important;
        flex-direction: column !important;
        align-items: center !important;
    }
    [data-testid="stImage"] img {
        max-height: 320px !important;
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

    /* Custom Progress Bars */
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
        margin-bottom: 1.65rem;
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

    /* Landing Page Typography & Cards */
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
        font-size: 2.45rem;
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
        margin-bottom: 1.65rem;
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

    /* Section Headings */
    .panel-title {
        display: flex;
        align-items: center;
        gap: 9px;
        font-size: 1.1rem;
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

    /* Result Banners */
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

    /* Streamlit Button Polish */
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

    /* Clean Bottom Footer */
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

    /* Sidebar Helpers */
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
    .sidebar-logout-btn:hover {
        background: #ffe4e6;
    }

    @media (max-width: 900px) {
        .metric-strip {
            grid-template-columns: repeat(2, 1fr);
        }
        .hero-heading {
            font-size: 1.9rem;
        }
    }

    @media (max-width: 640px) {
        .block-container {
            padding-left: 0.75rem !important;
            padding-right: 0.75rem !important;
        }
        .clean-header {
            padding: 0.9rem 1rem;
        }
        .hero-heading {
            font-size: 1.6rem;
        }
        .metric-strip {
            grid-template-columns: repeat(2, 1fr);
            gap: 8px;
        }
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def get_predictor():
    """Cached singleton instance of the predictor."""
    return NutrientDeficiencyPredictor()


def get_eval_accuracy() -> float:
    """Loads held-out test accuracy from evaluation_metrics.json with safe fallback."""
    try:
        if METRICS_PATH.exists():
            with open(METRICS_PATH, "r", encoding="utf-8") as f:
                return float(json.load(f).get("test_accuracy", 0.9685))
    except Exception:
        pass
    return 0.9685


def render_top_header(uon_logo_b64: str, right_html: str):
    """Renders a unified, simple top header bar with UON logo and department branding."""
    clean_right = " ".join(line.strip() for line in right_html.splitlines() if line.strip())
    header_html = (
        '<div class="clean-header">'
        '<div class="clean-brand-left">'
        f'<img src="data:image/png;base64,{uon_logo_b64}" class="clean-uon-logo" alt="University of Narowal Logo" />'
        '<div>'
        '<h2 class="clean-dept-name" style="color:#ffffff !important; margin:0;">Department Of Computer Science</h2>'
        '<p class="clean-uni-name" style="color:#5eead4 !important; margin:3px 0 0 0;">University Of Narowal</p>'
        '</div>'
        '</div>'
        f'<div class="clean-header-right">{clean_right}</div>'
        '</div>'
    )
    st.markdown(header_html, unsafe_allow_html=True)


def render_bottom_footer():
    """Renders a clean, minimal bottom footer."""
    footer_html = (
        '<div class="simple-footer">'
        '<div><b>AI Based Plant Nutrients Deficiency Detection</b></div>'
        '<div>Department of Computer Science • University of Narowal</div>'
        '</div>'
    )
    st.markdown(footer_html, unsafe_allow_html=True)


# =============================================================
# PUBLIC LANDING & LOGIN PAGE
# =============================================================
def render_landing_page(uon_logo_b64: str):
    """Renders a simple, clean login page with instant Guest Login and standard auth."""
    render_top_header(
        uon_logo_b64,
        '<span class="clean-pill">🌱 AgriVision AI</span>'
    )

    col_intro, col_auth = st.columns([1.2, 1], gap="large")

    with col_intro:
        intro_html = f"""<div class="hero-tag"><span class="hero-dot"></span><span>Precision Crop Health AI</span></div>
<h1 class="hero-heading">AI Based Plant Nutrients <span class="hero-heading-accent">Deficiency Detection</span></h1>
<p class="hero-subtext">A clean, rapid computer vision platform for detecting macro and micronutrient deficiencies from leaf photography with explainable visual heatmaps and bilingual agronomic guidance.</p>
<div class="clean-feature-stack">
<div class="clean-feature-card">
<div class="clean-feature-icon">{ICONS['layers']}</div>
<div><h4>Macro & Micro Nutrients Screening (9 Target Classes)</h4><p>Nitrogen, Phosphorus, Potassium, Calcium, Magnesium, Sulphur, Iron, Zinc, and Healthy foliage plus non-plant filtering.</p></div>
</div>
<div class="clean-feature-card">
<div class="clean-feature-icon">{ICONS['clipboard']}</div>
<div><h4>Actionable Agronomic Guidance (English & Urdu)</h4><p>Fertilizer formulations, field dosages, and soil pH management tailored to each diagnosed deficiency.</p></div>
</div>
</div>
<div class="metric-strip">
<div class="metric-tile"><span class="metric-tile-label">Accuracy</span><span class="metric-tile-val">96.85%</span><span class="metric-tile-sub">Held-Out Test</span></div>
<div class="metric-tile"><span class="metric-tile-label">Classes</span><span class="metric-tile-val">10</span><span class="metric-tile-sub">9 + OOD Filter</span></div>
<div class="metric-tile"><span class="metric-tile-label">Dataset</span><span class="metric-tile-val">99,480</span><span class="metric-tile-sub">Curated Leaves</span></div>
<div class="metric-tile"><span class="metric-tile-label">Latency</span><span class="metric-tile-val">&lt; 0.18s</span><span class="metric-tile-sub">MobileNetV2</span></div>
</div>"""
        st.markdown(intro_html, unsafe_allow_html=True)

    with col_auth:
        with st.container(border=True):
            st.markdown("""
<h3 style="margin:0 0 4px 0; font-size:1.22rem; font-weight:800; color:#0f172a;">Access Diagnostic Workstation</h3>
<p style="margin:0 0 14px 0; font-size:0.84rem; color:#64748b;">Enter directly as a guest or sign in with your account.</p>
""", unsafe_allow_html=True)

            # One-Click Guest Login Button
            if st.button("Continue as Guest (No Login Required)", type="primary", use_container_width=True, key="guest_login_btn"):
                st.session_state["authenticated"] = True
                st.session_state["user"] = {
                    "username": "guest",
                    "email": "guest@agrivision.ai",
                    "full_name": "Guest User",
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
                    username_or_email = st.text_input(
                        "Username or Email",
                        placeholder="Enter username or email",
                        value=""
                    )
                    password = st.text_input(
                        "Password",
                        type="password",
                        placeholder="Enter password",
                        value=""
                    )
                    submit_login = st.form_submit_button("Sign In", use_container_width=True)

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
                    submit_reg = st.form_submit_button("Create Account", use_container_width=True)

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
                    submit_reset = st.form_submit_button("Update Password", use_container_width=True)

                    if submit_reset:
                        success, message = reset_password(reset_email, new_pwd)
                        if success:
                            st.success(message)
                        else:
                            st.error(message)

    render_bottom_footer()


# =============================================================
# MAIN DIAGNOSTIC WORKSTATION
# =============================================================
def render_protected_dashboard(uon_logo_b64: str, user: dict):
    """Renders the simple, clean leaf nutrient deficiency diagnostic workstation."""
    predictor = get_predictor()
    is_urdu = st.session_state.get("lang_choice", "English") == "اردو (Urdu)"

    # Sidebar Navigation & Controls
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
<div style="font-size:0.68rem; text-transform:uppercase; color:#64748b; font-weight:700;">Session</div>
<div style="font-size:0.88rem; font-weight:700; color:#0f172a; margin-top:2px;">{user.get('full_name', 'Guest User')}</div>
<div style="font-size:0.74rem; font-weight:600; color:#0f766e;">Role: {user.get('role', 'guest').title()}</div>
<a href="?logout=true" target="_self" class="sidebar-logout-btn">{ICONS['log_out']} <span>{'لاگ آؤٹ' if is_urdu else 'Exit / Switch User'}</span></a>
</div>
""", unsafe_allow_html=True)

        st.divider()

        st.markdown(f"""
        <div class="sidebar-section-lbl">
            {ICONS['globe']}
            <span>{'زبان' if is_urdu else 'Language'}</span>
        </div>
        """, unsafe_allow_html=True)
        lang = st.radio(
            "Language",
            ["English", "اردو (Urdu)"],
            index=0,
            key="lang_choice",
            label_visibility="collapsed"
        )
        is_urdu = lang == "اردو (Urdu)"

        st.markdown(f"""
        <div class="sidebar-section-lbl">
            {ICONS['layers']}
            <span>{'فصل' if is_urdu else 'Crop Scope'}</span>
        </div>
        """, unsafe_allow_html=True)
        st.selectbox(
            "Crop Selection",
            ["Multi-Crop (Universal)", "Banana (Musa spp.)", "Rice (Oryza sativa)"],
            label_visibility="collapsed"
        )

        st.divider()

        st.markdown(f"""
        <div class="sidebar-section-lbl">
            {ICONS['cpu']}
            <span>{'ماڈل کی حالت' if is_urdu else 'Model Engine'}</span>
        </div>
        """, unsafe_allow_html=True)
        if predictor.is_ready():
            st.caption(f"**Architecture:** {predictor.architecture.upper()}")
            st.caption(f"**Classes:** {len(predictor.class_names)} Categories")
            st.caption(f"**Test Accuracy:** {get_eval_accuracy():.2%}")
        else:
            st.warning("Model weights not loaded.")

    # Top Header Bar
    user_label = user.get("full_name", "Guest User")
    logout_lbl = "لاگ آؤٹ" if is_urdu else "Log Out"
    right_header_html = (
        f'<span class="clean-pill">{ICONS["user"]} {user_label}</span>'
        f'<a href="?logout=true" target="_self" class="clean-logout-btn">{ICONS["log_out"]} <span>{logout_lbl}</span></a>'
    )
    render_top_header(uon_logo_b64, right_header_html)

    # Compact Metric Strip
    st.markdown(f"""
    <div class="metric-strip">
        <div class="metric-tile">
            <span class="metric-tile-label">{'درستگی' if is_urdu else 'Test Accuracy'}</span>
            <span class="metric-tile-val">96.85%</span>
            <span class="metric-tile-sub">{'10 زمرہ جات' if is_urdu else '10 Held-Out Classes'}</span>
        </div>
        <div class="metric-tile">
            <span class="metric-tile-label">{'زمرہ جات' if is_urdu else 'Target Classes'}</span>
            <span class="metric-tile-val">10 Classes</span>
            <span class="metric-tile-sub">{'9 غذائی + فلٹر' if is_urdu else '9 Nutrients + OOD'}</span>
        </div>
        <div class="metric-tile">
            <span class="metric-tile-label">{'ڈیٹاسیٹ' if is_urdu else 'Curated Dataset'}</span>
            <span class="metric-tile-val">99,480</span>
            <span class="metric-tile-sub">{'پتوں کی تصاویر' if is_urdu else 'Balanced Leaves'}</span>
        </div>
        <div class="metric-tile">
            <span class="metric-tile-label">{'رفتار' if is_urdu else 'Inference Time'}</span>
            <span class="metric-tile-val">&lt; 0.18s</span>
            <span class="metric-tile-sub">MobileNetV2</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Single Clean 2-Column Diagnostic Workspace (No Tabs / No Encyclopedia)
    col_left, col_right = st.columns([1, 1.3], gap="large")

    with col_left:
        with st.container(border=True):
            st.markdown(
                f'<div class="panel-title">{ICONS["upload"]}<span>{"پتے کی تصویر فراہم کریں" if is_urdu else "Upload Leaf Image"}</span></div>',
                unsafe_allow_html=True
            )

            input_mode = st.radio(
                "Source",
                ["Upload File" if not is_urdu else "تصویر اپ لوڈ کریں", "Camera Capture" if not is_urdu else "کیمرہ کھولیں"],
                horizontal=True,
                label_visibility="collapsed"
            )

            image_file = None
            if "Upload" in input_mode or "اپ لوڈ" in input_mode:
                image_file = st.file_uploader(
                    "Drop leaf photo here" if not is_urdu else "یہاں پتے کی تصویر ڈراپ کریں",
                    type=["jpg", "jpeg", "png"]
                )
            else:
                image_file = st.camera_input("Capture leaf photo" if not is_urdu else "کیمرے سے تصویر لیں")

            st.markdown(f"**{'فوری نمونے آزمائیں:' if is_urdu else 'Quick Test Samples:'}**")
            p_col1, p_col2 = st.columns(2)
            p_col3, p_col4 = st.columns(2)

            presets = [
                (ROOT_DIR / "app/assets/samples/healthy_sample.jpg" if (ROOT_DIR / "app/assets/samples/healthy_sample.jpg").exists() else ROOT_DIR / "data/processed/test/Healthy/Healthy_0000.jpg", "Healthy Leaf"),
                (ROOT_DIR / "app/assets/samples/nitrogen_sample.jpg" if (ROOT_DIR / "app/assets/samples/nitrogen_sample.jpg").exists() else ROOT_DIR / "data/processed/test/Nitrogen_N/Nitrogen_N_0000.jpg", "Nitrogen (N)"),
                (ROOT_DIR / "app/assets/samples/potassium_sample.jpg" if (ROOT_DIR / "app/assets/samples/potassium_sample.jpg").exists() else ROOT_DIR / "data/processed/test/Potassium_K/Potassium_K_0000.jpg", "Potassium (K)"),
                (ROOT_DIR / "app/assets/samples/irrelevant_sample.jpg" if (ROOT_DIR / "app/assets/samples/irrelevant_sample.jpg").exists() else ROOT_DIR / "data/processed/test/Irrelevant_Non_Plant/Irrelevant_Non_Plant_test_0000.jpg", "Non-Plant Test"),
            ]

            for idx, (p_path, display_name) in enumerate(presets):
                target_col = [p_col1, p_col2, p_col3, p_col4][idx]
                with target_col:
                    if st.button(display_name, key=f"btn_preset_{idx}", use_container_width=True):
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
                    st.image(
                        uploaded_img,
                        caption="Selected Leaf Image" if not is_urdu else "منتخب پتے کی تصویر",
                        width="stretch"
                    )
                except Exception:
                    uploaded_img = None
                    is_valid_format = False
                    st.error("Invalid or corrupted image file (JPEG, PNG, or WEBP required).")

    with col_right:
        with st.container(border=True):
            st.markdown(
                f'<div class="panel-title">{ICONS["microscope"]}<span>{"تشخیصی رپورٹ اور علاج" if is_urdu else "Diagnostic Report & Prescription"}</span></div>',
                unsafe_allow_html=True
            )

            if image_file:
                if not predictor.is_ready():
                    st.error("Model weights not available. Please train the model first.")
                elif not is_valid_format or uploaded_img is None:
                    st.error("Diagnostic pipeline halted: invalid image format.")
                else:
                    with st.spinner("Analyzing leaf image..." if not is_urdu else "پتے کا تجزیہ ہو رہا ہے..."):
                        if hasattr(image_file, "seek"):
                            image_file.seek(0)
                        res = predictor.predict(uploaded_img, generate_cam=True)

                    if res.get("status") == "rejected":
                        rej_msg = res.get("rejection_message_ur" if is_urdu else "rejection_message")
                        rej_title = "تصویر مسترد کر دی گئی" if is_urdu else "Input Rejected by Validation Gate"
                        st.markdown(
                            f'<div class="warn-box">{ICONS["shield"]}<div><b>{rej_title}</b><br>{rej_msg}</div></div>',
                            unsafe_allow_html=True
                        )
                    else:
                        top_class = res["predicted_class"]
                        confidence = res["confidence"]
                        is_confident = res["is_confident"]
                        guidance = res["guidance"]
                        is_healthy = "healthy" in top_class.lower()

                        hero_cls = "diag-healthy" if is_healthy else "diag-deficiency"
                        status_icon = ICONS["check_circle"] if is_healthy else ICONS["alert_triangle"]
                        class_title = guidance.get("title_ur" if is_urdu else "title", top_class)
                        diag_lbl = "تشخیصی نتیجہ" if is_urdu else "Primary Diagnosis"
                        conf_lbl = "اعتماد:" if is_urdu else "Confidence:"

                        st.markdown(
                            f'<div class="diag-banner {hero_cls}">'
                            '<div class="diag-banner-row">'
                            f'<div><span style="font-size:0.72rem; text-transform:uppercase; letter-spacing:0.05em; font-weight:700; opacity:0.9; color:#ffffff;">{diag_lbl}</span>'
                            f'<h2 class="diag-title" style="color:#ffffff !important; margin:3px 0 0 0;">{status_icon} <span>{class_title}</span></h2></div>'
                            f'<div class="diag-conf-pill">{conf_lbl} {confidence:.1%}</div>'
                            '</div></div>',
                            unsafe_allow_html=True
                        )

                        if not is_confident:
                            w_title = "کم اعتماد یا غیر واضح تصویر" if is_urdu else "Low Confidence or Image Blur Detected"
                            w_body = "براہِ کرم واضح روشنی میں پتے کی صاف تصویر اپ لوڈ کریں۔" if is_urdu else "Prediction confidence is below 55% or image appears blurry. Please upload a clearer photo."
                            st.markdown(
                                f'<div class="warn-box">{ICONS["alert_triangle"]}<div><b>{w_title}</b><br>{w_body}</div></div>',
                                unsafe_allow_html=True
                            )

                        st.markdown(
                            f'<div class="sub-heading">{ICONS["bar_chart"]}<span>{"امکانی درجات" if is_urdu else "Top Predictions"}</span></div>',
                            unsafe_allow_html=True
                        )

                        for pred in res["top_predictions"]:
                            p_name = pred["class"].replace("_", " ")
                            p_conf = pred["confidence"]
                            st.write(f"**{p_name}** — `{p_conf:.1%}`")
                            st.progress(float(p_conf))

                        if res.get("gradcam_overlay") is not None:
                            st.markdown(
                                f'<div class="sub-heading">{ICONS["scan"]}<span>{"Grad-CAM بصری معائنہ" if is_urdu else "Grad-CAM Saliency Map"}</span></div>',
                                unsafe_allow_html=True
                            )
                            cam_col1, cam_col2 = st.columns(2)
                            with cam_col1:
                                st.image(uploaded_img, caption="Original Leaf", width="stretch")
                            with cam_col2:
                                st.image(res["gradcam_overlay"], caption="Model Focus Heatmap", width="stretch")

                        st.markdown(
                            f'<div class="sub-heading">{ICONS["clipboard"]}<span>{"زرعی رہنمائی اور علاج" if is_urdu else "Agronomic Action Plan"}</span></div>',
                            unsafe_allow_html=True
                        )

                        symptoms_list = guidance.get("symptoms_ur" if is_urdu else "symptoms", [])
                        remedies_list = guidance.get("remedies", [])
                        fertilizer = guidance.get("fertilizer_recommendation", "N/A")
                        soil_factors = guidance.get("soil_factors", "N/A")

                        with st.expander("Identified Symptoms" if not is_urdu else "پتوں کی علامات", expanded=True):
                            for sym in symptoms_list:
                                st.markdown(f"• {sym}")

                        with st.expander("Recommended Treatment & Fertilizer" if not is_urdu else "تجویز کردہ کھاد اور علاج", expanded=True):
                            st.markdown(f"**{'کھاد:' if is_urdu else 'Fertilizer:'}** `{fertilizer}`")
                            st.markdown(f"**{'مٹی کا انتظام:' if is_urdu else 'Soil Management:'}** {soil_factors}")
                            for rem in remedies_list:
                                st.markdown(f"- {rem}")

                        disclaimer = res["disclaimer_ur"] if is_urdu else res["disclaimer_en"]
                        st.markdown(
                            f'<div class="note-box">{ICONS["shield"]}<div><b>Disclaimer:</b> {disclaimer}</div></div>',
                            unsafe_allow_html=True
                        )
            else:
                empty_title = "کوئی تصویر منتخب نہیں ہوئی" if is_urdu else "No Leaf Image Selected"
                empty_desc = "بائیں جانب سے تصویر اپ لوڈ کریں یا نمونہ منتخب کریں۔" if is_urdu else "Upload a leaf photo or choose a quick test sample on the left to begin."
                st.markdown(
                    f'<div style="background:#f8fafc; border:1.5px dashed #cbd5e1; border-radius:14px; padding:48px 20px; text-align:center; color:#64748b;">'
                    f'<div style="margin-bottom:10px;">{ICONS["upload_large"]}</div>'
                    f'<h4 style="margin:0 0 6px 0; color:#1e293b; font-size:1.05rem;">{empty_title}</h4>'
                    f'<p style="margin:0; font-size:0.86rem;">{empty_desc}</p>'
                    '</div>',
                    unsafe_allow_html=True
                )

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
