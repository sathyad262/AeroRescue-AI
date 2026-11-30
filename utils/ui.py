"""Dark tactical command-center UI components, styling, map, and charts for DisasterSight AI."""

from __future__ import annotations

import base64
import html
import io
import json
from pathlib import Path
from typing import Any

import numpy as np
import plotly.graph_objects as go
from PIL import Image

PRIORITY_COLORS = {
    "HIGH": "#ef4444",
    "MEDIUM": "#eab308",
    "LOW": "#22c55e",
}

PRIORITY_BG = {
    "HIGH": "#dc2626",
    "MEDIUM": "#ca8a04",
    "LOW": "#16a34a",
}

# Inline SVG icons matching the DisasterSight AI tactical command center
ICONS = {
    "drone": """<svg width="34" height="24" viewBox="0 0 42 28" fill="none" xmlns="http://www.w3.org/2000/svg">
        <path d="M5 7H14M28 7H37M9.5 7V11M32.5 7V11" stroke="#38bdf8" stroke-width="2" stroke-linecap="round"/>
        <path d="M12 11L17 14H25L30 11" stroke="#e2e8f0" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>
        <rect x="16" y="12.5" width="10" height="5.5" rx="2.5" fill="#1e3a5f" stroke="#38bdf8" stroke-width="1.6"/>
        <circle cx="21" cy="15.3" r="1.5" fill="#38bdf8"/>
        <path d="M16 18L13 23M26 18L29 23" stroke="#94a3b8" stroke-width="1.8" stroke-linecap="round"/>
        <circle cx="9.5" cy="7" r="1.8" fill="#e2e8f0"/>
        <circle cx="32.5" cy="7" r="1.8" fill="#e2e8f0"/>
    </svg>""",
    "telemetry": """<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#38bdf8" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M4.9 19.1C1 15.2 1 8.8 4.9 4.9"/><path d="M7.8 16.2c-2.3-2.3-2.3-6.1 0-8.5"/><circle cx="12" cy="12" r="2"/><path d="M16.2 7.8c2.3 2.3 2.3 6.1 0 8.5"/><path d="M19.1 4.9C23 8.8 23 15.1 19.1 19"/></svg>""",
    "pin": """<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="#38bdf8" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M20 10c0 6-8 12-8 12s-8-6-8-12a8 8 0 0 1 16 0Z"/><circle cx="12" cy="10" r="3"/></svg>""",
    "pin_red": """<svg width="12" height="12" viewBox="0 0 24 24" fill="#ef4444" stroke="#ef4444" stroke-width="1.5"><path d="M20 10c0 6-8 12-8 12s-8-6-8-12a8 8 0 0 1 16 0Z"/><circle cx="12" cy="10" r="3" fill="#0b1729"/></svg>""",
    "mountain": """<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="#38bdf8" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="m8 3 4 8 5-5 5 15H2L8 3z"/></svg>""",
    "compass": """<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="#38bdf8" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><polygon points="16.24 7.76 14.12 14.12 7.76 16.24 9.88 9.88 16.24 7.76"/></svg>""",
    "layers": """<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="#38bdf8" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polygon points="12 2 2 7 12 12 22 7 12 2"/><polyline points="2 17 12 22 22 17"/><polyline points="2 12 12 17 22 12"/></svg>""",
    "cpu": """<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="#38bdf8" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/><path d="M9 1v3M15 1v3M9 20v3M15 20v3M20 9h3M20 14h3M1 9h3M1 14h3"/></svg>""",
    "users": """<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#38bdf8" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/><path d="M22 21v-2a4 4 0 0 0-3-3.87"/><path d="M16 3.13a4 4 0 0 1 0 7.75"/></svg>""",
    "binoculars": """<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#2dd4bf" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="7" cy="15" r="4"/><circle cx="17" cy="15" r="4"/><path d="M11 15h2"/><path d="M5 11 7 5h3l1 6"/><path d="M19 11 17 5h-3l-1 6"/></svg>""",
    "frames": """<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#38bdf8" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polygon points="12 2 2 7 12 12 22 7 12 2"/><polyline points="2 17 12 22 22 17"/><polyline points="2 12 12 17 22 12"/></svg>""",
    "target": """<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#c084fc" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="4"/><line x1="12" y1="2" x2="12" y2="5"/><line x1="12" y1="19" x2="12" y2="22"/><line x1="2" y1="12" x2="5" y2="12"/><line x1="19" y1="12" x2="22" y2="12"/></svg>""",
    "video": """<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#e2e8f0" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="2" y="5" width="14" height="14" rx="2"/><polygon points="22 7 16 12 22 17 22 7" fill="#38bdf8" stroke="#38bdf8"/></svg>""",
    "play_box": """<svg width="18" height="18" viewBox="0 0 24 24" fill="#2563eb" stroke="#60a5fa" stroke-width="1.5"><rect x="2" y="4" width="20" height="16" rx="3"/><polygon points="10 8.5 16 12 10 15.5 10 8.5" fill="#ffffff" stroke="none"/></svg>""",
    "map_pin": """<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="#38bdf8" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M20 10c0 6-8 12-8 12s-8-6-8-12a8 8 0 0 1 16 0Z"/><circle cx="12" cy="10" r="3"/></svg>""",
    "chart": """<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="#38bdf8" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><line x1="18" y1="20" x2="18" y2="10"/><line x1="12" y1="20" x2="12" y2="4"/><line x1="6" y1="20" x2="6" y2="14"/></svg>""",
    "bolt": """<svg width="17" height="17" viewBox="0 0 24 24" fill="#facc15" stroke="#facc15" stroke-width="1.5" stroke-linejoin="round"><polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"/></svg>""",
    "users_sm": """<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="#38bdf8" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/><path d="M22 21v-2a4 4 0 0 0-3-3.87"/><path d="M16 3.13a4 4 0 0 1 0 7.75"/></svg>""",
    "info": """<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#38bdf8" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><line x1="12" y1="16" x2="12" y2="12"/><line x1="12" y1="8" x2="12.01" y2="8"/></svg>""",
    "check": """<svg width="18" height="18" viewBox="0 0 24 24" fill="#22c55e" stroke="#060d18" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10" stroke="none"/><polyline points="8 12.5 11 15.5 16.5 9.5" fill="none"/></svg>""",
}


def image_file_to_data_uri(path: Path) -> str:
    """Return a base64 data URI for an image file if present."""
    if not path.exists():
        return ""
    suffix = path.suffix.lower().lstrip(".") or "png"
    mime = "jpeg" if suffix in {"jpg", "jpeg"} else suffix
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/{mime};base64,{encoded}"


def rgb_array_to_data_uri(rgb: np.ndarray | None, size: tuple[int, int] = (96, 96)) -> str:
    """Encode an RGB numpy crop into a compact JPEG data URI for candidate cards."""
    if rgb is None or getattr(rgb, "size", 0) == 0:
        return ""
    image = Image.fromarray(rgb.astype(np.uint8))
    image.thumbnail(size)
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=85)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def format_duration(seconds: float) -> str:
    """Format seconds as HH:MM:SS or MM:SS."""
    total = max(0, int(round(seconds)))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def format_file_size(num_bytes: int) -> str:
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes / (1024 * 1024):.1f} MB"


def build_global_css(hero_bg_uri: str = "", sidebar_bg_uri: str = "") -> str:
    """Return the full DisasterSight AI dark command-center stylesheet."""
    hero_bg_css = (
        f"background-image: linear-gradient(90deg, rgba(6,13,24,0.97) 0%, rgba(7,16,31,0.90) 48%, rgba(7,16,31,0.42) 100%), url('{hero_bg_uri}');"
        if hero_bg_uri
        else "background: linear-gradient(110deg, #071224 0%, #0b1e39 60%, #102a4c 100%);"
    )
    sidebar_art_css = (
        f"""
        section[data-testid="stSidebar"] > div:first-child {{
            background-image: linear-gradient(180deg, #081323 0%, #081323 72%, rgba(8,19,35,0.45) 86%, rgba(8,19,35,0.18) 100%), url('{sidebar_bg_uri}');
            background-position: bottom center;
            background-repeat: no-repeat;
            background-size: 100% auto;
        }}
        """
        if sidebar_bg_uri
        else ""
    )

    return f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    :root {{
        --ds-bg: #060d18;
        --ds-bg-alt: #081323;
        --ds-card: rgba(10, 22, 40, 0.88);
        --ds-card-solid: #0a1628;
        --ds-border: rgba(56, 139, 253, 0.28);
        --ds-border-strong: rgba(56, 189, 248, 0.52);
        --ds-cyan: #38bdf8;
        --ds-blue: #2563eb;
        --ds-green: #22c55e;
        --ds-yellow: #eab308;
        --ds-red: #ef4444;
        --ds-text: #f1f5f9;
        --ds-muted: #94a3b8;
    }}

    html, body, [class*="css"] {{
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif !important;
        color: var(--ds-text);
    }}

    /* Hide Streamlit default header chrome while preserving layout */
    header[data-testid="stHeader"] {{
        background: transparent !important;
        height: 0.5rem !important;
    }}
    #MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"] {{
        display: none !important;
    }}

    /* Main app canvas */
    .stApp {{
        background:
            radial-gradient(circle at 88% 8%, rgba(29, 78, 216, 0.22), transparent 34%),
            radial-gradient(circle at 18% 92%, rgba(14, 116, 144, 0.14), transparent 38%),
            linear-gradient(180deg, #050b14 0%, #071120 45%, #050c17 100%) !important;
    }}

    .main .block-container {{
        padding-top: 0.35rem !important;
        padding-bottom: 1.25rem !important;
        padding-left: 1.15rem !important;
        padding-right: 1.15rem !important;
        max-width: 100% !important;
    }}

    /* Sidebar styling */
    section[data-testid="stSidebar"] {{
        background-color: #081323 !important;
        border-right: 1px solid rgba(56, 139, 253, 0.26) !important;
        min-width: 278px !important;
        max-width: 288px !important;
    }}
    section[data-testid="stSidebar"] .block-container {{
        padding-top: 0.9rem !important;
        padding-left: 1rem !important;
        padding-right: 1rem !important;
        padding-bottom: 10.5rem !important;
    }}
    {sidebar_art_css}

    .ds-sidebar-title {{
        display: flex;
        align-items: center;
        gap: 9px;
        font-size: 1.05rem;
        font-weight: 700;
        color: #f8fafc;
        padding-bottom: 0.7rem;
        margin-bottom: 0.85rem;
        border-bottom: 1px solid rgba(56, 139, 253, 0.22);
    }}

    .ds-field-label {{
        display: flex;
        align-items: center;
        gap: 7px;
        font-size: 0.8rem;
        font-weight: 500;
        color: #cbd5e1;
        margin: 0.55rem 0 0.25rem 0;
    }}

    /* Sidebar inputs */
    section[data-testid="stSidebar"] [data-testid="stNumberInput"] label,
    section[data-testid="stSidebar"] [data-testid="stSlider"] label,
    section[data-testid="stSidebar"] [data-testid="stSelectbox"] label {{
        display: none !important;
    }}
    section[data-testid="stSidebar"] [data-testid="stNumberInput"] > div {{
        background: rgba(11, 25, 46, 0.92) !important;
        border: 1px solid rgba(56, 139, 253, 0.34) !important;
        border-radius: 8px !important;
    }}
    section[data-testid="stSidebar"] [data-testid="stNumberInput"] input {{
        color: #f8fafc !important;
        font-weight: 600 !important;
        font-size: 0.88rem !important;
        background: transparent !important;
    }}
    section[data-testid="stSidebar"] [data-testid="stNumberInput"] button {{
        background: rgba(15, 32, 58, 0.9) !important;
        color: #cbd5e1 !important;
        border-left: 1px solid rgba(56, 139, 253, 0.2) !important;
    }}
    section[data-testid="stSidebar"] [data-testid="stNumberInput"] button:hover {{
        color: #ffffff !important;
        background: rgba(37, 99, 235, 0.35) !important;
    }}

    /* Selectbox dark style */
    section[data-testid="stSidebar"] [data-testid="stSelectbox"] > div > div {{
        background: rgba(10, 26, 46, 0.95) !important;
        border: 1px solid rgba(34, 197, 94, 0.45) !important;
        border-radius: 8px !important;
        color: #86efac !important;
        font-weight: 600 !important;
        font-size: 0.86rem !important;
    }}

    /* Sidebar info callout */
    .ds-sidebar-info {{
        display: flex;
        align-items: flex-start;
        gap: 9px;
        background: rgba(14, 34, 64, 0.72);
        border: 1px solid rgba(56, 139, 253, 0.36);
        border-radius: 10px;
        padding: 0.65rem 0.75rem;
        margin: 0.75rem 0 0.85rem 0;
        font-size: 0.76rem;
        line-height: 1.4;
        color: #bae6fd;
    }}

    /* Top Nav Bar */
    .ds-topbar-wrap {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 0.45rem 0.9rem;
        background: rgba(8, 18, 34, 0.92);
        border: 1px solid rgba(56, 139, 253, 0.28);
        border-radius: 12px;
        margin-bottom: 0.75rem;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.35);
    }}
    .ds-brand {{
        display: flex;
        align-items: center;
        gap: 10px;
    }}
    .ds-brand-title {{
        font-size: 1.18rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        color: #ffffff;
        line-height: 1.1;
    }}
    .ds-brand-title span {{
        color: #38bdf8;
    }}
    .ds-brand-sub {{
        font-size: 0.68rem;
        color: #94a3b8;
        margin-top: 2px;
    }}
    .ds-status-pill {{
        display: inline-flex;
        align-items: center;
        gap: 8px;
        padding: 0.36rem 0.85rem;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
        white-space: nowrap;
    }}
    .ds-status-pill.running {{
        background: rgba(16, 185, 129, 0.14);
        border: 1px solid rgba(34, 197, 94, 0.55);
        color: #86efac;
        box-shadow: 0 0 14px rgba(34, 197, 94, 0.22);
    }}
    .ds-status-pill.error {{
        background: rgba(239, 68, 68, 0.16);
        border: 1px solid rgba(239, 68, 68, 0.55);
        color: #fca5a5;
    }}
    .ds-pulse-dot {{
        width: 9px;
        height: 9px;
        border-radius: 50%;
        background: #22c55e;
        box-shadow: 0 0 8px #22c55e;
        display: inline-block;
    }}

    /* Navigation Buttons Row */
    .ds-nav-marker {{ display: none; }}
    div[data-testid="stHorizontalBlock"]:has(.ds-nav-btn-col) {{
        align-items: center !important;
        background: rgba(8, 18, 34, 0.92);
        border: 1px solid rgba(56, 139, 253, 0.28);
        border-radius: 12px;
        padding: 0.42rem 0.75rem;
        margin-bottom: 0.7rem;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.35);
    }}
    div[data-testid="stHorizontalBlock"]:has(.ds-nav-btn-col) button {{
        white-space: nowrap !important;
        height: 2.3rem !important;
        min-height: 2.3rem !important;
        padding: 0.28rem 0.45rem !important;
        font-size: 0.79rem !important;
        line-height: 1 !important;
    }}
    div[data-testid="stHorizontalBlock"]:has(.ds-nav-btn-col) button p {{
        white-space: nowrap !important;
        font-size: 0.79rem !important;
    }}
    div[data-testid="stHorizontalBlock"]:has(.ds-nav-btn-col) button[kind="secondary"] {{
        background: transparent !important;
        border: 1px solid transparent !important;
        color: #cbd5e1 !important;
        font-weight: 500 !important;
        border-radius: 8px !important;
        transition: all 0.15s ease;
    }}
    div[data-testid="stHorizontalBlock"]:has(.ds-nav-btn-col) button[kind="secondary"]:hover {{
        background: rgba(37, 99, 235, 0.18) !important;
        border-color: rgba(56, 139, 253, 0.35) !important;
        color: #ffffff !important;
    }}
    div[data-testid="stHorizontalBlock"]:has(.ds-nav-btn-col) button[kind="primary"] {{
        background: linear-gradient(180deg, rgba(29, 92, 184, 0.85) 0%, rgba(16, 56, 118, 0.92) 100%) !important;
        border: 1px solid rgba(56, 189, 248, 0.65) !important;
        color: #ffffff !important;
        font-weight: 600 !important;
        border-radius: 8px !important;
        box-shadow: 0 0 14px rgba(56, 189, 248, 0.25) !important;
    }}

    /* Hero Banner */
    .ds-hero {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 1.25rem;
        padding: 0.95rem 1.35rem;
        border-radius: 12px;
        border: 1px solid rgba(56, 139, 253, 0.24);
        margin-bottom: 0.85rem;
        {hero_bg_css}
        background-size: cover;
        background-position: right center;
        overflow: hidden;
    }}
    .ds-hero-left {{
        display: flex;
        align-items: center;
        gap: 1.3rem;
        flex-wrap: wrap;
    }}
    .ds-hero-title {{
        font-size: 2.05rem;
        font-weight: 800;
        letter-spacing: -0.025em;
        color: #ffffff;
        line-height: 1.05;
        margin: 0;
    }}
    .ds-hero-title span {{
        color: #38bdf8;
    }}
    .ds-hero-sub {{
        font-size: 0.92rem;
        font-weight: 500;
        color: #7dd3fc;
        margin-top: 0.25rem;
    }}
    .ds-hero-divider {{
        width: 1px;
        height: 44px;
        background: rgba(148, 163, 184, 0.35);
    }}
    .ds-hero-desc {{
        font-size: 0.86rem;
        color: #e2e8f0;
        line-height: 1.45;
        max-width: 380px;
    }}
    .ds-hero-chip {{
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 0.28rem 0.65rem;
        border-radius: 999px;
        background: rgba(8, 22, 42, 0.82);
        border: 1px solid rgba(56, 189, 248, 0.38);
        font-size: 0.72rem;
        font-weight: 600;
        color: #bae6fd;
        white-space: nowrap;
    }}

    /* KPI Row */
    .ds-kpi-grid {{
        display: grid;
        grid-template-columns: repeat(5, minmax(0, 1fr));
        gap: 0.75rem;
        margin-bottom: 0.85rem;
    }}
    .ds-kpi-card {{
        display: flex;
        align-items: center;
        gap: 0.8rem;
        background: linear-gradient(180deg, rgba(13, 28, 51, 0.92) 0%, rgba(8, 18, 34, 0.95) 100%);
        border: 1px solid rgba(56, 139, 253, 0.32);
        border-radius: 12px;
        padding: 0.72rem 0.95rem;
        box-shadow: inset 0 1px 0 rgba(125, 211, 252, 0.08), 0 6px 18px rgba(0, 0, 0, 0.28);
    }}
    .ds-kpi-card.status-active {{
        border-color: rgba(34, 197, 94, 0.55);
        background: linear-gradient(180deg, rgba(10, 36, 36, 0.92) 0%, rgba(8, 22, 32, 0.96) 100%);
        box-shadow: inset 0 1px 0 rgba(74, 222, 128, 0.14), 0 0 16px rgba(34, 197, 94, 0.12);
    }}
    .ds-kpi-card.status-error {{
        border-color: rgba(239, 68, 68, 0.6);
        background: linear-gradient(180deg, rgba(45, 14, 22, 0.92) 0%, rgba(24, 10, 18, 0.96) 100%);
    }}
    .ds-kpi-icon {{
        width: 42px;
        height: 42px;
        border-radius: 50%;
        display: flex;
        align-items: center;
        justify-content: center;
        flex-shrink: 0;
        background: rgba(37, 99, 235, 0.15);
        border: 1px solid rgba(56, 189, 248, 0.28);
    }}
    .ds-kpi-icon.teal {{
        background: rgba(20, 184, 166, 0.15);
        border-color: rgba(45, 212, 191, 0.32);
    }}
    .ds-kpi-icon.purple {{
        background: rgba(168, 85, 247, 0.15);
        border-color: rgba(192, 132, 252, 0.32);
    }}
    .ds-kpi-icon.green {{
        background: rgba(34, 197, 94, 0.14);
        border: 3px solid rgba(34, 197, 94, 0.8);
        border-top-color: rgba(34, 197, 94, 0.22);
    }}
    .ds-kpi-label {{
        font-size: 0.72rem;
        color: #94a3b8;
        font-weight: 500;
        line-height: 1.2;
        white-space: nowrap;
    }}
    .ds-kpi-value {{
        font-size: 1.55rem;
        font-weight: 800;
        color: #f8fafc;
        line-height: 1.15;
        font-variant-numeric: tabular-nums;
        margin-top: 2px;
    }}
    .ds-kpi-status {{
        font-size: 0.98rem;
        font-weight: 800;
        letter-spacing: 0.02em;
        color: #4ade80;
        margin-top: 3px;
    }}
    .ds-kpi-status.ready {{ color: #38bdf8; }}
    .ds-kpi-status.error {{ color: #f87171; }}

    /* Progress Bar Strip */
    .ds-progress-strip {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 1.15rem;
        background: linear-gradient(180deg, rgba(12, 26, 48, 0.92) 0%, rgba(8, 18, 34, 0.95) 100%);
        border: 1px solid rgba(56, 139, 253, 0.30);
        border-radius: 12px;
        padding: 0.65rem 1rem;
        margin-bottom: 0.85rem;
    }}
    .ds-file-block {{
        display: flex;
        align-items: center;
        gap: 0.75rem;
        min-width: 240px;
        padding-right: 1rem;
        border-right: 1px solid rgba(56, 139, 253, 0.2);
    }}
    .ds-file-icon {{
        width: 38px;
        height: 38px;
        border-radius: 9px;
        background: rgba(37, 99, 235, 0.22);
        border: 1px solid rgba(56, 189, 248, 0.38);
        display: flex;
        align-items: center;
        justify-content: center;
        flex-shrink: 0;
    }}
    .ds-file-name {{
        font-size: 0.88rem;
        font-weight: 700;
        color: #f8fafc;
        max-width: 195px;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }}
    .ds-file-meta {{
        font-size: 0.72rem;
        color: #94a3b8;
        margin-top: 2px;
    }}
    .ds-prog-center {{
        flex: 1;
        min-width: 200px;
    }}
    .ds-prog-top {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 5px;
    }}
    .ds-prog-title {{
        font-size: 0.8rem;
        font-weight: 600;
        color: #e2e8f0;
    }}
    .ds-prog-pct {{
        font-size: 0.84rem;
        font-weight: 700;
        color: #f8fafc;
        font-variant-numeric: tabular-nums;
    }}
    .ds-prog-track {{
        width: 100%;
        height: 9px;
        background: rgba(30, 58, 95, 0.75);
        border-radius: 999px;
        overflow: hidden;
    }}
    .ds-prog-fill {{
        height: 100%;
        border-radius: 999px;
        background: linear-gradient(90deg, #22c55e 0%, #34d399 65%, #38bdf8 100%);
        box-shadow: 0 0 10px rgba(34, 197, 94, 0.55);
        transition: width 0.25s ease;
    }}
    .ds-prog-sub {{
        font-size: 0.72rem;
        color: #94a3b8;
        margin-top: 5px;
    }}

    /* Dashboard Panel Cards */
    div[data-testid="stVerticalBlockBorderWrapper"] {{
        background: linear-gradient(180deg, rgba(11, 24, 44, 0.90) 0%, rgba(7, 16, 31, 0.95) 100%) !important;
        border: 1px solid rgba(56, 139, 253, 0.30) !important;
        border-radius: 12px !important;
        padding: 0.8rem 0.9rem !important;
        box-shadow: inset 0 1px 0 rgba(125, 211, 252, 0.08), 0 8px 24px rgba(0, 0, 0, 0.32) !important;
    }}

    .ds-panel-header {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 8px;
        margin-bottom: 0.65rem;
        padding-bottom: 0.45rem;
        border-bottom: 1px solid rgba(56, 139, 253, 0.18);
    }}
    .ds-panel-title {{
        display: flex;
        align-items: center;
        gap: 8px;
        font-size: 0.96rem;
        font-weight: 700;
        color: #f8fafc;
    }}
    .ds-live-tag {{
        font-size: 0.82rem;
        font-weight: 600;
        color: #4ade80;
    }}

    /* Video empty state & playback bar */
    .ds-video-empty {{
        height: 295px;
        border-radius: 10px;
        border: 1px dashed rgba(56, 189, 248, 0.35);
        background:
            radial-gradient(circle at 50% 45%, rgba(37, 99, 235, 0.14), rgba(6, 13, 24, 0.92)),
            repeating-linear-gradient(0deg, rgba(56, 189, 248, 0.03) 0px, rgba(56, 189, 248, 0.03) 1px, transparent 1px, transparent 24px),
            repeating-linear-gradient(90deg, rgba(56, 189, 248, 0.03) 0px, rgba(56, 189, 248, 0.03) 1px, transparent 1px, transparent 24px);
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        text-align: center;
        padding: 1.5rem;
        color: #94a3b8;
    }}
    .ds-video-empty h4 {{
        color: #e2e8f0;
        margin: 0.6rem 0 0.25rem 0;
        font-size: 0.98rem;
        font-weight: 700;
    }}
    .ds-video-empty p {{
        font-size: 0.8rem;
        margin: 0;
        max-width: 340px;
    }}
    .ds-playback-bar {{
        margin-top: 0.5rem;
        background: rgba(6, 14, 26, 0.9);
        border: 1px solid rgba(56, 139, 253, 0.2);
        border-radius: 8px;
        padding: 0.45rem 0.7rem;
    }}
    .ds-scrub-track {{
        width: 100%;
        height: 4px;
        background: rgba(148, 163, 184, 0.28);
        border-radius: 999px;
        margin-bottom: 0.4rem;
        position: relative;
    }}
    .ds-scrub-fill {{
        height: 100%;
        background: #38bdf8;
        border-radius: 999px;
    }}
    .ds-playback-controls {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        font-size: 0.74rem;
        color: #cbd5e1;
        font-variant-numeric: tabular-nums;
    }}

    /* Rescue Candidate Cards */
    .ds-cand-card {{
        display: flex;
        align-items: center;
        gap: 0.7rem;
        background: rgba(13, 28, 52, 0.82);
        border: 1px solid rgba(56, 139, 253, 0.24);
        border-radius: 10px;
        padding: 0.55rem 0.65rem;
        margin-bottom: 0.55rem;
        transition: border-color 0.15s ease, background 0.15s ease;
    }}
    .ds-cand-card:hover {{
        border-color: rgba(56, 189, 248, 0.55);
        background: rgba(17, 36, 66, 0.92);
    }}
    .ds-cand-thumb {{
        width: 60px;
        height: 60px;
        border-radius: 8px;
        object-fit: cover;
        border: 1px solid rgba(148, 163, 184, 0.3);
        flex-shrink: 0;
        background: #060d18;
    }}
    .ds-cand-thumb-placeholder {{
        width: 60px;
        height: 60px;
        border-radius: 8px;
        border: 1px solid rgba(56, 139, 253, 0.28);
        background: rgba(6, 13, 24, 0.9);
        display: flex;
        align-items: center;
        justify-content: center;
        color: #475569;
        font-size: 0.7rem;
        font-weight: 700;
        flex-shrink: 0;
    }}
    .ds-cand-info {{
        flex: 1;
        min-width: 0;
    }}
    .ds-cand-head {{
        display: flex;
        align-items: center;
        gap: 7px;
        margin-bottom: 3px;
    }}
    .ds-cand-id {{
        font-size: 0.92rem;
        font-weight: 800;
        color: #f8fafc;
    }}
    .ds-badge {{
        display: inline-block;
        padding: 1px 8px;
        border-radius: 999px;
        font-size: 0.65rem;
        font-weight: 800;
        letter-spacing: 0.04em;
        color: #ffffff;
        text-transform: uppercase;
    }}
    .ds-cand-stats {{
        font-size: 0.74rem;
        color: #cbd5e1;
        margin-bottom: 2px;
    }}
    .ds-cand-coords {{
        display: flex;
        align-items: center;
        gap: 4px;
        font-size: 0.71rem;
        color: #94a3b8;
        font-variant-numeric: tabular-nums;
    }}
    .ds-cand-chevron {{
        color: #64748b;
        font-size: 1.15rem;
        font-weight: 600;
        padding-left: 4px;
    }}
    .ds-cand-empty {{
        height: 152px;
        border-radius: 10px;
        border: 1px dashed rgba(56, 139, 253, 0.28);
        background: rgba(6, 14, 26, 0.65);
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        text-align: center;
        padding: 1.2rem;
        color: #94a3b8;
        font-size: 0.8rem;
        margin-bottom: 0.6rem;
    }}

    /* Triage Legend beside Donut */
    .ds-triage-legend {{
        display: flex;
        flex-direction: column;
        justify-content: center;
        gap: 0.78rem;
        padding-top: 2.2rem;
    }}
    .ds-triage-row {{
        display: grid;
        grid-template-columns: 11px 1fr auto;
        align-items: center;
        gap: 8px;
        font-size: 0.79rem;
        color: #e2e8f0;
        white-space: nowrap;
    }}
    .ds-triage-dot {{
        width: 11px;
        height: 11px;
        border-radius: 3px;
        flex-shrink: 0;
    }}

    /* Buttons global polish */
    .stButton > button, .stDownloadButton > button {{
        border-radius: 9px !important;
        font-weight: 600 !important;
        font-size: 0.82rem !important;
        transition: all 0.16s ease !important;
    }}
    .stDownloadButton > button {{
        font-size: 0.75rem !important;
        padding: 0.4rem 0.35rem !important;
        white-space: nowrap !important;
        min-height: 2.45rem !important;
    }}
    .stDownloadButton > button p {{
        font-size: 0.75rem !important;
        white-space: nowrap !important;
    }}
    .stButton > button[kind="primary"] {{
        background: linear-gradient(180deg, #2563eb 0%, #1d4ed8 100%) !important;
        border: 1px solid rgba(96, 165, 250, 0.65) !important;
        color: #ffffff !important;
        box-shadow: 0 0 16px rgba(37, 99, 235, 0.35) !important;
    }}
    .stButton > button[kind="primary"]:hover {{
        background: linear-gradient(180deg, #3b82f6 0%, #2563eb 100%) !important;
        box-shadow: 0 0 22px rgba(59, 130, 246, 0.5) !important;
    }}
    .stButton > button[kind="secondary"], .stDownloadButton > button {{
        background: rgba(14, 31, 58, 0.92) !important;
        border: 1px solid rgba(56, 139, 253, 0.38) !important;
        color: #e2e8f0 !important;
    }}
    .stButton > button[kind="secondary"]:hover, .stDownloadButton > button:hover {{
        background: rgba(24, 52, 92, 0.96) !important;
        border-color: rgba(56, 189, 248, 0.65) !important;
        color: #ffffff !important;
    }}

    /* Red Stop Analysis button override */
    .ds-stop-marker {{ display: none; }}
    div[data-testid="stColumn"]:has(.ds-stop-marker) button {{
        background: linear-gradient(180deg, rgba(153, 27, 27, 0.92) 0%, rgba(115, 22, 22, 0.96) 100%) !important;
        border: 1px solid rgba(248, 113, 113, 0.65) !important;
        color: #fee2e2 !important;
        min-height: 2.65rem !important;
        white-space: nowrap !important;
    }}
    div[data-testid="stColumn"]:has(.ds-stop-marker) button:hover {{
        background: linear-gradient(180deg, rgba(185, 28, 28, 0.96) 0%, rgba(153, 27, 27, 1) 100%) !important;
        border-color: #ef4444 !important;
        color: #ffffff !important;
    }}

    /* Compact sleek file uploader inside Actions card */
    [data-testid="stFileUploader"] {{
        padding: 0 !important;
    }}
    [data-testid="stFileUploader"] label {{
        display: none !important;
    }}
    [data-testid="stFileUploaderDropzone"] {{
        background: linear-gradient(180deg, rgba(29, 78, 216, 0.32) 0%, rgba(15, 42, 92, 0.62) 100%) !important;
        border: 1px solid rgba(56, 189, 248, 0.55) !important;
        border-radius: 10px !important;
        padding: 0.6rem 0.75rem !important;
        min-height: 0 !important;
    }}
    [data-testid="stFileUploaderDropzoneInstructions"] span {{
        font-size: 0.78rem !important;
        color: #e0f2fe !important;
    }}
    [data-testid="stFileUploaderDropzoneInstructions"] small {{
        font-size: 0.68rem !important;
        color: #93c5fd !important;
    }}
    [data-testid="stFileUploaderDropzone"] button {{
        background: #2563eb !important;
        color: #ffffff !important;
        border: 1px solid rgba(147, 197, 253, 0.55) !important;
        border-radius: 7px !important;
        font-size: 0.76rem !important;
        padding: 0.25rem 0.65rem !important;
    }}

    /* Dataframe & expanders dark polish */
    [data-testid="stDataFrame"] {{
        border: 1px solid rgba(56, 139, 253, 0.25);
        border-radius: 10px;
        overflow: hidden;
    }}
    details[data-testid="stExpander"] {{
        background: rgba(10, 22, 40, 0.85) !important;
        border: 1px solid rgba(56, 139, 253, 0.28) !important;
        border-radius: 10px !important;
    }}

    @media (max-width: 1100px) {{
        .ds-kpi-grid {{
            grid-template-columns: repeat(2, minmax(0, 1fr));
        }}
    }}
    </style>
    """


def render_hero_banner_html(detector_badge: str) -> str:
    return f"""
    <div class="ds-hero">
        <div class="ds-hero-left">
            <div>
                <div class="ds-hero-title">DisasterSight <span>AI</span></div>
                <div class="ds-hero-sub">From Drone Pixels to Rescue Decisions</div>
            </div>
            <div class="ds-hero-divider"></div>
            <div class="ds-hero-desc">
                AI-powered analysis of drone footage to detect survivors,
                estimate locations, and prioritize rescue operations.
            </div>
        </div>
        <div class="ds-hero-chip">{html.escape(detector_badge)}</div>
    </div>
    """


def render_kpi_row_html(
    survivor_candidates: int,
    human_observations: int,
    frames_processed: int,
    confirmed_candidates: int,
    status_text: str,
) -> str:
    status_upper = status_text.upper()
    is_running = "RUNNING" in status_upper or "ANALYS" in status_upper
    is_error = "ERROR" in status_upper
    card_cls = "status-error" if is_error else ("status-active" if (is_running or status_upper == "COMPLETE") else "")
    val_cls = "error" if is_error else ("" if (is_running or status_upper == "COMPLETE") else "ready")

    return f"""
    <div class="ds-kpi-grid">
        <div class="ds-kpi-card">
            <div class="ds-kpi-icon">{ICONS["users"]}</div>
            <div>
                <div class="ds-kpi-label">Survivor Candidates</div>
                <div class="ds-kpi-value">{survivor_candidates:,}</div>
            </div>
        </div>
        <div class="ds-kpi-card">
            <div class="ds-kpi-icon teal">{ICONS["binoculars"]}</div>
            <div>
                <div class="ds-kpi-label">Human Observations</div>
                <div class="ds-kpi-value">{human_observations:,}</div>
            </div>
        </div>
        <div class="ds-kpi-card">
            <div class="ds-kpi-icon">{ICONS["frames"]}</div>
            <div>
                <div class="ds-kpi-label">Frames Processed</div>
                <div class="ds-kpi-value">{frames_processed:,}</div>
            </div>
        </div>
        <div class="ds-kpi-card">
            <div class="ds-kpi-icon purple">{ICONS["target"]}</div>
            <div>
                <div class="ds-kpi-label">Confirmed Candidates</div>
                <div class="ds-kpi-value">{confirmed_candidates:,}</div>
            </div>
        </div>
        <div class="ds-kpi-card {card_cls}">
            <div class="ds-kpi-icon green"></div>
            <div>
                <div class="ds-kpi-label">System Status</div>
                <div class="ds-kpi-status {val_cls}">{html.escape(status_upper)}</div>
            </div>
        </div>
    </div>
    """


def render_progress_strip_html(
    video_name: str | None,
    video_meta: str,
    progress_pct: int,
    progress_detail: str,
    loaded: bool,
) -> str:
    safe_name = html.escape(video_name or "No drone footage loaded")
    safe_meta = html.escape(video_meta)
    safe_detail = html.escape(progress_detail)
    pct = max(0, min(100, int(progress_pct)))
    check_html = ICONS["check"] if loaded else ""
    return f"""
    <div class="ds-progress-strip">
        <div class="ds-file-block">
            <div class="ds-file-icon">{ICONS["video"]}</div>
            <div style="min-width:0; flex:1;">
                <div class="ds-file-name" title="{safe_name}">{safe_name}</div>
                <div class="ds-file-meta">{safe_meta}</div>
            </div>
            <div>{check_html}</div>
        </div>
        <div class="ds-prog-center">
            <div class="ds-prog-top">
                <span class="ds-prog-title">Analysis Progress</span>
                <span class="ds-prog-pct">{pct}%</span>
            </div>
            <div class="ds-prog-track">
                <div class="ds-prog-fill" style="width: {pct}%;"></div>
            </div>
            <div class="ds-prog-sub">{safe_detail}</div>
        </div>
    </div>
    """


def render_candidate_cards_html(candidates: dict[str, dict[str, Any]], max_items: int = 3) -> str:
    if not candidates:
        return """
        <div class="ds-cand-empty">
            <div style="font-size:1.4rem; margin-bottom:0.35rem; color:#38bdf8;">◎</div>
            <div style="font-weight:600; color:#cbd5e1; margin-bottom:0.25rem;">Awaiting Confirmed Candidates</div>
            <div>Repeated survivor detections (3+ observations) will appear here prioritized by triage score.</div>
        </div>
        """

    ordered = sorted(candidates.items(), key=lambda item: item[1]["triage_score"], reverse=True)[:max_items]
    cards = []
    for candidate_id, cand in ordered:
        priority = cand.get("priority", "LOW")
        badge_bg = PRIORITY_BG.get(priority, "#16a34a")
        badge_label = "MED" if priority == "MEDIUM" else priority
        thumb_uri = rgb_array_to_data_uri(cand.get("evidence"))
        if thumb_uri:
            thumb_html = f'<img class="ds-cand-thumb" src="{thumb_uri}" alt="{html.escape(candidate_id)}" />'
        else:
            thumb_html = f'<div class="ds-cand-thumb-placeholder">{html.escape(candidate_id)}</div>'
        cards.append(
            f"""
            <div class="ds-cand-card">
                {thumb_html}
                <div class="ds-cand-info">
                    <div class="ds-cand-head">
                        <span class="ds-cand-id">{html.escape(candidate_id)}</span>
                        <span class="ds-badge" style="background:{badge_bg};">{html.escape(badge_label)}</span>
                    </div>
                    <div class="ds-cand-stats">Conf: <strong>{cand['max_confidence']:.2f}</strong> &nbsp;&nbsp; Obs: <strong>{cand['observations']}</strong></div>
                    <div class="ds-cand-coords">{ICONS["pin_red"]} {cand['latitude']:.6f}, {cand['longitude']:.6f}</div>
                </div>
                <div class="ds-cand-chevron">›</div>
            </div>
            """
        )
    return "".join(cards)


def build_triage_donut(candidates: dict[str, dict[str, Any]]) -> tuple[go.Figure, dict[str, tuple[int, int]]]:
    """Return a dark transparent Plotly donut chart and per-priority (count, pct) breakdown."""
    counts = {"HIGH": 0, "MEDIUM": 0, "LOW": 0}
    for cand in candidates.values():
        p = cand.get("priority", "LOW")
        counts[p] = counts.get(p, 0) + 1
    total = sum(counts.values())

    breakdown = {
        key: (val, int(round((val / total) * 100)) if total else 0)
        for key, val in counts.items()
    }

    if total > 0:
        labels = ["High Priority", "Medium Priority", "Low Priority"]
        values = [counts["HIGH"], counts["MEDIUM"], counts["LOW"]]
        colors = [PRIORITY_COLORS["HIGH"], PRIORITY_COLORS["MEDIUM"], PRIORITY_COLORS["LOW"]]
        hover = "%{label}: %{value} (%{percent})<extra></extra>"
    else:
        labels = ["No Candidates"]
        values = [1]
        colors = ["#1e3a5f"]
        hover = "No confirmed candidates yet<extra></extra>"

    fig = go.Figure(
        data=[
            go.Pie(
                labels=labels,
                values=values,
                hole=0.68,
                sort=False,
                direction="clockwise",
                marker=dict(colors=colors, line=dict(color="#0a1628", width=3)),
                textinfo="none",
                hovertemplate=hover,
            )
        ]
    )
    fig.update_layout(
        showlegend=False,
        margin=dict(l=4, r=4, t=4, b=4),
        height=204,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        annotations=[
            dict(
                text=f"<b style='font-size:26px;color:#f8fafc;'>{total}</b><br><span style='font-size:11px;color:#94a3b8;'>Candidates</span>",
                x=0.5,
                y=0.5,
                font=dict(size=14, color="#f8fafc", family="Inter, sans-serif"),
                showarrow=False,
            )
        ],
    )
    return fig, breakdown


def build_observations_timeline(timeline_points: list[dict[str, Any]]) -> go.Figure:
    """Return a dark tactical dual-series Plotly timeline chart for detections & confirmed candidates."""
    if timeline_points:
        x_vals = [pt["label"] for pt in timeline_points]
        det_vals = [pt["detections"] for pt in timeline_points]
        cand_vals = [pt["confirmed"] for pt in timeline_points]
    else:
        x_vals = ["0:00", "0:30", "1:00", "1:30", "2:00"]
        det_vals = [0, 0, 0, 0, 0]
        cand_vals = [0, 0, 0, 0, 0]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=x_vals,
            y=det_vals,
            name="Detections",
            mode="lines+markers",
            line=dict(color="#38bdf8", width=2.4, shape="spline"),
            marker=dict(size=5.5, color="#38bdf8", line=dict(color="#081323", width=1)),
            fill="tozeroy",
            fillcolor="rgba(56, 189, 248, 0.14)",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x_vals,
            y=cand_vals,
            name="Confirmed Candidates",
            mode="lines+markers",
            line=dict(color="#22c55e", width=2.4, shape="spline"),
            marker=dict(size=5.5, color="#22c55e", line=dict(color="#081323", width=1)),
            fill="tozeroy",
            fillcolor="rgba(34, 197, 94, 0.10)",
        )
    )
    max_y = max(max(det_vals, default=0), max(cand_vals, default=0), 4)
    fig.update_layout(
        height=204,
        margin=dict(l=28, r=10, t=28, b=24),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="center",
            x=0.5,
            font=dict(size=11, color="#cbd5e1", family="Inter, sans-serif"),
        ),
        xaxis=dict(
            showgrid=True,
            gridcolor="rgba(56, 139, 253, 0.10)",
            tickfont=dict(size=10, color="#94a3b8"),
            zeroline=False,
            nticks=7,
        ),
        yaxis=dict(
            showgrid=True,
            gridcolor="rgba(56, 139, 253, 0.14)",
            tickfont=dict(size=10, color="#94a3b8"),
            zeroline=False,
            range=[0, max_y * 1.18],
        ),
        hovermode="x unified",
    )
    return fig


def render_leaflet_map_html(
    candidates: dict[str, dict[str, Any]],
    drone_lat: float,
    drone_lon: float,
    height_px: int = 338,
) -> str:
    """Build an interactive satellite Leaflet map with priority pins, zone overlay, and controls."""
    markers_payload = []
    for cid, cand in candidates.items():
        priority = cand.get("priority", "LOW")
        markers_payload.append(
            {
                "id": cid,
                "lat": float(cand["latitude"]),
                "lon": float(cand["longitude"]),
                "priority": priority,
                "short_priority": "MED" if priority == "MEDIUM" else priority,
                "color": PRIORITY_COLORS.get(priority, "#22c55e"),
                "confidence": round(float(cand.get("max_confidence", 0.0)), 2),
                "observations": int(cand.get("observations", 0)),
                "source": cand.get("source", "SAR"),
            }
        )

    center_lat = (
        sum(m["lat"] for m in markers_payload) / len(markers_payload)
        if markers_payload
        else float(drone_lat)
    )
    center_lon = (
        sum(m["lon"] for m in markers_payload) / len(markers_payload)
        if markers_payload
        else float(drone_lon)
    )
    markers_json = json.dumps(markers_payload)

    return f"""
    <!DOCTYPE html>
    <html>
    <head>
        <meta charset="utf-8" />
        <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
        <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
        <style>
            html, body, #map {{
                margin: 0;
                padding: 0;
                width: 100%;
                height: {height_px}px;
                background: #071322;
                font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
                border-radius: 10px;
                overflow: hidden;
            }}
            .leaflet-container {{
                background:
                    radial-gradient(circle at 50% 50%, rgba(18, 45, 78, 0.45), #06101e),
                    repeating-linear-gradient(0deg, rgba(56,189,248,0.06) 0 1px, transparent 1px 32px),
                    repeating-linear-gradient(90deg, rgba(56,189,248,0.06) 0 1px, transparent 1px 32px);
            }}
            .ds-pin-wrap {{
                display: flex;
                align-items: center;
                gap: 6px;
                transform: translate(-11px, -28px);
                pointer-events: auto;
            }}
            .ds-pin-svg {{
                filter: drop-shadow(0 3px 6px rgba(0, 0, 0, 0.7));
            }}
            .ds-pin-label {{
                background: rgba(8, 17, 31, 0.90);
                border: 1.5px solid var(--pin-color);
                color: #ffffff;
                padding: 2px 7px;
                border-radius: 6px;
                font-size: 11px;
                font-weight: 700;
                line-height: 1.15;
                white-space: nowrap;
                box-shadow: 0 3px 10px rgba(0,0,0,0.55);
            }}
            .ds-pin-label span {{
                display: block;
                font-size: 9px;
                font-weight: 600;
                opacity: 0.92;
            }}
            .ds-drone-marker {{
                width: 16px;
                height: 16px;
                border-radius: 50%;
                background: #38bdf8;
                border: 3px solid #ffffff;
                box-shadow: 0 0 0 6px rgba(56, 189, 248, 0.30);
            }}
            .leaflet-control-zoom a {{
                background: rgba(10, 22, 40, 0.92) !important;
                color: #f8fafc !important;
                border-color: rgba(56, 139, 253, 0.4) !important;
            }}
            .leaflet-control-zoom a:hover {{
                background: #1d4ed8 !important;
            }}
            .leaflet-control-layers {{
                background: rgba(10, 22, 40, 0.92) !important;
                color: #e2e8f0 !important;
                border: 1px solid rgba(56, 139, 253, 0.4) !important;
                border-radius: 8px !important;
            }}
            .leaflet-control-scale-line {{
                background: rgba(8, 17, 31, 0.85) !important;
                color: #e2e8f0 !important;
                border-color: #94a3b8 !important;
                font-size: 10px !important;
                font-weight: 600 !important;
            }}
            .ds-recenter-btn {{
                background: rgba(10, 22, 40, 0.92);
                border: 1px solid rgba(56, 139, 253, 0.45);
                color: #38bdf8;
                width: 30px;
                height: 30px;
                border-radius: 6px;
                cursor: pointer;
                display: flex;
                align-items: center;
                justify-content: center;
                font-size: 15px;
                font-weight: 700;
            }}
            .ds-recenter-btn:hover {{
                background: #1d4ed8;
                color: #ffffff;
            }}
        </style>
    </head>
    <body>
        <div id="map"></div>
        <script>
            const markers = {markers_json};
            const droneLat = {float(drone_lat)};
            const droneLon = {float(drone_lon)};
            const centerLat = {center_lat};
            const centerLon = {center_lon};

            const map = L.map('map', {{
                center: [centerLat, centerLon],
                zoom: 18,
                zoomControl: true,
                attributionControl: false
            }});

            const darkMap = L.tileLayer(
                'https://{{s}}.basemaps.cartocdn.com/dark_all/{{z}}/{{x}}/{{y}}{{r}}.png',
                {{ maxZoom: 20 }}
            );
            const streetMap = L.tileLayer(
                'https://{{s}}.tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png',
                {{ maxZoom: 19 }}
            );
            darkMap.addTo(map);

            L.control.layers(
                {{ "Dark Tactical": darkMap, "Street": streetMap }},
                null,
                {{ position: 'topright' }}
            ).addTo(map);
            L.control.scale({{ imperial: false, position: 'bottomright' }}).addTo(map);

            // Recenter control
            const Recenter = L.Control.extend({{
                options: {{ position: 'topleft' }},
                onAdd: function() {{
                    const btn = L.DomUtil.create('button', 'ds-recenter-btn');
                    btn.innerHTML = '⌖';
                    btn.title = 'Recenter on search zone';
                    btn.onclick = function(e) {{
                        L.DomEvent.stopPropagation(e);
                        map.setView([centerLat, centerLon], 18);
                    }};
                    return btn;
                }}
            }});
            map.addControl(new Recenter());

            // Drone telemetry anchor marker
            L.marker([droneLat, droneLon], {{
                icon: L.divIcon({{
                    className: '',
                    html: '<div class="ds-drone-marker"></div>',
                    iconSize: [16, 16],
                    iconAnchor: [8, 8]
                }})
            }}).addTo(map).bindPopup(
                '<b>Drone Telemetry Origin</b><br/>' + droneLat.toFixed(6) + ', ' + droneLon.toFixed(6)
            );

            // Search zone polygon around drone/high-priority area
            const zoneLat = markers.length ? (markers.find(m => m.priority === 'HIGH') || markers[0]).lat : droneLat;
            const zoneLon = markers.length ? (markers.find(m => m.priority === 'HIGH') || markers[0]).lon : droneLon;
            const d = 0.00028;
            L.polygon([
                [zoneLat + d * 0.9, zoneLon - d * 0.3],
                [zoneLat + d * 0.25, zoneLon + d * 1.15],
                [zoneLat - d * 0.95, zoneLon + d * 0.45],
                [zoneLat - d * 0.45, zoneLon - d * 1.1]
            ], {{
                color: '#ef4444',
                weight: 1.5,
                opacity: 0.75,
                fillColor: '#ef4444',
                fillOpacity: 0.22
            }}).addTo(map);

            const bounds = [[droneLat, droneLon]];
            markers.forEach((m) => {{
                bounds.push([m.lat, m.lon]);
                const pinHtml = `
                    <div class="ds-pin-wrap" style="--pin-color:${{m.color}};">
                        <svg class="ds-pin-svg" width="22" height="30" viewBox="0 0 24 32" fill="none">
                            <path d="M12 0C5.37 0 0 5.37 0 12c0 8.5 12 20 12 20s12-11.5 12-20C24 5.37 18.63 0 12 0z" fill="${{m.color}}" stroke="#ffffff" stroke-width="1.5"/>
                            <circle cx="12" cy="11.5" r="4.2" fill="#081323"/>
                        </svg>
                        <div class="ds-pin-label" style="background:${{m.color}}dd;">
                            ${{m.id}} <span>(${{m.short_priority}})</span>
                        </div>
                    </div>
                `;
                L.marker([m.lat, m.lon], {{
                    icon: L.divIcon({{
                        className: '',
                        html: pinHtml,
                        iconSize: [110, 32],
                        iconAnchor: [11, 28]
                    }})
                }}).addTo(map).bindPopup(
                    `<b>${{m.id}} — ${{m.priority}} PRIORITY</b><br/>` +
                    `Confidence: ${{(m.confidence * 100).toFixed(1)}}% | Obs: ${{m.observations}}<br/>` +
                    `Detector: ${{m.source}}<br/>` +
                    `GPS: ${{m.lat.toFixed(6)}}, ${{m.lon.toFixed(6)}}`
                );
            }});

            if (markers.length > 1) {{
                map.fitBounds(bounds, {{ padding: [45, 45], maxZoom: 19 }});
            }}
        </script>
    </body>
    </html>
    """


def generate_triage_report(result: dict[str, Any] | None, telemetry: dict[str, Any]) -> str:
    """Generate a human-reviewable Markdown rescue triage report."""
    lines = [
        "# DisasterSight AI — Rescue Triage Report",
        "",
        "> **Responsible Use Notice:** Every candidate below is an AI recommendation and requires visual and operational verification by trained human responders before dispatch.",
        "",
        "## Flight & Telemetry Context",
        f"- **Drone Origin:** `{telemetry['lat']:.6f}, {telemetry['lon']:.6f}`",
        f"- **Altitude AGL:** `{telemetry['altitude']:.1f} m`",
        f"- **Heading / Yaw:** `{telemetry['yaw']:.1f}°`",
        f"- **Frame Interval:** Every `{telemetry['process_every']}` frame(s)",
        f"- **Compute Device:** `{telemetry['device_label']}`",
        "",
    ]

    if not result:
        lines.extend([
            "## Analysis Summary",
            "No completed video analysis available yet. Upload recorded drone/SAR footage and run analysis to populate rescue candidates.",
        ])
        return "\n".join(lines)

    candidates = result.get("candidates", {})
    lines.extend([
        "## Analysis Summary",
        f"- **Timestamp:** {result['timestamp']}",
        f"- **Footage:** `{result['video_name']}`",
        f"- **Frames Processed:** {result['processed_frames']:,}",
        f"- **Human Observations:** {result['total_observations']:,}",
        f"- **Confirmed Candidates:** {len(candidates)}",
        f"- **Vehicle False-Positives Rejected:** {result['rejected_vehicles']:,}",
        f"- **Custom SAR Detector:** {'Active' if result['custom_available'] else 'Fallback Only'}",
        "",
        "## Prioritised Rescue Candidates",
        "",
    ])

    if not candidates:
        lines.append("No repeated survivor candidate reached the confirmation threshold (3 observations). Manual search remains required.")
    else:
        lines.append("| Candidate | Priority | Confidence | Observations | Triage Score | Detector | Estimated GPS (Approx.) |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- |")
        for cid, cand in sorted(candidates.items(), key=lambda item: item[1]["triage_score"], reverse=True):
            lines.append(
                f"| {cid} | {cand['priority']} | {cand['max_confidence']:.1%} | "
                f"{cand['observations']} | {cand['triage_score']:.2f} | {cand['source']} | "
                f"`{cand['latitude']:.6f}, {cand['longitude']:.6f}` |"
            )

    lines.extend(["", "---", "Status: `REQUIRES HUMAN REVIEW`"])
    return "\n".join(lines)
