"""
DengueScope: analytical dashboard for the Dengue symptom & exposure project (Phase III).

Run from the project root (or from the app/ folder):
    pip install streamlit plotly joblib scikit-learn pandas numpy
    streamlit run app/app.py

The dashboard only LOADS what the notebook exported (models/*.joblib, models/model_metadata.json,
outputs/tables/*.csv, data/processed/dengue_model_ready.csv). It trains nothing.

Inputs: only the 3 most influential features of every research question (ranked by the permutation
importance computed in the notebook; RQ1 has only two features). All other model features are held at the
typical-participant value of the survey.

Optional real media: create an `assets/` folder next to `models/` and drop in any of
    hero.mp4 (looping hero video), mosquito.jpg, blood.jpg, patient.jpg  (png/webp also work).
Missing files fall back to the built-in animated graphics, so the dashboard looks complete either way.

EDUCATIONAL PROJECT ONLY: not a medical device, must not be used to diagnose dengue.
"""
import base64
import html as _html
import json
import random
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

st.set_page_config(page_title="DengueScope | Dengue Analytics", page_icon="🩸", layout="wide",
                   initial_sidebar_state="expanded")


# ======================================================================================
# 1. Paths and cached loaders
# ======================================================================================
def find_root() -> Path:
    here = Path(__file__).resolve().parent
    for p in [here, *here.parents]:
        if (p / "models" / "model_metadata.json").exists():
            return p
    return here.parent


ROOT = find_root()
MODEL_DIR, TAB_DIR, FIG_DIR = ROOT / "models", ROOT / "outputs" / "tables", ROOT / "outputs" / "figures"


@st.cache_resource(show_spinner=False)
def load_artifacts():
    meta = json.loads((MODEL_DIR / "model_metadata.json").read_text())
    return meta, joblib.load(MODEL_DIR / "best_model.joblib"), joblib.load(MODEL_DIR / "all_models.joblib")


@st.cache_data(show_spinner=False)
def load_table(name):
    p = TAB_DIR / f"{name}.csv"
    return pd.read_csv(p, index_col=0) if p.exists() else None


@st.cache_data(show_spinner=False)
def load_data():
    return pd.read_csv(ROOT / "data" / "processed" / "dengue_model_ready.csv")


# ======================================================================================
# 2. Look and feel (CSS)
# ======================================================================================
CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
:root{--bg:#070b16;--card:rgba(255,255,255,.045);--line:rgba(255,255,255,.09);--txt:#e6eaf5;--mut:#93a0b8;
--red:#ff4d6d;--sky:#38bdf8;--teal:#2dd4bf;--amber:#fbbf24;}
html,body,.stApp{font-family:'Inter','Segoe UI',system-ui,sans-serif;}
.stApp{background:radial-gradient(1100px 560px at 88% -8%,rgba(255,77,109,.17),transparent 60%),
radial-gradient(900px 520px at -8% 18%,rgba(56,189,248,.12),transparent 60%),linear-gradient(180deg,#070b16,#0b1226 60%,#0a0f1e);
color:var(--txt);}
#MainMenu,footer{visibility:hidden;}
header[data-testid="stHeader"]{background:transparent;}
.block-container{padding-top:1.4rem;padding-bottom:3rem;max-width:1280px;position:relative;z-index:1;}
.stApp [data-testid="stMarkdownContainer"] p,.stApp [data-testid="stCaptionContainer"],
.stApp [data-testid="stWidgetLabel"] p,.stApp [data-testid="stWidgetLabel"] label{color:var(--txt)!important;}
.stApp [data-testid="stWidgetLabel"] p{font-size:.84rem;font-weight:500;color:#cfd7e8!important;}

/* sidebar */
section[data-testid="stSidebar"]{background:linear-gradient(180deg,#0a1022,#0c142a);border-right:1px solid var(--line);}
section[data-testid="stSidebar"] *{color:var(--txt);}
.brand{display:flex;align-items:center;gap:12px;padding:6px 4px 14px;}
.brand img{width:46px;height:46px;}
.brand-t{font-weight:800;font-size:1.25rem;letter-spacing:.2px;line-height:1.1;}
.brand-s{font-size:.72rem;color:var(--mut)!important;}
section[data-testid="stSidebar"] div[role="radiogroup"]{gap:6px;}
section[data-testid="stSidebar"] label[data-baseweb="radio"]{background:rgba(255,255,255,.035);border:1px solid transparent;
border-radius:12px;padding:9px 12px;width:100%;transition:all .25s ease;cursor:pointer;}
section[data-testid="stSidebar"] label[data-baseweb="radio"]:hover{background:rgba(255,77,109,.10);transform:translateX(3px);}
section[data-testid="stSidebar"] label[data-baseweb="radio"]>div:first-child{display:none;}
section[data-testid="stSidebar"] label[data-baseweb="radio"]:has(input:checked){background:linear-gradient(90deg,rgba(255,77,109,.28),rgba(255,77,109,.06));
border-color:rgba(255,77,109,.55);box-shadow:0 0 18px rgba(255,77,109,.18);}
section[data-testid="stSidebar"] label[data-baseweb="radio"] p{font-weight:600;font-size:.92rem;}
.side-h{font-size:.7rem;letter-spacing:1.4px;text-transform:uppercase;color:var(--mut)!important;margin:16px 0 6px;font-weight:700;}
.rq-tag{display:inline-block;font-size:.72rem;font-weight:700;padding:3px 10px;border-radius:999px;margin:10px 0 2px;
background:rgba(255,255,255,.06);border:1px solid var(--line);}

/* widgets */
div[data-baseweb="select"]>div{background:rgba(255,255,255,.06)!important;border:1px solid var(--line)!important;border-radius:10px!important;}
div[data-baseweb="select"] *{color:var(--txt)!important;}
div[data-baseweb="select"] svg{fill:var(--mut)!important;}
div[data-baseweb="popover"] ul,div[data-baseweb="popover"] li{background:#101a33!important;color:var(--txt)!important;}
div[data-baseweb="popover"] li:hover{background:#1c2c55!important;}
[data-testid="stSliderThumbValue"]{color:#fff!important;font-weight:700;}
[data-testid="stTickBarMin"],[data-testid="stTickBarMax"]{color:var(--mut)!important;}
[data-testid="stCheckbox"] p,[data-testid="stToggle"] p{color:var(--txt)!important;}
.stButton>button{width:100%;background:rgba(255,255,255,.06);border:1px solid var(--line);color:var(--txt);border-radius:10px;
font-weight:600;font-size:.78rem;padding:.35rem .2rem;transition:all .2s ease;}
.stButton>button:hover{border-color:var(--red);color:#fff;background:rgba(255,77,109,.14);transform:translateY(-1px);}
button[data-baseweb="tab"] p{color:var(--mut)!important;font-weight:600;}
button[data-baseweb="tab"][aria-selected="true"] p{color:#fff!important;}
div[data-baseweb="tab-highlight"]{background:var(--red)!important;}
div[data-baseweb="tab-border"]{background:var(--line)!important;}

/* animation */
@keyframes fadeUp{from{opacity:0;transform:translateY(16px)}to{opacity:1;transform:none}}
@keyframes pulse{0%,100%{transform:scale(1)}50%{transform:scale(1.09)}}
@keyframes drift{from{transform:translateY(112vh) rotate(0)}to{transform:translateY(-25vh) rotate(360deg)}}
@keyframes sheen{0%{background-position:-200% 0}100%{background-position:200% 0}}
.bgc{position:fixed;left:0;top:0;border-radius:50%;pointer-events:none;z-index:0;opacity:.06;
background:radial-gradient(circle,#6b0f1f 0 26%,#e11d48 32% 100%);animation:drift linear infinite;}

/* components */
.ph{display:flex;align-items:center;gap:16px;margin:2px 0 18px;animation:fadeUp .6s ease both;}
.ph img{width:58px;height:58px;}
.ph-t{font-size:1.75rem;font-weight:800;line-height:1.1;letter-spacing:-.3px;}
.ph-s{color:var(--mut)!important;font-size:.9rem;margin-top:3px;}
.hero{position:relative;border-radius:24px;overflow:hidden;border:1px solid var(--line);min-height:330px;animation:fadeUp .7s ease both;
box-shadow:0 20px 60px rgba(0,0,0,.45);}
.hero>img{position:absolute;inset:0;width:100%;height:100%;object-fit:cover;}
.hero-x{position:relative;padding:54px 48px;max-width:720px;}
.hero-k{display:inline-block;font-size:.72rem;letter-spacing:2px;text-transform:uppercase;font-weight:700;color:var(--red)!important;
background:rgba(255,77,109,.12);border:1px solid rgba(255,77,109,.4);padding:5px 12px;border-radius:999px;}
.hero-h{font-size:2.55rem;font-weight:800;line-height:1.08;margin:16px 0 12px;letter-spacing:-.8px;color:#fff!important;}
.hero-h b{background:linear-gradient(90deg,#ff4d6d,#fbbf24);-webkit-background-clip:text;background-clip:text;color:transparent!important;}
.hero-p{color:#c3cde0!important;font-size:1.02rem;line-height:1.55;}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:14px;margin:18px 0;}
.kpi{background:var(--card);border:1px solid var(--line);border-radius:16px;padding:16px 18px;animation:fadeUp .6s ease both;
transition:transform .25s ease,border-color .25s ease,box-shadow .25s ease;backdrop-filter:blur(8px);}
.kpi:hover{transform:translateY(-4px);border-color:rgba(255,77,109,.5);box-shadow:0 10px 30px rgba(255,77,109,.12);}
.kpi-l{font-size:.7rem;letter-spacing:1.2px;text-transform:uppercase;color:var(--mut)!important;font-weight:700;}
.kpi-v{font-size:1.65rem;font-weight:800;margin-top:4px;line-height:1.15;}
.kpi-n{font-size:.76rem;color:var(--mut)!important;margin-top:2px;}
.grid4{display:grid;grid-template-columns:repeat(auto-fit,minmax(250px,1fr));gap:14px;margin:6px 0 18px;}
.glass{background:var(--card);border:1px solid var(--line);border-radius:18px;padding:18px 20px;animation:fadeUp .7s ease both;
transition:transform .25s ease,border-color .25s ease;backdrop-filter:blur(8px);}
.glass:hover{transform:translateY(-4px);}
.rq-h{display:flex;align-items:center;gap:10px;font-weight:700;font-size:1rem;margin-bottom:10px;}
.rq-i{font-size:1.5rem;animation:pulse 2.6s ease-in-out infinite;}
.drv{margin:8px 0;font-size:.82rem;}
.drv-b{height:7px;border-radius:99px;background:rgba(255,255,255,.08);margin-top:4px;overflow:hidden;}
.drv-b>i{display:block;height:100%;border-radius:99px;}
.step{display:flex;gap:14px;align-items:flex-start;}
.step-n{min-width:34px;height:34px;border-radius:50%;display:flex;align-items:center;justify-content:center;font-weight:800;
background:linear-gradient(135deg,#ff4d6d,#be123c);color:#fff;}
.step-t{font-weight:700;}
.step-d{color:var(--mut)!important;font-size:.84rem;margin-top:2px;}
.verdict{border-radius:18px;padding:20px 22px;border:1px solid var(--line);animation:fadeUp .5s ease both;}
.verdict-l{font-size:.7rem;letter-spacing:1.3px;text-transform:uppercase;font-weight:700;opacity:.8;}
.verdict-v{font-size:2rem;font-weight:800;margin:4px 0;}
.verdict-d{font-size:.84rem;color:#c3cde0!important;}
.bar-lbl{font-size:.8rem;color:var(--mut)!important;}
.note{font-size:.78rem;color:var(--mut)!important;margin:2px 0 14px;}
.disc{font-size:.76rem;color:var(--mut)!important;border-left:3px solid var(--red);padding:4px 12px;margin-top:14px;}
.model-banner{display:flex;flex-wrap:wrap;gap:10px;align-items:center;}
.chip{display:inline-block;font-size:.76rem;font-weight:600;padding:5px 12px;border-radius:999px;background:rgba(255,255,255,.06);
border:1px solid var(--line);}
.chip.r{background:rgba(255,77,109,.14);border-color:rgba(255,77,109,.45);}
.chip.t{background:rgba(45,212,191,.12);border-color:rgba(45,212,191,.4);}
table.tbl{width:100%;border-collapse:collapse;font-size:.83rem;}
table.tbl th{text-align:right;color:var(--mut);font-weight:700;font-size:.7rem;letter-spacing:1px;text-transform:uppercase;
padding:9px 10px;border-bottom:1px solid var(--line);}
table.tbl th:first-child,table.tbl td:first-child{text-align:left;}
table.tbl td{text-align:right;padding:9px 10px;border-bottom:1px solid rgba(255,255,255,.05);color:var(--txt);}
table.tbl tr:hover td{background:rgba(255,255,255,.04);}
table.tbl td.best{color:#2dd4bf;font-weight:800;}
table.tbl td.sel{color:#ff8fa3;font-weight:700;}
[data-testid="stPlotlyChart"]{background:var(--card);border:1px solid var(--line);border-radius:18px;padding:8px 6px 2px;
animation:fadeUp .7s ease both;backdrop-filter:blur(8px);}
[data-testid="stImage"] img{border-radius:16px;border:1px solid var(--line);}
[data-testid="stVerticalBlockBorderWrapper"]{background:var(--card);border:1px solid var(--line)!important;border-radius:18px!important;
backdrop-filter:blur(8px);transition:border-color .3s ease,box-shadow .3s ease;}
[data-testid="stVerticalBlockBorderWrapper"]:hover{border-color:rgba(255,77,109,.45)!important;box-shadow:0 10px 34px rgba(255,77,109,.10);}
.scene{border-radius:22px;overflow:hidden;border:1px solid var(--line);box-shadow:0 20px 60px rgba(0,0,0,.45);animation:fadeUp .7s ease both;}
.scene img{width:100%;display:block;}
.live-dot{display:inline-block;width:9px;height:9px;border-radius:50%;background:#2dd4bf;margin-right:8px;box-shadow:0 0 0 0 rgba(45,212,191,.7);
animation:ping 1.6s infinite;}
@keyframes ping{0%{box-shadow:0 0 0 0 rgba(45,212,191,.6)}70%{box-shadow:0 0 0 10px rgba(45,212,191,0)}100%{box-shadow:0 0 0 0 rgba(45,212,191,0)}}
.sec{display:flex;align-items:center;font-size:1.05rem;font-weight:800;margin:22px 0 10px;}
.sec small{color:var(--mut);font-weight:500;margin-left:10px;font-size:.78rem;}
.hero-v{position:absolute;inset:0;width:100%;height:100%;object-fit:cover;opacity:.5;}
.hero.media::after{content:"";position:absolute;inset:0;background:linear-gradient(90deg,rgba(7,11,22,.88),rgba(7,11,22,.2));}
.hero-x{z-index:2;}
.hero{min-height:0!important;border-radius:22px;background:linear-gradient(120deg,rgba(255,77,109,.16),rgba(56,189,248,.08) 60%,rgba(255,255,255,.02));}
.hero-x{padding:38px 44px!important;max-width:none!important;}
.hero-h{font-size:2.3rem!important;margin:12px 0 8px!important;}
.hero-stats{display:flex;flex-wrap:wrap;gap:12px;margin-top:26px;}
.hero-stats>div{flex:1 1 150px;padding:12px 16px;border-radius:14px;background:rgba(255,255,255,.06);border:1px solid var(--line);backdrop-filter:blur(6px);}
.hero-stats b{display:block;font-size:1.4rem;font-weight:800;color:#fff!important;line-height:1.2;}
.hero-stats span{font-size:.7rem;letter-spacing:1.2px;text-transform:uppercase;color:var(--mut)!important;font-weight:700;}
.vis{position:relative;border-radius:20px;overflow:hidden;border:1px solid var(--line);height:230px;animation:fadeUp .8s ease both;
transition:transform .3s ease,box-shadow .3s ease;}
.vis:hover{transform:translateY(-5px);box-shadow:0 16px 40px rgba(255,77,109,.18);}
.vis>img{width:100%;height:100%;object-fit:cover;display:block;}
.vis-c{position:absolute;left:0;right:0;bottom:0;padding:26px 16px 12px;background:linear-gradient(0deg,rgba(7,11,22,.92),transparent);}
.vis-t{font-weight:700;font-size:.95rem;color:#fff!important;}
.vis-d{font-size:.76rem;color:#b6c2d8!important;}
/* ===== input interface polish ===== */
/* input cards */
[data-testid="stVerticalBlockBorderWrapper"]:has(.rq-h){padding:6px 8px 10px;background:linear-gradient(160deg,rgba(255,255,255,.07),rgba(255,255,255,.02));
box-shadow:0 8px 28px rgba(0,0,0,.30);}
.rq-h{padding:10px 14px;margin:2px 0 14px;border-radius:12px;background:rgba(255,255,255,.05);border:1px solid var(--line);
border-left:4px solid currentColor;font-size:1rem;letter-spacing:.2px;}
.rq-i{animation:none!important;font-size:1.3rem;}
/* each widget sits in its own soft tile */
[data-testid="stVerticalBlockBorderWrapper"]:has(.rq-h) [data-testid="stSlider"],
[data-testid="stVerticalBlockBorderWrapper"]:has(.rq-h) [data-testid="stSelectbox"],
[data-testid="stVerticalBlockBorderWrapper"]:has(.rq-h) [data-testid="stToggle"]{background:rgba(255,255,255,.04);border:1px solid var(--line);
border-radius:14px;padding:10px 14px 8px;margin-bottom:10px;transition:border-color .2s ease,background .2s ease;}
[data-testid="stVerticalBlockBorderWrapper"]:has(.rq-h) [data-testid="stSlider"]:hover,
[data-testid="stVerticalBlockBorderWrapper"]:has(.rq-h) [data-testid="stSelectbox"]:hover,
[data-testid="stVerticalBlockBorderWrapper"]:has(.rq-h) [data-testid="stToggle"]:hover{border-color:rgba(255,77,109,.5);background:rgba(255,77,109,.06);}
/* sliders: gradient track, glowing round thumb, value badge */
div[data-baseweb="slider"] div[role="slider"]{background:linear-gradient(135deg,#ff4d6d,#fb7185)!important;border:3px solid #fff!important;
height:22px!important;width:22px!important;box-shadow:0 0 0 5px rgba(255,77,109,.22),0 4px 12px rgba(0,0,0,.5)!important;transition:box-shadow .2s ease,transform .2s ease;}
div[data-baseweb="slider"] div[role="slider"]:hover,div[data-baseweb="slider"] div[role="slider"]:focus{transform:scale(1.12);
box-shadow:0 0 0 9px rgba(255,77,109,.28),0 4px 14px rgba(0,0,0,.55)!important;}
div[data-baseweb="slider"]>div>div:first-child{height:8px!important;border-radius:99px!important;}
[data-testid="stSliderThumbValue"]{background:rgba(255,77,109,.18);border:1px solid rgba(255,77,109,.5);border-radius:8px;padding:1px 8px;font-size:.78rem;}
/* toggles */
[data-testid="stToggle"] label{display:flex;align-items:center;gap:10px;cursor:pointer;}
[data-testid="stToggle"] label>div:first-child{transform:scale(1.15);}
[data-testid="stToggle"] [role="checkbox"][aria-checked="true"],[data-testid="stToggle"] input:checked+div{background-color:#2dd4bf!important;}
/* selectbox */
div[data-baseweb="select"]>div{min-height:42px;transition:border-color .2s ease,box-shadow .2s ease;}
div[data-baseweb="select"]>div:hover,div[data-baseweb="select"]>div:focus-within{border-color:var(--red)!important;box-shadow:0 0 0 3px rgba(255,77,109,.18);}
/* quick-profile buttons as pills */
.stButton>button{border-radius:999px;padding:.5rem .8rem;background:linear-gradient(135deg,rgba(255,255,255,.08),rgba(255,255,255,.03));letter-spacing:.2px;}
.stButton>button:hover{box-shadow:0 6px 18px rgba(255,77,109,.25);}
.stButton>button:active{transform:scale(.97);}
/* sidebar inputs */
section[data-testid="stSidebar"] [data-testid="stSlider"],section[data-testid="stSidebar"] [data-testid="stSelectbox"],
section[data-testid="stSidebar"] [data-testid="stToggle"]{background:rgba(255,255,255,.04);border:1px solid var(--line);border-radius:12px;padding:8px 12px 6px;margin-bottom:8px;}
.rq-tag{padding:5px 12px;margin:14px 0 6px;border-left:3px solid currentColor;border-radius:8px;background:rgba(255,255,255,.05);}
/* motion: ranking bars */
@keyframes grow{from{transform:scaleX(0)}to{transform:scaleX(1)}}
.race-r{display:grid;grid-template-columns:150px 1fr 56px;align-items:center;gap:12px;margin:9px 0;font-size:.84rem;}
.race-n{font-weight:600;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}
.race-t{height:12px;border-radius:99px;background:rgba(255,255,255,.07);overflow:hidden;}
.race-f{display:block;height:100%;border-radius:99px;background:linear-gradient(90deg,#38bdf8,#2dd4bf);transform-origin:left;animation:grow 1.1s cubic-bezier(.2,.8,.2,1) both;}
.race-f.sel{background:linear-gradient(90deg,#ff4d6d,#fbbf24);box-shadow:0 0 14px rgba(255,77,109,.5);}
.race-v{text-align:right;font-weight:700;color:var(--mut);}
"""

# ======================================================================================
# 3. Animated SVG motion graphics (rendered as <img>, so animations run without scripts)
# ======================================================================================
PAL = {"pos": "#ff4d6d", "neg": "#38bdf8", "pat": "#fbbf24", "teal": "#2dd4bf"}
RQ_COLORS = ["#fbbf24", "#38bdf8", "#ff4d6d", "#2dd4bf"]


def svg_uri(svg: str) -> str:
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode("utf-8")).decode()


def img_tag(svg: str, cls: str = "", style: str = "") -> str:
    return f'<img class="{cls}" style="{style}" src="{svg_uri(svg)}" alt=""/>'


def flat(s: str) -> str:
    """Collapse HTML to one line so Markdown never treats indentation as a code block."""
    return " ".join(line.strip() for line in s.strip().splitlines())


RBC_DEFS = ('<radialGradient id="rbc" cx="50%" cy="50%" r="50%"><stop offset="0%" stop-color="#6b0f1f"/>'
            '<stop offset="36%" stop-color="#a30f2d"/><stop offset="76%" stop-color="#e11d48"/>'
            '<stop offset="100%" stop-color="#ff7b93"/></radialGradient>')

MOSQ_CSS = ("<style>.wing{transform-box:fill-box;transform-origin:50% 100%;animation:flap .11s ease-in-out infinite alternate}"
            "@keyframes flap{from{transform:scaleX(1)}to{transform:scaleX(.5)}}</style>")


def mosquito_group(scale: float = 1.0) -> str:
    """Mosquito facing left, centred on (0, 0)."""
    return f"""<g transform="scale({scale})">
<g transform="translate(-10,-8) rotate(-28)"><ellipse class="wing" cx="0" cy="-22" rx="8" ry="27" fill="rgba(186,230,253,.30)" stroke="rgba(186,230,253,.85)"/></g>
<g transform="translate(-4,-8) rotate(-2)"><ellipse class="wing" cx="0" cy="-22" rx="7" ry="25" fill="rgba(186,230,253,.22)" stroke="rgba(186,230,253,.75)"/></g>
<path d="M-14 8 L-22 26 L-31 38 M-8 9 L-6 28 L-11 43 M0 8 L10 27 L8 41" stroke="#94a3b8" stroke-width="1.5" fill="none" stroke-linecap="round"/>
<ellipse cx="20" cy="2" rx="31" ry="7.5" fill="#1b2030" stroke="#475069"/>
<path d="M5 -5 V9 M17 -6 V10 M29 -5 V9 M41 -3 V7" stroke="#cbd5e1" stroke-width="2" opacity=".65"/>
<ellipse cx="-12" cy="-1" rx="13" ry="10" fill="#2b3140" stroke="#475069"/>
<circle cx="-32" cy="0" r="7" fill="#2b3140" stroke="#475069"/><circle cx="-34.5" cy="-2" r="2.3" fill="#ff4d6d"/>
<path d="M-38 2 L-66 13" stroke="#e2e8f0" stroke-width="1.9" stroke-linecap="round"/>
<path d="M-35 -5 Q-42 -16 -52 -19" stroke="#94a3b8" stroke-width="1.2" fill="none"/></g>"""


def hero_svg() -> str:
    """Calm, static hero background (no moving elements)."""
    return """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 380" preserveAspectRatio="xMidYMid slice">
<defs><linearGradient id="bg" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#0a1022"/><stop offset=".55" stop-color="#16101f"/><stop offset="1" stop-color="#2a0f1d"/></linearGradient>
<radialGradient id="gl" cx="80%" cy="20%" r="55%"><stop offset="0" stop-color="#ff4d6d" stop-opacity=".25"/><stop offset="1" stop-color="#ff4d6d" stop-opacity="0"/></radialGradient></defs>
<rect width="1200" height="380" fill="url(#bg)"/><rect width="1200" height="380" fill="url(#gl)"/>
<path d="M0 330 H380 L410 330 L430 290 L452 362 L476 250 L500 345 L520 330 H1200" fill="none" stroke="#ff4d6d" stroke-width="2.4" opacity=".55" stroke-linecap="round" stroke-linejoin="round" stroke-dasharray="1300" stroke-dashoffset="1300">
<animate attributeName="stroke-dashoffset" values="1300;0;0;-1300" keyTimes="0;.45;.6;1" dur="6s" repeatCount="indefinite"/></path></svg>"""


def transmission_svg() -> str:
    """Bite -> virus in the bloodstream -> fever. Loops slowly, 3 labelled stages."""
    virus = "".join(
        f'<g><animateMotion dur="7s" begin="{b}s" repeatCount="indefinite" path="M330,112 C400,100 460,126 530,112 S640,104 700,112"/>'
        f'<circle r="7" fill="none" stroke="#fbbf24" stroke-width="4" stroke-dasharray="2 3.6"/><circle r="4.2" fill="#fbbf24"/></g>'
        for b in (0, 1.6, 3.2, 4.8))
    cells = "".join(
        f'<g><animateMotion dur="{d}s" begin="-{b}s" repeatCount="indefinite" path="M330,112 C400,124 460,98 530,112 S640,120 700,112"/>'
        f'<ellipse rx="9" ry="6" fill="url(#rbc)" opacity=".85"/></g>'
        for b, d in ((0, 9), (2, 9), (4, 9), (6, 9), (8, 9)))
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 200" preserveAspectRatio="xMidYMid meet">{MOSQ_CSS}
<defs>{RBC_DEFS}<linearGradient id="bgt" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#0d1530"/><stop offset="1" stop-color="#241024"/></linearGradient></defs>
<rect width="900" height="200" fill="url(#bgt)"/>
<path d="M300,112 C400,100 460,126 530,112 S640,104 730,112" fill="none" stroke="rgba(255,77,109,.18)" stroke-width="34" stroke-linecap="round"/>
<path d="M300,112 C400,100 460,126 530,112 S640,104 730,112" fill="none" stroke="rgba(255,77,109,.35)" stroke-width="2" stroke-dasharray="6 8"/>
{cells}{virus}
<g><animateMotion dur="7s" repeatCount="indefinite" path="M-30,40 C60,10 130,90 230,60 S300,70 290,95" keyPoints="0;1;1" keyTimes="0;.6;1" calcMode="linear"/>
<g transform="scale(-1,1)">{mosquito_group(.55)}</g></g>
<circle cx="296" cy="104" r="6" fill="#ff4d6d" opacity="0"><animate attributeName="opacity" values="0;0;.9;0" keyTimes="0;.55;.62;1" dur="7s" repeatCount="indefinite"/>
<animate attributeName="r" values="4;4;16;4" keyTimes="0;.55;.7;1" dur="7s" repeatCount="indefinite"/></circle>
<rect x="793" y="34" width="14" height="96" rx="7" fill="rgba(255,255,255,.08)" stroke="rgba(255,255,255,.35)"/>
<circle cx="800" cy="142" r="15" fill="#ff4d6d"><animate attributeName="opacity" values=".7;1;.7" dur="1.6s" repeatCount="indefinite"/></circle>
<rect x="797" y="120" width="6" height="22" rx="3" fill="#ff4d6d"><animate attributeName="y" values="120;120;50;50;120" keyTimes="0;.4;.75;.9;1" dur="7s" repeatCount="indefinite"/>
<animate attributeName="height" values="22;22;92;92;22" keyTimes="0;.4;.75;.9;1" dur="7s" repeatCount="indefinite"/></rect>
<g font-family="Inter,Segoe UI,Arial" font-size="13" font-weight="700" fill="#93a0b8" text-anchor="middle">
<text x="150" y="182"><tspan fill="#fbbf24">1</tspan>  Mosquito bite</text><text x="515" y="182"><tspan fill="#fbbf24">2</tspan>  Virus spreads in the blood</text>
<text x="800" y="182"><tspan fill="#fbbf24">3</tspan>  Fever and symptoms</text></g></svg>"""


def chase_svg() -> str:
    """Overview scene: a swarm of mosquitoes flies in from the left, a terrified patient runs away to the right.
    One 7 s loop: the patient enters first, the swarm closes in behind, both leave on the right, then it repeats."""
    T, X0, X1 = 7, -100, 1300                      # loop length (s), patient start / end x
    KT = "0;.25;.5;.75;1"
    xp = [X0 + (X1 - X0) * k / 4 for k in range(5)]  # patient x at each key time

    def swing(cx, cy, a, flip=False):
        v = f"{-a} {cx} {cy};{a} {cx} {cy};{-a} {cx} {cy}" if flip else f"{a} {cx} {cy};{-a} {cx} {cy};{a} {cx} {cy}"
        return f'<animateTransform attributeName="transform" type="rotate" values="{v}" dur=".7s" repeatCount="indefinite"/>'

    def mosquito(scale, ys, gaps, amp, wob, buzz=False):
        """Flies left -> right, always a few steps behind the patient; the gap shrinks and grows so it lunges."""
        pos = ";".join(f"{x - g:.0f} {y}" for x, g, y in zip(xp, gaps, ys))
        wv = f"0 0;0 {-amp};0 0;0 {amp};0 0"
        spl = ";".join([".45 0 .55 1"] * 4)
        txt = (f'<text x="{-52 * scale - 4:.0f}" y="-4" text-anchor="end" font-family="Arial,sans-serif" font-size="11" font-style="italic" '
               f'font-weight="700" fill="#bae6fd">bzz<animate attributeName="opacity" values=".1;.9;.1" dur=".4s" repeatCount="indefinite"/></text>') if buzz else ""
        return (f'<g><animateTransform attributeName="transform" type="translate" values="{pos}" keyTimes="{KT}" dur="{T}s" repeatCount="indefinite"/>'
                f'<g><animateTransform attributeName="transform" type="translate" values="{wv}" keyTimes="{KT}" calcMode="spline" keySplines="{spl}" dur="{wob}s" repeatCount="indefinite"/>'
                f'{txt}<g transform="rotate(9)"><g transform="scale(-1,1)">{mosquito_group(scale)}</g></g></g></g>')

    swarm = "".join((
        mosquito(.62, [120, 112, 126, 110, 118], [275, 205, 125, 150, 140], 8, 1.1),
        mosquito(.56, [140, 132, 142, 130, 138], [310, 180, 95, 185, 180], 7, 1.3),
        mosquito(.70, [96, 100, 78, 96, 90], [350, 245, 170, 200, 160], 10, .8, buzz=True),
        mosquito(.78, [78, 70, 92, 74, 80], [200, 150, 62, 110, 100], 9, .9, buzz=True)))
    sweat = "".join(
        f'<path d="M0 0 q5 9 0 15 q-5 -6 0 -15z" fill="#7dd3fc"><animateTransform attributeName="transform" type="translate" '
        f'values="{x} {y};{x - 46} {y - 14}" dur=".9s" begin="{b}s" repeatCount="indefinite"/>'
        f'<animate attributeName="opacity" values="1;0" dur=".9s" begin="{b}s" repeatCount="indefinite"/></path>'
        for x, y, b in ((-4, -150, 0), (10, -138, .3), (-12, -128, .6)))
    lines = "".join(
        f'<path d="M{x} {y} h{w}" stroke="rgba(255,255,255,.35)" stroke-width="3" stroke-linecap="round">'
        f'<animate attributeName="opacity" values="0;.8;0" dur=".7s" begin="{b}s" repeatCount="indefinite"/></path>'
        for x, y, w, b in ((-70, -100, 34, 0), (-90, -70, 44, .2), (-64, -40, 30, .4), (-100, -120, 36, .5)))
    dust = "".join(
        f'<circle cx="-18" cy="-4" r="5" fill="rgba(255,255,255,.28)"><animateTransform attributeName="transform" type="translate" '
        f'values="0 0;-60 -10" dur=".8s" begin="{b}s" repeatCount="indefinite"/><animate attributeName="opacity" values=".5;0" dur=".8s" begin="{b}s" repeatCount="indefinite"/></circle>'
        for b in (0, .27, .54))
    patient = (
        '<g transform="rotate(7)"><g><animateTransform attributeName="transform" type="translate" values="0 0;0 -7;0 0" dur=".35s" repeatCount="indefinite"/>'
        '<g><path d="M0 -50 L-4 0" stroke="#1f2937" stroke-width="12" stroke-linecap="round">' + swing(0, -50, 48) + '</path>'
        '<path d="M0 -50 L4 0" stroke="#1f2937" stroke-width="12" stroke-linecap="round">' + swing(0, -50, 48, flip=True) + '</path></g>'
        '<path d="M-18 -104 Q-20 -50 -14 -46 L14 -46 Q20 -50 18 -104 Q0 -112 -18 -104Z" fill="#1f6f78"/>'
        '<path d="M0 -98 L-22 -66" stroke="#f1c7a3" stroke-width="9" stroke-linecap="round">' + swing(0, -98, 55, flip=True) + '</path>'
        '<path d="M0 -98 L22 -66" stroke="#f1c7a3" stroke-width="9" stroke-linecap="round">' + swing(0, -98, 55) + '</path>'
        '<rect x="-7" y="-116" width="14" height="14" rx="5" fill="#f1c7a3"/>'
        '<circle cx="0" cy="-134" r="22" fill="#f1c7a3"/><path d="M-22 -138 Q-22 -160 0 -160 Q22 -160 22 -138 Q10 -150 0 -148 Q-12 -150 -22 -138Z" fill="#1f2937"/>'
        '<ellipse cx="-12" cy="-124" rx="6" ry="4" fill="#ff4d6d" opacity=".45"/><ellipse cx="12" cy="-124" rx="6" ry="4" fill="#ff4d6d" opacity=".45"/>'
        '<path d="M-14 -147 l8 -3 M14 -147 l-8 -3" stroke="#1f2937" stroke-width="2.2" stroke-linecap="round"/>'
        '<circle cx="-8" cy="-139" r="5.5" fill="#fff"/><circle cx="8" cy="-139" r="5.5" fill="#fff"/>'
        '<circle cx="-11" cy="-139" r="2.4" fill="#1f2937"/><circle cx="5" cy="-139" r="2.4" fill="#1f2937"/>'   # pupils: looking back at the swarm
        '<ellipse cx="0" cy="-123" rx="5" ry="6" fill="#7c2d2d"><animate attributeName="ry" values="6;3.5;6" dur=".35s" repeatCount="indefinite"/></ellipse>'
        + sweat + '</g></g>')
    return ("""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 230" preserveAspectRatio="xMidYMid slice">""" + MOSQ_CSS + """
<defs><linearGradient id="sky" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#0d1530"/><stop offset="1" stop-color="#2a0f1d"/></linearGradient>
<radialGradient id="dg" cx="10%" cy="40%" r="60%"><stop offset="0" stop-color="#ff4d6d" stop-opacity=".28"/><stop offset="1" stop-color="#ff4d6d" stop-opacity="0"/></radialGradient></defs>
<rect width="900" height="230" fill="url(#sky)"/><rect width="900" height="230" fill="url(#dg)"><animate attributeName="opacity" values=".6;1;.6" dur="1.4s" repeatCount="indefinite"/></rect>
<rect y="200" width="900" height="30" fill="#0a0f1e"/><path d="M0 214 H900" stroke="rgba(255,255,255,.22)" stroke-width="3" stroke-dasharray="26 22"/>
<g fill="#2dd4bf" opacity=".35" font-family="Arial" font-weight="700" font-size="22">
<text x="120" y="60">+<animateTransform attributeName="transform" type="translate" values="0 0;-160 0" dur="6s" repeatCount="indefinite"/></text>
<text x="700" y="40">+<animateTransform attributeName="transform" type="translate" values="0 0;-300 0" dur="8s" repeatCount="indefinite"/></text>
<text x="880" y="90">+<animateTransform attributeName="transform" type="translate" values="0 0;-420 0" dur="9s" repeatCount="indefinite"/></text></g>
<g transform="translate(0 200)"><g><animateMotion dur=\"""" + str(T) + """s" repeatCount="indefinite" path="M""" + f"{X0},0 L{X1},0" + """"/>""" + lines + dust + patient + """
<text x="-38" y="-140" text-anchor="end" font-family="Arial,Helvetica,sans-serif" font-size="15" font-weight="800" fill="#fbbf24">HELP!<animate attributeName="opacity" values="1;.25;1" dur=".5s" repeatCount="indefinite"/></text></g></g>
""" + swarm + """</svg>""")


def race_bars(tb: pd.DataFrame, selected: str) -> str:
    """Models ranked by AUC; bars grow in one after another."""
    d = tb["AUC"].sort_values(ascending=False)
    rows = ""
    for i, (name, v) in enumerate(d.items()):
        w = max(4, min(100, (float(v) - .5) / .5 * 100))
        cls = "race-f sel" if name == selected else "race-f"
        rows += (f'<div class="race-r"><span class="race-n">{_html.escape(str(name))}</span><div class="race-t">'
                 f'<i class="{cls}" style="width:{w:.1f}%;animation-delay:{i * .14:.2f}s"></i></div><span class="race-v">{float(v):.3f}</span></div>')
    return flat(f'<div class="glass"><div class="side-h" style="margin-top:0">AUC ranking, tuned models</div>{rows}</div>')


def icon_svg(kind: str) -> str:
    if kind == "drop":
        body = ('<g transform="translate(32,34)"><g><animateTransform attributeName="transform" type="scale" values="1;1.08;1" dur="1.6s" repeatCount="indefinite"/>'
                '<g transform="translate(-32,-34)"><path d="M32 6 C32 6 12 28 12 40 a20 20 0 0 0 40 0 C52 28 32 6 32 6Z" fill="url(#g)"/>'
                '<path d="M22 40 a10 10 0 0 0 8 10" stroke="#fff" stroke-width="3" fill="none" opacity=".55" stroke-linecap="round"/></g></g></g>')
    elif kind == "ecg":
        body = ('<circle cx="32" cy="32" r="27" fill="none" stroke="#ff4d6d" stroke-opacity=".35" stroke-width="2"/>'
                '<path d="M6 34 H20 L25 22 L32 46 L38 12 L44 38 L48 34 H58" fill="none" stroke="url(#g)" stroke-width="3.4" '
                'stroke-linecap="round" stroke-linejoin="round" stroke-dasharray="120" stroke-dashoffset="120">'
                '<animate attributeName="stroke-dashoffset" from="120" to="0" dur="1.8s" repeatCount="indefinite"/></path>')
    elif kind == "cells":
        body = ('<g fill="url(#rbc)"><circle cx="22" cy="24" r="13"><animate attributeName="cy" values="24;19;24" dur="2.4s" repeatCount="indefinite"/></circle>'
                '<circle cx="42" cy="30" r="11"><animate attributeName="cy" values="30;36;30" dur="2s" repeatCount="indefinite"/></circle>'
                '<circle cx="28" cy="46" r="9"><animate attributeName="cy" values="46;42;46" dur="1.8s" repeatCount="indefinite"/></circle></g>')
    else:   # mosquito
        body = f'<g transform="translate(38,34)">{mosquito_group(.5)}</g>'
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">{MOSQ_CSS}<defs>{RBC_DEFS}'
            '<linearGradient id="g" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#ff7b93"/><stop offset="1" stop-color="#be123c"/></linearGradient></defs>'
            f'{body}</svg>')


def patient_svg(temp_f: float, prob: float) -> str:
    """Patient + thermometer. Thermometer height follows the temperature, face flush and heartbeat follow the probability."""
    frac = float(np.clip((temp_f - 99) / 7, 0, 1))
    y_top, h = 210 - frac * 160, frac * 160 + 2
    flush = round(min(.8, prob * .9), 2)
    sweat = ""
    if prob >= .5:
        for x0, d in ((208, 2.0), (92, 2.6)):
            sweat += (f'<path d="M{x0} 98 q6 10 0 17 q-6 -7 0 -17z" fill="#7dd3fc"><animateTransform attributeName="transform" type="translate" '
                      f'values="0 0;0 24;0 0" dur="{d}s" repeatCount="indefinite"/><animate attributeName="opacity" values="1;0;1" dur="{d}s" repeatCount="indefinite"/></path>')
    mouth_y = 150 + (6 if prob >= .5 else -2)
    beat = f"{max(1.0, 3.4 - 2.2 * prob):.2f}"
    ticks = "".join(f'<path d="M290 {210 - (t - 99) / 7 * 160:.1f} h8" stroke="#64748b"/>'
                    f'<text x="303" y="{214 - (t - 99) / 7 * 160:.1f}" font-size="10" fill="#94a3b8" font-family="Inter,Arial">{t}</text>' for t in range(99, 107))
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 360 300">{MOSQ_CSS}<defs>
<linearGradient id="bg" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#0d1530"/><stop offset="1" stop-color="#1c1022"/></linearGradient>
<linearGradient id="hg" x1="0" y1="1" x2="0" y2="0"><stop offset="0" stop-color="#be123c"/><stop offset="1" stop-color="#ff6b81"/></linearGradient></defs>
<rect width="360" height="300" rx="20" fill="url(#bg)"/>
<path d="M20 36 H62 L68 24 L75 50 L83 8 L91 58 L97 36 H140 L146 24 L153 50 L161 8 L169 58 L175 36 H232" fill="none" stroke="#2dd4bf" stroke-width="2.2"
stroke-linecap="round" stroke-linejoin="round" stroke-dasharray="460" stroke-dashoffset="460"><animate attributeName="stroke-dashoffset" from="460" to="0" dur="{beat}s" repeatCount="indefinite"/></path>
<path d="M60 300 Q60 220 125 204 L175 204 Q240 220 240 300Z" fill="#1f6f78"/><path d="M128 204 L150 232 L172 204Z" fill="#e8f1f2"/>
<rect x="136" y="170" width="28" height="40" rx="10" fill="#e0b48f"/>
<circle cx="150" cy="128" r="52" fill="#f1c7a3"/>
<path d="M98 122 Q100 70 150 68 Q200 70 202 122 Q190 94 150 91 Q110 94 98 122Z" fill="#1f2937"/>
<ellipse cx="120" cy="148" rx="15" ry="9" fill="#ff4d6d" opacity="{flush}"/><ellipse cx="180" cy="148" rx="15" ry="9" fill="#ff4d6d" opacity="{flush}"/>
<circle cx="130" cy="130" r="4.2" fill="#1f2937"/><circle cx="170" cy="130" r="4.2" fill="#1f2937"/>
<path d="M136 {mouth_y + 6} Q150 {mouth_y - 2} 164 {mouth_y + 6}" stroke="#7c3f2c" stroke-width="3" fill="none" stroke-linecap="round"/>{sweat}
<rect x="265" y="40" width="22" height="172" rx="11" fill="rgba(255,255,255,.10)" stroke="rgba(255,255,255,.28)"/>
<circle cx="276" cy="228" r="22" fill="rgba(255,255,255,.10)" stroke="rgba(255,255,255,.28)"/><circle cx="276" cy="228" r="15" fill="#be123c"/>
<rect x="271" y="{y_top:.1f}" width="10" height="{h:.1f}" rx="5" fill="url(#hg)"><animate attributeName="y" from="214" to="{y_top:.1f}" dur="1.3s" fill="freeze" calcMode="spline" keyTimes="0;1" keySplines=".2 .8 .2 1"/>
<animate attributeName="height" from="0" to="{h:.1f}" dur="1.3s" fill="freeze" calcMode="spline" keyTimes="0;1" keySplines=".2 .8 .2 1"/></rect>{ticks}
<g transform="translate(0,0)"><animateMotion dur="9s" repeatCount="indefinite" path="M230,70 C260,30 330,40 335,90 S250,140 230,70"/>{mosquito_group(.5)}</g></svg>"""


def scene_svg(kind: str) -> str:
    """Illustrations for the Overview visual strip (used when no photo is supplied)."""
    rnd = random.Random({"blood": 11, "mosquito": 5}.get(kind, 1))
    if kind == "blood":
        items = ""
        for _ in range(16):
            r, x, y = rnd.randint(16, 46), rnd.randint(0, 520), rnd.randint(0, 300)
            d = rnd.randint(5, 11)
            items += (f'<g><circle cx="{x}" cy="{y}" r="{r}" fill="url(#rbc)" opacity="{rnd.uniform(.5, .95):.2f}"/>'
                      f'<ellipse cx="{x}" cy="{y}" rx="{r * .42:.0f}" ry="{r * .3:.0f}" fill="#5a0b19" opacity=".55"/>'
                      f'<animateTransform attributeName="transform" type="translate" values="0 0;{rnd.randint(-30, 30)} {rnd.randint(-22, 22)};0 0" '
                      f'dur="{d}s" repeatCount="indefinite"/></g>')
        for _ in range(14):
            items += (f'<circle cx="{rnd.randint(0, 520)}" cy="{rnd.randint(0, 300)}" r="{rnd.randint(3, 6)}" fill="#fde68a" opacity=".7">'
                      f'<animate attributeName="opacity" values=".3;.9;.3" dur="{rnd.randint(2, 5)}s" repeatCount="indefinite"/></circle>')
        inner = items
    elif kind == "mosquito":
        dots = "".join(f'<circle cx="{rnd.randint(0, 520)}" cy="{rnd.randint(0, 300)}" r="{rnd.randint(1, 3)}" fill="#7dd3fc" opacity=".35"/>' for _ in range(40))
        inner = (dots + '<g><animateMotion dur="11s" repeatCount="indefinite" path="M380,120 C470,40 520,150 400,200 S200,260 160,170 S300,60 380,120"/>'
                 + mosquito_group(1.9) + '</g>')
    else:
        return patient_svg(103.5, .62)
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 520 300" preserveAspectRatio="xMidYMid slice">{MOSQ_CSS}<defs>{RBC_DEFS}'
            '<linearGradient id="bg" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#0d1530"/><stop offset="1" stop-color="#2a0f1d"/></linearGradient></defs>'
            f'<rect width="520" height="300" fill="url(#bg)"/>{inner}</svg>')


@st.cache_data(show_spinner=False)
def asset_uri(stem: str, kind: str = "image"):
    """data-URI of assets/<stem>.<ext> if the file exists (and is small enough), else None."""
    exts = {"image": [("jpg", "image/jpeg"), ("jpeg", "image/jpeg"), ("png", "image/png"), ("webp", "image/webp")],
            "video": [("mp4", "video/mp4"), ("webm", "video/webm")]}[kind]
    for folder in (ROOT / "assets", ROOT / "app" / "assets", Path(__file__).resolve().parent / "assets"):
        for ext, mime in exts:
            f = folder / f"{stem}.{ext}"
            if f.exists() and f.stat().st_size < 12_000_000:
                return f"data:{mime};base64," + base64.b64encode(f.read_bytes()).decode()
    return None


def visual_strip():
    """Mosquito / blood / patient cards: real photo if supplied, animated illustration otherwise."""
    cards = ""
    for stem, title, desc in (("mosquito", "The vector", "Aedes mosquitoes spread dengue between people"),
                              ("blood", "The blood", "Infection changes blood and shows up as fever and pain"),
                              ("patient", "The patient", "Symptoms and exposure are what the survey recorded")):
        uri = asset_uri(stem)
        pic = f'<img src="{uri}" alt=""/>' if uri else img_tag(scene_svg(stem), style="width:100%;height:100%;object-fit:cover")
        cards += f'<div class="vis">{pic}<div class="vis-c"><div class="vis-t">{title}</div><div class="vis-d">{desc}</div></div></div>'
    st.markdown(flat(f'<div class="grid4" style="grid-template-columns:repeat(auto-fit,minmax(260px,1fr))">{cards}</div>'), unsafe_allow_html=True)


ADVICE = {
    "low": (["Your symptom pattern looks", "less like dengue. Rest, drink fluids", "and see a doctor if fever persists."], "Thank you, doctor."),
    "mid": (["Some of your signs match dengue.", "Keep track of fever and pain and", "please arrange a check-up soon."], "I will, doctor."),
    "high": (["Your pattern matches dengue.", "Please get tested and see a doctor", "today. Stay hydrated and rest."], "I will go right away."),
}


def consult_svg(temp_f: float, prob: float) -> str:
    """Doctor advising a patient. Doctor's message, patient's colour and mood follow the model output."""
    band = "high" if prob >= .6 else ("mid" if prob >= .3 else "low")
    lines, reply = ADVICE[band]
    flush = round(min(.8, prob * .9), 2)
    mouth = 190 if prob >= .5 else 184
    texts = "".join(f'<text x="236" y="{46 + i * 22}" font-size="14.5" fill="#0f172a" font-family="Inter,Segoe UI,Arial" font-weight="600">{t}</text>'
                    for i, t in enumerate(lines))
    sweat = ""
    if prob >= .5:
        sweat = ('<path d="M668 138 q6 10 0 17 q-6 -7 0 -17z" fill="#7dd3fc"><animateTransform attributeName="transform" type="translate" '
                 'values="0 0;0 24;0 0" dur="2.2s" repeatCount="indefinite"/></path>')
    plus = "".join(f'<text x="{x}" y="{y}" font-size="22" fill="#2dd4bf" opacity=".5" font-family="Arial" font-weight="700">+'
                   f'<animate attributeName="y" values="{y};{y - 18};{y}" dur="{d}s" repeatCount="indefinite"/></text>'
                   for x, y, d in ((560, 290, 4), (800, 120, 5), (70, 200, 6), (430, 300, 4.5)))
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 340" preserveAspectRatio="xMidYMid slice">{MOSQ_CSS}<defs>
<linearGradient id="wall" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#0d1530"/><stop offset="1" stop-color="#241024"/></linearGradient>
<linearGradient id="coat" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#ffffff"/><stop offset="1" stop-color="#dbe4ee"/></linearGradient></defs>
<rect width="900" height="340" fill="url(#wall)"/><rect y="296" width="900" height="44" fill="#0a0f1e"/>
<rect x="20" y="18" width="150" height="84" rx="12" fill="#0a0f1e" stroke="rgba(255,255,255,.18)"/>
<path d="M30 62 H62 L70 44 L80 84 L90 30 L100 76 L108 62 H160" fill="none" stroke="#2dd4bf" stroke-width="2.4" stroke-linecap="round"
stroke-linejoin="round" stroke-dasharray="260" stroke-dashoffset="260"><animate attributeName="stroke-dashoffset" from="260" to="0" dur="{max(1.2, 3.2 - 2 * prob):.1f}s" repeatCount="indefinite"/></path>
<text x="32" y="94" font-size="10" fill="#93a0b8" font-family="Arial">HEART RATE</text>
<rect x="740" y="24" width="120" height="86" rx="10" fill="rgba(255,255,255,.05)" stroke="rgba(255,255,255,.14)"/>
<path d="M792 40 h16 v14 h14 v16 h-14 v14 h-16 v-14 h-14 v-16 h14z" fill="#ff4d6d" opacity=".85"/>{plus}
<g><animateTransform attributeName="transform" type="translate" values="0 0;0 -3;0 0" dur="3s" repeatCount="indefinite"/>
<path d="M50 340 Q50 232 130 214 L190 214 Q270 232 270 340Z" fill="url(#coat)"/><path d="M134 214 L160 258 L186 214Z" fill="#2dd4bf"/>
<path d="M160 258 V340" stroke="#cbd5e1" stroke-width="2"/>
<path d="M132 218 Q118 292 160 298 Q202 292 188 218" stroke="#334155" stroke-width="4" fill="none" stroke-linecap="round"/><circle cx="160" cy="300" r="8" fill="#94a3b8" stroke="#475569" stroke-width="2"/>
<path d="M206 262 h18 v-8 h10 v8 h18 v-8" fill="none"/><rect x="214" y="250" width="54" height="70" rx="6" fill="#e2e8f0" stroke="#94a3b8" transform="rotate(-8 240 285)"/>
<g stroke="#94a3b8" stroke-width="2" transform="rotate(-8 240 285)"><path d="M222 268 h38 M222 280 h38 M222 292 h28 M222 304 h34"/></g>
<rect x="142" y="176" width="36" height="44" rx="12" fill="#e8b98f"/>
<circle cx="160" cy="146" r="48" fill="#e8b98f"/><path d="M110 140 Q108 92 160 90 Q212 92 210 140 Q196 112 160 110 Q124 112 110 140Z" fill="#1f2937"/>
<circle cx="143" cy="150" r="9" fill="none" stroke="#334155" stroke-width="2"/><circle cx="177" cy="150" r="9" fill="none" stroke="#334155" stroke-width="2"/><path d="M152 150 h16" stroke="#334155" stroke-width="2"/>
<circle cx="143" cy="150" r="3.6" fill="#1f2937"/><circle cx="177" cy="150" r="3.6" fill="#1f2937"/>
<path d="M142 172 Q160 188 178 172" stroke="#7c3f2c" stroke-width="3.2" fill="none" stroke-linecap="round"/></g>
<path d="M600 340 L600 288 H720 V340" fill="#1a2238" stroke="rgba(255,255,255,.12)"/>
<g><animateTransform attributeName="transform" type="rotate" values="0 660 200;-2.5 660 200;0 660 200" dur="3.4s" repeatCount="indefinite"/>
<path d="M590 340 Q590 236 650 218 L690 218 Q750 236 750 340Z" fill="#1f6f78"/><path d="M644 218 L670 250 L696 218Z" fill="#e8f1f2"/>
<rect x="652" y="182" width="36" height="42" rx="12" fill="#f1c7a3"/>
<circle cx="670" cy="150" r="48" fill="#f1c7a3"/><path d="M620 144 Q620 96 670 94 Q720 96 720 144 Q706 116 670 114 Q634 116 620 144Z" fill="#1f2937"/>
<ellipse cx="640" cy="168" rx="14" ry="9" fill="#ff4d6d" opacity="{flush}"/><ellipse cx="700" cy="168" rx="14" ry="9" fill="#ff4d6d" opacity="{flush}"/>
<circle cx="652" cy="150" r="4" fill="#1f2937"/><circle cx="688" cy="150" r="4" fill="#1f2937"/>
<path d="M654 {mouth} Q670 {mouth - 8 if prob < .5 else mouth + 2} 686 {mouth}" stroke="#7c3f2c" stroke-width="3" fill="none" stroke-linecap="round"/>{sweat}</g>
<g><animateMotion dur="10s" repeatCount="indefinite" path="M820,90 C860,50 890,110 840,140 S780,110 820,90"/>{mosquito_group(.45)}</g></svg>"""


def bg_cells() -> str:
    rnd = random.Random(3)
    out = ""
    for _ in range(9):
        s = rnd.randint(40, 120)
        out += (f'<span class="bgc" style="left:{rnd.randint(0, 95)}vw;width:{s}px;height:{s}px;'
                f'animation-duration:{rnd.randint(40, 80)}s;animation-delay:-{rnd.randint(0, 60)}s"></span>')
    return out


# ======================================================================================
# 4. Load artifacts and set up constants
# ======================================================================================
st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)
st.markdown(bg_cells(), unsafe_allow_html=True)

try:
    META, BEST_MODEL, ALL_MODELS = load_artifacts()
    DATA = load_data()
except FileNotFoundError:
    st.error("Model files not found. Run `notebooks/Dengue_End_to_End_Phase1_Phase2.ipynb` first "
             "(it creates the `models/` and `data/processed/` files), then restart the app.")
    st.stop()

FEATURES, LABELS = META["features"], META["labels"]
NUMERIC, BINARY, NOMINAL = META["numeric"], META["binary"], META["nominal"]
CATS, NINFO = META["categories"], META["numeric_info"]
TEMP_LOW, TEMP_HIGH = META["temp_window"]
RQ_GROUPS = META["rq_groups"]
RQ_COLOR = {g: RQ_COLORS[i] for i, g in enumerate(RQ_GROUPS)}
RQ_ICON = ["🌡️", "🤒", "🩸", "🦟"]
RQ_SHORT = {"RQ1": "Fever", "RQ2": "Symptoms", "RQ3": "Pain & vomiting", "RQ4": "Exposure"}
Y = DATA["dengue_positive"]


def short(c: str) -> str:
    return LABELS[c].split(" (")[0]


def rq_short(g: str) -> str:
    k = g.split()[0]
    return f"{k} {RQ_SHORT.get(k, '')}".strip()


# ---- typical participant and group profiles (median / most common value from the survey)
def profile(mask) -> dict:
    d = DATA[mask]
    out = {}
    for c in FEATURES:
        if c in NUMERIC:
            out[c] = float(d[c].median())
        else:
            out[c] = d[c].mode().iloc[0]
            if c in BINARY:
                out[c] = int(out[c])
    return out


REFERENCE = profile(Y >= 0)
PROFILES = {"Typical": REFERENCE, "Positive": profile(Y == 1), "Negative": profile(Y == 0)}


# ---- the 3 most influential features of each RQ (permutation importance from the notebook)
def top_features(k: int = 3) -> dict:
    imp = load_table("step_e_permutation_importance")
    out = {}
    for g, cols in RQ_GROUPS.items():
        if imp is not None and "AUC drop" in imp:
            ranked = imp.loc[[c for c in cols if c in imp.index]].sort_values("AUC drop", ascending=False).index.tolist()
        else:
            ranked = list(cols)
        out[g] = ranked[:k]
    return out


INPUT_GROUPS = top_features(3)
INPUT_FEATURES = [c for cols in INPUT_GROUPS.values() for c in cols]
RANGE = {c: (NINFO[c]["min"], NINFO[c]["max"]) for c in NUMERIC}
POS_RATE = {c: DATA.groupby(c)["dengue_positive"].mean().to_dict() for c in NOMINAL}
RQ3_NUMERIC = next((c for g, cols in INPUT_GROUPS.items() if g.startswith("RQ3") for c in cols if c in NUMERIC), "muscle_pain")


# ======================================================================================
# 5. Input state (sidebar widgets are kept alive across pages)
# ======================================================================================
def state_value(c, v):
    if c == "temp_f":
        return float(np.clip(v, TEMP_LOW, TEMP_HIGH))
    if c in NUMERIC:
        return int(round(np.clip(v, *RANGE[c])))
    if c in BINARY:
        return bool(v)
    return v


def apply_profile(name: str):
    for c in INPUT_FEATURES:
        st.session_state[f"in_{c}"] = state_value(c, PROFILES[name][c])


for _c in INPUT_FEATURES:
    _k = f"in_{_c}"
    if _k not in st.session_state:
        st.session_state[_k] = state_value(_c, REFERENCE[_c])
    else:
        st.session_state[_k] = st.session_state[_k]      # keeps the value while the widget is hidden on other pages


def current_values() -> dict:
    v = dict(REFERENCE)
    for c in INPUT_FEATURES:
        x = st.session_state[f"in_{c}"]
        v[c] = float(x) if c in NUMERIC else (int(x) if c in BINARY else x)
    return v


def render_input(c: str):
    key = f"in_{c}"
    if c == "temp_f":
        st.slider(LABELS[c], float(TEMP_LOW), float(TEMP_HIGH), step=0.5, key=key)
    elif c in NUMERIC:
        st.slider(LABELS[c], int(RANGE[c][0]), int(RANGE[c][1]), step=1, key=key)
    elif c in BINARY:
        st.toggle(LABELS[c], key=key)
    else:
        st.selectbox(LABELS[c], CATS[c], key=key)


def profile_buttons(prefix: str):
    cols = st.columns(len(PROFILES))
    for col, name in zip(cols, PROFILES):
        col.button(name, key=f"{prefix}_{name}", on_click=apply_profile, args=(name,))


def input_panel():
    """Sidebar version (used on the Live Visualizations page)."""
    st.markdown('<div class="side-h">Patient input</div>', unsafe_allow_html=True)
    profile_buttons("sb")
    for gi, (g, cols) in enumerate(INPUT_GROUPS.items()):
        st.markdown(f'<span class="rq-tag" style="color:{RQ_COLORS[gi]}">{RQ_ICON[gi]} {rq_short(g)}</span>', unsafe_allow_html=True)
        for c in cols:
            render_input(c)
    st.markdown('<div class="note">Quick profiles use the survey median of all, positive or negative participants. '
                'All other model inputs stay at the typical value.</div>', unsafe_allow_html=True)


# ======================================================================================
# 6. Model calls and analysis (cached per input combination)
# ======================================================================================
def to_frame(rows: list) -> pd.DataFrame:
    df = pd.DataFrame(rows)[FEATURES].copy()
    t = pd.to_numeric(df["temp_f"], errors="coerce")
    df["temp_f"] = t.where(t.between(TEMP_LOW, TEMP_HIGH))
    return df


def predict(rows: list, model=None) -> np.ndarray:
    return (model or BEST_MODEL).predict_proba(to_frame(rows))[:, 1]


def grid_for(c: str) -> np.ndarray:
    if c == "temp_f":
        return np.arange(TEMP_LOW, TEMP_HIGH + 0.01, 0.5)
    return np.arange(int(RANGE[c][0]), int(RANGE[c][1]) + 1, 1.0)


@st.cache_data(show_spinner=False)
def analyse(key: tuple) -> dict:
    v = dict(zip(FEATURES, key))
    prob = float(predict([v])[0])

    alt = predict([{**v, c: REFERENCE[c]} for c in INPUT_FEATURES])
    drivers = pd.DataFrame({"feature": INPUT_FEATURES, "label": [short(c) for c in INPUT_FEATURES],
                            "delta": (prob - alt) * 100})
    alt_rq = predict([{**v, **{c: REFERENCE[c] for c in cols}} for cols in INPUT_GROUPS.values()])
    rq = pd.DataFrame({"rq": [rq_short(g) for g in INPUT_GROUPS], "delta": (prob - alt_rq) * 100})

    sweeps = {}
    for c in ("temp_f", "fever_days", RQ3_NUMERIC):
        xs = grid_for(c)
        sweeps[c] = (xs, predict([{**v, c: x} for x in xs]) * 100)

    xs, ys = grid_for("temp_f"), grid_for(RQ3_NUMERIC)
    z = predict([{**v, "temp_f": x, RQ3_NUMERIC: y} for y in ys for x in xs]).reshape(len(ys), len(xs)) * 100

    agree = pd.DataFrame({"model": list(ALL_MODELS), "p": [float(predict([v], m)[0]) * 100 for m in ALL_MODELS.values()]})
    return {"prob": prob, "drivers": drivers, "rq": rq, "sweeps": sweeps, "heat": (xs, ys, z), "agree": agree}


# ======================================================================================
# 7. Plot and HTML helpers
# ======================================================================================
def rgba(hex_color: str, a: float) -> str:
    h = hex_color.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{a})"


def style_fig(fig, title: str = "", height: int = 380):
    fig.update_layout(
        title=dict(text=f"<b>{title}</b>" if title else "", x=0.02, y=0.97, font=dict(size=14, color="#e6eaf5")),
        height=height, margin=dict(l=18, r=18, t=56 if title else 20, b=18),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, Segoe UI, Arial", color="#aab6cc", size=12),
        legend=dict(orientation="h", y=-0.12, x=0.5, xanchor="center", bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(bgcolor="#101a33", font=dict(color="#fff")),
        transition=dict(duration=600, easing="cubic-in-out"),
    )
    fig.update_xaxes(gridcolor="rgba(255,255,255,.07)", zerolinecolor="rgba(255,255,255,.18)", linecolor="rgba(255,255,255,.12)")
    fig.update_yaxes(gridcolor="rgba(255,255,255,.07)", zerolinecolor="rgba(255,255,255,.18)", linecolor="rgba(255,255,255,.12)")
    return fig


def show(fig):
    st.plotly_chart(fig, theme=None, config={"displayModeBar": False})


def page_header(title: str, sub: str, icon: str):
    st.markdown(flat(f'<div class="ph">{img_tag(icon_svg(icon))}<div><div class="ph-t">{title}</div>'
                     + (f'<div class="ph-s">{sub}</div>' if sub else '') + '</div></div>'), unsafe_allow_html=True)


def kpi_row(items):
    cards = "".join(f'<div class="kpi"><div class="kpi-l">{l}</div><div class="kpi-v" style="color:{c}">{v}</div>'
                    f'<div class="kpi-n">{n}</div></div>' for l, v, n, c in items)
    st.markdown(flat(f'<div class="kpis">{cards}</div>'), unsafe_allow_html=True)


def html_table(df: pd.DataFrame, higher=(), lower=(), selected=None, digits=4) -> str:
    best = {}
    for c in higher:
        if c in df:
            best[c] = df[c].idxmax()
    for c in lower:
        if c in df:
            best[c] = df[c].idxmin()
    head = "<tr><th>Model</th>" + "".join(f"<th>{_html.escape(str(c))}</th>" for c in df.columns) + "</tr>"
    body = ""
    for idx, row in df.iterrows():
        tds = f'<td class="{"sel" if idx == selected else ""}">{_html.escape(str(idx))}</td>'
        for c in df.columns:
            val = row[c]
            txt = f"{val:.{digits}f}" if isinstance(val, (int, float, np.floating)) and not pd.isna(val) else _html.escape(str(val))
            tds += f'<td class="{"best" if best.get(c) == idx else ""}">{txt}</td>'
        body += f"<tr>{tds}</tr>"
    return flat(f'<div class="glass" style="overflow-x:auto"><table class="tbl">{head}{body}</table></div>')


def risk_style(prob: float):
    if prob >= .6:
        return PAL["pos"], "High"
    if prob >= .3:
        return PAL["pat"], "Moderate"
    return PAL["teal"], "Low"


# ======================================================================================
# 8. Pages
# ======================================================================================
def page_overview():
    t = META["test_metrics_best"]
    st.markdown(flat(f"""<div class="hero"><img src="{svg_uri(hero_svg())}" alt=""/><div class="hero-x">
<span class="hero-k">Dengue analytics · Bangladesh survey</span>
<div class="hero-h">Dengue risk, read from <b>symptoms</b> and <b>exposure</b></div>
<div class="hero-p">Set a patient profile below and the model responds instantly.</div>
<div class="hero-stats"><div><b>{META['n_rows']:,}</b><span>participants</span></div>
<div><b>{t['AUC']:.3f}</b><span>test AUC</span></div>
<div><b>{t['Accuracy']:.1%}</b><span>test accuracy</span></div>
<div><b>{META['best_model']}</b><span>selected model</span></div></div></div></div>"""), unsafe_allow_html=True)
    predictor_section()


def predictor_section():
    v = current_values()
    a = analyse(tuple(v[c] for c in FEATURES))
    prob = a["prob"]
    col, label = risk_style(prob)
    verdict = "Positive" if prob >= .5 else "Negative"

    # 1) chase scene: mosquitoes fly in, the frightened patient runs away
    st.markdown(flat(f'<div class="scene">{img_tag(chase_svg(), style="width:100%;height:230px;object-fit:cover;display:block")}</div>'), unsafe_allow_html=True)

    # 2) inputs: 3 most influential features per research question
    st.markdown('<div class="sec"><span class="live-dot"></span>Patient details<small>top 3 features of each research question</small></div>',
                unsafe_allow_html=True)
    profile_buttons("pg")
    cols = st.columns(len(INPUT_GROUPS), gap="medium")
    for gi, ((g, feats), holder) in enumerate(zip(INPUT_GROUPS.items(), cols)):
        with holder:
            with st.container(border=True):
                st.markdown(f'<div class="rq-h" style="color:{RQ_COLORS[gi]}"><span class="rq-i">{RQ_ICON[gi]}</span><span>{rq_short(g)}</span></div>',
                            unsafe_allow_html=True)
                for c in feats:
                    render_input(c)

    # 3) live result
    st.markdown('<div class="sec"><span class="live-dot"></span>Live prediction</div>', unsafe_allow_html=True)
    left, right = st.columns([1, 1.15], gap="medium")
    with left:
        fig = go.Figure(go.Indicator(
            mode="gauge+number", value=prob * 100, number=dict(suffix="%", font=dict(size=52, color=col)),
            title=dict(text="Probability of dengue positive", font=dict(size=14, color="#aab6cc")),
            gauge=dict(axis=dict(range=[0, 100], tickcolor="#64748b", tickfont=dict(color="#93a0b8")),
                       bar=dict(color=col, thickness=.3), bgcolor="rgba(0,0,0,0)", borderwidth=0,
                       steps=[dict(range=[0, 30], color="rgba(45,212,191,.16)"), dict(range=[30, 60], color="rgba(251,191,36,.16)"),
                              dict(range=[60, 100], color="rgba(255,77,109,.18)")],
                       threshold=dict(line=dict(color="#ffffff", width=3), thickness=.85, value=50))))
        show(style_fig(fig, height=300))
        st.markdown(flat(f"""<div class="verdict" style="background:{rgba(col, .10)};border-color:{rgba(col, .45)}">
<div class="verdict-l" style="color:{col}">{label} probability</div><div class="verdict-v">Model output: {verdict}</div>
<div class="verdict-d">Threshold 0.5. The model recognises a pattern from the survey, it does not diagnose.</div></div>"""), unsafe_allow_html=True)
    with right:
        d = a["drivers"].reindex(a["drivers"]["delta"].abs().sort_values().index)
        fig = go.Figure(go.Bar(x=d["delta"], y=d["label"], orientation="h", marker_color=[PAL["pos"] if x > 0 else PAL["neg"] for x in d["delta"]],
                               text=[f"{x:+.1f}" for x in d["delta"]], textposition="outside", cliponaxis=False, textfont=dict(color="#e6eaf5")))
        fig.update_xaxes(title="Change in probability vs a typical participant (pp)")
        show(style_fig(fig, "What moves this patient's probability", height=470))
    st.markdown('<div class="note">Red pushes towards Positive, blue towards Negative. Open Live Visualizations for more charts.</div>',
                unsafe_allow_html=True)
    st.markdown('<div class="disc">Educational project, not a medical tool. If you have a high fever or warning signs, see a doctor.</div>',
                unsafe_allow_html=True)


def page_live():
    page_header("Live Visualizations", "Every chart is computed from the patient input in the sidebar and redraws on each change.", "ecg")
    v = current_values()
    a = analyse(tuple(v[c] for c in FEATURES))
    prob = a["prob"]
    col, label = risk_style(prob)
    top = a["drivers"].reindex(a["drivers"]["delta"].abs().sort_values(ascending=False).index).iloc[0]
    n_same = int(((a["agree"]["p"] >= 50) == (prob >= .5)).sum())
    kpi_row([("Probability", f"{prob:.1%}", f"{label} band", col),
             ("Model output", "Positive" if prob >= .5 else "Negative", META["best_model"], PAL["pos"] if prob >= .5 else PAL["neg"]),
             ("Strongest driver", top["label"], f"{top['delta']:+.1f} percentage points", PAL["pat"]),
             ("Models agreeing", f"{n_same} / {len(ALL_MODELS)}", "with the selected model", PAL["teal"])])

    # ---- row 1: gauge + radar -----------------------------------------------------
    c1, c2 = st.columns([1, 1.25], gap="medium")
    with c1:
        fig = go.Figure(go.Indicator(
            mode="gauge+number", value=prob * 100, number=dict(suffix="%", font=dict(size=46, color=col)),
            gauge=dict(axis=dict(range=[0, 100], tickcolor="#64748b"), bar=dict(color=col, thickness=.3), bgcolor="rgba(0,0,0,0)", borderwidth=0,
                       steps=[dict(range=[0, 30], color="rgba(45,212,191,.16)"), dict(range=[30, 60], color="rgba(251,191,36,.16)"),
                              dict(range=[60, 100], color="rgba(255,77,109,.18)")],
                       threshold=dict(line=dict(color="#fff", width=3), thickness=.85, value=50))))
        show(style_fig(fig, "Probability of dengue positive", height=400))
    with c2:
        def scaled(c, val):
            if c in NUMERIC:
                lo, hi = RANGE[c]
                return float(np.clip((val - lo) / (hi - lo), 0, 1))
            if c in BINARY:
                return float(val)
            return float(POS_RATE[c].get(val, .5))

        def group_mean(c, mask):
            s = DATA.loc[mask, c]
            if c in NUMERIC:
                lo, hi = RANGE[c]
                return float(((s - lo) / (hi - lo)).mean())
            if c in BINARY:
                return float(s.mean())
            return float(s.map(POS_RATE[c]).mean())

        names = [short(c) for c in INPUT_FEATURES]
        fig = go.Figure()
        for nm, vals, color, fill in (("Positive group (mean)", [group_mean(c, Y == 1) for c in INPUT_FEATURES], PAL["pos"], .12),
                                      ("Negative group (mean)", [group_mean(c, Y == 0) for c in INPUT_FEATURES], PAL["neg"], .12),
                                      ("This patient", [scaled(c, v[c]) for c in INPUT_FEATURES], PAL["pat"], .30)):
            fig.add_trace(go.Scatterpolar(r=vals + vals[:1], theta=names + names[:1], name=nm, fill="toself", fillcolor=rgba(color, fill),
                                          line=dict(color=color, width=3 if nm == "This patient" else 1.6)))
        fig.update_layout(polar=dict(bgcolor="rgba(0,0,0,0)", radialaxis=dict(range=[0, 1], showticklabels=False, gridcolor="rgba(255,255,255,.10)"),
                                     angularaxis=dict(gridcolor="rgba(255,255,255,.10)", tickfont=dict(size=11, color="#cbd5e1"))))
        show(style_fig(fig, "Patient profile against the two survey groups", height=400))
    st.markdown('<div class="note">Axes are scaled 0 to 1 (range of the survey). Category inputs show the positive share of the chosen category.</div>',
                unsafe_allow_html=True)

    # ---- row 2: risk map + sensitivity ---------------------------------------------
    xs, ys, z = a["heat"]
    fig = go.Figure(go.Heatmap(z=z, x=xs, y=ys, zmin=0, zmax=100, zsmooth="best",
                               colorscale=[[0, "#0f766e"], [.35, "#2dd4bf"], [.5, "#fbbf24"], [1, "#ef4444"]],
                               colorbar=dict(title="%", thickness=10, tickfont=dict(color="#93a0b8")),
                               hovertemplate=f"{short('temp_f')}: %{{x}}<br>{short(RQ3_NUMERIC)}: %{{y}}<br>P(Positive): %{{z:.1f}}%<extra></extra>"))
    fig.add_trace(go.Scatter(x=[v["temp_f"]], y=[v[RQ3_NUMERIC]], mode="markers", name="This patient",
                             marker=dict(size=16, color=PAL["pat"], line=dict(color="#fff", width=2.5), symbol="diamond")))
    fig.update_xaxes(title=LABELS["temp_f"])
    fig.update_yaxes(title=LABELS[RQ3_NUMERIC])
    c1, c2 = st.columns([1, 1.3], gap="medium")
    with c1:
        show(style_fig(fig, "Risk map: temperature x pain", height=400))
    with c2:
        fig = make_subplots(rows=1, cols=3, subplot_titles=[short(c) for c in a["sweeps"]], horizontal_spacing=.07)
        for i, (c, (sx, sy)) in enumerate(a["sweeps"].items(), 1):
            fig.add_trace(go.Scatter(x=sx, y=sy, mode="lines", line=dict(color=PAL["pos"], width=3, shape="spline"),
                                     fill="tozeroy", fillcolor=rgba(PAL["pos"], .12), showlegend=False,
                                     hovertemplate="%{x}: %{y:.1f}%<extra></extra>"), row=1, col=i)
            fig.add_trace(go.Scatter(x=[v[c]], y=[prob * 100], mode="markers", showlegend=False,
                                     marker=dict(size=13, color=PAL["pat"], line=dict(color="#fff", width=2))), row=1, col=i)
            fig.update_yaxes(range=[0, 100], row=1, col=i, title="P(Positive) %" if i == 1 else None)
        fig.update_annotations(font=dict(size=12, color="#cbd5e1"))
        show(style_fig(fig, "Sensitivity: one input changes, the rest stay", height=400))

    # ---- row 3: drivers + RQ blocks ------------------------------------------------
    d = a["drivers"].reindex(a["drivers"]["delta"].abs().sort_values().index)
    fig = go.Figure(go.Bar(x=d["delta"], y=d["label"], orientation="h", marker_color=[PAL["pos"] if x > 0 else PAL["neg"] for x in d["delta"]],
                           text=[f"{x:+.1f}" for x in d["delta"]], textposition="outside", cliponaxis=False, textfont=dict(color="#e6eaf5")))
    fig.update_xaxes(title="percentage points vs typical participant")
    r = a["rq"]
    fig2 = go.Figure(go.Bar(x=r["rq"], y=r["delta"], marker_color=[RQ_COLORS[i] for i in range(len(r))],
                            text=[f"{x:+.1f}" for x in r["delta"]], textposition="outside", cliponaxis=False, textfont=dict(color="#e6eaf5")))
    fig2.update_yaxes(title="percentage points")
    c1, c2 = st.columns([1.2, 1], gap="medium")
    with c1:
        show(style_fig(fig, "Driver of each input", height=400))
    with c2:
        show(style_fig(fig2, "Contribution of each research question", height=400))

    # ---- row 4: distributions + model agreement -------------------------------------
    fig = make_subplots(rows=1, cols=2, subplot_titles=[short("temp_f"), short(RQ3_NUMERIC)], horizontal_spacing=.1)
    for i, c in enumerate(("temp_f", RQ3_NUMERIC), 1):
        for nm, mask, color in (("Positive", Y == 1, PAL["pos"]), ("Negative", Y == 0, PAL["neg"])):
            fig.add_trace(go.Histogram(x=DATA.loc[mask, c].dropna(), name=nm, histnorm="percent", opacity=.62, marker_color=color,
                                       nbinsx=14, showlegend=(i == 1)), row=1, col=i)
        fig.add_vline(x=v[c], line=dict(color=PAL["pat"], width=3, dash="dash"), row=1, col=i)
        fig.update_xaxes(title=LABELS[c], row=1, col=i)
    fig.update_layout(barmode="overlay")
    fig.update_yaxes(title="% of group", row=1, col=1)
    fig.update_annotations(font=dict(size=12, color="#cbd5e1"))
    ag = a["agree"].sort_values("p")
    fig2 = go.Figure(go.Bar(x=ag["p"], y=ag["model"], orientation="h", marker_color=[PAL["pos"] if p >= 50 else PAL["neg"] for p in ag["p"]],
                            text=[f"{p:.0f}%" for p in ag["p"]], textposition="outside", cliponaxis=False, textfont=dict(color="#e6eaf5")))
    fig2.add_vline(x=50, line=dict(color="#fff", width=1.5, dash="dot"))
    fig2.update_xaxes(range=[0, 112], title="P(Positive) %")
    c1, c2 = st.columns([1.2, 1], gap="medium")
    with c1:
        show(style_fig(fig, "Where the patient sits in the survey (dashed line)", height=380))
    with c2:
        show(style_fig(fig2, f"Do the {len(ALL_MODELS)} models agree?", height=380))


def page_performance():
    page_header("Model Performance", "", "cells")
    t = META["test_metrics_best"]
    kpi_row([("Accuracy", f"{t['Accuracy']:.3f}", "hold-out test", PAL["teal"]), ("F1", f"{t['F1']:.3f}", "hold-out test", PAL["neg"]),
             ("AUC", f"{t['AUC']:.3f}", "hold-out test", PAL["pat"]), ("RMSE", f"{t['RMSE']:.3f}", "lower is better", PAL["pos"])])

    tb = load_table("app_cv_step_D")
    hi, lo = ("Accuracy", "Precision", "Recall", "F1", "AUC"), ("MAE", "MSE", "RMSE", "Mean rank")
    if tb is not None:
        st.markdown(race_bars(tb, META["best_model"]), unsafe_allow_html=True)
    st.markdown('<div class="side-h">Tuned models (cross-validated)</div>', unsafe_allow_html=True)
    if tb is not None:
        st.markdown(html_table(tb.drop(columns=["Best parameters"], errors="ignore"), hi, lo, META["best_model"]), unsafe_allow_html=True)
    st.markdown('<div class="note">Best value per column in green. Mean rank = average rank on Accuracy, F1, AUC and RMSE. '
                'MAE, MSE and RMSE compare the predicted probability with the true 0/1 label.</div>', unsafe_allow_html=True)


def page_insights():
    page_header("Research Insights", "What the data says about each research question.", "mosquito")
    rq_names = list(RQ_GROUPS)
    choice = st.selectbox("Research question", rq_names)
    i = rq_names.index(choice)
    pos, neg = DATA[Y == 1], DATA[Y == 0]
    if i == 0:
        fig = make_subplots(rows=1, cols=2, subplot_titles=[short("temp_f"), short("fever_days")])
        for j, c in enumerate(("temp_f", "fever_days"), 1):
            for nm, d, color in (("Positive", pos, PAL["pos"]), ("Negative", neg, PAL["neg"])):
                fig.add_trace(go.Box(y=d[c].dropna(), name=nm, marker_color=color, boxmean=True, showlegend=(j == 1)), row=1, col=j)
        fig.update_annotations(font=dict(size=12, color="#cbd5e1"))
        facts = [("Median temperature", f"{pos['temp_f'].median():.0f} vs {neg['temp_f'].median():.0f} °F", "positive vs negative"),
                 ("Median fever duration", f"{pos['fever_days'].median():.0f} vs {neg['fever_days'].median():.0f} days", "positive vs negative")]
    elif i == 1:
        rows = sorted(((short(c), pos[c].mean() * 100, neg[c].mean() * 100) for c in BINARY), key=lambda r_: r_[1] - r_[2])
        fig = go.Figure()
        fig.add_trace(go.Bar(y=[r_[0] for r_ in rows], x=[r_[1] for r_ in rows], orientation="h", name="Positive", marker_color=PAL["pos"]))
        fig.add_trace(go.Bar(y=[r_[0] for r_ in rows], x=[r_[2] for r_ in rows], orientation="h", name="Negative", marker_color=PAL["neg"]))
        fig.update_layout(barmode="group")
        fig.update_xaxes(title="% reporting the symptom")
        big = max(rows, key=lambda r_: abs(r_[1] - r_[2]))
        facts = [("Largest gap", big[0], f"{big[1]:.0f}% vs {big[2]:.0f}%")]
    elif i == 2:
        cols_ = list(RQ_GROUPS[choice])
        fig = go.Figure()
        for nm, d, color in (("Positive", pos, PAL["pos"]), ("Negative", neg, PAL["neg"])):
            fig.add_trace(go.Box(x=[short(c) for c in cols_ for _ in range(len(d))], y=pd.concat([d[c] for c in cols_]).values,
                                 name=nm, marker_color=color))
        fig.update_layout(boxmode="group")
        fig.update_yaxes(title="Score / episodes per day")
        facts = [(short(c), f"{pos[c].median():.0f} vs {neg[c].median():.0f}", "median, positive vs negative") for c in INPUT_GROUPS[choice]]
    else:
        labels_, vals_, cnt_ = [], [], []
        for c in RQ_GROUPS[choice]:
            for cat, g in DATA.groupby(c)["dengue_positive"]:
                labels_.append(f"{short(c)}: {cat}")
                vals_.append(g.mean() * 100)
                cnt_.append(len(g))
        order_ = np.argsort(vals_)
        fig = go.Figure(go.Bar(x=[vals_[k] for k in order_], y=[labels_[k] for k in order_], orientation="h",
                               marker_color=[PAL["pos"] if vals_[k] >= META["positive_share"] * 100 else PAL["neg"] for k in order_],
                               text=[f"{vals_[k]:.0f}%  (n={cnt_[k]})" for k in order_], textposition="outside", cliponaxis=False,
                               textfont=dict(color="#e6eaf5")))
        fig.add_vline(x=META["positive_share"] * 100, line=dict(color="#fff", dash="dot"))
        fig.update_xaxes(range=[0, 112], title="% tested positive")
        facts = [("Overall positive share", f"{META['positive_share']:.0%}", "dashed line")]
    kpi_row([(a_, b_, c_, RQ_COLORS[i]) for a_, b_, c_ in facts])
    show(style_fig(fig, f"{choice}: positive vs negative participants", height=440))
    st.markdown('<div class="note">Descriptive comparison inside this survey sample, not a causal claim and not a prevalence estimate.</div>',
                unsafe_allow_html=True)


# ======================================================================================
# 9. Sidebar navigation and routing


# ======================================================================================
PAGES = {"🏠  Overview": page_overview, "📈  Live Visualizations": page_live,
         "🧪  Model Performance": page_performance, "🔬  Research Insights": page_insights}

with st.sidebar:
    st.markdown(flat(f'<div class="brand">{img_tag(icon_svg("drop"))}<div><div class="brand-t">DengueScope</div>'
                     f'<div class="brand-s">Symptom &amp; exposure analytics</div></div></div>'), unsafe_allow_html=True)
    page = st.radio("Navigation", list(PAGES), label_visibility="collapsed", key="page")
    if page == "📈  Live Visualizations":
        st.divider()
        input_panel()

PAGES[page]()
