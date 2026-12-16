"""Look and feel of the app: CSS theme, title screen, the animated race track with its standings
overlay, reveal banners and verdict cards. Presentation only: no data, model or evaluation code.

Everything is plain HTML/CSS rendered with st.markdown(unsafe_allow_html=True); animations are CSS
keyframes, so they replay each time Streamlit redraws the element (e.g. after every round).
"""
from __future__ import annotations

import html

import pandas as pd

import config as cfg

ACCENT = cfg.APP_COLORS["You"]                 # neon pink

CSS = f"""
<style>
@font-face {{ font-family: 'Press Start 2P'; src: url('app/static/fonts/press-start-2p-latin-400-normal.woff2') format('woff2'); font-display: swap; }}
@font-face {{ font-family: 'VT323'; src: url('app/static/fonts/vt323-latin-400-normal.woff2') format('woff2'); font-display: swap; }}
@font-face {{ font-family: 'Share Tech Mono'; src: url('app/static/fonts/share-tech-mono-latin-400-normal.woff2') format('woff2'); font-display: swap; }}
.stApp {{ background: radial-gradient(1200px 500px at 50% -10%, #2a1d0c 0%, #0b1020 55%) fixed; }}
h1, h2, h3 {{ letter-spacing: .3px; }}
div[data-testid="stMetric"] {{ background: #141b2d; border: 1px solid #263252; border-radius: 14px;
    padding: 10px 14px; }}
.stButton button, .stFormSubmitButton button {{ border-radius: 999px; font-weight: 600;
    transition: transform .12s ease; }}
.stButton button:hover, .stFormSubmitButton button:hover {{ transform: scale(1.04); }}

/* title screen */
.hero {{ position: relative; height: 250px; border-radius: 22px; overflow: hidden; margin-bottom: 14px;
    background: linear-gradient(180deg, #0b1020 0%, #1b2140 45%, #6b3a1a 80%, #f5a623 100%); }}
.hero .sun {{ position: absolute; left: 50%; width: 120px; height: 120px; margin-left: -60px;
    border-radius: 50%; background: radial-gradient(circle, #fff3c4 0%, #ffd166 45%, #f5a623 75%);
    box-shadow: 0 0 60px 20px rgba(245,166,35,.55); animation: rise 3.2s ease-out forwards; }}
@keyframes rise {{ from {{ bottom: -130px; }} to {{ bottom: 0px; }} }}
.hero .horizon {{ position: absolute; bottom: 0; width: 100%; height: 48px; z-index: 2; background: #0b1020;
    border-top: 2px solid rgba(245,166,35,.6); }}
.hero .title {{ position: absolute; top: 22px; width: 100%; text-align: center; color: #fff;
    font-size: 40px; font-weight: 800; text-shadow: 0 2px 18px rgba(0,0,0,.6); z-index: 3;
    animation: fadein 1.6s ease-out; }}
.hero .sub {{ position: absolute; top: 76px; z-index: 3; width: 100%; text-align: center; color: #ffe2a8;
    font-size: 16px; animation: fadein 2.4s ease-out; }}
@keyframes fadein {{ from {{ opacity: 0; transform: translateY(-8px); }} to {{ opacity: 1; }} }}

/* race track */
.track {{ position: relative; background: repeating-linear-gradient(90deg, #1d6b3a 0 60px, #1a6235 60px 120px);
    border-radius: 18px; padding: 14px 14px 10px 14px; border: 3px solid #5a3b1c; margin: 6px 0 12px 0; }}
.lane {{ position: relative; height: 46px; border-bottom: 2px dashed rgba(255,255,255,.35); }}
.lane:last-child {{ border-bottom: none; }}
.lane .name {{ position: absolute; left: 4px; top: 13px; font-size: 12px; font-weight: 700; color: #fff;
    background: rgba(0,0,0,.45); padding: 2px 8px; border-radius: 999px; z-index: 2; }}
.finish {{ position: absolute; top: 0; bottom: 0; left: 66%; width: 10px;
    background: repeating-linear-gradient(0deg, #fff 0 8px, #111 8px 16px); opacity: .85; }}
.rwline {{ position: absolute; top: 0; bottom: 0; width: 2px; background: rgba(255,255,255,.55); }}
.horse {{ position: absolute; top: 4px; font-size: 32px; line-height: 1; transform: scaleX(-1);
    filter: drop-shadow(0 3px 3px rgba(0,0,0,.5)); }}
.horse .tag {{ display: inline-block; transform: scaleX(-1); font-size: 11px; font-weight: 800;
    padding: 1px 6px; border-radius: 6px; vertical-align: middle; margin-left: 2px; color: #0b1020; }}

/* broadcast-style standings overlay */
.overlay {{ position: absolute; top: 10px; right: 12px; z-index: 5; width: 31%; min-width: 280px;
    background: rgba(11,16,32,.86); backdrop-filter: blur(4px); border: 1px solid rgba(245,166,35,.7);
    border-radius: 12px; padding: 8px 10px; color: #e8ecf4; font-size: 12.5px;
    box-shadow: 0 8px 24px rgba(0,0,0,.45); animation: slidein .6s ease-out; }}
@keyframes slidein {{ from {{ opacity: 0; transform: translateX(30px); }} to {{ opacity: 1; }} }}
.overlay .hdr {{ font-weight: 800; color: {ACCENT}; letter-spacing: .6px; font-size: 11px;
    text-transform: uppercase; margin-bottom: 4px; }}
.overlay table {{ width: 100%; border-collapse: collapse; }}
.overlay td, .overlay th {{ padding: 2px 4px; text-align: right; }}
.overlay th {{ color: #9aa6c4; font-weight: 600; font-size: 11px; }}
.overlay td.l, .overlay th.l {{ text-align: left; }}
.overlay tr.you td {{ color: {ACCENT}; font-weight: 800; }}
.overlay .foot {{ color: #9aa6c4; font-size: 11px; margin-top: 4px; }}
.dot {{ display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin-right: 5px; }}

/* reveal banner and verdict cards */
.reveal {{ border-radius: 16px; padding: 14px 18px; margin: 6px 0 10px 0; color: #fff;
    animation: pop .55s cubic-bezier(.2,1.6,.4,1); }}
.reveal .big {{ font-size: 40px; font-weight: 900; line-height: 1.1; }}
.reveal.win {{ background: linear-gradient(90deg, #1b7a43, #2fb36b); }}
.reveal.lose {{ background: linear-gradient(90deg, #8a2430, #d0414f); }}
.reveal.mid {{ background: linear-gradient(90deg, #6b4a12, #c88a1d); }}
@keyframes pop {{ 0% {{ transform: scale(.6); opacity: 0; }} 100% {{ transform: scale(1); opacity: 1; }} }}
.card {{ border-radius: 16px; padding: 14px 16px; background: #141b2d; border: 1px solid #263252;
    height: 100%; animation: fadein .8s ease-out; }}
.card .k {{ color: #9aa6c4; font-size: 12px; text-transform: uppercase; letter-spacing: .6px; }}
.card .v {{ font-size: 34px; font-weight: 900; margin: 2px 0; }}
.card .t {{ font-size: 13.5px; color: #d5dbea; }}
.good {{ color: #46d17f; }} .bad {{ color: #ff6b6b; }} .meh {{ color: #ffc857; }}

/* ---------- retro 8-bit layer ---------- */
.stApp, .stMarkdown p, .stMarkdown li, label, .stCaption, div[data-testid="stCaptionContainer"] {{
    font-family: 'VT323', ui-monospace, monospace !important; font-size: 20px; }}
h1, h2, h3, h4, .hero .title, .hero .sub, .overlay .hdr, .card .k, .reveal > div:first-child {{
    font-family: 'Press Start 2P', ui-monospace, monospace !important; letter-spacing: 0; }}
h2 {{ font-size: 20px !important; }} h3 {{ font-size: 16px !important; }} h4 {{ font-size: 14px !important; }}
.stButton button, .stFormSubmitButton button {{ border-radius: 0 !important;
    font-family: 'Press Start 2P', monospace !important; font-size: 11px !important;
    border: 3px solid #000 !important; box-shadow: 4px 4px 0 #000; }}
.stButton button:active, .stFormSubmitButton button:active {{ transform: translate(3px,3px);
    box-shadow: 1px 1px 0 #000; }}
div[data-testid="stMetric"] {{ border-radius: 0 !important; border: 3px solid #263252 !important;
    box-shadow: 4px 4px 0 #000; }}
div[data-testid="stMetricValue"] {{ font-family: 'VT323', monospace !important; font-size: 34px !important; }}
div[data-testid="stForm"], div[data-testid="stAlert"] {{ border-radius: 0 !important; }}
.hero, .track, .overlay, .reveal, .card {{ border-radius: 0 !important; box-shadow: 6px 6px 0 #000 !important; }}
.track {{ border: 4px solid #5a3b1c !important;
    background: repeating-linear-gradient(90deg, #2e8b45 0 24px, #2a7f3f 24px 48px) !important; }}
.track::before {{ content: ""; position: absolute; left: 0; right: 0; top: -10px; height: 8px;
    background: repeating-linear-gradient(90deg, #e9d3a2 0 8px, transparent 8px 16px); }}
.lane .name {{ border-radius: 0 !important; font-family: 'Press Start 2P', monospace; font-size: 8px; top: 15px; }}
.overlay {{ font-family: 'VT323', monospace; font-size: 16px; line-height: 1.05; padding: 6px 8px !important;
    border: 3px solid {ACCENT} !important; }}
.overlay td, .overlay th {{ padding: 1px 4px !important; white-space: nowrap; }}
.overlay .hdr {{ font-size: 8px; }} .overlay th {{ font-size: 14px; }} .overlay .foot {{ font-size: 13px; }}
.lane {{ height: 50px !important; }}
.reveal .big {{ font-family: 'Press Start 2P', monospace; font-size: 30px; margin: 6px 0; }}
.card .v {{ font-family: 'VT323', monospace; font-size: 44px; }} .card .k {{ font-size: 9px; }}
.hero .title {{ font-size: 28px; top: 30px; }} .hero .sub {{ font-size: 11px; top: 82px; }}
.horse {{ font-size: 0; transform: none !important; filter: none !important; top: 2px; }}
.horse svg {{ image-rendering: pixelated; shape-rendering: crispEdges; display: inline-block; vertical-align: middle; }}
.horse .tag {{ transform: none !important; border-radius: 0 !important; font-family: 'Press Start 2P', monospace;
    font-size: 7px; padding: 2px 3px; margin-right: 2px; }}
.legs-a {{ animation: gallop-a .3s steps(1) infinite; }}
.legs-b {{ animation: gallop-b .3s steps(1) infinite; }}
@keyframes gallop-a {{ 0% {{ opacity: 1; }} 50% {{ opacity: 0; }} }}
@keyframes gallop-b {{ 0% {{ opacity: 0; }} 50% {{ opacity: 1; }} }}
.pxsun {{ position: absolute; left: 50%; margin-left: -64px; width: 128px; height: 128px;
    animation: rise 3.2s steps(12) forwards; }}
.star {{ position: absolute; width: 4px; height: 4px; background: #fff; animation: twinkle 1.2s steps(2) infinite; }}
@keyframes twinkle {{ 50% {{ opacity: .2; }} }}

/* ---------- dusk + neon layer (CRT scanlines, chromatic title, glowing buttons) ---------- */
.stApp {{ background: linear-gradient(180deg, #1b2a3f 0%, #16233a 30%, #0e1626 70%, #0a1120 100%) fixed !important; }}
.stApp::before {{ content: ""; position: fixed; inset: 0; pointer-events: none; z-index: 1000;
    background: repeating-linear-gradient(0deg, rgba(0,0,0,.18) 0 1px, transparent 1px 3px); }}
.stApp::after {{ content: ""; position: fixed; inset: 0; pointer-events: none; z-index: 999;
    background: radial-gradient(ellipse at center, transparent 55%, rgba(0,0,0,.45) 100%); }}
/* charts sit above the scanlines and vignette so their lines stay smooth (labels keep the pixel fonts) */
div[data-testid="stPlotlyChart"] {{ position: relative; z-index: 1001; isolation: isolate; }}
div[data-testid="stPlotlyChart"] svg path {{ shape-rendering: geometricPrecision; }}
.stMarkdown p, .stMarkdown li {{ color: #b9c6d6; }}
label, .stCaption, div[data-testid="stCaptionContainer"], div[data-testid="stMetricLabel"] {{
    font-family: 'Share Tech Mono', ui-monospace, monospace !important; text-transform: uppercase;
    letter-spacing: 2px; font-size: 13px !important; color: #8fa3b8 !important; }}
h1, h2, h3, h4 {{ color: #e8f1fb !important;
    text-shadow: -2px 0 rgba(255,92,138,.75), 2px 0 rgba(92,225,230,.75); }}
.hero {{ background: linear-gradient(180deg, #1b2a3f 0%, #2a3550 45%, #5a3d5c 78%, #c8566f 100%) !important;
    border: 2px solid #2b3c58; }}
.hero .title {{ color: #fff !important; letter-spacing: 4px;
    text-shadow: -3px 0 #ff5c8a, 3px 0 #5ce1e6, 0 0 18px rgba(255,92,138,.6) !important; }}
.hero .sub {{ color: #5ce1e6 !important; letter-spacing: 3px; text-transform: uppercase; }}
.hero .horizon {{ background: #0e1a2e !important; border-top: 2px solid #5ce1e6 !important;
    box-shadow: 0 -6px 18px rgba(92,225,230,.35); }}
.pxsun {{ filter: drop-shadow(0 0 22px rgba(255,140,90,.75)); }}
.cloud {{ position: absolute; height: 18px; background: rgba(200,170,190,.22);
    box-shadow: 18px -12px 0 rgba(200,170,190,.22), 36px -12px 0 rgba(200,170,190,.22),
                54px 0 0 rgba(200,170,190,.22), 72px 0 0 rgba(200,170,190,.22);
    width: 36px; animation: drift 38s linear infinite; }}
@keyframes drift {{ from {{ transform: translateX(-140px); }} to {{ transform: translateX(1500px); }} }}
.stButton button, .stFormSubmitButton button {{ font-family: 'Share Tech Mono', monospace !important;
    font-size: 15px !important; letter-spacing: 4px; text-transform: uppercase;
    border: 2px solid #ff5c8a !important; box-shadow: 0 0 14px rgba(255,92,138,.55), 4px 4px 0 #000 !important; }}
.stButton button p, .stFormSubmitButton button p {{ font-family: 'Share Tech Mono', monospace !important;
    font-size: 15px !important; letter-spacing: 3px; }}
.stButton button[kind="secondary"] {{ background: #0e1626 !important; color: #5ce1e6 !important;  border-color: #5ce1e6 !important;
    box-shadow: 0 0 14px rgba(92,225,230,.45), 4px 4px 0 #000 !important; }}
div[data-testid="stMetric"], .card {{ background: rgba(14,22,38,.85) !important; border: 1px solid #2b3c58 !important; }}
.overlay {{ background: rgba(10,17,32,.9) !important; border: 2px solid #ff5c8a !important;
    box-shadow: 0 0 18px rgba(255,92,138,.45), 6px 6px 0 #000 !important; }}
.overlay .hdr {{ color: #5ce1e6 !important; }} .overlay td {{ border-bottom: 1px dashed rgba(143,163,184,.25); }}
.track {{ background: repeating-linear-gradient(90deg, #1f5a4a 0 24px, #1c5244 24px 48px) !important;
    border: 3px solid #2b3c58 !important; box-shadow: 0 0 22px rgba(92,225,230,.18), 6px 6px 0 #000 !important; }}
.track::before {{ background: repeating-linear-gradient(90deg, #5ce1e6 0 8px, transparent 8px 16px) !important; opacity: .6; }}
.reveal.win {{ background: linear-gradient(90deg, #0f6e72, #5ce1e6) !important; color: #06121f !important; }}
.reveal.mid {{ background: linear-gradient(90deg, #6b4a12, #ffc857) !important; color: #1a1200 !important; }}
.reveal.lose {{ background: linear-gradient(90deg, #7a1f3d, #ff5c8a) !important; }}

/* ---------- readability fixes ---------- */
* {{ font-synthesis: none; }}                       /* no fake bold/italic on the pixel fonts */
.stMarkdown strong, .stMarkdown b {{ font-weight: 400 !important; color: #ffffff; }}
h1, h2, h3, h4 {{ font-weight: 400 !important; line-height: 1.6 !important; letter-spacing: 1px !important;
    text-shadow: -1px 0 rgba(255,92,138,.55), 1px 0 rgba(92,225,230,.55) !important; }}
h2 {{ font-size: 17px !important; }} h3 {{ font-size: 14px !important; }} h4 {{ font-size: 13px !important; }}
div[data-testid="stCaptionContainer"], .stCaption {{ text-transform: none !important; letter-spacing: .5px !important;
    font-size: 15px !important; line-height: 1.45; }}
div[data-testid="stButtonGroup"] button, div[data-testid="stButtonGroup"] button p {{
    font-family: 'Press Start 2P', monospace !important; font-size: 10px !important; border-radius: 0 !important;
    letter-spacing: 0; }}
div[data-testid="stButtonGroup"] button {{ padding: 10px 14px !important; }}
.lane .name {{ font-size: 9px !important; padding: 4px 8px !important; top: 13px !important; }}
.horse .tag {{ font-size: 8px !important; padding: 3px 4px !important; }}
.overlay {{ font-size: 17px !important; line-height: 1.25 !important; }}
.overlay .hdr {{ font-size: 9px !important; margin-bottom: 6px; line-height: 1.6; }}
.lane {{ height: 54px !important; }}
.hero .title {{ font-size: 26px !important; }}
.card .v {{ font-size: 40px !important; }}
.overlay td {{ font-size: 19px !important; font-family: 'VT323', monospace !important; }}
.overlay th {{ font-size: 15px !important; font-family: 'VT323', monospace !important; }}
.overlay .foot {{ font-size: 15px !important; }}
div[data-testid="InputInstructions"] {{ display: none !important; }}
/* markdown documents shown in expanders (data sources): small headings, tables that scroll instead of overflowing */
div[data-testid="stExpander"] h1 {{ font-size: 15px !important; line-height: 1.6 !important; }}
div[data-testid="stExpander"] h2 {{ font-size: 13px !important; }} div[data-testid="stExpander"] h3 {{ font-size: 12px !important; }}
div[data-testid="stExpander"] table {{ display: block; max-width: 100%; overflow-x: auto; border-collapse: collapse; }}
div[data-testid="stExpander"] table th, div[data-testid="stExpander"] table td {{ font-family: 'VT323', monospace !important; font-size: 17px !important;
    padding: 4px 8px !important; vertical-align: top; min-width: 90px; max-width: 360px;
    white-space: normal !important; overflow-wrap: anywhere; word-break: break-word; }}
div[data-testid="stExpander"] table th {{ font-family: 'Share Tech Mono', monospace !important; font-size: 12px !important;
    letter-spacing: 1.5px; text-transform: uppercase; color: #8fa3b8; }}
.lboard {{ background: rgba(10,17,32,.9); border: 2px solid #5ce1e6; padding: 10px 14px; margin: 8px 0 14px 0;
    box-shadow: 0 0 18px rgba(92,225,230,.35), 6px 6px 0 #000; animation: fadein .8s ease-out; }}
.lboard .hdr {{ font-family: 'Press Start 2P', monospace; font-size: 10px; color: #ff5c8a; margin-bottom: 8px;
    line-height: 1.6; }}
.lboard table {{ width: 100%; border-collapse: collapse; }}
.lboard th {{ font-family: 'Share Tech Mono', monospace; font-size: 12px; letter-spacing: 2px; text-transform: uppercase;
    color: #8fa3b8; text-align: right; padding: 4px 8px; border-bottom: 1px solid #2b3c58; }}
.lboard td {{ font-family: 'VT323', monospace; font-size: 21px; color: #dce6f2; text-align: right; padding: 3px 8px;
    border-bottom: 1px dashed rgba(143,163,184,.25); }}
.lboard .l {{ text-align: left; }} .lboard .dim {{ color: #6f8299; }}
.ptable {{ overflow-x: auto; background: rgba(10,17,32,.85); border: 1px solid #2b3c58; padding: 6px 10px;
    margin: 4px 0 12px 0; box-shadow: 4px 4px 0 #000; }}
.ptable table {{ width: 100%; border-collapse: collapse; }}
.ptable th {{ font-family: 'Share Tech Mono', monospace; font-size: 12px; letter-spacing: 1.5px; text-transform: uppercase;
    color: #8fa3b8; text-align: right; padding: 5px 8px; border: none !important; border-bottom: 1px solid #2b3c58 !important;
    white-space: nowrap; }}
.ptable td {{ font-family: 'VT323', monospace; font-size: 20px; color: #dce6f2; text-align: right; padding: 2px 8px;
    border: none !important; border-bottom: 1px dashed rgba(143,163,184,.22) !important; white-space: nowrap; }}
.ptable .l {{ text-align: left; }} .ptable td.idx {{ color: #5ce1e6; }}
.ptable tr:hover td {{ background: rgba(92,225,230,.06); }}
.lboard td.good {{ color: #46d17f; }} .lboard td.bad {{ color: #ff6b6b; }} .lboard td.meh {{ color: #ffc857; }}
.lboard td, .lboard th {{ border-left: none !important; border-right: none !important; }}
.lboard tr.you td {{ color: #ff5c8a; }} .lboard tr.you td.good {{ color: #46d17f; }}   /* hide "Press Enter to submit form" */

/* the bp call: a pixel number box with neon − / + buttons */
div[data-testid="stNumberInput"] div[data-baseweb="input"], div[data-testid="stNumberInputContainer"] {{
    border-radius: 0 !important; border: 2px solid #ff5c8a !important; background: #0a1120 !important;
    box-shadow: 0 0 12px rgba(255,92,138,.4), 4px 4px 0 #000; }}
div[data-testid="stNumberInput"] input {{ font-family: 'VT323', monospace !important; font-size: 34px !important;
    color: #fff !important; text-align: center; height: 48px; background: transparent !important; }}
button[data-testid="stNumberInputStepDown"], button[data-testid="stNumberInputStepUp"] {{ border-radius: 0 !important; width: 52px;
    height: auto !important; align-self: stretch !important; padding: 0 !important; margin: 0 !important;
    display: flex !important; align-items: center !important; justify-content: center !important;
    background: #16233a !important; color: #5ce1e6 !important; border-left: 2px solid #2b3c58 !important; }}
button[data-testid="stNumberInputStepDown"]:hover, button[data-testid="stNumberInputStepUp"]:hover {{ background: #5ce1e6 !important; color: #06121f !important; }}
button[data-testid="stNumberInputStepDown"] svg, button[data-testid="stNumberInputStepUp"] svg {{ width: 22px; height: 22px;
    margin: 0 !important; display: block; }}
div[data-testid="stNumberInputContainer"] {{ align-items: stretch !important; height: 52px; }}
</style>
"""


# ---------------------------------------------------------------- pixel art (original sprites)
_HORSE_TOP = [
    "........HH......",
    ".......JJJ...DD.",
    "........JJ..DBBB",
    ".......JJ..DBBBW",
    "T......JJBBBB...",
    "TTBBBBBBBBBB....",
    ".TBBBBBBBBBB....",
    "..BBBBBBBBBB....",
    "..BBBBBBBBB.....",
]
_LEGS_A = ["..B.B....B.B....", ".B...B..B...B...", ".D...D..D...D..."]
_LEGS_B = ["...BB....BB.....", "...B.B...B.B....", "...D.D...D.D...."]
_PX = 3


def _rects(rows: list[str], y0: int, palette: dict[str, str]) -> str:
    out = []
    for y, row in enumerate(rows):
        for x, ch in enumerate(row):
            if ch in palette:
                out.append(f'<rect x="{x * _PX}" y="{(y0 + y) * _PX}" width="{_PX}" height="{_PX}" '
                           f'fill="{palette[ch]}"/>')
    return "".join(out)


def horse_svg(silk: str) -> str:
    """16x12 pixel horse with a jockey in the forecaster's colour; two leg frames for the gallop."""
    pal = {"B": "#8b5a2b", "D": "#2b1a0e", "T": "#2b1a0e", "W": "#f1e3c8", "J": silk, "H": silk}
    w, h = 16 * _PX, 12 * _PX
    return (f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg">'
            f'{_rects(_HORSE_TOP, 0, pal)}'
            f'<g class="legs-a">{_rects(_LEGS_A, 9, pal)}</g><g class="legs-b">{_rects(_LEGS_B, 9, pal)}</g></svg>')


def pixel_sun(size: int = 16, px: int = 8) -> str:
    """A pixel-art sun: a filled circle drawn from square pixels, lighter towards the middle."""
    c, r = (size - 1) / 2, size / 2
    rects = []
    for y in range(size):
        for x in range(size):
            d = ((x - c) ** 2 + (y - c) ** 2) ** 0.5
            if d <= r - 0.2:
                col = "#fff3c4" if d < r * 0.45 else "#ffd166" if d < r * 0.8 else "#f5a623"
                rects.append(f'<rect x="{x * px}" y="{y * px}" width="{px}" height="{px}" fill="{col}"/>')
    n = size * px
    return (f'<svg class="pxsun" width="{n}" height="{n}" viewBox="0 0 {n} {n}" shape-rendering="crispEdges" '
            f'xmlns="http://www.w3.org/2000/svg">{"".join(rects)}</svg>')


def hero(subtitle: str) -> str:
    stars = "".join(f'<div class="star" style="left:{x}%;top:{y}px;animation-delay:{d}s"></div>'
                    for x, y, d in ((8, 30, 0), (18, 90, .4), (30, 50, .8), (70, 40, .2), (82, 100, .6),
                                    (92, 24, 1.0), (58, 120, .3), (40, 140, .9)))
    clouds = "".join(f'<div class="cloud" style="top:{t}px; animation-delay:-{d}s; animation-duration:{u}s"></div>'
                     for t, d, u in ((60, 4, 42), (110, 22, 55), (36, 31, 48)))
    return (f'<div class="hero">{stars}{clouds}{pixel_sun()}<div class="horizon"></div>'
            f'<div class="title">FOLLOW THE SUN</div><div class="sub">{html.escape(subtitle)}</div></div>')


def race_track(standings: pd.DataFrame, previous: pd.DataFrame | None, round_no: int, rounds: int,
               regime_hits: dict[str, int] | None = None, uid: str = "0") -> str:
    """Animated race: each horse runs from its previous to its new position.

    Position = progress through the game (rounds played / rounds) plus its lead over the random walk
    (cumulative squared-error gain, scaled to at most +-10% of the track). The random walk sits exactly
    on the progress line (white marker); horses ahead of it have forecast better so far."""
    progress = 15 + 40 * round_no / max(rounds, 1)       # starts clear of the lane names; the track ends at
    prev_progress = 15 + 40 * max(round_no - 1, 0) / max(rounds, 1)  # the finish line (66%), standings beyond it
    lead = standings["Lead (bp²)"]
    scale = max(float(lead.abs().max()), 25.0)
    old = previous["Lead (bp²)"] if previous is not None else lead * 0
    scale_old = max(float(old.abs().max()), 25.0)

    def pos(v, s, p):
        return max(12.0, min(62.0, p + 9 * v / s))

    lanes = []
    for i, name in enumerate(("You", "OLS", "ARIMA", "Random walk")):
        x1, x0 = pos(lead[name], scale, progress), pos(old.get(name, 0.0), scale_old, prev_progress)
        color = cfg.APP_COLORS[name]
        anim = f"run{uid}_{i}"
        lanes.append(
            f'<style>@keyframes {anim} {{ from {{ left: {x0:.1f}%; }} to {{ left: {x1:.1f}%; }} }}</style>'
            f'<div class="lane"><span class="name" style="border:1px solid {color}">{html.escape(name)}</span>'
            f'<div class="horse" style="left:{x1:.1f}%; animation: {anim} 1.6s cubic-bezier(.3,.8,.3,1);">'
            f'<span class="tag" style="background:{color}">{html.escape(name.split()[0])}</span>'
            f'{horse_svg(color)}</div></div>')

    rows = []
    for rank, (name, r) in enumerate(standings.iterrows(), start=1):
        rmse = "–" if pd.isna(r["RMSE (bp)"]) else f'{r["RMSE (bp)"]:.2f}'
        cls = ' class="you"' if name == "You" else ""
        rows.append(f'<tr{cls}><td class="l">{rank}</td><td class="l"><span class="dot" '
                    f'style="background:{cfg.APP_COLORS[name]}"></span>{html.escape(name)}</td>'
                    f'<td>{r["Lead (bp²)"]:+.0f}</td><td>{rmse}</td></tr>')
    foot = ""
    if regime_hits:
        short = {"Constant variance": "Const"}
        foot = ('<div class="foot">Vol calls right: '
                + " · ".join(f"{html.escape(short.get(k, k))} {v}/{round_no}" for k, v in regime_hits.items())
                + '<br>Lead = squared-error gain vs the random walk</div>')
    overlay = (f'<div class="overlay"><div class="hdr">🏇 Standings · after {round_no} of {rounds}</div>'
               '<table><tr><th class="l">#</th><th class="l">Forecaster</th><th>Lead (bp²)</th>'
               f'<th>RMSE</th></tr>{"".join(rows)}</table>{foot}</div>')
    return (f'<div class="track"><div class="finish"></div>'
            f'<div class="rwline" style="left: calc({progress:.1f}% + 30px)"></div>'
            f'{overlay}{"".join(lanes)}</div>')


def reveal_banner(actual: float, regime: str, verdict: str, mood: str) -> str:
    move = "0 bp" if round(actual) == 0 else f"{actual:+.0f} bp"
    return (f'<div class="reveal {mood}"><div>Today the Bund moved</div><div class="big">{move}</div>'
            f'<div>Regime: <b>{html.escape(regime)}</b> · {html.escape(verdict)}</div></div>')


def card(kicker: str, value: str, text: str, tone: str = "") -> str:
    return (f'<div class="card"><div class="k">{html.escape(kicker)}</div>'
            f'<div class="v {tone}">{html.escape(value)}</div><div class="t">{text}</div></div>')


def leaderboard(lb: pd.DataFrame, highlight: str | None = None) -> str:
    """Pixel-styled leaderboard (top entries first). Ratio < 1 = the player beat the random walk."""
    medals = {0: "🥇", 1: "🥈", 2: "🥉"}
    rows = []
    for i, (_, r) in enumerate(lb.iterrows()):
        ratio = float(r["ratio to random walk"])
        tone = "good" if ratio < 1 else "bad" if ratio > 1 else "meh"
        verdict = "beat the RW" if ratio < 1 else "lost to the RW" if ratio > 1 else "tied"
        you = ' class="you"' if highlight and str(r["name"]) == highlight else ""
        rows.append(
            f'<tr{you}><td class="l">{medals.get(i, i + 1)}</td><td class="l">{html.escape(str(r["name"]))}</td>'
            f'<td>{int(r["rounds"])}</td><td class="l">{html.escape(str(r["mode"]).split(" ")[0])}</td>'
            f'<td>{float(r["your RMSE"]):.2f}</td><td>{float(r["random walk RMSE"]):.2f}</td>'
            f'<td class="{tone}">{ratio:.3f}</td><td class="l {tone}">{verdict}</td>'
            f'<td>{int(r["regime hits"])}/{int(r["rounds"])}</td>'
            f'<td class="l dim">{html.escape(str(r["date"])[5:])}</td></tr>')
    return ('<div class="lboard"><div class="hdr">🏆 Hall of fame · ratio to the random walk (lower is better)</div>'
            '<table><tr><th class="l">#</th><th class="l">Trader</th><th>Days</th><th class="l">Mode</th>'
            '<th>Your RMSE</th><th>RW RMSE</th><th>Ratio</th><th class="l"></th><th>Vol calls</th>'
            f'<th class="l">When</th></tr>{"".join(rows)}</table></div>')


def _fmt(x) -> str:
    """Compact cell text: whole numbers without decimals, others to at most 4 decimals."""
    if isinstance(x, (bool,)) or x is None:
        return html.escape(str(x))
    if isinstance(x, (int, float)) and not isinstance(x, bool):
        if pd.isna(x):
            return "–"
        if float(x).is_integer() and abs(x) < 1e9:
            return f"{int(x):,}" if abs(x) >= 10000 else f"{int(x)}"
        if abs(x) >= 1000:
            return f"{x:,.1f}"
        if abs(x) < 0.00005:
            return f"{x:.1e}"
        return f"{x:.4f}".rstrip("0").rstrip(".")
    return html.escape(str(x))


def table(df: pd.DataFrame, index: bool = True) -> str:
    """Any results table in the app's style (replaces st.dataframe, which cannot take the theme)."""
    cols = list(df.columns)
    head = ('<th class="l"></th>' if index else "") + "".join(f"<th>{html.escape(str(c))}</th>" for c in cols)
    body = []
    for idx, row in df.iterrows():
        cells = (f'<td class="l idx">{html.escape(str(idx))}</td>' if index else "")
        cells += "".join(f"<td>{_fmt(v)}</td>" for v in row.tolist())
        body.append(f"<tr>{cells}</tr>")
    return f'<div class="ptable"><table><tr>{head}</tr>{"".join(body)}</table></div>'


def style_fig(fig):
    """Give a Plotly figure the app's look, so charts match the tables: titles in the pixel font, axis titles
    and legends in the table-header font, ticks, hover labels and annotations in the table-cell font."""
    grid, text, muted = "#22324d", "#dce6f2", "#8fa3bf"
    fig.update_layout(
        template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(10,17,32,.85)",
        font=dict(family="VT323, monospace", size=19, color=text),
        title_font=dict(family="'Press Start 2P', monospace", size=11, color=text),
        legend=dict(font=dict(family="'Share Tech Mono', monospace", size=13, color=muted)),
        hoverlabel=dict(font=dict(family="VT323, monospace", size=19), bgcolor="#0e1626", bordercolor="#5ce1e6"),
    )
    axis = dict(gridcolor=grid, zerolinecolor="#2b3c58", linecolor="#2b3c58",
                tickfont=dict(family="VT323, monospace", size=18, color=muted),
                title_font=dict(family="'Share Tech Mono', monospace", size=13, color=muted))
    fig.update_xaxes(**axis)
    fig.update_yaxes(**axis)
    for a in fig.layout.annotations:        # subplot titles (paper-anchored) look like titles; labels like headers
        a.font = (dict(family="'Press Start 2P', monospace", size=11, color=text) if a.xref == "paper"
                  else dict(family="'Share Tech Mono', monospace", size=13, color=muted))
    for shape in fig.layout.shapes:          # zero lines drawn in black are invisible on the dark theme
        if shape.type == "line" and shape.line.color == "black":
            shape.line.color = "#8fa3bf"
    return fig
