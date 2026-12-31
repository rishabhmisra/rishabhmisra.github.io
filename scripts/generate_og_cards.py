#!/usr/bin/env python3
"""
Generates 20 deslopped, mobile-legible 1200x630 Open Graph preview cards
(rendered at 2x 2400x1260 and Lanczos-downsampled) in images/og/.

Strictly enforces:
  1. deslop-ui: Zero eyebrow pills, zero '01.' prefixes, zero 'word · word'
     separator chains, zero 3-tile KPI rows, and zero nested card borders.
  2. Princeton ZLab figure-guide: Pure #FFFFFF canvas on figure/table cards,
     Arial/Helvetica >= 19-22px labels (legible at 450px feed thumbnail width),
     crisp #111111 axes/borders & short sharp arrows, manual round Y-ticks,
     and zero decorative graph-paper grid washes or pastel SaaS boxes.
  3. feedback-carousel-monochrome-tables-and-reader-flow: Monochrome MAE
     booktabs tables (zero vertical lines, zero red/blue colored text columns,
     zero stacked boxes/rules adjacent to booktabs tables; bold winner only).
"""

from __future__ import annotations

import math
import pathlib
from typing import Callable
from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "images" / "og"

S = 2  # 2x supersampling (2400x1260 -> 1200x630)
W, H = 1200 * S, 630 * S

# Tokens (DESIGN.md + ZLab academic palette)
WHITE = (255, 255, 255)
PAPER = (250, 249, 246)
SUBTLE_FILL = (244, 243, 239)
INK = (15, 23, 42)
BLACK = (17, 17, 17)
MUTED = (71, 85, 105)
TERTIARY = (100, 116, 139)
HAIRLINE = (218, 222, 229)
ACCENT = (194, 65, 12)
ZLAB_BLUE = (27, 118, 210)
ZLAB_INDIGO = (72, 62, 140)


def load_font(bold: bool = False, mono: bool = False, serif: bool = False, size: float = 22) -> ImageFont.FreeTypeFont:
    px = int(round(size * S))
    if mono:
        candidates = [
            "/System/Library/Fonts/SFNSMono.ttf",
            "/System/Library/Fonts/Menlo.ttc",
            "/System/Library/Fonts/Supplemental/Courier New Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Courier New.ttf",
        ]
    elif serif:
        candidates = [
            "/System/Library/Fonts/Supplemental/Georgia Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Georgia.ttf",
        ]
    elif bold:
        candidates = [
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
            "/System/Library/Fonts/HelveticaNeue.ttc",
        ]
    else:
        candidates = [
            "/System/Library/Fonts/Supplemental/Arial.ttf",
            "/System/Library/Fonts/HelveticaNeue.ttc",
        ]
    for path in candidates:
        p = pathlib.Path(path)
        if p.exists():
            try:
                return ImageFont.truetype(str(p), px)
            except Exception:
                continue
    return ImageFont.load_default()


def wrap_text(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont, max_w: int) -> list[str]:
    words = text.split()
    lines: list[str] = []
    cur = ""
    for word in words:
        cand = f"{cur} {word}".strip()
        bbox = draw.textbbox((0, 0), cand, font=font)
        if (bbox[2] - bbox[0]) <= max_w or not cur:
            cur = cand
        else:
            lines.append(cur)
            cur = word
    if cur:
        lines.append(cur)
    return lines


def text_w(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont) -> int:
    b = draw.textbbox((0, 0), text, font=font)
    return b[2] - b[0]


def draw_sharp_arrow(
    draw: ImageDraw.ImageDraw,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    color: tuple[int, int, int] = BLACK,
) -> None:
    draw.line([(x1, y1), (x2, y2)], fill=color, width=int(2.0 * S))
    ang = math.atan2(y2 - y1, x2 - x1)
    hl = 10 * S
    hw = 5.2 * S
    bx = x2 - hl * math.cos(ang)
    by = y2 - hl * math.sin(ang)
    p1 = (x2, y2)
    p2 = (bx + hw * math.sin(ang), by - hw * math.cos(ang))
    p3 = (bx - hw * math.sin(ang), by + hw * math.cos(ang))
    draw.polygon([p1, p2, p3], fill=color)


def draw_left_editorial(
    draw: ImageDraw.ImageDraw,
    *,
    title: str,
    summary: str,
    route: str,
    role_note: str = "Principal ML Architect, Atlassian",
    max_x: int = 568,
) -> None:
    """Clean, eyebrow-free, KPI-box-free left column with >=20px readable hierarchy."""
    x0 = 64 * S
    col_w = (max_x - 64) * S

    # 1. Dominant Headline (46-50px, avoid 1-word orphan line when 1-line fit is close)
    f_title = load_font(bold=True, size=48)
    t_lines = wrap_text(draw, title, f_title, col_w)
    if len(t_lines) == 2 and len(t_lines[1].split()) == 1 and len(title) <= 26:
        f_title = load_font(bold=True, size=43)
        t_lines = wrap_text(draw, title, f_title, col_w)
    elif len(t_lines) > 3:
        f_title = load_font(bold=True, size=42)
        t_lines = wrap_text(draw, title, f_title, col_w)[:3]
    elif len(t_lines) == 3:
        f_title = load_font(bold=True, size=44)
        t_lines = wrap_text(draw, title, f_title, col_w)[:3]

    y = 74 * S
    step = 56 * S if len(t_lines) <= 2 else 51 * S
    for ln in t_lines:
        draw.text((x0, y), ln, font=f_title, fill=INK)
        y += step

    # 2. Single clear thesis / value sentence (23.5px, 2-4 lines, zero nested boxes)
    f_sum = load_font(bold=False, size=23.5)
    s_lines = wrap_text(draw, summary, f_sum, col_w)[:4]
    y += 22 * S
    for ln in s_lines:
        draw.text((x0, y), ln, font=f_sum, fill=MUTED)
        y += 34 * S

    # 3. Clean bottom attribution baseline (zero middle-dot separator chains)
    f_name = load_font(bold=True, size=20)
    f_role = load_font(bold=False, size=18.5)
    f_url = load_font(bold=False, mono=False, size=18.5)
    if text_w(draw, route, f_url) > col_w:
        f_url = load_font(bold=False, mono=False, size=16.5)

    draw.text((x0, 496 * S), "Rishabh Misra", font=f_name, fill=INK)
    nw = text_w(draw, "Rishabh Misra", f_name)
    draw.text((x0 + nw + 14 * S, 497 * S), role_note, font=f_role, fill=MUTED)
    draw.text((x0, 530 * S), route, font=f_url, fill=ACCENT)


def right_booktabs_table(
    caption: str,
    headers: tuple[str, str],
    rows: list[tuple[str, str, bool]],
) -> Callable[[Image.Image, ImageDraw.ImageDraw], None]:
    """
    Monochrome MAE booktabs table (zero vertical lines, zero outer box border,
    zero colored red/blue columns, >=19.5px Arial, bolding ONLY focal/winning values).
    """
    def _render(img: Image.Image, draw: ImageDraw.ImageDraw) -> None:
        rx0, rx1 = 618 * S, 1136 * S
        tw = rx1 - rx0

        f_head = load_font(bold=True, size=19.5)
        f_cell = load_font(bold=False, size=19.5)
        f_win = load_font(bold=True, size=19.5)
        f_cap = load_font(bold=False, size=18)

        row_h = 62 * S
        table_h = 52 * S + len(rows) * row_h
        # Vertically center table + below-float caption cleanly
        ty = max(78 * S, (H - table_h - 46 * S) // 2)

        # Top thick booktabs rule (\shline)
        draw.line([(rx0, ty), (rx1, ty)], fill=BLACK, width=int(2.4 * S))
        draw.text((rx0 + 6 * S, ty + 14 * S), headers[0], font=f_head, fill=BLACK)
        h2_w = text_w(draw, headers[1], f_head)
        draw.text((rx1 - h2_w - 6 * S, ty + 14 * S), headers[1], font=f_head, fill=BLACK)

        # Mid thin rule
        mid_y = ty + 50 * S
        draw.line([(rx0, mid_y), (rx1, mid_y)], fill=BLACK, width=int(1.2 * S))

        ry = mid_y + 18 * S
        for idx, (col1, col2, is_winner) in enumerate(rows):
            draw.text((rx0 + 6 * S, ry), col1, font=f_cell, fill=BLACK)
            f_r = f_win if is_winner else f_cell
            w2 = text_w(draw, col2, f_r)
            draw.text((rx1 - w2 - 6 * S, ry), col2, font=f_r, fill=BLACK)
            ry += row_h

        bot_y = mid_y + len(rows) * row_h + 4 * S
        draw.line([(rx0, bot_y), (rx1, bot_y)], fill=BLACK, width=int(2.4 * S))

        # Below-float caption (ZLab Section 7.1: 1-2 sizes smaller than main prose, placed below table)
        c_lines = wrap_text(draw, caption, f_cap, tw)[:2]
        cy = bot_y + 18 * S
        for cl in c_lines:
            draw.text((rx0 + 6 * S, cy), cl, font=f_cap, fill=MUTED)
            cy += 25 * S

    return _render


def right_unframed_media(
    photo_rel: str,
    caption: str,
    contain_mode: bool = False,
) -> Callable[[Image.Image, ImageDraw.ImageDraw], None]:
    """Single clean visual anchor (book cover or portrait) without nested wrapper borders."""
    def _render(img: Image.Image, draw: ImageDraw.ImageDraw) -> None:
        rx0, rx1 = 668 * S, 1136 * S
        mw = rx1 - rx0
        iy0 = 74 * S
        ih = 424 * S

        p = ROOT / photo_rel
        if p.exists():
            src = Image.open(p).convert("RGB")
            if contain_mode:
                fitted = ImageOps.contain(src, (mw, ih), Image.Resampling.LANCZOS)
                ox = rx0 + (mw - fitted.width) // 2
                oy = iy0 + (ih - fitted.height) // 2
                img.paste(fitted, (ox, oy))
                draw.rectangle([ox, oy, ox + fitted.width, oy + fitted.height], outline=HAIRLINE, width=S)
            else:
                crop = ImageOps.fit(src, (mw, ih), Image.Resampling.LANCZOS, centering=(0.5, 0.18))
                mask = Image.new("L", (mw, ih), 0)
                ImageDraw.Draw(mask).rounded_rectangle([0, 0, mw, ih], radius=10 * S, fill=255)
                img.paste(crop, (rx0, iy0), mask)
                draw.rounded_rectangle([rx0, iy0, rx0 + mw, iy0 + ih], radius=10 * S, outline=HAIRLINE, width=S)

        f_cap = load_font(bold=False, size=17.5)
        c_lines = wrap_text(draw, caption, f_cap, mw)[:2]
        cy = iy0 + ih + 16 * S
        for cl in c_lines:
            cw = text_w(draw, cl, f_cap)
            cx = rx0 + max(0, (mw - cw) // 2) if contain_mode else rx0
            draw.text((cx, cy), cl, font=f_cap, fill=MUTED)
            cy += 23 * S

    return _render


def right_roofline_plot(img: Image.Image, draw: ImageDraw.ImageDraw) -> None:
    """Pure #FFFFFF ZLab landscape roofline plot (manual round ticks, >=19px labels, zero wrapper boxes)."""
    px0, py0, px1, py1 = 664 * S, 104 * S, 1132 * S, 434 * S
    f_ax = load_font(bold=False, size=19)
    f_bld = load_font(bold=True, size=19.5)
    f_tick = load_font(bold=False, size=17.5)

    # Faint dashed horizontal gridlines at manual round levels
    for idx, label in enumerate(("1000", "500")):
        gy = py0 + 52 * S + idx * 124 * S
        for gx in range(px0, px1, 14 * S):
            draw.line([(gx, gy), (min(gx + 7 * S, px1), gy)], fill=HAIRLINE, width=int(1.2 * S))
        tw = text_w(draw, label, f_tick)
        draw.text((px0 - tw - 10 * S, gy - 10 * S), label, font=f_tick, fill=MUTED)

    draw.text((px0 - text_w(draw, "0", f_tick) - 10 * S, py1 - 12 * S), "0", font=f_tick, fill=MUTED)

    # Pure black crisp axes
    draw.line([(px0, py0), (px0, py1)], fill=BLACK, width=int(2.0 * S))
    draw.line([(px0, py1), (px1, py1)], fill=BLACK, width=int(2.0 * S))

    knee_x, knee_y = px0 + 204 * S, py0 + 52 * S
    # Roofline curve (warm terracotta/coral #C2410C)
    draw.line([(px0 + 18 * S, py1 - 24 * S), (knee_x, knee_y)], fill=ACCENT, width=int(3.8 * S))
    draw.line([(knee_x, knee_y), (px1 - 14 * S, knee_y)], fill=ACCENT, width=int(3.8 * S))

    # Ridge dashed vertical (#1b76d2)
    for vy in range(knee_y, py1, 12 * S):
        draw.line([(knee_x, vy), (knee_x, min(vy + 6 * S, py1))], fill=ZLAB_BLUE, width=int(1.8 * S))

    r = 6 * S
    draw.ellipse([knee_x - r, knee_y - r, knee_x + r, knee_y + r], fill=ZLAB_BLUE)

    # Clean non-overlapping >=19px direct annotations (placed strictly in open upper-left space)
    draw.text((px0 + 14 * S, py0 + 36 * S), "HBM-bound", font=f_bld, fill=BLACK)
    draw.text((px0 + 14 * S, py0 + 62 * S), "(<Batch 64)", font=f_ax, fill=MUTED)

    draw.text((knee_x + 16 * S, knee_y + 18 * S), "Compute ceiling", font=f_bld, fill=BLACK)
    draw.text((knee_x + 16 * S, knee_y + 44 * S), "295 FLOPs/Byte (H100)", font=f_ax, fill=ZLAB_BLUE)
    draw.text((knee_x + 16 * S, knee_y + 72 * S), "FP8 wins >=Batch 64", font=f_ax, fill=MUTED)
    draw.text((knee_x + 16 * S, knee_y + 98 * S), "$110.80 COGS on $40 seat", font=f_ax, fill=ACCENT)

    # X-axis round ticks & label
    for tx, tlbl in ((px0 + 40 * S, "32"), (knee_x, "295"), (px1 - 44 * S, "512")):
        draw.line([(tx, py1), (tx, py1 + 6 * S)], fill=BLACK, width=int(1.6 * S))
        tw = text_w(draw, tlbl, f_tick)
        draw.text((tx - tw // 2, py1 + 12 * S), tlbl, font=f_tick, fill=MUTED)

    xlbl = "Arithmetic intensity (FLOPs / Byte)"
    draw.text((px0 + (px1 - px0 - text_w(draw, xlbl, f_ax)) // 2, py1 + 44 * S), xlbl, font=f_ax, fill=BLACK)


def right_acl_recall_plot(img: Image.Image, draw: ImageDraw.ImageDraw) -> None:
    """Pure #FFFFFF ZLab landscape plot: ACL selectivity vs Recall@10."""
    px0, py0, px1, py1 = 668 * S, 104 * S, 1132 * S, 434 * S
    f_ax = load_font(bold=False, size=19)
    f_bld = load_font(bold=True, size=19.5)
    f_tick = load_font(bold=False, size=17.5)

    for gy, label in ((py0 + 28 * S, "100%"), (py0 + 178 * S, "50%")):
        for gx in range(px0, px1, 14 * S):
            draw.line([(gx, gy), (min(gx + 7 * S, px1), gy)], fill=HAIRLINE, width=int(1.2 * S))
        tw = text_w(draw, label, f_tick)
        draw.text((px0 - tw - 10 * S, gy - 10 * S), label, font=f_tick, fill=MUTED)
    draw.text((px0 - text_w(draw, "0%", f_tick) - 10 * S, py1 - 12 * S), "0%", font=f_tick, fill=MUTED)

    draw.line([(px0, py0), (px0, py1)], fill=BLACK, width=int(2.0 * S))
    draw.line([(px0, py1), (px1, py1)], fill=BLACK, width=int(2.0 * S))

    # Two-hop ACORN pre-filter (ZLab blue #1b76d2)
    draw.line([(px0 + 16 * S, py0 + 36 * S), (px1 - 16 * S, py0 + 30 * S)], fill=ZLAB_BLUE, width=int(3.8 * S))
    draw.text((px0 + 24 * S, py0 + 50 * S), "2-hop ACORN (<2% ACL: 98% recall)", font=f_bld, fill=ZLAB_BLUE)
    draw.text((px0 + 24 * S, py0 + 76 * S), "+ salted KV closes 49 ms TTFT leak", font=f_ax, fill=BLACK)

    # Naive HNSW post-filter collapse (terracotta #C2410C)
    pts = [
        (px0 + 16 * S, py1 - 14 * S),
        (px0 + 105 * S, py1 - 28 * S),
        (px0 + 225 * S, py0 + 184 * S),
        (px1 - 16 * S, py0 + 62 * S),
    ]
    draw.line(pts, fill=ACCENT, width=int(3.8 * S))
    draw.text((px0 + 170 * S, py1 - 80 * S), "Naive HNSW post-filter", font=f_bld, fill=ACCENT)
    draw.text((px0 + 170 * S, py1 - 53 * S), "collapses below 2% ACL", font=f_ax, fill=MUTED)

    for tx, tlbl in ((px0 + 24 * S, "0.5%"), (px0 + 115 * S, "2%"), (px0 + 240 * S, "10%"), (px1 - 36 * S, "50%")):
        draw.line([(tx, py1), (tx, py1 + 6 * S)], fill=BLACK, width=int(1.6 * S))
        tw = text_w(draw, tlbl, f_tick)
        draw.text((tx - tw // 2, py1 + 12 * S), tlbl, font=f_tick, fill=MUTED)

    xlbl = "Tenant ACL selectivity (% permitted docs)"
    draw.text((px0 + (px1 - px0 - text_w(draw, xlbl, f_ax)) // 2, py1 + 44 * S), xlbl, font=f_ax, fill=BLACK)


def right_zlab_mechanism(
    steps: list[tuple[str, str, bool]],
    caption: str,
) -> Callable[[Image.Image, ImageDraw.ImageDraw], None]:
    """
    ZLab single-mechanism vertical flow diagram: pure #FFFFFF canvas, crisp #111111
    1.6px borders, short sharp black arrows, sentence-case >=20px Arial labels,
    and at most ONE dark/blue solid focal node (DyT style). Zero wrapper card!
    """
    def _render(img: Image.Image, draw: ImageDraw.ImageDraw) -> None:
        rx0, rx1 = 626 * S, 1136 * S
        bw = rx1 - rx0
        bh = 86 * S
        gap = 28 * S
        total_h = len(steps) * bh + (len(steps) - 1) * gap
        y = max(72 * S, (H - total_h - 42 * S) // 2)

        f_main = load_font(bold=False, size=20.5)
        f_focal = load_font(bold=True, size=20.5)
        f_sub = load_font(bold=False, size=18)
        f_cap = load_font(bold=False, size=17.5)

        for idx, (line1, line2, is_focal) in enumerate(steps):
            fill = ZLAB_BLUE if is_focal else WHITE
            fg1 = WHITE if is_focal else BLACK
            fg2 = (228, 240, 255) if is_focal else MUTED
            draw.rounded_rectangle(
                [rx0, y, rx1, y + bh],
                radius=5 * S,
                fill=fill,
                outline=BLACK,
                width=int(1.8 * S),
            )
            draw.text((rx0 + 20 * S, y + 15 * S), line1, font=f_focal if is_focal else f_main, fill=fg1)
            draw.text((rx0 + 20 * S, y + 46 * S), line2, font=f_sub, fill=fg2)
            if idx < len(steps) - 1:
                mid_x = rx0 + bw // 2
                draw_sharp_arrow(draw, mid_x, y + bh + 2 * S, mid_x, y + bh + gap - 2 * S)
            y += bh + gap

        draw.text((rx0 + 4 * S, y - gap + 16 * S), caption, font=f_cap, fill=MUTED)

    return _render


CARDS: list[dict] = [
    {
        "out_rel": "images/og-default.png",
        "bg": PAPER,
        "title": "Architecting AI at Scale",
        "summary": "Principal ML Architect at Atlassian and Founder of Afterdays - partnering with AI Aspire (by Andrew Ng), Udacity, and LinkedIn Learning, and advising 50+ organizations.",
        "role_note": "ex-Twitter, Attentive, Amazon",
        "route": "rishabhmisra.github.io",
        "right": right_unframed_media(
            "images/Headshot.jpg",
            "Author of Sculpting Data for ML (1,300+ citations, EB-1)",
            contain_mode=False,
        ),
    },
    {
        "filename": "collaborate.png",
        "bg": PAPER,
        "title": "Work With Rishabh Misra via Afterdays",
        "summary": "Partnering with AI Aspire (by Andrew Ng) and advising 50+ engineering organizations on foundation models, LLM inference, and technical GTM.",
        "route": "rishabhmisra.github.io/collaborate",
        "right": right_booktabs_table(
            "Four engagement tracks grounded in 10M+ QPS production ML.",
            ("Engagement track", "Scope & proof"),
            [
                ("Advisory & AI training", "50+ orgs, AI Aspire", True),
                ("Technical GTM & benchmarks", "193K+ reach, $500+", False),
                ("Keynotes & workshops", "20+ global stages", False),
                ("1:1 mentorship & consults", "5.0 rating (54+)", False),
            ],
        ),
    },
    {
        "filename": "sculpting-data-for-ml.png",
        "bg": PAPER,
        "title": "Sculpting Data for ML",
        "summary": "The first act of Machine Learning: Python dataset curation by Rishabh Misra and Jigyasa Grover, adopted at Cornell Tech, DeepLearning.AI, and Google.",
        "route": "rishabhmisra.github.io/sculpting-data-for-ml",
        "right": right_unframed_media(
            "images/book/sculpting-data-cover.jpg",
            "105+ citations, forewords by UCSD, Google & Microsoft leaders",
            contain_mode=True,
        ),
    },
    {
        "filename": "publications.png",
        "bg": WHITE,
        "title": "Research Papers, Book & Datasets",
        "summary": "1,300+ citations (top 1% global impact) across ACL, WSDM, RecSys, and Springer Nature, plus open benchmarks with 204,000+ Kaggle downloads.",
        "route": "rishabhmisra.github.io/publications",
        "right": right_booktabs_table(
            "Invited member of Meta Research Advisory Council and 25+ PCs.",
            ("Research area", "Venue & impact"),
            [
                ("SpoilerNet review corpus", "ACL 2019 (top 10% CS)", True),
                ("Ordinal size & fit semantics", "WSDM & RecSys 2018", False),
                ("News & Sarcasm benchmarks", "AI Open, 185K+ downloads", False),
                ("Privacy-preserving ML", "Springer, Stanford FSI", False),
            ],
        ),
    },
    {
        "filename": "reviews.png",
        "bg": PAPER,
        "title": "54+ Verified 5.0-Star Client Reviews",
        "summary": "Top 6% mentor globally on MentorCruise (2026) and 5.0/5.0 on MeetAPro across ML system design, production RAG/agents, and career offers.",
        "route": "rishabhmisra.github.io/reviews",
        "right": right_booktabs_table(
            "Filterable testimonials across MentorCruise and MeetAPro.",
            ("Focus area", "Verified outcome"),
            [
                ("Career & interview prep", "FAANG & Mistral offers", True),
                ("LLM, RAG & agent design", "0-to-1 production launches", False),
                ("10M+ QPS ML architecture", "Staff+ gap diagnosis", False),
                ("Academic ML mentorship", "Published peer-reviewed papers", False),
            ],
        ),
    },
    {
        "filename": "experience.png",
        "bg": PAPER,
        "title": "Engineering & Leadership Track Record",
        "summary": "Over a decade taking ML systems from first-principles research to low-latency foundation models serving tens of millions of QPS.",
        "route": "rishabhmisra.github.io/experience",
        "right": right_booktabs_table(
            "MS in Computer Science, UC San Diego (Prof. Julian McAuley).",
            ("Organization", "Role & scale"),
            [
                ("Atlassian (2025 - Present)", "Principal ML Architect", True),
                ("Afterdays (2021 - Present)", "Founder, 50+ orgs advised", False),
                ("Attentive (2023 - 2025)", "Staff ML Lead (0-to-1)", False),
                ("Twitter & Amazon", "10M+ QPS ranking, 2 patents", False),
            ],
        ),
    },
    {
        "filename": "aboutme.png",
        "bg": PAPER,
        "title": "About Rishabh Misra",
        "summary": "Principal ML Architect at Atlassian (Search & Rovo AI), Founder of Afterdays, US Gov EB-1 researcher, and co-author of Sculpting Data for ML.",
        "route": "rishabhmisra.github.io/aboutme",
        "right": right_unframed_media(
            "images/Headshot.jpg",
            "San Francisco Bay Area, CA",
            contain_mode=False,
        ),
    },
    {
        "filename": "features.png",
        "bg": PAPER,
        "title": "Media Features & Policy Citations",
        "summary": "Expert AI commentary, interviews, and governance citations across 15+ international media outlets and academic policy institutes.",
        "route": "rishabhmisra.github.io/features",
        "right": right_booktabs_table(
            "Reaching over 100M combined readers worldwide.",
            ("Publication", "Featured topic"),
            [
                ("Stanford Cyber Policy Center", "Cited 3x on GenAI governance", True),
                ("Yahoo Finance", "Applied AI agents masterclass", False),
                ("TechCrunch & NBC", "SpoilerNet deep learning", False),
                ("Gizmodo, Lifewire & The Sun", "Generative AI & alignment", False),
            ],
        ),
    },
    {
        "filename": "blog.png",
        "bg": WHITE,
        "title": "25 Production AI & ML Deep-Dives",
        "summary": "First-principles engineering articles on GPU roofline math, KV-cache paging, 15ms SLM agent routing, generative RecSys, and debiased evals.",
        "route": "rishabhmisra.github.io/blog",
        "right": right_booktabs_table(
            "328K+ combined reads across LinkedIn and Towards Data Science.",
            ("Technical cluster", "Core mechanism"),
            [
                ("LLM inference physics", "Roofline, Paged KV, FP8", True),
                ("Pragmatic agent systems", "15ms SLM complexity router", False),
                ("Generative recommenders", "RQ-VAE Semantic IDs", False),
                ("Evaluation rigor", "IPS/SNIPS & judge debiasing", False),
            ],
        ),
    },
    {
        "filename": "labs-hub.png",
        "bg": WHITE,
        "title": "Interactive AI Architecture Labs",
        "summary": "Five browser-native simulators turning GPU roofline limits, 10M QPS traffic waves, Semantic-ID drift, ACL HNSW recall, and judge bias into live models.",
        "route": "rishabhmisra.github.io/labs",
        "right": right_booktabs_table(
            "Zero-install client-side models running at 60fps in the browser.",
            ("Interactive simulator", "Failure regime modeled"),
            [
                ("Survive 10M QPS", "Prefill stalls & retry storms", True),
                ("GPU Roofline & Margin", "Batch-64 W4A16/FP8 & COGS", False),
                ("Semantic-ID Drift", "RQ-VAE collisions & tries", False),
                ("ACL HNSW & Judge Bias", "RBAC recall & swap flips", False),
            ],
        ),
    },
    {
        "filename": "lab-survive-10m-qps.png",
        "bg": WHITE,
        "title": "Survive 10M QPS: GPU Serving Simulator",
        "summary": "Defend a 250-pod 8x H100 fleet across five multimodal and MCP 504 shock waves using <15ms SLM routing, chunked prefill, and Batch-64 FP8.",
        "route": "rishabhmisra.github.io/labs/survive-10m-qps",
        "right": right_zlab_mechanism(
            [
                ("10.0M QPS -> Tier-0 + <15ms SLM funnel", "80-85% routine queries deflected off 70B", True),
                ("256-tok chunked prefill + Paged KV", "Holds P99 < 100 ms (<4% HBM waste)", False),
                ("Batch >= 64 FP8 + MCP idempotency", "Disables EAGLE saturation & 504 storms", False),
            ],
            "Interactive 90-second production drill and free-play sandbox.",
        ),
    },
    {
        "filename": "lab-gpu-roofline-margin.png",
        "bg": WHITE,
        "title": "GPU Roofline & Seat-Margin Simulator",
        "summary": "Audit local JSONL token logs against H100/H200/B200 Ops/Byte limits, Batch-64 W4A16-to-FP8 crossovers, and $40/mo SaaS seat margins.",
        "route": "rishabhmisra.github.io/labs/gpu-roofline-margin-calculator",
        "right": right_roofline_plot,
    },
    {
        "filename": "lab-semantic-id-drift.png",
        "bg": WHITE,
        "title": "Semantic-ID & Catalog-Drift Explorer",
        "summary": "Inspect RQ-VAE vs. SRQ-VAE collisions, prefix-trie beam search, T8 refit collapse (-68%), and the Cold vs. Head-Repeat crossover.",
        "route": "rishabhmisra.github.io/labs/semantic-id-explainer",
        "right": right_zlab_mechanism(
            [
                ("Head/Repeat sequential -> Collab-SID", "2.1x NDCG@10 win + 0% invalid trie IDs", True),
                ("Sub-1M Day-0 cold -> Dense-SASRec", "1.9x-6.7x higher cold recall vs. RQ-VAE", False),
                ("Mid-stream T8 refit without warm-start", "Mutates tokens -> -34% to -68% NDCG drop", False),
            ],
            "Interactive companion to DriftSID-Bench (arXiv:2612.42339).",
        ),
    },
    {
        "filename": "lab-acl-rag-hnsw.png",
        "bg": WHITE,
        "title": "ACL-Filtered HNSW & RAG Cache Lab",
        "summary": "See why post-filtered HNSW collapses below 2% RBAC selectivity while two-hop ACORN restores recall and salted KV closes 49 ms TTFT leaks.",
        "route": "rishabhmisra.github.io/labs/acl-rag-hnsw-explorer",
        "right": right_acl_recall_plot,
    },
    {
        "filename": "lab-llm-judge-bias.png",
        "bg": WHITE,
        "title": "Pairwise LLM-Judge Bias Auditor",
        "summary": "Audit (A, B) vs. (B, A) position-swap flips, verbosity slopes, and Rogan-Gladen true win rates locally on CSV/JSONL eval logs.",
        "route": "rishabhmisra.github.io/labs/llm-judge-bias-auditor",
        "right": right_booktabs_table(
            "Drop in a local CSV or JSONL eval log (0% server egress, N = 500).",
            ("Evaluation protocol", "Flip / bias rate"),
            [
                ("Pointwise 1-5 Likert score", "31.4% band compression", False),
                ("Single-order (A, B) judge", "32.0% swap flip rate", False),
                ("Unpenalized verbosity", "+18.6% length tilt", False),
                ("Swap-and-tie + Rogan-Gladen", "2.1% calibrated error", True),
            ],
        ),
    },
    {
        "filename": "dataset-driftsid-bench.png",
        "bg": WHITE,
        "title": "DriftSID-Bench: Codebook Drift Suite",
        "summary": "Open benchmark (arXiv:2612.42339) measuring longitudinal RQ-VAE/SRQ collisions, Cold vs. Head-Repeat recall, and T8 refit stability.",
        "route": "rishabhmisra.github.io/datasets/driftsid-bench",
        "right": right_booktabs_table(
            "Open Python harness, Hugging Face parquet, and BibTeX.",
            ("Benchmark dimension", "Specification"),
            [
                ("arXiv preprint", "arXiv:2612.42339 (v1.1.0)", True),
                ("Quantizers & baseline", "RQ, SRQ, Collab-SID, SASRec", False),
                ("Longitudinal stress", "12-month churn & T8 refit", False),
                ("Regime crossover", "2.1x Head vs. Day-0 Cold", False),
            ],
        ),
    },
    {
        "filename": "dataset-news-category.png",
        "bg": WHITE,
        "title": "News Category Benchmark Dataset",
        "summary": "209,527 HuffPost headlines and descriptions (2012-2022) across 42 categories, downloaded over 120,000 times for NLP classification research.",
        "route": "rishabhmisra.github.io/datasets/news-category-dataset",
        "right": right_booktabs_table(
            "Adopted in university NLP coursework including Paris-Saclay.",
            ("Dataset property", "Value"),
            [
                ("Labeled records", "209,527 articles", True),
                ("Target taxonomy", "42 news categories", False),
                ("Temporal span", "2012 - 2022 (10 years)", False),
                ("Community adoption", "120,000+ Kaggle downloads", False),
            ],
        ),
    },
    {
        "filename": "dataset-sarcasm-headlines.png",
        "bg": WHITE,
        "title": "Sarcasm Detection Headlines Dataset",
        "summary": "28,619 high-precision headlines pairing formal HuffPost reporting against satirical TheOnion headlines without noisy hashtag labels.",
        "route": "rishabhmisra.github.io/datasets/sarcasm-headlines-dataset",
        "right": right_booktabs_table(
            "Peer-reviewed in AI Open and used in DeepLearning.AI NLP.",
            ("Dataset property", "Value"),
            [
                ("Labeled records", "28,619 headlines", True),
                ("Supervision sources", "TheOnion vs. HuffPost", False),
                ("Journal venue", "AI Open (2023)", False),
                ("Community adoption", "65,000+ Kaggle downloads", False),
            ],
        ),
    },
    {
        "filename": "dataset-imdb-spoiler.png",
        "bg": WHITE,
        "title": "IMDb Spoiler Detection Dataset",
        "summary": "573,913 user reviews across 1,572 TV shows and movies from ACL 2019 (SpoilerNet), covered by TechCrunch, NBC, and Gizmodo.",
        "route": "rishabhmisra.github.io/datasets/imdb-spoiler-dataset",
        "right": right_booktabs_table(
            "Misra, Wan & McAuley (ACL 2019, UC San Diego).",
            ("Dataset property", "Value"),
            [
                ("Review corpus", "573,913 user reviews", True),
                ("Catalog coverage", "1,572 shows & movies", False),
                ("Published venue", "ACL 2019 (top 10% CS)", False),
                ("Task structure", "Review + item metadata", False),
            ],
        ),
    },
    {
        "filename": "dataset-clothing-fit.png",
        "bg": WHITE,
        "title": "Clothing Fit & Size RecSys Datasets",
        "summary": "275,334 ModCloth and RentTheRunway transactions with body measurements, catalog sizing, and ordinal small / fit / large feedback.",
        "route": "rishabhmisra.github.io/datasets/clothing-fit-dataset",
        "right": right_booktabs_table(
            "Published at WSDM 2018 and ACM RecSys 2018 (UC San Diego).",
            ("Dataset property", "Value"),
            [
                ("Total transactions", "275,334 fit records", True),
                ("ModCloth split", "82,790 transactions", False),
                ("RentTheRunway split", "192,544 transactions", False),
                ("Published venues", "WSDM & RecSys 2018", False),
            ],
        ),
    },
    {
        "filename": "dataset-politifact.png",
        "bg": WHITE,
        "title": "PolitiFact Fact-Check Dataset",
        "summary": "21,152 public statements evaluated by Pulitzer Prize-winning PolitiFact journalists (2008-2022) across six ordinal truthfulness rulings.",
        "route": "rishabhmisra.github.io/datasets/politifact-fact-check-dataset",
        "right": right_booktabs_table(
            "Companion dataset to Springer Nature (2023) ML chapter.",
            ("Dataset property", "Value"),
            [
                ("Verified claims", "21,152 statements", True),
                ("Ordinal labels", "6 truthfulness rulings", False),
                ("Temporal span", "2008 - 2022 (14 years)", False),
                ("Metadata", "Speaker, medium & dates", False),
            ],
        ),
    },
]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for spec in CARDS:
        img = Image.new("RGB", (W, H), spec["bg"])
        draw = ImageDraw.Draw(img)
        draw_left_editorial(
            draw,
            title=spec["title"],
            summary=spec["summary"],
            route=spec["route"],
            role_note=spec.get("role_note", "Principal ML Architect, Atlassian"),
        )
        spec["right"](img, draw)
        final = img.resize((1200, 630), Image.Resampling.LANCZOS)
        out_path = (ROOT / spec["out_rel"]) if "out_rel" in spec else (OUT_DIR / spec["filename"])
        label = spec.get("out_rel") or spec["filename"]
        final.save(out_path, format="PNG", optimize=True)
        kb = out_path.stat().st_size / 1024.0
        print(f"[og-v2] {label:34s} -> 1200x630 ({kb:5.1f} KB)")

    # Auto-sync any updated images/blog/*.svg -> images/blog/og/*.png (+ raster mirrors)
    blog_dir = ROOT / "images" / "blog"
    blog_og_dir = blog_dir / "og"
    blog_og_dir.mkdir(parents=True, exist_ok=True)
    try:
        import resvg_py  # type: ignore
        from io import BytesIO
        for svg_p in sorted(blog_dir.glob("*.svg")):
            og_p = blog_og_dir / f"{svg_p.stem}.png"
            if (not og_p.exists()) or (svg_p.stat().st_mtime > og_p.stat().st_mtime):
                raw_png = resvg_py.svg_to_bytes(svg_string=svg_p.read_text(encoding="utf-8"), width=1600, height=900)
                im16 = Image.open(BytesIO(raw_png)).convert("RGB")
                canv = Image.new("RGB", (1200, 630), (255, 255, 255))
                canv.paste(im16.resize((1120, 630), Image.Resampling.LANCZOS), (40, 0))
                canv.save(og_p, format="PNG", optimize=True)
                print(f"[blog-og-sync] {svg_p.name:30s} -> images/blog/og/{og_p.name}")
    except ImportError:
        stale = [
            s.name for s in sorted(blog_dir.glob("*.svg"))
            if not (blog_og_dir / f"{s.stem}.png").exists()
            or s.stat().st_mtime > (blog_og_dir / f"{s.stem}.png").stat().st_mtime
        ]
        if stale:
            print(f"[blog-og-sync] WARNING: install resvg-py to sync stale blog OGs: {stale}")


if __name__ == "__main__":
    main()
