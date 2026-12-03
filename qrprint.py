"""Print a file as pages of QR codes for a cheap paper backup, and read it back.

    python qrprint.py encode report.pdf            # writes report.pdf.qr.html to print
    python qrprint.py encode notes.txt --mode bare  # codes any phone scanner app can read
    python qrprint.py restore scans/                # rebuilds the file from scans or photos
    python qrprint.py capacity                      # how much fits per page at each density

encode writes an HTML page of QR codes laid out for printing. Print it at 100%
scale with no browser margins; each page has a 1-inch bar to check that. Each
page has a one-line header, and the last page ends with a description of the
backup and how to read it back. There are two modes.

Framed mode (the default) zips a regular file (a zip archive, including .docx
and the like, is kept as is) and needs this script's restore to read it back.
The codes are fountain.py frames, so qrcopy.py's webcam receiver can read them
too. Numbered codes #1..#K carry the file's blocks in order. Spare codes after
them each mix a random half of the blocks and can stand in for numbered codes
that won't read, in any combination: with S spares, up to about S - 3 lost
codes can usually be rebuilt (S - 7 almost always). By default 5% spares are
added, and empty slots on the last page are filled with more.

restore reads every QR code it finds in images (PNG, JPEG, TIFF, ...), PDFs
(needs PyMuPDF: pip install pymupdf) or folders of them, in any order, and saves
the file once it has enough codes. Otherwise it lists the numbered codes it is
still missing. Scan at 600 dpi, or 1200 dpi for the 3dot and 2dot densities.

Bare mode is for reading back with nothing but a QR scanner app: each code
holds just the next piece of the file, with no header, compression or spare
codes, so every code has to scan, in order. The file goes in as text if it
will survive being scanned and pasted unchanged (UTF-8 with only printable
characters, spaces and line breaks); otherwise, or with --encoding base32
or base64, as Base32 or Base64 text to decode after joining the codes.
"""

import argparse
import base64
import hashlib
import html
import io
import math
import re
import sys
import unicodedata
import zipfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import segno
import segno.consts

import fountain

QUIET = 4  # modules of white the QR spec asks for around each code; neighbors share it
DPI = 600  # printer resolution that "dots" refer to
PX = 1 / 96  # a CSS pixel: browsers snap boxes to whole ones, so codes are spaced in them

# name: (module size, description). Code sizes are for QR version 40.
DENSITIES = {
    "phone": ("0.40mm", "phone-friendly"),
    "easy": ("0.25mm", "easy to scan"),
    "4dot": ("4dots", "4 printer dots at 600 dpi"),
    "3dot": ("3dots", "3 printer dots at 600 dpi"),
    "2dot": ("2dots", "2 printer dots at 600 dpi"),
}
PAPERS = {"letter": (8.5, 11.0), "legal": (8.5, 14.0), "a4": (210 / 25.4, 297 / 25.4)}
ECC_LEVELS = {"L": segno.consts.ERROR_LEVEL_L, "M": segno.consts.ERROR_LEVEL_M,
              "Q": segno.consts.ERROR_LEVEL_Q, "H": segno.consts.ERROR_LEVEL_H}
COMPRESSIONS = {"deflate": zipfile.ZIP_DEFLATED, "bzip2": zipfile.ZIP_BZIP2, "lzma": zipfile.ZIP_LZMA}
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp", ".gif", ".pdf"}

# Page furniture, in inches
HEADER_H = 0.16  # one line; the codes' quiet zone separates it from the first row
DETAILS_PT = 6.5  # text size of the description on the last page
DETAILS_LINE = 1.35  # its line height, in ems
LABEL_H = 0.085  # strip under each code for its number (5pt text)

UNITS = {"in": 1.0, "mm": 1 / 25.4, "cm": 1 / 2.54, "pt": 1 / 72}


# --- Base45 (RFC 9285): its 45 characters are exactly QR's alphanumeric set ---

B45 = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ $%*+-./:"
B45_INDEX = {c: i for i, c in enumerate(B45)}


def base45_encode(data):
    out = []
    for i in range(0, len(data) - 1, 2):
        n = data[i] * 256 + data[i + 1]
        n, c = divmod(n, 45)
        e, d = divmod(n, 45)
        out += (B45[c], B45[d], B45[e])
    if len(data) % 2:
        d, c = divmod(data[-1], 45)
        out += (B45[c], B45[d])
    return "".join(out)


def base45_decode(text):
    try:
        values = [B45_INDEX[c] for c in text]
    except KeyError:
        raise ValueError("not Base45") from None
    out = bytearray()
    for i in range(0, len(values), 3):
        group = values[i:i + 3]
        n = sum(v * 45 ** j for j, v in enumerate(group))
        if len(group) == 3 and n <= 0xFFFF:
            out += n.to_bytes(2, "big")
        elif len(group) == 2 and n <= 0xFF:
            out.append(n)
        else:
            raise ValueError("not Base45")
    return bytes(out)


# --- Sizes ---

def parse_length(text, default_unit):
    """Parse '0.25in', '6mm', '3dots' (at DPI) or a bare number in default_unit; return inches."""
    m = re.fullmatch(r"\s*([0-9]*\.?[0-9]+)\s*(in|mm|cm|pt|dots?)?\s*", text.lower())
    if not m:
        raise argparse.ArgumentTypeError(f"not a length: {text!r} (try 0.25in, 6mm or 3dots)")
    value, unit = float(m.group(1)), m.group(2) or default_unit
    return value / DPI if unit.startswith("dot") else value * UNITS[unit]


def parse_paper(text):
    if text.lower() in PAPERS:
        return PAPERS[text.lower()]
    m = re.fullmatch(r"\s*([0-9.]+)\s*x\s*([0-9.]+)\s*(in|mm|cm)?\s*", text.lower())
    if not m:
        raise argparse.ArgumentTypeError(f"paper must be {', '.join(PAPERS)} or like 8.5x11in / 210x297mm")
    scale = UNITS[m.group(3) or "in"]
    return float(m.group(1)) * scale, float(m.group(2)) * scale


def parse_grid(text):
    m = re.fullmatch(r"\s*(\d+)\s*[x×]\s*(\d+)\s*", text.lower())
    if not m or int(m.group(1)) < 1 or int(m.group(2)) < 1:
        raise argparse.ArgumentTypeError("grid must be ROWSxCOLS, like 8x6")
    return int(m.group(1)), int(m.group(2))


def describe_module(inches):
    dots = inches * DPI
    text = f"{inches * 25.4:.3f} mm"
    if abs(dots - round(dots)) < 0.01:
        text += f" ({round(dots)} dots at {DPI} dpi)"
    return text


def byte_capacity(version, ecc):
    """Bytes that fit in one code in byte mode."""
    bits = segno.consts.SYMBOL_CAPACITY[version][ECC_LEVELS[ecc]] - 4  # minus the mode indicator
    return (bits - (8 if version < 10 else 16)) // 8  # minus the character count field


def alnum_capacity(version, ecc):
    """Characters that fit in one code in alphanumeric mode."""
    bits = segno.consts.SYMBOL_CAPACITY[version][ECC_LEVELS[ecc]] - 4
    bits -= 9 if version < 10 else 11 if version < 27 else 13
    return bits // 11 * 2 + (1 if bits % 11 >= 6 else 0)  # 11 bits per 2 characters, 6 for a last one


def frame_capacity(version, ecc, encoding):
    """Bytes of frame that fit in one code."""
    if encoding == "binary":
        return byte_capacity(version, ecc)
    chars = alnum_capacity(version, ecc)
    return chars // 3 * 2 + (1 if chars % 3 == 2 else 0)  # Base45: 3 characters per 2 bytes


def data_per_code(mode, encoding, version, ecc):
    """Bytes of the file (framed mode: of the zip) that one code carries."""
    if mode == "framed":
        return frame_capacity(version, ecc, encoding) - fountain.OVERHEAD
    if encoding == "base32":
        return alnum_capacity(version, ecc) // 8 * 5  # 8 characters per 5 bytes
    if encoding == "base64":
        return byte_capacity(version, ecc) // 4 * 3  # 4 characters per 3 bytes
    return byte_capacity(version, ecc)  # text, at most; less where a split has to move


def modules_per_side(version):
    return 17 + 4 * version


# --- Layout ---

@dataclass
class Layout:
    page_w: float
    page_h: float
    box: tuple  # content area: left, top, right, bottom (inches from the page's top left)
    module: float
    n: int  # modules per side
    labels: bool
    cols: int
    rows: int
    xs: list  # left edge of each column
    ys: list  # top edge of each row

    @property
    def code(self):
        return self.n * self.module

    @property
    def per_page(self):
        return self.cols * self.rows


def content_box(args):
    page_w, page_h = args.paper
    m = args.margin
    left = top = right = bottom = m
    if args.gutter_side == "left":
        left += args.gutter
    elif args.gutter_side == "top":
        top += args.gutter
    return page_w, page_h, (left, top, page_w - right, page_h - bottom)


def grid_area(box):
    left, top, right, bottom = box
    return right - left, bottom - top - HEADER_H


def gaps(module, labels):
    """Smallest space between codes across (x) and down (y)."""
    quiet = QUIET * module
    # A label sits outside its own code's quiet zone and the next one's
    return quiet, 2 * quiet + LABEL_H if labels else quiet


def module_for_grid(rows, cols, n, box, labels):
    """Largest module, in whole printer dots, at which a rows x cols grid fits."""
    width, height = grid_area(box)
    by_width = width / (cols * n + (cols - 1) * QUIET)
    # A quiet zone under the header, then each row; with labels, each row also has a
    # label strip and a quiet zone above it
    if labels:
        by_height = (height - rows * LABEL_H) / (rows * n + 2 * rows * QUIET)
    else:
        by_height = height / (rows * n + rows * QUIET)
    module = min(by_width, by_height)
    dots = math.floor(module * DPI + 1e-9)
    if dots < 1:
        raise SystemExit(f"A {rows}x{cols} grid doesn't fit: modules would be under one printer dot")
    return dots / DPI


def make_layout(args, version, module, grid=None):
    page_w, page_h, box = content_box(args)
    labels = args.labels == "each"
    n = modules_per_side(version)
    code = n * module
    gap_x, gap_y = gaps(module, labels)
    block_h = code + (QUIET * module + LABEL_H if labels else 0)  # code plus its label
    width, height = grid_area(box)
    height -= QUIET * module  # between the header and the first row
    cols = int((width + gap_x) // (code + gap_x) + 1e-9)
    rows = int((height - block_h + code + gap_y) // (code + gap_y) + 1e-9) if height >= block_h else 0
    if grid:
        rows, cols = min(rows, grid[0]), min(cols, grid[1])
    if rows < 1 or cols < 1:
        raise SystemExit(f"A {code:.2f} in code doesn't fit on the page: use smaller modules, "
                         "a lower QR version or smaller margins")

    def spread(start, room, count, size, gap):
        """Positions of count codes, centered, sharing spare room equally around them.

        The pitch is a whole number of CSS pixels where possible, so every gap
        snaps to the same width and never shrinks below the quiet zone.
        """
        pitch = size + gap
        if count > 1:
            even = pitch + (room - count * size - (count - 1) * gap) / (count + 1)
            for candidate in (math.floor(even / PX) * PX, math.ceil(pitch / PX) * PX):
                if candidate >= pitch and size + (count - 1) * candidate <= room:
                    pitch = candidate
                    break
        first = round((start + (room - size - (count - 1) * pitch) / 2) / PX) * PX
        return [first + i * pitch for i in range(count)]

    left, top = box[0], box[1] + HEADER_H + QUIET * module
    xs = spread(left, width, cols, code, gap_x)
    ys = spread(top, height, rows, block_h, gap_y - (block_h - code))
    return Layout(page_w, page_h, box, module, n, labels, cols, rows, xs, ys)


# --- Payload ---

def prepare_payload(path, compression):
    """Return (name, bytes, wrapped) to print: a zip as is, anything else zipped (wrapped)."""
    data = path.read_bytes()
    if zipfile.is_zipfile(io.BytesIO(data)):
        return path.name, data, False
    candidates = []
    methods = COMPRESSIONS.values() if compression == "best" else [COMPRESSIONS[compression]]
    for method in [zipfile.ZIP_STORED, *methods]:  # stored wins for incompressible files
        buf = io.BytesIO()
        info = zipfile.ZipInfo.from_file(path, path.name)
        info.compress_type = method
        kwargs = {"compresslevel": 9} if method in (zipfile.ZIP_DEFLATED, zipfile.ZIP_BZIP2) else {}
        with zipfile.ZipFile(buf, "w") as z:
            z.writestr(info, data, **kwargs)
        candidates.append(buf.getvalue())
    return path.name + ".zip", min(candidates, key=len), True


def render_code(job):
    """QR matrix of one code's content, packed 1 bit per module, row by row, as base64.

    content is bytes or ASCII text for byte mode, or text for alphanumeric mode.
    """
    content, mode, version, ecc = job
    qr = segno.make(content, mode=mode, error=ecc, version=version, boost_error=False, micro=False)
    bits = np.packbits(np.array(qr.matrix, dtype=np.uint8))
    return base64.b64encode(bits.tobytes()).decode("ascii")


def render_codes(contents, version, ecc):
    """Render (content, mode) pairs."""
    jobs = [(content, mode, version, ecc) for content, mode in contents]
    if len(jobs) < 16:
        return [render_code(j) for j in jobs]
    with ProcessPoolExecutor() as pool:
        return list(pool.map(render_code, jobs, chunksize=8))


# --- HTML ---

CSS = """
@page { size: %(w).4fin %(h).4fin; margin: 0; }
html, body { margin: 0; padding: 0; }
body { font-family: Arial, Helvetica, sans-serif; color: #000; }
.page { position: relative; width: %(w).4fin; height: %(h).4fin; overflow: hidden;
        background: #fff; break-after: page; }
.page.last { break-after: auto; }
/* visible: browsers snap the box to whole pixels, which would clip the last row or column */
.qr { position: absolute; display: block; overflow: visible; }
.label { position: absolute; font-size: 5pt; line-height: 1; text-align: center; white-space: nowrap; }
.hdr { position: absolute; display: flex; justify-content: space-between; align-items: baseline;
       gap: 0.2in; white-space: nowrap; overflow: hidden; }
.hdr .lead { min-width: 0; overflow: hidden; text-overflow: ellipsis; }
.title { font-size: 9pt; font-weight: bold; }
.info { font-size: 6.5pt; }
.side { flex: none; font-size: 9pt; font-weight: bold; }
.bar { display: inline-block; width: 1in; height: 4pt; border: 0.5pt solid #000; border-top: 0;
       box-sizing: border-box; margin-left: 3pt; }
.barlabel { font-size: 6.5pt; font-weight: normal; margin-left: 10pt; }
.details { position: absolute; font-size: %(dpt)spt; line-height: %(dline)s; border-top: 0.5pt solid #000;
           padding-top: 3pt; box-sizing: border-box; overflow: hidden; overflow-wrap: anywhere; }
.details p { margin: 0 0 3pt; }
.note { font: 14px/1.5 system-ui, sans-serif; background: #fffbe6; border: 1px solid #d9c46c;
        max-width: 8in; margin: 16px auto; padding: 10px 16px; }
@media screen {
  body { background: #777; padding: 1px 0; }
  .page { margin: 24px auto; box-shadow: 0 2px 10px rgba(0, 0, 0, .5); }
}
@media print { .note { display: none; } }
"""

SCRIPT = """
// Draw each code from its packed bits (kept compact in the file) as filled runs of modules
(function () {
  for (const svg of document.querySelectorAll("svg.qr")) {
    const n = +svg.dataset.n, raw = atob(svg.dataset.m);
    const bit = i => (raw.charCodeAt(i >> 3) >> (7 - (i & 7))) & 1;
    const d = [];
    for (let y = 0; y < n; y++) {
      for (let x = 0; x < n; ) {
        if (!bit(y * n + x)) { x++; continue; }
        const s = x;
        while (x < n && bit(y * n + x)) x++;
        d.push(`M${s} ${y}h${x - s}v1h${s - x}z`);
      }
    }
    const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
    path.setAttribute("d", d.join(""));
    svg.appendChild(path);
  }
})();
"""


def inch(v):
    return f"{v:.4f}in"


@dataclass
class Plan:
    """What encode prints, from either mode."""
    codes: list  # (content, QR mode) for each code
    labels: list  # number printed under each code
    summary: list  # lines for the console
    info: object  # info(first, last) -> header HTML for a page showing codes first..last
    details: list  # paragraphs (HTML) describing the backup, printed once after the last code
    note: str  # HTML shown on screen above the pages, not printed


def details_height(paragraphs, layout):
    """Generous estimate, in inches, of the height the details take wrapped to the page."""
    left, _, right, _ = layout.box
    per_line = (right - left) * 72 / (DETAILS_PT * 0.56)  # Arial averages under 0.56 em a character
    lines = sum(math.ceil(len(html.unescape(re.sub(r"<[^>]+>", "", p))) / per_line) for p in paragraphs)
    pt = (lines + 1) * DETAILS_PT * DETAILS_LINE + 3 * len(paragraphs) + 3  # + slack, gaps, padding
    return pt / 72


def details_top(layout, used):
    """Where the details start on a page whose first `used` slots hold codes."""
    if not used:
        return layout.box[1] + HEADER_H + 0.05
    rows = math.ceil(used / layout.cols)
    below = QUIET * layout.module + LABEL_H if layout.labels else 0
    return layout.ys[rows - 1] + layout.code + below + QUIET * layout.module


def codes_before_details(layout, need):
    """Most codes a page can hold with room for `need` inches of details below them."""
    for rows in range(layout.rows, -1, -1):
        if layout.box[3] - details_top(layout, rows * layout.cols) >= need:
            return rows * layout.cols
    return 0


def paginate(layout, plan):
    """(pages, whether the details need a page of their own after the codes)."""
    per = layout.per_page
    pages = max(1, math.ceil(len(plan.codes) / per))
    last = len(plan.codes) - (pages - 1) * per
    own = codes_before_details(layout, details_height(plan.details, layout)) < last
    return pages + own, own


def build_html(*, title, layout, plan):
    esc = html.escape
    per_page = layout.per_page
    pages, _ = paginate(layout, plan)
    left, top, right, bottom = layout.box
    width = right - left
    code = layout.code
    css = CSS % {"w": layout.page_w, "h": layout.page_h, "dpt": DETAILS_PT, "dline": DETAILS_LINE}
    out = [
        "<!DOCTYPE html>",
        '<html lang="en"><head><meta charset="utf-8">',
        f"<title>{esc(title)} — QR backup</title>",
        f"<style>{css}</style></head><body>",
        '<div class="note"><b>Printing:</b> scale 100% (“Actual size”, not “Fit to page”), margins '
        "None, headers and footers off. After printing, check the 1-inch bar at the top of a page "
        f"with a ruler. {pages} page{'s' if pages != 1 else ''}, {len(plan.codes)} codes.<br>{plan.note}</div>",
        "<noscript><div class=note>JavaScript is needed to draw the codes.</div></noscript>",
    ]
    for p in range(pages):
        first = p * per_page
        page_codes = plan.codes[first:first + per_page]
        last_page = p == pages - 1
        about = "about this backup: below" if last_page else f"about this backup: page {pages}"
        info = f"{plan.info(first, first + len(page_codes) - 1)} · " if page_codes else ""
        out.append(f'<div class="page{" last" if last_page else ""}">')
        out.append(
            f'<div class="hdr" style="left:{inch(left)};top:{inch(top)};width:{inch(width)};'
            f'height:{inch(HEADER_H)}"><div class="lead"><span class="title">{esc(title)}</span>'
            f'<span class="info"> · {info}{about}</span></div>'
            f'<div class="side">Page {p + 1} of {pages}<span class="barlabel">1 inch</span>'
            f'<span class="bar"></span></div></div>')
        for j, b64 in enumerate(page_codes):
            r, c = divmod(j, layout.cols)
            x, y = layout.xs[c], layout.ys[r]
            out.append(f'<svg class="qr" viewBox="0 0 {layout.n} {layout.n}" shape-rendering="crispEdges" '
                       f'style="left:{inch(x)};top:{inch(y)};width:{inch(code)};height:{inch(code)}" '
                       f'data-n="{layout.n}" data-m="{b64}"></svg>')
            if layout.labels:
                out.append(f'<div class="label" style="left:{inch(x)};top:{inch(y + code + QUIET * layout.module)};'
                           f'width:{inch(code)}">{esc(plan.labels[first + j])}</div>')
        if last_page:
            y = details_top(layout, len(page_codes))
            out.append(f'<div class="details" style="left:{inch(left)};top:{inch(y)};width:{inch(width)};'
                       f'height:{inch(bottom - y)}">'
                       + "".join(f"<p>{para}</p>" for para in plan.details) + "</div>")
        out.append("</div>")
    out.append(f"<script>{SCRIPT}</script></body></html>")
    return "\n".join(out)


# --- Framed mode ---

def spare_count(text, k):
    text = text.strip()
    if text.endswith("%"):
        return math.ceil(k * float(text[:-1]) / 100)
    return int(text)


def plan_framed(args, layout):
    source = args.input
    payload_name, payload, wrapped = prepare_payload(source, args.compression)
    block_size = data_per_code("framed", args.encoding, args.version, args.ecc)
    if block_size < 1:
        raise SystemExit(f"QR version {args.version} at ECC {args.ecc} is too small to hold a frame")
    encoder = fountain.Encoder(payload_name, payload, block_size)
    k = encoder.k
    needed = k + spare_count(args.spare, k)
    sha = hashlib.sha256(payload).hexdigest()
    what = f"a zip of {source.name}, {source.stat().st_size:,} bytes" if wrapped else "a zip archive"
    today = date.today().isoformat()
    fmt = "Base45 text" if args.encoding == "base45" else "byte mode"

    def details(total):
        spares = total - k
        return [
            f"<b>About this backup.</b> A paper backup made by qrprint.py on {today} of "
            f"{html.escape(payload_name)} ({html.escape(what)}): {len(payload):,} bytes, SHA-256 {sha}. "
            f"Backup ID {encoder.file_id:08X}: {k} numbered codes, then {spares} spares.",
            f"<b>To restore:</b> scan or photograph the pages and run <code>python qrprint.py restore "
            f"SCANS...</code> Pages and codes can be read in any order, and about {max(spares - 3, 0)} "
            f"codes can be missing or unreadable.",
            f"<b>Format:</b> QR version {args.version}, ECC {args.ecc}, {fmt}, "
            f"{describe_module(layout.module)} modules, codes left to right, top to bottom. Each code is a "
            f"frame (big-endian): “QF”, 1, backup ID (4 bytes), length (4), block size (2) = {block_size}, "
            f"sequence (4), block, CRC-32 (4). Numbered code n is sequence n−1; its block is bytes "
            f"(n−1)·{block_size} on of: name length (2), name, SHA-256 of file (32), file. Spares XOR "
            f"blocks (see fountain.py).",
        ]

    # Fill the last page with spares, up to the room the details need below them
    per = layout.per_page
    total = needed
    for _ in range(3):  # the details' length depends a little on the spare count
        fit = codes_before_details(layout, details_height(details(total), layout))
        total = fit + max(0, math.ceil((needed - fit) / per)) * per
    spares = total - k
    frames = [encoder.frame(s) for s in range(total)]
    if args.encoding == "base45":
        codes = [(base45_encode(f), "alphanumeric") for f in frames]
    else:
        codes = [(f, "byte") for f in frames]
    labels = [f"#{i + 1}" if i < k else f"spare {i - k + 1}" for i in range(total)]

    def info(first, last):
        parts = [f"backup {encoder.file_id:08X}"]
        if first < k:
            parts.append(f"codes {first + 1}–{min(last, k - 1) + 1} of {k}")
        if last >= k:
            parts.append(f"spares {max(first, k) - k + 1}–{last - k + 1} of {spares}")
        return " · ".join(parts + [today])

    note = (f"<b>Restoring:</b> <code>python qrprint.py restore SCANS...</code> — any order, any subset "
            f"of pages, as long as at most about {max(spares - 3, 0)} codes are missing.")
    lead = f"{source.name} ({source.stat().st_size:,} bytes) zipped to" if wrapped else f"{source.name}:"
    summary = [f"{lead} {len(payload):,} bytes",
               f"{k} codes + {spares} spares, {block_size:,} bytes per code"]
    return Plan(codes, labels, summary, info, details(total), note)


# --- Bare mode ---

def text_problem(data):
    """Why data might not survive being scanned and pasted as text, or None if it will."""
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as e:
        return f"it isn't UTF-8 text at byte {e.start:,}"
    if not text:
        return "it is empty"
    if text[0] == "﻿":
        return "it starts with a byte order mark"
    body = text[:-1] if text.endswith("\n") else text  # one final line break is allowed

    def where(i):
        line_start = body.rfind("\n", 0, i) + 1
        return f"line {body.count(chr(10), 0, i) + 1}, column {i - line_start + 1}"

    names = {"\r": "a carriage return (Windows line ending)", "\t": "a tab"}
    for i, ch in enumerate(body):
        if ch not in " \n" and not ch.isprintable():
            name = names.get(ch) or f"U+{ord(ch):04X} {unicodedata.name(ch, 'control character')}"
            return f"it has {name} at {where(i)}"
    if body[0] in " \n":
        return "it starts with whitespace"
    if body[-1] in " \n":
        return "it ends with whitespace other than a single line break"
    i = body.find(" \n")
    if i >= 0:
        return f"it has a space at the end of {where(i).split(',')[0]}, which apps and editors often strip"
    if not unicodedata.is_normalized("NFC", text):
        return "it has Unicode characters not in NFC form, which apps may silently convert"
    return None


def split_text(data, cap):
    """Split UTF-8 data into pieces of at most cap bytes.

    Splits fall between characters and never next to a space or line break, so
    no piece starts or ends with whitespace a scanner app might trim.
    """
    pieces, start = [], 0
    while start < len(data):
        end = min(start + cap, len(data))
        if end < len(data):
            # 0x80-0xBF continue a multi-byte character; space and \n never occur inside one
            while end > start and ((data[end] & 0xC0) == 0x80 or data[end] in b" \n"
                                   or data[end - 1] in b" \n"):
                end -= 1
            if end == start:
                raise SystemExit(f"Can't split the text: over {cap:,} bytes in a row of whitespace. "
                                 "Use --encoding base32.")
        pieces.append(data[start:end])
        start = end
    return pieces


def bare_codes(data, encoding, version, ecc):
    """(content, QR mode) for each code of a bare backup, in order."""
    if encoding == "text":
        return [(piece, "byte") for piece in split_text(data, byte_capacity(version, ecc))]
    per = data_per_code("bare", encoding, version, ecc)
    if per < 5:
        raise SystemExit(f"QR version {version} at ECC {ecc} is too small for {encoding}")
    pieces = [data[i:i + per] for i in range(0, len(data), per)]
    if encoding == "base64":
        return [(base64.b64encode(p).decode("ascii"), "byte") for p in pieces]
    codes = [(base64.b32encode(p).decode("ascii"), "alphanumeric") for p in pieces[:-1]]
    last = pieces[-1]
    if len(last) % 5 == 0:
        codes.append((base64.b32encode(last).decode("ascii"), "alphanumeric"))
    else:
        # Base32 pads the end with "=", which alphanumeric mode can't hold, so the
        # last code is in byte mode; split it first if it won't fit that way
        tail = base64.b32encode(last).decode("ascii")
        if len(tail) > byte_capacity(version, ecc):
            head = last[:len(last) // 5 * 5]
            codes.append((base64.b32encode(head).decode("ascii"), "alphanumeric"))
            tail = base64.b32encode(last[len(head):]).decode("ascii")
        codes.append((tail, "byte"))
    return codes


BARE_HOW = {
    "text": "join their text with nothing in between",
    "base32": "join their text and decode it as Base32 (base32 -d, or Python's base64.b32decode)",
    "base64": "join their text and decode it as Base64 (base64 -d, or certutil -decode on Windows)",
}
BARE_KIND = {"text": "text", "base32": "Base32", "base64": "Base64"}
BARE_PIECES = {
    "text": "the next piece of the file as UTF-8 text, split only between non-space characters",
    "base32": "the next piece of the file in Base32 (A–Z and 2–7, 5 bytes per 8 characters, with “=” "
              "padding only at the very end)",
    "base64": "the next piece of the file in Base64 (3 bytes per 4 characters, with “=” padding only "
              "at the very end)",
}


def plan_bare(args, layout):
    source = args.input
    data = source.read_bytes()
    if not data:
        raise SystemExit(f"{source.name} is empty")
    encoding = args.encoding
    problem = text_problem(data) if encoding in ("text", "auto") else None
    if encoding == "text" and problem:
        raise SystemExit(f"{source.name} can't go in as text: {problem}. Use --encoding base32.")
    if encoding == "auto":
        encoding = "base32" if problem else "text"
    final_break = encoding == "text" and data.endswith(b"\n")
    codes = bare_codes(data[:-1] if final_break else data, encoding, args.version, args.ecc)
    total = len(codes)
    labels = [f"{i + 1} of {total}" for i in range(total)]
    sha = hashlib.sha256(data).hexdigest()
    how = BARE_HOW[encoding]
    if final_break:  # a scanner app could trim it, so it is left out of the codes and asked for here
        how += ", then add a line break at the end"
    kind = BARE_KIND[encoding]

    def info(first, last):
        return f"bare {kind}: codes {first + 1}–{last + 1} of {total}, in order · {date.today().isoformat()}"

    details = [
        f"<b>About this backup.</b> A paper backup made by qrprint.py on {date.today().isoformat()} of "
        f"{html.escape(source.name)}: {len(data):,} bytes, SHA-256 {sha}.",
        f"<b>To read it back:</b> scan the {total} codes in order (left to right, top to bottom, page by "
        f"page) with any QR scanner app and {html.escape(how)}. Every code must scan. Check the result "
        f"against the SHA-256 above: <code>certutil -hashfile FILE SHA256</code> on Windows, "
        f"<code>sha256sum FILE</code> elsewhere.",
        f"<b>Format:</b> QR version {args.version}, ECC {args.ecc}, {describe_module(layout.module)} modules. "
        f"Each code holds {BARE_PIECES[encoding]}. There are no headers, compression or spare codes.",
    ]
    note = (f"<b>Reading back:</b> scan the codes in order with any QR scanner app and "
            f"{html.escape(how)}. Every code must scan.")
    why = f", since {problem}" if problem and args.encoding == "auto" else ""
    summary = [f"{source.name}: {len(data):,} bytes as {kind}{why}. No compression or spares",
               f"{total} codes, up to {data_per_code('bare', encoding, args.version, args.ecc):,} "
               "bytes per code"]
    return Plan(codes, labels, summary, info, details, note)


# --- Commands ---

def resolve_module(args, version):
    _, _, box = content_box(args)
    if args.grid:
        return module_for_grid(*args.grid, modules_per_side(version), box, args.labels == "each")
    if args.module is not None:
        return args.module
    return parse_length(DENSITIES[args.density][0], "mm")


def cmd_encode(args):
    source = args.input
    if not source.is_file():
        raise SystemExit(f"No such file: {source}")
    module = resolve_module(args, args.version)
    layout = make_layout(args, args.version, module, args.grid)
    if module * DPI < 2 - 1e-9:
        print(f"Warning: {describe_module(module)} modules are under 2 printer dots at {DPI} dpi "
              "and may not print or scan reliably", file=sys.stderr)

    plan = (plan_framed if args.mode == "framed" else plan_bare)(args, layout)
    pages, own = paginate(layout, plan)
    for line in plan.summary:
        print(line)
    print(f"{pages} page{'s' if pages != 1 else ''} of {layout.rows} x {layout.cols} codes: QR version "
          f"{args.version}, ECC {args.ecc}, {describe_module(module)} modules, {layout.code:.2f} in codes" + (", details on a page of their own" if own else ""))
    if args.dry_run:
        return
    if pages > 50:
        print(f"Rendering {pages} pages; this can take a while", file=sys.stderr)

    plan.codes = render_codes(plan.codes, args.version, args.ecc)
    out = args.output or Path(source.name + ".qr.html")
    out.write_text(build_html(title=args.title or source.name, layout=layout, plan=plan), encoding="utf-8")
    print(f"Wrote {out}")


def cmd_capacity(args):
    encoding = "text" if args.encoding == "auto" else args.encoding
    print(f"Per page on {args.paper[0]:.2f} x {args.paper[1]:.2f} in paper, {args.mode} mode, {encoding}, "
          f"QR version {args.version}, ECC {args.ecc}, labels {args.labels}:")
    per_code = data_per_code(args.mode, encoding, args.version, args.ecc)
    rows = [("density", "module", "code", "grid", "codes", "data per page")]
    for name, (size, desc) in DENSITIES.items():
        module = parse_length(size, "mm")
        try:
            layout = make_layout(args, args.version, module)
        except SystemExit:
            rows.append((name, describe_module(module), "", "doesn't fit", "", ""))
            continue
        rows.append((f"{name}", describe_module(module), f"{layout.code:.2f} in",
                     f"{layout.rows} x {layout.cols}", str(layout.per_page),
                     f"{per_code * layout.per_page / 1000:,.0f} KB"))
    widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    for r in rows:
        print("  ".join(v.ljust(w) for v, w in zip(r, widths)).rstrip())


def find_images(paths):
    for p in paths:
        if p.is_dir():
            yield from find_images(sorted(q for q in p.iterdir() if q.suffix.lower() in IMAGE_SUFFIXES))
        elif p.is_file():
            yield p
        else:
            print(f"Skipping {p}: not found", file=sys.stderr)


def load_images(path, dpi):
    """Yield (description, grayscale image) for an image file or each page of a PDF."""
    import cv2

    if path.suffix.lower() == ".pdf":
        try:
            import pymupdf
        except ImportError:
            raise SystemExit("Reading PDFs needs PyMuPDF: pip install pymupdf") from None
        with pymupdf.open(path) as doc:
            for i, page in enumerate(doc):
                pix = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY)
                img = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.stride)[:, :pix.width]
                yield f"{path.name} page {i + 1}", img
        return
    img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_GRAYSCALE)  # fromfile: non-ASCII paths
    if img is None:
        print(f"Skipping {path}: not an image", file=sys.stderr)
        return
    yield path.name, img


def tiles(img):
    """The whole image, then overlapping tiles a third of its short side across.

    zxing misses some codes on a page crowded with them; each one sits wholly
    inside some tile as long as it is under a sixth of the short side across
    (1.4 in on letter paper). Bigger codes are few enough to be found whole.
    """
    yield img
    h, w = img.shape[:2]
    size = min(h, w) // 3
    step = size // 2
    if step < 100:
        return
    for y in range(0, max(h - size, 0) + step, step):
        for x in range(0, max(w - size, 0) + step, step):
            yield img[y:y + size, x:x + size]


def frames_in(img):
    """Fountain frames of every QR code zxing finds in the image."""
    import zxingcpp

    found = {}
    for tile in tiles(img):
        for r in zxingcpp.read_barcodes(tile, formats=zxingcpp.BarcodeFormat.QRCode):
            if r.bytes not in found:
                found[r.bytes] = r.text
    frames = []
    for raw, text in found.items():
        data = raw
        if not fountain.is_frame(data):
            try:
                data = base45_decode(text)
            except ValueError:
                continue
        try:
            frames.append(fountain.parse_frame(data))
        except fountain.FrameError:
            continue
    return frames


def ranges(numbers):
    """'1-3, 7, 9-10' for [1, 2, 3, 7, 9, 10]."""
    out, numbers = [], sorted(numbers)
    i = 0
    while i < len(numbers):
        j = i
        while j + 1 < len(numbers) and numbers[j + 1] == numbers[j] + 1:
            j += 1
        out.append(f"#{numbers[i]}" if i == j else f"#{numbers[i]}-#{numbers[j]}")
        i = j + 1
    return ", ".join(out)


def cmd_restore(args):
    from qrcopy import save_received, size_text

    decoders = {}
    seen = {}  # file_id -> sequence numbers read (the decoder stops tracking once done)
    for path in find_images(args.scans):
        for desc, img in load_images(path, args.dpi):
            found = frames_in(img)
            for file_id, length, block_size, seq, block in found:
                d = decoders.get(file_id)
                if d is None or not d.matches(file_id, length, block_size):
                    d = decoders[file_id] = fountain.Decoder(file_id, length, block_size)
                d.add(seq, block)
                seen.setdefault(file_id, set()).add(seq)
            print(f"{desc}: {len(found)} codes")
    if not decoders:
        raise SystemExit("No qrprint codes found")

    args.out.mkdir(parents=True, exist_ok=True)
    failed = False
    for file_id, d in decoders.items():
        numbered = {s for s in seen[file_id] if s < d.k}
        spares = len(seen[file_id]) - len(numbered)
        print(f"Backup {file_id:08X}: {len(numbered)} of {d.k} numbered codes and {spares} spares read")
        if not d.done:
            failed = True
            missing = sorted(s + 1 for s in range(d.k) if s not in numbered)
            print(f"  Not enough codes: {d.k - d.rank} more needed. Missing numbered codes: {ranges(missing)}")
            continue
        try:
            name, content = d.result()
        except fountain.FrameError as e:
            failed = True
            print(f"  Rebuilt data is corrupt: {e}")
            continue
        path = save_received(args.out, name, content)
        print(f"  Saved {path} ({size_text(len(content))}, SHA-256 checked)")
    if failed:
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter,
                                     epilog="\n".join(__doc__.splitlines()[1:5]))
    sub = parser.add_subparsers(dest="command", required=True)

    page = argparse.ArgumentParser(add_help=False)
    g = page.add_argument_group("page layout")
    g.add_argument('-p', "--paper", type=parse_paper, default="letter",
                   help="letter (default), legal, a4, or a size like 8.5x11in or 210x297mm")
    g.add_argument('-m', "--margin", type=lambda s: parse_length(s, "in"), default="0.25in",
                   help="blank border on every side (default 0.25in; a bare number is inches)")
    g.add_argument("--gutter", type=lambda s: parse_length(s, "in"), default="0in",
                   help="extra blank space on the binding edge, such as 0.5in for a hole punch "
                        "(default none)")
    g.add_argument("--gutter-side", choices=["left", "top", "none"], default="left",
                   help="edge the gutter is on (default left; none turns it off)")
    g.add_argument('-l', "--labels", choices=["each", "none"],
                   help="print a number under each code. Framed mode: none (default; codes carry "
                        "their own numbers, and leaving them off fits more rows) or each. Bare mode: "
                        "always each")
    g.add_argument('-v', "--version", type=int, default=40, choices=range(1, 41), metavar="1-40",
                   help="QR version: 40 (default) is the densest, 177 modules per side")
    g.add_argument('-e', "--ecc", choices=list(ECC_LEVELS), default="M", type=str.upper,
                   help="QR error correction: L 7%%, M 15%% (default), Q 25%%, H 30%% of each code")
    g.add_argument("--mode", choices=["framed", "bare"], default="framed",
                   help="framed (default): zipped, with headers and spare codes, read back with "
                        "restore; bare: just the file, for any QR scanner app, every code needed")
    g.add_argument('-b', "--encoding", choices=["binary", "base45", "auto", "text", "base32", "base64"],
                   help="framed mode: binary (default) or base45 (3%% less data; qrcopy.py's webcam "
                        "receiver reads only binary). Bare mode: auto (default: text if the file will "
                        "survive scanning as text, else base32), text, base32 or base64 (21%% less "
                        "data than base32)")

    enc = sub.add_parser("encode", parents=[page], help="write a printable HTML page of QR codes",
                         description="Write a printable HTML page of QR codes for a file.")
    enc.add_argument("input", type=Path, help="file to back up; a zip archive is kept as is, "
                                              "anything else is zipped")
    enc.add_argument("-o", "--output", type=Path, help="HTML file to write (default: INPUT.qr.html "
                                                       "in the current folder)")
    enc.add_argument('-t', "--title", help="heading on every page (default: the input file name)")
    d = enc.add_argument_group("density (pick one; default --density 4dot)")
    d.add_argument('-d', "--density", choices=list(DENSITIES), default="4dot",
                   help="; ".join(f"{k}: {v[0]}, {v[1]}" for k, v in DENSITIES.items()))
    d.add_argument("--module", type=lambda s: parse_length(s, "mm"),
                   help="module (QR pixel) size, like 0.2mm or 5dots; a bare number is mm")
    d.add_argument('-g', "--grid", type=parse_grid, metavar="ROWSxCOLS",
                   help="codes per page, like 8x6: modules as big as fit, in whole printer dots")
    enc.add_argument('-c', "--compression", choices=[*COMPRESSIONS, "best"],
                     help="framed mode: zip method for a regular file: deflate (default; opens anywhere), "
                          "bzip2, lzma, or best (smallest of the three; may need 7-Zip to open)")
    enc.add_argument("--spare",
                     help="framed mode: spare codes to add, as a count or a percentage (default 5%%); "
                          "empty slots on the last page are always filled with spares too")
    enc.add_argument("-n", "--dry-run", action="store_true", help="show the plan without writing")
    enc.set_defaults(func=cmd_encode)

    cap = sub.add_parser("capacity", parents=[page], help="show how much fits per page at each density")
    cap.set_defaults(func=cmd_capacity)

    res = sub.add_parser("restore", help="rebuild a file from scans or photos of printed pages")
    res.add_argument("scans", type=Path, nargs="+", help="images, PDFs or folders of them")
    res.add_argument("-o", "--out", type=Path, default=Path("."),
                     help="folder to save the file into (default: current folder)")
    res.add_argument("--dpi", type=int, default=1200, help="resolution to render PDF pages at (default 1200)")
    res.set_defaults(func=cmd_restore)

    args = parser.parse_args()
    if getattr(args, "gutter_side", None) == "none":
        args.gutter_side, args.gutter = "left", 0.0
    if args.command == "encode" and (args.module is not None) + (args.grid is not None) > 1:
        parser.error("use only one of --density, --module and --grid")
    if args.command in ("encode", "capacity"):
        framed = args.mode == "framed"
        allowed = ("binary", "base45") if framed else ("auto", "text", "base32", "base64")
        if args.encoding is None:
            args.encoding = allowed[0]
        elif args.encoding not in allowed:
            parser.error(f"{args.mode} mode takes --encoding {', '.join(allowed)}")
        if args.labels is None:
            args.labels = "none" if framed else "each"
        elif not framed and args.labels == "none":
            parser.error("bare mode needs --labels each: the numbers are the only record of the order")
        if args.command == "encode":
            if not framed and (args.spare is not None or args.compression is not None):
                parser.error("--spare and --compression are for framed mode")
            args.spare = args.spare or "5%"
            args.compression = args.compression or "deflate"
    args.func(args)


if __name__ == "__main__":
    main()
