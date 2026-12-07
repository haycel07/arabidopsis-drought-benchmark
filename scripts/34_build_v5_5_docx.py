"""Build submission-grade Physiologia Plantarum Resource Article DOCX package (v4.3)
with native Word typography, zero raw Markdown/LaTeX artifacts, exact 166-mm tables,
and automated lint + extracted text export for Round 4 independent DeepSeek sign-off.
"""
from __future__ import annotations

import re
import shutil
import textwrap
from pathlib import Path

from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Mm, Pt, RGBColor

DRAFTS = Path(r"F:\PPL_Submission_v3_2_Optimization\swap_r2\drafts")
OUT_DIR = Path(r"F:\PPL_Submission_v3_2_Optimization\docx_v5_5")
EXT_DIR = Path(r"F:\PPL_Submission_v3_2_Optimization\extracted_v5_5_final")
EXT_DIR.mkdir(parents=True, exist_ok=True)

DARK = RGBColor(0x11, 0x11, 0x11)
MUTED = RGBColor(0x44, 0x44, 0x44)
ACCENT = RGBColor(0x1B, 0x36, 0x5D)

SUP_MAP = str.maketrans("0123456789+-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻")
SUB_MAP = str.maketrans("0123456789+-", "₀₁₂₃₄₅₆₇₈₉₊₋")


def latex_to_unicode(expr: str) -> str:
    """Convert bounded inline LaTeX math expressions to clean publication Unicode."""
    s = expr.strip()
    s = s.replace(r"\{", "«LB»").replace(r"\}", "«RB»")
    # Specific compound tokens first
    repls = [
        (r"\lambda_{\mathrm{ABA}}", "λ_ABA"),
        (r"\lambda", "λ"),
        (r"\bar{\rho}", "ρ̄"),
        (r"\mathcal{N}", "N"),
        (r"t_{\mathrm{CAM}}", "t_CAM"),
        (r"p_{\mathrm{CAM}}", "p_CAM"),
        (r"^\circ\text{C}", "°C"),
        (r"\mathrm{df}", "df"),
        (r"\mathrm{VIF}", "VIF"),
        (r"10^{-18}", "10⁻¹⁸"),
        (r"10^{-8}", "10⁻⁸"),
        (r"\text{", ""),
        (r"\log_2(\mathrm{CPM} + 1)", "log₂(CPM + 1)"),
        (r"\log_2(\mathrm{CPM}+1)", "log₂(CPM + 1)"),
        (r"\log_2\mathrm{FC}", "log₂FC"),
        (r"\log_2", "log₂"),
        (r"\log_{10}\mathrm{FDR}", "log₁₀(FDR)"),
        (r"\hat{\beta}_{\mathrm{ABA}}", "β̂_ABA"),
        (r"\hat{\beta}_{\mathrm{soil}}", "β̂_soil"),
        (r"\hat{\beta}", "β̂"),
        (r"\mathrm{SE}^2", "SE²"),
        (r"\mathrm{SS}_{\mathrm{study}}", "SS_study"),
        (r"\mathrm{SS}_{\mathrm{drought}}", "SS_drought"),
        (r"\mathrm{SS}_{\mathrm{inter}}", "SS_inter"),
        (r"\mathrm{SBR}_g", "SBR_g"),
        (r"\mathrm{AUC}", "AUC"),
        (r"\mathrm{LFC}", "LFC"),
        (r"\mathrm{CDRI}", "CDRI"),
        (r"\mathrm{Paradigm}", "Paradigm"),
        (r"\mathrm{Tissue}", "Tissue"),
        (r"k_{\mathrm{studies}}", "k_studies"),
        (r"n_{\mathrm{eff}}", "n_eff"),
        (r"p_{\mathrm{adj}}", "p_adj"),
        (r"q_{\mathrm{mod}}", "q_mod"),
        (r"\Delta\mathrm{CDRI}", "ΔCDRI"),
        (r"\Delta", "Δ"),
        (r"\tau^2", "τ²"),
        (r"\tau", "τ"),
        (r"\alpha", "α"),
        (r"\in", "∈"),
        (r"\sim", "~"),
        (r"\approx", "≈"),
        (r"\_", "_"),
        (r"\%", "%"),
        (r"\beta", "β"),
        (r"\rho", "ρ"),
        (r"\sigma", "σ"),
        (r"\ge", "≥"),
        (r"\le", "≤"),
        (r"\times", "×"),
        (r"\mid", " | "),
        (r"\min", "min"),
        (r"\max", "max"),
        (r"\sum", "Σ"),
        (r"\text{–}", "–"),
        (r"\text{-}", "-"),
        (r"R^2", "R²"),
        (r"I^2", "I²"),
        (r"f^+", "f⁺"),
        (r"t_{k-1}", "t_(k−1)"),
        (r"m^{-1/2}", "m⁻¹/²"),
        (r"10^{-27}", "10⁻²⁷"),
        (r"10^{-4}", "10⁻⁴"),
        (r"10^{-5}", "10⁻⁵"),
        (r"10^{-6}", "10⁻⁶"),
        (r"10^{-7}", "10⁻⁷"),
        (r"10^{-11}", "10⁻¹¹"),
        (r"10^{-15}", "10⁻¹⁵"),
        (r"n_C", "n_C"),
        (r"n_T", "n_T"),
        (r"k^*", "k∗"),
        (r"w^*", "w∗"),
        (r"\beta_{\mathrm{SBR}}", "β_SBR"),
        (r"\mathrm{SBR}_{\mathrm{pct}}", "SBR_pct"),
        (r"\mathrm{CPM}_A", "CPM_A"),
        (r"\mathrm{CPM}_B", "CPM_B"),
        (r"\mathrm{Ct}_A", "Ct_A"),
        (r"\mathrm{Ct}_B", "Ct_B"),
        (r"\mathrm{Ct}", "Ct"),
        (r"\mathrm{sign}", "sign"),
        (r"\mathrm{ref}", "ref"),
        (r"\mathrm{ext}", "ext"),
        (r"\mathrm{GSE222529}", "GSE222529"),
        (r"\mathrm{outcome}", "outcome"),
        (r"\mathrm{mean\_expr}", "mean_expr"),
        (r"\mathrm{effect}", "effect"),
        (r"\mathrm{target}", "target"),
        (r"\mathrm{", ""),
    ]
    for a, b in repls:
        s = s.replace(a, b)
    # Generic 10^{...}
    s = re.sub(r"10\^\{([0-9+-]+)\}", lambda m: "10" + m.group(1).translate(SUP_MAP), s)
    s = re.sub(r"\^\{([0-9+-]+)\}", lambda m: m.group(1).translate(SUP_MAP), s)
    s = re.sub(r"_\{([0-9+-]+)\}", lambda m: m.group(1).translate(SUB_MAP), s)
    # Remove any leftover grouping braces from \mathrm{...}, then restore literal \{ \}
    s = s.replace("{", "").replace("}", "").replace("«LB»", "{").replace("«RB»", "}")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def clean_inline_math(text: str) -> str:
    return re.sub(r"\$([^$]+)\$", lambda m: latex_to_unicode(m.group(1)), text)


def add_formatted_runs(p, text: str, font_name: str = "Arial", font_size: float = 10.0,
                       base_bold: bool = False, base_italic: bool = False, color: RGBColor = DARK):
    """Render inline **bold** (including nested *italic*), *italic*, `code` (plain), <sub>/<sup>, and _sub tokens cleanly."""
    text = clean_inline_math(text)
    # Strip backticks cleanly (keep inner text)
    text = re.sub(r"`([^`]+)`", r"\1", text)
    # Convert escaped markdown asterisks (e.g. w\*, k\*) to publication superscript asterisk
    text = text.replace(r"\*", "<sup>∗</sup>")
    # First tokenize **bold** so <sub>/<sup> inside **...** never breaks bold boundaries
    bold_pat = re.compile(r"(\*\*(?:(?!\*\*).)+\*\*)")
    if bold_pat.search(text):
        pos = 0
        for m in bold_pat.finditer(text):
            if m.start() > pos:
                add_formatted_runs(p, text[pos:m.start()], font_name, font_size, base_bold, base_italic, color)
            add_formatted_runs(p, m.group(0)[2:-2], font_name, font_size, True, base_italic, color)
            pos = m.end()
        if pos < len(text):
            add_formatted_runs(p, text[pos:], font_name, font_size, base_bold, base_italic, color)
        return
    # Handle explicit HTML <sub>...</sub> and <sup>...</sup> tags BEFORE standalone *italic* tokenization
    html_parts = re.split(r"(<sub>.*?</sub>|<sup>.*?</sup>)", text)
    if len(html_parts) > 1:
        for hp in html_parts:
            if not hp:
                continue
            if hp.startswith("<sub>") and hp.endswith("</sub>"):
                inner_sub = re.sub(r"\*([^*]+)\*", r"\1", hp[5:-6])
                r = p.add_run(inner_sub)
                r.font.name = font_name
                r.font.size = Pt(font_size)
                r.bold = base_bold
                r.italic = "*" in hp[5:-6]
                r.font.subscript = True
                r.font.color.rgb = color
            elif hp.startswith("<sup>") and hp.endswith("</sup>"):
                inner_sup = re.sub(r"\*([^*]+)\*", r"\1", hp[5:-6])
                r = p.add_run(inner_sup)
                r.font.name = font_name
                r.font.size = Pt(font_size)
                r.bold = base_bold
                r.italic = "*" in hp[5:-6]
                r.font.superscript = True
                r.font.color.rgb = color
            else:
                add_formatted_runs(p, hp, font_name, font_size, base_bold, base_italic, color)
        return
    # Tokenize standalone *italic*
    pattern = re.compile(r"(\*\*(?:(?!\*\*).)+\*\*|\*[^*]+\*)")
    pos = 0
    for m in pattern.finditer(text):
        if m.start() > pos:
            _emit_sub_aware_runs(p, text[pos:m.start()], font_name, font_size, base_bold, base_italic, color)
        tok = m.group(0)
        if tok.startswith("**") and tok.endswith("**"):
            inner = tok[2:-2]
            # Handle *italic* nested inside **bold**
            add_formatted_runs(p, inner, font_name, font_size, True, base_italic, color)
        elif tok.startswith("*") and tok.endswith("*"):
            inner = tok[1:-1]
            _emit_sub_aware_runs(p, inner, font_name, font_size, base_bold, True, color)
        pos = m.end()
    if pos < len(text):
        _emit_sub_aware_runs(p, text[pos:], font_name, font_size, base_bold, base_italic, color)


SUB_TOKENS = re.compile(
    r"(p_adj|k_studies|n_eff|q_mod|SS_study|SS_drought|SS_inter|SBR_g|SBR_pct|β̂_ABA|β̂_soil|β_SBR|CPM_A|CPM_B|Ct_A|Ct_B|n_C|n_T|t_\(k−1\))"
)


def _emit_sub_aware_runs(p, seg: str, font_name: str, font_size: float,
                         bold: bool, italic: bool, color: RGBColor):
    # First handle explicit HTML <sub>...</sub> and <sup>...</sup> tags natively in Word
    html_parts = re.split(r"(<sub>.*?</sub>|<sup>.*?</sup>)", seg)
    if len(html_parts) > 1:
        for hp in html_parts:
            if not hp:
                continue
            if hp.startswith("<sub>") and hp.endswith("</sub>"):
                r = p.add_run(hp[5:-6])
                r.font.name = font_name
                r.font.size = Pt(font_size)
                r.bold = bold
                r.italic = False
                r.font.subscript = True
                r.font.color.rgb = color
            elif hp.startswith("<sup>") and hp.endswith("</sup>"):
                r = p.add_run(hp[5:-6])
                r.font.name = font_name
                r.font.size = Pt(font_size)
                r.bold = bold
                r.italic = False
                r.font.superscript = True
                r.font.color.rgb = color
            else:
                _emit_sub_aware_runs(p, hp, font_name, font_size, bold, italic, color)
        return
    pos = 0
    for m in SUB_TOKENS.finditer(seg):
        if m.start() > pos:
            _emit_glyph_safe_runs(p, seg[pos:m.start()], font_name, font_size, bold, italic, color)
        tok = m.group(0)
        head, tail = tok.split("_", 1)
        r1 = p.add_run(head)
        r1.font.name = "Cambria Math" if head == "β̂" else font_name
        r1.font.size = Pt(font_size)
        r1.bold = bold
        r1.italic = True if head in ("p", "k", "n", "q", "t") else (False if head == "β̂" else italic)
        r1.font.color.rgb = color
        r2 = p.add_run(tail)
        r2.font.name = font_name
        r2.font.size = Pt(font_size)
        r2.bold = bold
        r2.italic = False
        r2.font.subscript = True
        r2.font.color.rgb = color
        pos = m.end()
    if pos < len(seg):
        _emit_glyph_safe_runs(p, seg[pos:], font_name, font_size, bold, italic, color)


def _emit_glyph_safe_runs(p, text: str, font_name: str, font_size: float,
                          bold: bool, italic: bool, color: RGBColor):
    """Use Cambria Math for combining circumflex beta (β̂) so Windows Arial never offsets the hat."""
    parts = re.split(r"(β̂)", text)
    for part in parts:
        if not part:
            continue
        r = p.add_run(part)
        r.font.name = "Cambria Math" if part == "β̂" else font_name
        r.font.size = Pt(font_size)
        r.bold = bold
        r.italic = False if part == "β̂" else italic
        r.font.color.rgb = color


def set_page_a4(doc: Document, margin_mm: float = 22.0, landscape: bool = False):
    sec = doc.sections[0]
    if landscape:
        sec.orientation = WD_ORIENT.LANDSCAPE
        sec.page_width = Mm(297)
        sec.page_height = Mm(210)
    else:
        sec.orientation = WD_ORIENT.PORTRAIT
        sec.page_width = Mm(210)
        sec.page_height = Mm(297)
    sec.top_margin = Mm(margin_mm)
    sec.bottom_margin = Mm(margin_mm)
    sec.left_margin = Mm(margin_mm)
    sec.right_margin = Mm(margin_mm)


def add_page_number_footer(doc: Document, left_label: str):
    footer = doc.sections[0].footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    r1 = p.add_run(f"{left_label}   |   Page ")
    r1.font.name = "Arial"
    r1.font.size = Pt(8.5)
    r1.font.color.rgb = MUTED
    fld = parse_xml(r'<w:fldSimple %s w:instr="PAGE"/>' % nsdecls("w"))
    p._p.append(fld)


def join_wrapped_md_paragraphs(md_text: str) -> list[tuple[str, str]]:
    """Parse wrapped Markdown into typed blocks: ('h1'|'h2'|'h3'|'bullet'|'num'|'p', text)."""
    blocks: list[tuple[str, str]] = []
    buf: list[str] = []
    cur_kind: str | None = None

    def flush():
        nonlocal buf, cur_kind
        if buf and cur_kind:
            joined = " ".join(x.strip() for x in buf if x.strip())
            blocks.append((cur_kind, joined))
        buf = []
        cur_kind = None

    for raw in md_text.splitlines():
        line = raw.rstrip()
        if not line.strip():
            flush()
            continue
        if line.strip() == "---":
            flush()
            continue
        if line.startswith("# "):
            flush()
            blocks.append(("h1", line[2:].strip()))
        elif line.startswith("## "):
            flush()
            blocks.append(("h2", line[3:].strip()))
        elif line.startswith("### "):
            flush()
            blocks.append(("h3", line[4:].strip()))
        elif re.match(r"^- ", line):
            flush()
            cur_kind = "bullet"
            buf = [line[2:].strip()]
        elif re.match(r"^\d+\.\s+", line):
            flush()
            cur_kind = "num"
            buf = [line.strip()]
        elif line.startswith("  ") and cur_kind in ("bullet", "num"):
            buf.append(line.strip())
        elif raw.endswith("  "):
            # Explicit markdown line break inside frontmatter/header block
            if cur_kind and cur_kind != "p":
                flush()
            if buf:
                buf.append(line.strip())
                flush()
            else:
                blocks.append(("p_tight", line.strip()))
        else:
            if cur_kind != "p":
                flush()
                cur_kind = "p"
            buf.append(line.strip())
    flush()
    return blocks


def build_manuscript_docx():
    md = (DRAFTS / "Manuscript_PPL_v5_5.md").read_text(encoding="utf-8")
    doc = Document()
    set_page_a4(doc, margin_mm=22.0, landscape=False)
    add_page_number_footer(doc, "Tang (2026) | Physiologia Plantarum Resource Article")

    blocks = join_wrapped_md_paragraphs(md)
    in_refs = False
    in_legends = False

    for kind, txt in blocks:
        if kind == "h1":
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(8)
            p.paragraph_format.line_spacing = 1.15
            add_formatted_runs(p, txt, font_size=14.5, base_bold=True, color=DARK)
        elif kind == "h2":
            in_refs = txt.strip().lower() == "references"
            in_legends = txt.strip().lower() == "figure legends"
            if in_refs or in_legends:
                doc.add_page_break()
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(12)
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.keep_with_next = True
            add_formatted_runs(p, txt, font_size=11.5, base_bold=True, color=ACCENT)
        elif kind == "h3":
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(9)
            p.paragraph_format.space_after = Pt(3)
            p.paragraph_format.keep_with_next = True
            add_formatted_runs(p, txt, font_size=10.5, base_bold=True, color=DARK)
        elif kind == "bullet":
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Mm(6)
            p.paragraph_format.first_line_indent = Mm(-3.5)
            p.paragraph_format.space_before = Pt(1.5)
            p.paragraph_format.space_after = Pt(3.5)
            p.paragraph_format.line_spacing = 1.15
            add_formatted_runs(p, "• " + txt, font_size=10.0)
        elif kind == "num":
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Mm(6)
            p.paragraph_format.first_line_indent = Mm(-4.5)
            p.paragraph_format.space_before = Pt(1.5)
            p.paragraph_format.space_after = Pt(3.5)
            p.paragraph_format.line_spacing = 1.15
            add_formatted_runs(p, txt, font_size=10.0)
        elif kind == "p_tight":
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(2)
            p.paragraph_format.line_spacing = 1.15
            add_formatted_runs(p, txt, font_size=9.8)
        else:
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(5 if not in_refs else 4)
            p.paragraph_format.line_spacing = 1.15 if not in_refs else 1.12
            if in_refs:
                p.paragraph_format.left_indent = Mm(8)
                p.paragraph_format.first_line_indent = Mm(-8)
                add_formatted_runs(p, txt, font_size=9.2)
            elif in_legends:
                p.paragraph_format.space_after = Pt(4)
                p.paragraph_format.line_spacing = 1.12
                add_formatted_runs(p, txt, font_size=9.5)
            else:
                add_formatted_runs(p, txt, font_size=10.0)

    out = OUT_DIR / "Manuscript_Physiologia_Plantarum_v4_Resource.docx"
    doc.save(out)
    return out


def set_cell_shading(cell, fill_hex: str):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    tcPr.append(shd)


def set_cell_margins(cell, top=55, bottom=55, left=70, right=70):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for k, v in [("top", top), ("bottom", bottom), ("left", left), ("right", right)]:
        node = OxmlElement(f"w:{k}")
        node.set(qn("w:w"), str(v))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def style_table_borders(table):
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="single" w:sz="8" w:space="0" w:color="1B365D"/>'
        '<w:bottom w:val="single" w:sz="8" w:space="0" w:color="1B365D"/>'
        '<w:insideH w:val="single" w:sz="4" w:space="0" w:color="D0D7DE"/>'
        '<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
        '</w:tblBorders>'
    )
    tblPr.append(borders)


def parse_md_tables(md_text: str):
    """Return list of (caption_str, header_list, rows_list)."""
    sections = re.split(r"\n---\n", md_text)
    results = []
    for sec in sections:
        lines = [l.rstrip() for l in sec.splitlines() if l.strip()]
        cap_lines = []
        tbl_lines = []
        for l in lines:
            if l.startswith("# "):
                continue
            if l.startswith("|"):
                tbl_lines.append(l)
            else:
                cap_lines.append(l.strip())
        if not tbl_lines:
            continue
        caption = " ".join(cap_lines)
        header = [c.strip() for c in tbl_lines[0].strip("|").split("|")]
        rows = []
        for tl in tbl_lines[2:]:
            rows.append([c.strip() for c in tl.strip("|").split("|")])
        results.append((caption, header, rows))
    return results


def build_tables_docx():
    md = (DRAFTS / "Tables_PPL_v5_5.md").read_text(encoding="utf-8")
    doc = Document()
    # Portrait A4 with 22 mm left/right margins => exact 166 mm content width (PPL spec!)
    set_page_a4(doc, margin_mm=22.0, landscape=False)
    add_page_number_footer(doc, "Tang (2026) | Main Tables (166 mm PPL Width)")

    # Exact column width allocations summing strictly to 166.0 mm per table
    COL_WIDTHS = [
        [27.0, 20.5, 16.5, 10.5, 39.5, 34.0, 18.0],           # Table 1 (7 cols = 166.0 mm)
        [34.0, 22.0, 18.0, 44.0, 48.0],                       # Table 2 (5 cols = 166.0 mm)
    ]
    FONT_SIZES = [7.4, 7.3]

    tables = parse_md_tables(md)
    for idx, (caption, header, rows) in enumerate(tables):
        if idx > 0:
            doc.add_page_break()
        pcap = doc.add_paragraph()
        pcap.paragraph_format.space_before = Pt(0)
        pcap.paragraph_format.space_after = Pt(5)
        pcap.paragraph_format.line_spacing = 1.12
        pcap.paragraph_format.keep_with_next = True
        add_formatted_runs(pcap, caption, font_size=8.8)

        widths = COL_WIDTHS[idx]
        fsize = FONT_SIZES[idx]
        tbl = doc.add_table(rows=1 + len(rows), cols=len(header))
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        tbl.autofit = False
        style_table_borders(tbl)

        # Header row
        hdr_row = tbl.rows[0]
        trPr = hdr_row._tr.get_or_add_trPr()
        trPr.append(parse_xml(f'<w:tblHeader {nsdecls("w")}/>'))
        trPr.append(parse_xml(f'<w:cantSplit {nsdecls("w")}/>'))
        for j, htxt in enumerate(header):
            cell = hdr_row.cells[j]
            cell.width = Mm(widths[j])
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            set_cell_shading(cell, "EAF0F6")
            set_cell_margins(cell, top=60, bottom=60, left=55, right=55)
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.05
            add_formatted_runs(p, htxt, font_size=fsize, base_bold=True, color=ACCENT)

        # Body rows
        for i, row_vals in enumerate(rows):
            row = tbl.rows[i + 1]
            rPr = row._tr.get_or_add_trPr()
            rPr.append(parse_xml(f'<w:cantSplit {nsdecls("w")}/>'))
            bg = "F8FAFC" if i % 2 == 1 else "FFFFFF"
            for j, val in enumerate(row_vals):
                cell = row.cells[j]
                cell.width = Mm(widths[j])
                cell.vertical_alignment = WD_ALIGN_VERTICAL.TOP
                if bg != "FFFFFF":
                    set_cell_shading(cell, bg)
                set_cell_margins(cell, top=45, bottom=45, left=55, right=55)
                p = cell.paragraphs[0]
                p.paragraph_format.space_before = Pt(0)
                p.paragraph_format.space_after = Pt(0)
                p.paragraph_format.line_spacing = 1.05
                add_formatted_runs(p, val, font_size=fsize)

    out = OUT_DIR / "Tables_Physiologia_Plantarum_v4.docx"
    doc.save(out)
    return out


def build_simple_doc(src_md: Path, out_docx: Path, footer_label: str):
    md = src_md.read_text(encoding="utf-8")
    doc = Document()
    set_page_a4(doc, margin_mm=24.0, landscape=False)
    add_page_number_footer(doc, footer_label)
    for kind, txt in join_wrapped_md_paragraphs(md):
        p = doc.add_paragraph()
        p.paragraph_format.line_spacing = 1.15
        if kind == "h1":
            p.paragraph_format.space_after = Pt(8)
            add_formatted_runs(p, txt, font_size=13.0, base_bold=True, color=ACCENT)
        elif kind == "h2":
            p.paragraph_format.space_before = Pt(8)
            p.paragraph_format.space_after = Pt(4)
            add_formatted_runs(p, txt, font_size=11.0, base_bold=True, color=DARK)
        elif kind == "bullet":
            p.paragraph_format.left_indent = Mm(6)
            p.paragraph_format.first_line_indent = Mm(-3.5)
            p.paragraph_format.space_after = Pt(5)
            add_formatted_runs(p, "• " + txt, font_size=10.0)
        elif kind == "num":
            p.paragraph_format.left_indent = Mm(6)
            p.paragraph_format.first_line_indent = Mm(-4.5)
            p.paragraph_format.space_after = Pt(4.5)
            add_formatted_runs(p, txt, font_size=10.0)
        elif kind == "p_tight":
            p.paragraph_format.space_after = Pt(1.5)
            add_formatted_runs(p, txt, font_size=10.0)
        else:
            p.paragraph_format.space_after = Pt(6)
            add_formatted_runs(p, txt, font_size=10.0)
    doc.save(out_docx)
    return out_docx


def lint_and_extract_docx(docx_path: Path, txt_out: Path):
    doc = Document(docx_path)
    all_lines = []
    for p in doc.paragraphs:
        if p.text.strip():
            all_lines.append(p.text)
    for ti, tbl in enumerate(doc.tables, 1):
        all_lines.append(f"[TABLE {ti}]")
        for row in tbl.rows:
            cells = [" ".join(c.text.split()) for c in row.cells]
            all_lines.append(" | ".join(cells))
    full_txt = "\n".join(all_lines)
    # Zero-artifact lint (including literal backslash, HTML tags, and stray asterisk)
    bad_patterns = [r"`", r"\*\*", r"\*", r"\$", r"\\", r"</?sub>", r"</?sup>", r"\bTBD\b"]
    issues = []
    for bp in bad_patterns:
        hits = re.findall(bp, full_txt)
        if hits:
            issues.append((bp, len(hits)))
    # Save <=110 char wrapped text for DeepSeek Round 4 lossless audit
    wrapped = []
    for line in all_lines:
        if len(line) <= 110:
            wrapped.append(line)
        else:
            wrapped.extend(textwrap.wrap(line, width=110, break_long_words=False, break_on_hyphens=False))
    txt_out.write_text("\n".join(wrapped) + "\n", encoding="utf-8")
    return len(all_lines), len(full_txt.split()), issues


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    built = [
        (build_manuscript_docx(), EXT_DIR / "Manuscript_v5_5_from_docx.txt"),
        (build_tables_docx(), EXT_DIR / "Tables_v5_5_from_docx.txt"),
        (build_simple_doc(DRAFTS / "Article_Highlights_PPL_v5_5.md",
                          OUT_DIR / "Article_Highlights_PPL_v4.docx",
                          "Tang (2026) | Article Highlights"),
         EXT_DIR / "Highlights_v5_5_from_docx.txt"),
        (build_simple_doc(DRAFTS / "Cover_Letter_PPL_v5_5.md",
                          OUT_DIR / "Cover_Letter_PPL_v4.docx",
                          "Tang (2026) | Cover Letter"),
         EXT_DIR / "Cover_Letter_v5_5_from_docx.txt"),
    ]
    shutil.copy2(DRAFTS / "Cover_Letter_PPL_v5_5.md", OUT_DIR / "Cover_Letter_PPL_v4.md")

    total_issues = 0
    for docx_p, txt_p in built:
        n_lines, n_words, issues = lint_and_extract_docx(docx_p, txt_p)
        print(f"BUILT {docx_p.name}: {docx_p.stat().st_size:,} bytes | {n_lines} blocks | {n_words} words | lint_issues={issues}")
        total_issues += len(issues)
    if total_issues > 0:
        raise RuntimeError(f"DOCX artifact lint failed with {total_issues} issue types!")
    print("ALL 4 DOCX FILES BUILT & PASSED ZERO-ARTIFACT LINT!")


if __name__ == "__main__":
    main()
