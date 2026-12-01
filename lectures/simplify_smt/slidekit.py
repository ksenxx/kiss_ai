"""Drawing primitives for the Simplify / SMT lecture deck (python-pptx).

Every helper takes the slide and coordinates in inches and returns the shape it added.
Prose is set in BODY_FONT; formulas and code are set in CODE_FONT, whose
coverage of logic symbols is complete, so a formula never mixes fallback fonts.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml import parse_xml
from pptx.oxml.ns import qn
from pptx.oxml.xmlchemy import OxmlElement
from pptx.presentation import Presentation as Deck
from pptx.slide import Slide
from pptx.util import Inches, Pt
from pygments.lexer import RegexLexer
from pygments.lexers import CLexer, PythonLexer
from pygments.token import Comment, Keyword, Name, Number, String, Text

NAVY = RGBColor(0x11, 0x18, 0x27)      # ink: titles, primary diagram boxes
TEAL = RGBColor(0x0B, 0x6E, 0x64)      # accent: equality / E-graph side
ORANGE = RGBColor(0xD9, 0x4E, 0x1F)    # warm accent: exercises, conflicts
BLUE = RGBColor(0x1D, 0x4E, 0xD8)      # second accent: arithmetic side
GREY = RGBColor(0x4B, 0x55, 0x63)      # secondary text and boxes
MUTED = RGBColor(0x9C, 0xA3, 0xAF)     # footers, labels
LINE = RGBColor(0xE5, 0xE7, 0xEB)      # hairlines
LIGHT = RGBColor(0xF3, 0xF4, 0xF6)     # soft surface
CODE_BG = RGBColor(0x0F, 0x17, 0x2A)
CODE_FG = RGBColor(0xE2, 0xE8, 0xF0)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
BODY_FONT = "Helvetica Neue"
CODE_FONT = "Menlo"
FOOTER = "Cooperating decision procedures  \u00b7  Simplify and SMT solvers"

W, H = 13.333, 7.5    # slide size in inches


def new_deck() -> Deck:
    """Return an empty 16:9 presentation."""
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(W), Inches(H)
    return prs


def _blank(prs: Deck) -> Slide:
    return prs.slides.add_slide(prs.slide_layouts[6])


def _style(run: Any, size: float, color: RGBColor = NAVY, bold: bool = False, font: str = BODY_FONT) -> None:
    run.font.size = Pt(size)
    run.font.color.rgb = color
    run.font.bold = bold
    run.font.name = font


def text_box(slide: Slide, x: float, y: float, w: float, h: float, lines: Sequence[Any], size: float = 20,
             color: RGBColor = NAVY, font: str = BODY_FONT, align: Any = PP_ALIGN.LEFT) -> Any:
    """Add a text box; each line is a str or (str, {"bold", "color", "size", "space", "font"})."""
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    for i, line in enumerate(lines):
        text, opts = (line, {}) if isinstance(line, str) else line
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.alignment = align
        para.space_after = Pt(opts.get("space", 6))
        run = para.add_run()
        run.text = text
        _style(run, opts.get("size", size), opts.get("color", color), opts.get("bold", False), opts.get("font", font))
    return box


def bullets(slide: Slide, x: float, y: float, w: float, h: float, items: Sequence[str], size: float = 20) -> Any:
    """Add bulleted items with an accent-coloured marker; an item starting with two spaces is a sub-bullet."""
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    for i, item in enumerate(items):
        sub = item.startswith("  ")
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.space_after = Pt(4 if sub else 10)
        para.line_spacing = 1.08
        _bullet(para, "\u2013" if sub else "\u2022", MUTED if sub else TEAL, Inches(0.62 if sub else 0.3),
                Inches(0.26 if sub else 0.3))
        run = para.add_run()
        run.text = item.strip()
        _style(run, size - 3 if sub else size, GREY if sub else NAVY)
    return box


def _bullet(para: Any, char: str, color: RGBColor, left: int, hang: int) -> None:
    """Give *para* a hanging bullet *char* in *color*, text indented to *left*, marker *hang* to its left."""
    p_pr = para._p.get_or_add_pPr()
    p_pr.set("marL", str(int(left)))
    p_pr.set("indent", str(-int(hang)))
    clr = OxmlElement("a:buClr")
    rgb = OxmlElement("a:srgbClr")
    rgb.set("val", str(color))
    clr.append(rgb)
    font = OxmlElement("a:buFont")
    font.set("typeface", "Arial")
    bu = OxmlElement("a:buChar")
    bu.set("char", char)
    for element in (clr, font, bu):
        p_pr.append(element)


def _flat(shape: Any) -> Any:
    """Remove the theme's outline and shadow from *shape* (its p:style), for a flat look."""
    shape.line.fill.background()
    shape.shadow.inherit = False
    style = shape._element.find(qn("p:style"))
    if style is not None:
        shape._element.remove(style)
    return shape


def rect(slide: Slide, x: float, y: float, w: float, h: float, fill: RGBColor) -> Any:
    """Add a flat filled rectangle (rules, bars, backgrounds)."""
    shape = _flat(slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h)))
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill
    return shape


def block(slide: Slide, x: float, y: float, w: float, h: float, text: str, fill: RGBColor = TEAL, color: RGBColor = WHITE,
          size: float = 16, bold: bool = True, shape: Any = MSO_SHAPE.ROUNDED_RECTANGLE, font: str = BODY_FONT) -> Any:
    """Add a filled box with centred text, for diagrams; a newline splits lines (later lines smaller, plain)."""
    box = _flat(slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h)))
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        box.adjustments[0] = 0.1 / min(w, h)
    box.fill.solid()
    box.fill.fore_color.rgb = fill
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = tf.margin_right = Inches(0.08)
    tf.margin_top = tf.margin_bottom = Inches(0.03)
    for i, line in enumerate(text.split("\n")):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.alignment = PP_ALIGN.CENTER
        run = para.add_run()
        run.text = line
        _style(run, size if i == 0 else size - 3, color, bold and i == 0, font)
    return box


def node(slide: Slide, cx: float, cy: float, d: float, text: str, fill: RGBColor = TEAL, color: RGBColor = WHITE,
         size: float = 14) -> Any:
    """Add a graph node: a circle of diameter *d* centred at (cx, cy) with *text* in the formula font."""
    shape = block(slide, cx - d / 2, cy - d / 2, d, d, text, fill, color, size, True, MSO_SHAPE.OVAL, CODE_FONT)
    shape.text_frame.word_wrap = False    # a label never breaks inside its circle
    return shape


def line(slide: Slide, x1: float, y1: float, x2: float, y2: float, color: RGBColor = GREY, width: float = 1.5,
         dashed: bool = False, head: bool = False) -> Any:
    """Draw a straight line from (x1, y1) to (x2, y2); *head* adds an arrowhead at the end, *dashed* dashes it."""
    conn = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    conn.line.color.rgb = color
    conn.line.width = Pt(width)
    if dashed:
        conn.line.dash_style = MSO_LINE_DASH_STYLE.DASH
    if head:
        ln = conn.line._get_or_add_ln()
        ln.append(ln.makeelement(qn("a:tailEnd"), {"type": "triangle"}))
    return conn


def arrow(slide: Slide, x1: float, y1: float, x2: float, y2: float, color: RGBColor = GREY, width: float = 1.5,
          dashed: bool = False) -> Any:
    """Draw a straight arrow from (x1, y1) to (x2, y2)."""
    return line(slide, x1, y1, x2, y2, color, width, dashed, head=True)


def formula(slide: Slide, x: float, y: float, w: float, h: float, lines: Sequence[Any], size: float = 18,
            fill: RGBColor | None = LIGHT, align: Any = PP_ALIGN.LEFT) -> Any:
    """Add a formula panel; a line is a str or a list of (text, colour) or (text, colour, font) segments.

    Text is set in the formula font unless a segment names another one.
    """
    shape = _flat(slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h)))
    if fill is None:
        shape.fill.background()
    else:
        shape.fill.solid()
        shape.fill.fore_color.rgb = fill
    tf = shape.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = tf.margin_right = Inches(0.2)
    for i, item in enumerate(lines):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.alignment = align
        para.space_after = Pt(4)
        for text, color, *font in ([(item, NAVY)] if isinstance(item, str) else item):
            run = para.add_run()
            run.text = text
            _style(run, size, color, False, font[0] if font else CODE_FONT)
    return shape


def callout(slide: Slide, x: float, y: float, w: float, h: float, head: str, lines: Sequence[Any],
            accent: RGBColor = TEAL, size: float = 16) -> list[Any]:
    """Add a tinted panel with an accent bar, a small upper-case *head* and body *lines* (as for text_box).

    Returns the list of its four shapes, so that reveal() can show the whole panel on one click.
    """
    panel = rect(slide, x, y, w, h, LIGHT)
    bar = rect(slide, x, y, 0.07, h, accent)
    title = text_box(slide, x + 0.2, y + 0.08, w - 0.3, 0.3, [(head.upper(), {"bold": True})], size=11,
                     color=accent)
    body = text_box(slide, x + 0.2, y + 0.4, w - 0.35, h - 0.45, lines, size=size)
    return [panel, bar, title, body]


def tag(slide: Slide, text: str, color: RGBColor = ORANGE) -> Any:
    """Add a pill in the top-right corner of a content slide ('TRY IT', 'WORKED EXAMPLE', 'HANDS-ON')."""
    width = 0.55 + 0.105 * len(text)
    return block(slide, W - 0.5 - width, 0.2, width, 0.32, text, color, WHITE, 11)


def frame(prs: Deck, title: str, section: str, notes: str) -> Slide:
    """Add a content slide: section label, title, hairline, footer with page number, and speaker notes."""
    slide = _blank(prs)
    rect(slide, 0.5, 0.3, 0.36, 0.05, TEAL)
    text_box(slide, 0.95, 0.17, 9.0, 0.3, [section.upper()], size=11, color=TEAL)
    text_box(slide, 0.45, 0.42, 12.4, 0.7, [(title, {"bold": True})], size=28)
    rect(slide, 0.5, 1.12, 12.33, 0.01, LINE)
    text_box(slide, 0.45, 7.14, 8.0, 0.3, [FOOTER], size=9, color=MUTED)
    text_box(slide, 11.9, 7.14, 1.0, 0.3, [str(len(prs.slides))], size=9, color=MUTED, align=PP_ALIGN.RIGHT)
    slide.notes_slide.notes_text_frame.text = notes
    return slide


def title_slide(prs: Deck, kicker: str, title: str, subtitle: str, credit: str, notes: str) -> Slide:
    """Add the opening slide: a small *kicker* line, the *title*, a *subtitle* and a *credit* line."""
    slide = _blank(prs)
    rect(slide, 0, 0, 0.18, H, TEAL)
    text_box(slide, 0.85, 1.95, 11.5, 0.4, [kicker.upper()], size=13, color=TEAL)
    text_box(slide, 0.8, 2.4, 11.8, 1.7, [(title, {"bold": True})], size=46)
    text_box(slide, 0.85, 4.25, 11.5, 0.9, [subtitle], size=22, color=GREY)
    rect(slide, 0.9, 5.45, 0.6, 0.05, ORANGE)
    text_box(slide, 0.85, 5.65, 11.5, 0.8, [credit], size=13, color=MUTED)
    slide.notes_slide.notes_text_frame.text = notes
    return slide


_P_NS = 'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"'

# The empty animation timeline PowerPoint writes for a slide: a root node holding the main click sequence.
_TIMELINE = (
    f'<p:timing {_P_NS}><p:tnLst><p:par><p:cTn id="1" dur="indefinite" restart="never" nodeType="tmRoot">'
    '<p:childTnLst><p:seq concurrent="1" nextAc="seek"><p:cTn id="2" dur="indefinite" nodeType="mainSeq">'
    '<p:childTnLst/></p:cTn>'
    '<p:prevCondLst><p:cond evt="onPrev" delay="0"><p:tgtEl><p:sldTgt/></p:tgtEl></p:cond></p:prevCondLst>'
    '<p:nextCondLst><p:cond evt="onNext" delay="0"><p:tgtEl><p:sldTgt/></p:tgtEl></p:cond></p:nextCondLst>'
    '</p:seq></p:childTnLst></p:cTn></p:par></p:tnLst></p:timing>'
)


def _appear(node_id: int, shape_id: int, node_type: str) -> str:
    """Return the XML of one 'Appear' entrance effect for the shape *shape_id*; it uses two timeline ids."""
    return (
        f'<p:par><p:cTn id="{node_id}" presetID="1" presetClass="entr" presetSubtype="0" fill="hold" '
        f'nodeType="{node_type}"><p:stCondLst><p:cond delay="0"/></p:stCondLst><p:childTnLst><p:set><p:cBhvr>'
        f'<p:cTn id="{node_id + 1}" dur="1" fill="hold"><p:stCondLst><p:cond delay="0"/></p:stCondLst></p:cTn>'
        f'<p:tgtEl><p:spTgt spid="{shape_id}"/></p:tgtEl><p:attrNameLst><p:attrName>style.visibility</p:attrName>'
        '</p:attrNameLst></p:cBhvr><p:to><p:strVal val="visible"/></p:to></p:set></p:childTnLst></p:cTn></p:par>'
    )


def reveal(slide: Slide, *shapes: Any) -> None:
    """Keep *shapes* hidden in the slide show until the next click, then show them all at once.

    Successive calls reveal their shapes on successive clicks. An argument may be one
    shape or a list of shapes (what callout returns). Exports to PDF show everything.
    """
    targets = [s for item in shapes for s in (item if isinstance(item, list) else [item])]
    timing = slide._element.find(qn("p:timing"))
    if timing is None:
        timing = parse_xml(_TIMELINE)
        slide._element.append(timing)
    first = len(timing.findall(".//" + qn("p:cTn"))) + 1
    effects = "".join(_appear(first + 2 + 2 * k, shape.shape_id, "withEffect" if k else "clickEffect")
                      for k, shape in enumerate(targets))
    click = (
        f'<p:par {_P_NS}><p:cTn id="{first}" fill="hold"><p:stCondLst><p:cond delay="indefinite"/></p:stCondLst>'
        f'<p:childTnLst><p:par><p:cTn id="{first + 1}" fill="hold"><p:stCondLst><p:cond delay="0"/></p:stCondLst>'
        f'<p:childTnLst>{effects}</p:childTnLst></p:cTn></p:par></p:childTnLst></p:cTn></p:par>'
    )
    main_sequence = timing.find(".//" + qn("p:seq")).find(qn("p:cTn")).find(qn("p:childTnLst"))
    main_sequence.append(parse_xml(click))


def section_slide(prs: Deck, part: str, title: str, subtitle: str, notes: str) -> Slide:
    """Add a full-bleed divider slide for one part of the lecture."""
    slide = _blank(prs)
    rect(slide, 0, 0, W, H, NAVY)
    rect(slide, 1, 2.55, 0.6, 0.06, ORANGE)
    text_box(slide, 0.95, 2.75, 11, 0.5, [part.upper()], size=14, color=MUTED)
    text_box(slide, 0.95, 3.2, 11.4, 1.0, [(title, {"bold": True})], size=40, color=WHITE)
    text_box(slide, 0.95, 4.35, 11.4, 1.2, [subtitle], size=20, color=MUTED)
    text_box(slide, 0.95, 7.0, 8.0, 0.3, [FOOTER], size=10, color=GREY)
    slide.notes_slide.notes_text_frame.text = notes
    return slide


def table(slide: Slide, x: float, y: float, rows: Sequence[Sequence[str]], col_widths: Sequence[float],
          size: float = 14, row_h: float = 0.42, mono_cols: Sequence[int] = ()) -> Any:
    """Add an open table: a grey header label row, then rows split by hairlines.

    The first row is the header, the first column is bold, and the columns in
    *mono_cols* are set in the formula font. *col_widths* and *row_h* are inches.
    """
    shape = slide.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(sum(col_widths)),
                                   Inches(row_h * len(rows)))
    tbl = shape.table
    tbl.first_row = tbl.horz_banding = False
    for j, cw in enumerate(col_widths):
        tbl.columns[j].width = Inches(cw)
    for i, row in enumerate(rows):
        tbl.rows[i].height = Inches(row_h)
        for j, value in enumerate(row):
            cell = tbl.cell(i, j)
            cell.fill.solid()
            cell.fill.fore_color.rgb = WHITE
            cell.margin_left = cell.margin_right = Inches(0.1)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            _cell_rule(cell, NAVY if i == 0 else LINE, Pt(1.25) if i == 0 else Pt(0.75))
            run = cell.text_frame.paragraphs[0].add_run()
            run.text = value.upper() if i == 0 else value
            if i == 0:
                _style(run, size - 3, GREY, True)
            else:
                _style(run, size, NAVY, j == 0, CODE_FONT if j in mono_cols else BODY_FONT)
    return shape


def _cell_rule(cell: Any, color: RGBColor, width: int) -> None:
    """Give table *cell* only a bottom rule of *color* and *width* (no left, right or top border)."""
    tc_pr = cell._tc.get_or_add_tcPr()
    for k, name in enumerate(("a:lnL", "a:lnR", "a:lnT", "a:lnB")):
        for old in tc_pr.findall(qn(name)):
            tc_pr.remove(old)
        ln = OxmlElement(name)
        if name == "a:lnB":
            ln.set("w", str(int(width)))
            fill = OxmlElement("a:solidFill")
            clr = OxmlElement("a:srgbClr")
            clr.set("val", str(color))
            fill.append(clr)
            ln.append(fill)
        else:
            ln.set("w", "0")
            ln.append(OxmlElement("a:noFill"))
        tc_pr.insert(k, ln)


class SmtLibLexer(RegexLexer):
    """Lexer for SMT-LIB 2 scripts: ';' comments, commands, sorts and logic names, numerals."""

    tokens = {"root": [
        (r";.*$", Comment),
        (r"(?<=\()(set-logic|set-option|declare-sort|declare-fun|declare-const|define-fun|assert|check-sat"
         r"|get-model|get-value|push|pop|exit)\b", Keyword),
        (r"\b(Int|Real|Bool|Array|QF_[A-Z]+)\b", Name.Builtin),
        (r":[a-z-]+", Name.Decorator),
        (r"\b\d+\b", Number),
        (r'"[^"\n]*"', String),
        (r"\s+|[()]|[^\s()\";]+", Text),
    ]}


class PseudoLexer(RegexLexer):
    """Lexer for the pseudo-code on the algorithm slides: '#' comments and a few control words."""

    tokens = {"root": [
        (r"#.*$", Comment),
        (r"\b(proc|loop|repeat|until|for|each|in|if|elif|else|while|return|choose|and|or|not)\b", Keyword),
        (r"\b[A-Z][A-Za-z]*(?=\()", Name.Function),
        (r"\s+|\w+|.", Text),
    ]}


LEXERS = {"python": PythonLexer, "c": CLexer, "smt": SmtLibLexer, "pseudo": PseudoLexer}

# Colours for token types on CODE_BG; a token takes the colour of its nearest listed ancestor type.
TOKEN_COLORS = {
    Comment: RGBColor(0x94, 0xA3, 0xB8),
    Keyword: RGBColor(0xC4, 0xB5, 0xFD),
    Name.Builtin: RGBColor(0xFC, 0xD3, 0x4D),
    Name.Decorator: RGBColor(0xFC, 0xD3, 0x4D),
    Name.Function: RGBColor(0x7D, 0xD3, 0xFC),
    String: RGBColor(0x86, 0xEF, 0xAC),
    Number: RGBColor(0xFD, 0xBA, 0x74),
}


def token_color(ttype: Any) -> RGBColor:
    """Return the colour of pygments token type *ttype* (CODE_FG when no ancestor is listed)."""
    while ttype not in TOKEN_COLORS and ttype.parent is not None:
        ttype = ttype.parent
    return TOKEN_COLORS.get(ttype, CODE_FG)


def code_box(slide: Slide, x: float, y: float, w: float, h: float, code: str, size: float = 14,
             lang: str = "python") -> Any:
    """Add a dark rounded panel holding *code*, highlighted for *lang* ('python', 'c', 'smt' or 'pseudo')."""
    shape = _flat(slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h)))
    shape.adjustments[0] = min(0.03, 0.12 / min(w, h))
    shape.fill.solid()
    shape.fill.fore_color.rgb = CODE_BG
    tf = shape.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.TOP
    tf.margin_left = tf.margin_right = Inches(0.2)
    tf.margin_top = Inches(0.12)
    para = tf.paragraphs[0]
    # ensurenl stays on (some lexers end a comment only at a newline); the added newline is dropped below
    tokens = list(LEXERS[lang](stripnl=False).get_tokens(code.strip("\n")))
    tokens[-1] = (tokens[-1][0], tokens[-1][1][:-1])
    for ttype, value in tokens:
        for j, piece in enumerate(value.split("\n")):
            if j:
                para = tf.add_paragraph()
            run = para.add_run()
            run.text = piece
            _style(run, size, token_color(ttype), False, CODE_FONT)
    for para in tf.paragraphs:
        para.alignment = PP_ALIGN.LEFT
        para.space_after = Pt(0)
    return shape
