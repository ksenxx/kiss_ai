# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests of the document and data extractors of ``/git_extract_knowledge``.

Every test builds a real file of its format (CSV, JSON and XML by hand, zip
packages with ``zipfile``, a workbook with ``openpyxl``, PDFs with ``pypdf``,
a database with ``sqlite3``) and checks the exact text and rows that
``git_knowledge_extract.extract`` returns for its bytes.  The row, column, cell
and text caps are lowered through the module constants; the oversized zip member
is a real one.  The one stand-in is the password-protected Office file:
nothing installed writes one, so the test gives the bytes of it that the
extractors look at.  Every branch of the module is reached without a test
double.
"""

from __future__ import annotations

import codecs
import csv
import datetime
import io
import json
import logging
import sqlite3
import subprocess
import sys
import threading
import time
import tracemalloc
import warnings
import zipfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

import openpyxl.chart  # type: ignore[import-untyped]
import pytest
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from kiss.agents.seas.git_extract_knowledge import git_knowledge_extract as gke
from kiss.agents.seas.git_extract_knowledge.git_knowledge_extract import Extracted, Table, extract

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
STRICT_W_NS = "http://purl.oclc.org/ooxml/wordprocessingml/main"
A_NS = "http://schemas.openxmlformats.org/drawingml/2006/main"
P_NS = "http://schemas.openxmlformats.org/presentationml/2006/main"
R_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
STRICT_R_NS = "http://purl.oclc.org/ooxml/officeDocument/relationships"
MC_NS = "http://schemas.openxmlformats.org/markup-compatibility/2006"
RELS_NS = "http://schemas.openxmlformats.org/package/2006/relationships"

Rows = list[tuple[gke.Value, ...]]


def _extract(path: str, data: bytes) -> Extracted:
    """The extraction of a file that has an extractor."""
    extracted = extract(path, data)
    assert extracted is not None
    return extracted


def _peak(path: str, data: bytes) -> tuple[Extracted, int]:
    """The extraction of a file and the most bytes that Python held at a time for it.

    The file is extracted once before that, unmeasured: what a library loads on its
    first use (``pathlib`` imports ``urllib.request`` for the first database) is not counted.
    """
    _extract(path, data)
    tracing = tracemalloc.is_tracing()
    tracemalloc.start()
    tracemalloc.reset_peak()
    held = tracemalloc.get_traced_memory()[0]
    try:
        return _extract(path, data), tracemalloc.get_traced_memory()[1] - held
    finally:
        if not tracing:
            tracemalloc.stop()


def _kinds(rows: Rows) -> list[list[type]]:
    """The type of every cell of *rows*: 1 == 1.0, so equal rows can differ in their types."""
    return [[type(cell) for cell in row] for row in rows]


def _zip(members: dict[str, str]) -> bytes:
    """A zip archive holding *members* (name -> text)."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, text in members.items():
            archive.writestr(name, text)
    return buffer.getvalue()


def _edited(data: bytes, member: str, old: bytes, new: bytes) -> bytes:
    """The zip archive *data* with *old* replaced by *new* in *member*."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(data)) as source, zipfile.ZipFile(buffer, "w") as target:
        for info in source.infolist():
            content = source.read(info)
            if info.filename == member:
                assert old in content
                content = content.replace(old, new)
            target.writestr(info, content)
    return buffer.getvalue()


def _p(text: str, prefix: str = "w") -> str:
    """A paragraph with one run of *text* (prefix ``w`` for Word, ``a`` for slides)."""
    return f"<{prefix}:p><{prefix}:r><{prefix}:t>{text}</{prefix}:t></{prefix}:r></{prefix}:p>"


def _word(root: str, content: str, namespace: str = W_NS) -> str:
    """A part of a Word document: *content* inside the element *root*."""
    return f'<w:{root} xmlns:w="{namespace}" xmlns:mc="{MC_NS}">{content}</w:{root}>'


def _docx(body: str, namespace: str = W_NS) -> bytes:
    """A Word document with *body* inside ``w:body``."""
    return _zip({"word/document.xml": _word("document", f"<w:body>{body}</w:body>", namespace)})


def _part(root: str, shapes: str) -> str:
    """A slide (``sld``) or notes (``notes``) part showing *shapes*."""
    spaces = f'xmlns:p="{P_NS}" xmlns:a="{A_NS}"'
    return f"<p:{root} {spaces}><p:cSld><p:spTree>{shapes}</p:spTree></p:cSld></p:{root}>"


def _rels(*relationships: tuple[str, str, str]) -> str:
    """A relationships part from (id, type name, target) triples."""
    items = "".join(
        f'<Relationship Id="{key}" Type="{R_NS}/{kind}" Target="{target}"/>'
        for key, kind, target in relationships
    )
    return f'<Relationships xmlns="{RELS_NS}">{items}</Relationships>'


def _pptx() -> bytes:
    """Two slides whose file names run against the presentation order.

    The first slide shown (``slide2.xml``) has a notes part holding only the
    slide number field; the second has a tab stop, a line break, a table and
    real speaker notes.
    """
    slide_ids = '<p:sldId id="256" r:id="rId2"/><p:sldId id="257" r:id="rId1"/>'
    field = '<a:p><a:fld type="slidenum"><a:t>9</a:t></a:fld></a:p>'
    shipping = (
        '<a:p><a:pPr><a:tabLst><a:tab pos="914400"/></a:tabLst></a:pPr>'
        "<a:r><a:t>Ship</a:t></a:r><a:br/><a:r><a:t>it</a:t></a:r></a:p>"
    )
    table = f"<a:tbl><a:tr><a:tc>{_p('Q1', 'a')}</a:tc><a:tc>{_p('10', 'a')}</a:tc></a:tr></a:tbl>"
    return _zip(
        {
            "ppt/presentation.xml": f'<p:presentation xmlns:p="{P_NS}" xmlns:r="{R_NS}">'
            f"<p:sldIdLst>{slide_ids}</p:sldIdLst></p:presentation>",
            "ppt/_rels/presentation.xml.rels": _rels(
                ("rId1", "slide", "slides/slide1.xml"),
                ("rId2", "slide", "/ppt/slides/slide2.xml"),
                ("rId3", "slideMaster", "slideMasters/slideMaster1.xml"),
            ),
            "ppt/slides/slide1.xml": _part("sld", _p("Roadmap", "a") + shipping + table),
            "ppt/slides/_rels/slide1.xml.rels": _rels(
                ("rId1", "slideLayout", "../slideLayouts/slideLayout1.xml"),
                ("rId2", "notesSlide", "../notesSlides/notesSlide1.xml"),
            ),
            "ppt/notesSlides/notesSlide1.xml": _part("notes", _p("Mention the delay", "a") + field),
            "ppt/slides/slide2.xml": _part("sld", _p("Welcome", "a")),
            "ppt/slides/_rels/slide2.xml.rels": _rels(
                ("rId1", "notesSlide", "../notesSlides/notesSlide2.xml")
            ),
            "ppt/notesSlides/notesSlide2.xml": _part("notes", field),
        }
    )


def _pdf(pages: list[str], password: str = "") -> bytes:
    """A PDF that draws each of *pages* line by line in Helvetica; ``''`` is a blank page."""
    writer = PdfWriter()
    names = {"/Type": "/Font", "/Subtype": "/Type1", "/BaseFont": "/Helvetica"}
    font = DictionaryObject({NameObject(key): NameObject(value) for key, value in names.items()})
    for text in pages:
        page = writer.add_blank_page(width=612, height=792)
        if text:
            lines = " ".join(f"({line}) Tj T*" for line in text.split("\n"))
            stream = DecodedStreamObject()
            stream.set_data(f"BT /F1 12 Tf 72 720 Td 14 TL {lines} ET".encode())
            page.replace_contents(stream.flate_encode())
            fonts = DictionaryObject({NameObject("/F1"): font})
            page[NameObject("/Resources")] = DictionaryObject({NameObject("/Font"): fonts})
    if password:
        writer.encrypt(password)
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


def _xlsx(sheets: dict[str, list[list[object]]]) -> bytes:
    """A workbook with one sheet per item of *sheets* (title -> rows) and a chart sheet."""
    book = openpyxl.Workbook()
    book.remove(book.worksheets[0])
    for title, rows in sheets.items():
        sheet = book.create_sheet(title)
        for row in rows:
            sheet.append(row)
    chart = openpyxl.chart.BarChart()
    chart.add_data(openpyxl.chart.Reference(book.worksheets[0], min_col=1, min_row=1, max_row=2))
    book.create_chartsheet("Chart").add_chart(chart)
    buffer = io.BytesIO()
    book.save(buffer)
    return buffer.getvalue()


def _sqlite(tmp_path: Path, script: str) -> bytes:
    """The bytes of a database created by running *script*."""
    path = tmp_path / "data.db"
    with closing(sqlite3.connect(path)) as connection:
        connection.executescript(script)
    return path.read_bytes()


def test_csv_types_columns_and_names_them() -> None:
    """Header row, per-column types, blank cells and lines, blank and repeated names."""
    data = (
        b"\xef\xbb\xbfid,name,price,code,big,phone,,ID\r\n"
        b'1,pen,1.5,007,99999999999999999999,+1555,x,"a\nb"\r\n'
        b"2\x1f,ink, 20 ,010,5, ,,\r\n"  # white space around numbers, also a kind int() refuses
        b"\r\n"  # a blank line is no record
        b", ,,,,,,\r\n"  # a record of blank fields is a row
        b"3,,3,011,6,+1666,y,c,extra\r\n"
    )
    columns = ("id", "name", "price", "code", "big", "phone", "c7", "ID_2", "c9")
    rows: Rows = [
        (1, "pen", 1.5, "007", "99999999999999999999", "+1555", "x", "a\nb", None),
        (2, "ink", 20.0, "010", "5", None, None, None, None),
        (None,) * 9,
        (3, None, 3.0, "011", "6", "+1666", "y", "c", "extra"),
    ]
    assert extract("orders.csv", data) == Extracted("", (Table("rows", columns, rows, 4),), "")
    # A header alone is a table without rows, a record of empty fields is a row
    # and a file of blank lines is no table.
    assert extract("a.csv", b"a,b\n") == Extracted("", (Table("rows", ("a", "b"), [], 0),), "")
    empty = Table("rows", ("a", "b"), [(None, None)], 1)
    assert extract("a.csv", b'a,b\n,""\n') == Extracted("", (empty,), "")
    assert extract("a.csv", b"\n\r\n") == Extracted("", (), "")
    # The table starts at the first record that holds a value: the records of empty
    # fields above it (an export that leaves its first row empty) are no rows.
    assert extract("a.csv", b',""\n\n,\na,b\n,""\n') == Extracted("", (empty,), "")
    assert extract("a.csv", b',""\n') == Extracted("", (), "")
    # A column is numbers only when no value changes by it: an integer that a float
    # rounds, a number out of the range of a float and an integer beyond 64 bits (not
    # converted at all, however long) leave their column as text.
    exact = 2**53  # up to here a float holds every integer
    huge = "9" * 5000
    numbers = (
        "rounded,exact,over,under,word,int64,beyond,huge\n"
        f"{exact + 1},{exact},1e400,1e-400,inf,{2**63 - 1},{2**63},{huge}\n"
        f"1.5,0.0,1.5,1.5,1.5,{-(2**63)},1,1\n"
    )
    kept: Rows = [
        (str(exact + 1), float(exact), "1e400", "1e-400", "inf", 2**63 - 1, str(2**63), huge),
        ("1.5", 0.0, "1.5", "1.5", "1.5", -(2**63), "1", "1"),
    ]
    typed = _extract("numbers.csv", numbers.encode())
    found = typed.tables[0].rows
    assert (found, _kinds(found), typed.note) == (kept, _kinds(kept), "")
    # A file that ends inside a quoted field keeps the rows before that record, which is
    # counted as the last row of the file: the table holds less than its file.
    cut = Table("rows", ("a", "b"), [(1, 2)], 2)
    note = "csv: line 3: unexpected end of data; the rows from there on are not read"
    assert extract("cut.csv", b'a,b\n1,2\n3,"unfinished\n4,second\n') == Extracted("", (cut,), note)


def test_csv_without_header_and_other_dialects() -> None:
    """A first row holding a number is data; the delimiter is detected or falls back."""
    generated = "csv: no header row, columns named c1..cN"
    headerless = Table("rows", ("c1", "c2", "c3"), [(1, "alice", 30.0), (2, "bob", -25.0)], 2)
    numbered = extract("a.csv", b"1,alice,30\n2,bob,-2.5e1\n")
    assert numbered == Extracted("", (headerless,), generated)
    # Digits that are no number as written (a code) make a first row data all the same.
    codes = Table("rows", ("c1", "c2"), [("007", "Alice"), ("008", "Bob"), ("009", "Carol")], 3)
    coded = extract("a.csv", b"007,Alice\n008,Bob\n009,Carol\n")
    assert coded == Extracted("", (codes,), generated)
    # Known limit: a header that holds numbers (years) is taken for data; the note says so.
    assert _extract("years.csv", b"country,2021,2022\nFR,1,2\n").note == generated
    people = Table("rows", ("name", "city"), [("Ann", "Paris"), ("caf\xe9", "x, y")], 2)
    tabbed = "name\tcity\nAnn\tParis\ncaf\xe9\tx, y\n"
    files = {
        "semicolons.csv": b"name;city\nAnn;Paris\ncaf\xe9;x, y\n",  # Latin-1 bytes
        "spaces.csv": b'name, city\nAnn, Paris\ncaf\xc3\xa9, "x, y"\n',  # one after each comma
        "bars.csv": b"name|city\nAnn|Paris\ncaf\xc3\xa9|x, y\n",
        "export.csv": tabbed.encode("utf-16"),  # tabs, UTF-16 after its byte order mark
        "export32.csv": tabbed.encode("utf-32"),  # the UTF-32 mark starts like the UTF-16 one
        "export32be.csv": codecs.BOM_UTF32_BE + tabbed.encode("utf-32-be"),
        "people.tsv": b"name\tcity\nAnn\tParis\ncaf\xc3\xa9\tx, y\n",
    }
    for name, data in files.items():
        assert extract(name, data) == Extracted("", (people,), ""), name
    # One column leaves nothing to detect: comma for .csv, tab for .tsv.
    names = Table("rows", ("a", "a_2", "a_2_2", "A_3"), [("x; y", None, None, None)], 1)
    assert extract("names.tsv", b"a\ta\ta_2\tA\nx; y\n") == Extracted("", (names,), "")
    one = Table("rows", ("note",), [("x; y",)], 1)
    assert extract("one.csv", b"note\nx; y\n") == Extracted("", (one,), "")


def test_csv_larger_than_the_sniffing_sample() -> None:
    """The delimiter comes from whole lines of the sample; quoting holds beyond it."""
    rows = b"".join(b"%d;plain text %d\n" % (n, n) for n in range(5000))
    assert len(rows) > gke.SNIFF_CHARS
    (table,) = _extract("big.csv", b"id;text\n" + rows + b'5000;"say ""hi""; ok"\n').tables
    assert (table.columns, table.total_rows) == (("id", "text"), 5001)
    assert table.rows[-1] == (5000, 'say "hi"; ok')
    # One line, longer than the sample and wider than a table: the first columns are kept.
    line = Table("rows", tuple(f"c{n}" for n in range(1, 1001)), [(7,) * 1000], 1, 39001)
    generated = "no header row, columns named c1..cN"
    note = f"csv: {generated}; table rows: columns beyond the first 1000 dropped: 39001"
    assert extract("line.csv", b"7;" * 40000) == Extracted("", (line,), note)
    # A long run of digits that ends in a letter is a name, and is seen as one in linear time.
    code = "1" * 300_000 + "x"
    (named,) = _extract("code.csv", f"{code},n\n1,2\n".encode()).tables
    assert (named.columns, named.rows) == ((code, "n"), [(1, 2)])
    # A cell longer than the csv module allows by default is read, by several threads at
    # once too: the module's limit is raised to the file and not lowered under a reader.
    limit = csv.field_size_limit()
    essay = "x" * (limit + 1)
    data = f"id,text\n1,{essay}\n".encode()
    try:
        with ThreadPoolExecutor(8) as pool:
            read = list(pool.map(_extract, ["essay.csv"] * 40, [data] * 40))
        assert read == [Extracted("", (Table("rows", ("id", "text"), [(1, essay)], 1),), "")] * 40
        assert csv.field_size_limit() == len(data)
    finally:
        csv.field_size_limit(limit)


def test_json_arrays_of_objects_become_tables() -> None:
    """The top-level array, or each array of objects one key below; nested values as JSON."""
    document = {
        "orders": [
            {"id": 1, "tags": ["a", "b"], "paid": True},
            {"id": 2**70, "ship": {"to": "Zo\xeb"}, "paid": None},
        ],
        "users": [{"name": "Ann", "score": 1.5}],
        "meta": {"count": 2},
        "ids": [1, 2],
        "mixed": [{"a": 1}, 2],
        "none": [],
        "blank": [{}],
    }
    orders: Rows = [(1, '["a","b"]', 1, None), (str(2**70), None, None, '{"to":"Zo\xeb"}')]
    assert extract("shop.json", json.dumps(document).encode()) == Extracted(
        "",
        (
            Table("orders", ("id", "tags", "paid", "ship"), orders, 2),
            Table("users", ("name", "score"), [("Ann", 1.5)], 1),
        ),
        "",
    )
    rows = Table("rows", ("a", "b"), [(1, None), (None, "x")], 2)
    assert _extract("list.json", b'[{"a": 1}, {"b": "x"}]').tables == (rows,)
    # A number beyond a double is the text of its literal, nested or not, and never null;
    # the note counts them once for the file.
    beyond = (
        b'{"x": [{"n": 1e400, "deep": {"v": -1E400}}],'
        b' "y": [{"all": [NaN, Infinity, -Infinity, 1.5]}]}'
    )
    kept = (
        Table("x", ("n", "deep"), [("1e400", '{"v":"-1E400"}')], 1),
        Table("y", ("all",), [('["NaN","Infinity","-Infinity",1.5]',)], 1),
    )
    note = "json: numbers beyond a double kept as text: 5"
    assert extract("x.json", beyond) == Extracted("", kept, note)
    # An integer beyond 64 bits is the text of its literal, however long, also when nested.
    huge = "9" * 5000
    digits = f'[{{"n": {huge}, "deep": {{"n": {huge}}}}}]'.encode()
    assert _extract("x.json", digits).tables[0].rows == [(huge, f'{{"n":"{huge}"}}')]
    # Without a table there is no note, of such a number either.
    for nothing in (b'"text"', b"[1, 2]", b'{"a": 1}', b'{"a": 1e400}'):
        assert extract("x.json", nothing) == Extracted("", (), "")
    note = "json: JSONDecodeError: Expecting value: line 1 column 1 (char 0)"
    assert extract("x.json", b"") == Extracted("", (), note)


def test_jsonl_unions_the_keys_and_counts_what_it_skips() -> None:
    """Objects become rows; blank lines are ignored, other lines are skipped and counted."""
    huge = b"9" * 5000  # an integer that Python does not convert: text, in an object all the same
    data = b'{"a": 1, "b": {"c": [1]}}\n\n[1, 1e400]\nnot json\n{"b": "x", "d": false}\n'
    data += b'{"a": %s}\n' % huge
    # Numbers beyond a double are their text and counted, those of a skipped line are not.
    data += b'{"a": -1e400, "b": [NaN]}\n'
    rows: Rows = [
        (1, '{"c":[1]}', None),
        (None, "x", 0),
        (huge.decode(), None, None),
        ("-1e400", '["NaN"]', None),
    ]
    table = Table("rows", ("a", "b", "d"), rows, 4)
    skipped = "non-object lines skipped: 2"
    note = f"jsonl: {skipped}; numbers beyond a double kept as text: 2"
    assert extract("log.jsonl", data) == Extracted("", (table,), note)
    one = Table("rows", ("a",), [(1,)], 1)
    assert extract("log.ndjson", b'{"a": 1}\n') == Extracted("", (one,), "")
    # Without a table the note says nothing of such a number.
    assert extract("log.ndjson", b"1\n1e400\n") == Extracted("", (), f"ndjson: {skipped}")


def test_ipynb_cells_sources_and_text_outputs() -> None:
    """Cell headers, sources given as text or lines, stream and text/plain outputs only."""
    outputs = [
        {"output_type": "stream", "name": "stdout", "text": ["42\n"]},
        {"output_type": "display_data", "data": {"image/png": "iVBORw0KGgo="}},
        {"output_type": "execute_result", "data": {"text/plain": "<Figure>", "image/png": "A"}},
        {"output_type": "error", "ename": "ValueError", "evalue": "bad", "traceback": ["x"]},
    ]
    cells = [
        {"cell_type": "markdown", "source": ["# Sales\n", "Totals per region."]},
        {"cell_type": "code", "source": "print(total)\n", "outputs": outputs},
        {"cell_type": "raw", "source": ""},
    ]
    text = (
        "# %% [markdown]\n# Sales\nTotals per region.\n\n"
        "# %% [code]\nprint(total)\n# %% [output]\n42\n# %% [output]\n<Figure>\n\n"
        "# %% [raw]"
    )
    notebook = json.dumps({"nbformat": 4, "cells": cells}).encode()
    assert extract("sales.ipynb", notebook) == Extracted(text, (), "")
    # An integer that Python does not convert (5,000 digits) is no obstacle.
    counted = notebook.replace(b'"nbformat": 4', b'"nbformat": 4, "count": ' + b"9" * 5000)
    assert counted != notebook and extract("count.ipynb", counted) == Extracted(text, (), "")
    # The same parser reads a notebook: a number beyond a double is the text of its literal.
    stray = b'{"cells": [{"cell_type": "code", "source": 1e400}]}'
    assert extract("stray.ipynb", stray) == Extracted("# %% [code]\n1e400", (), "")
    note = "ipynb: not a notebook of nbformat 4 or later (no cells)"
    for other in (b"[]", b'{"nbformat": 3, "worksheets": [{"cells": []}]}'):
        assert extract("x.ipynb", other) == Extracted("", (), note)


def test_docx_paragraphs_and_table_rows_in_document_order() -> None:
    """Runs, tabs, breaks, tables (nested too), a text box in place; no tab stops or legacy copy."""
    box = (
        "<mc:AlternateContent><mc:Choice><w:drawing>"
        f"<w:txbxContent>{_p('Boxed')}</w:txbxContent></w:drawing></mc:Choice>"
        f"<mc:Fallback><w:pict>{_p('Boxed')}</w:pict></mc:Fallback></mc:AlternateContent>"
    )
    body = (
        '<w:p><w:pPr><w:pStyle w:val="Heading1"/><w:tabs><w:tab w:val="left" w:pos="720"/>'
        "</w:tabs></w:pPr><w:r><w:t>Quarterly report</w:t></w:r></w:p>"
        "<w:p><w:r><w:t>Revenue</w:t><w:tab/><w:t>grew</w:t><w:br/><w:t>non</w:t>"
        "<w:noBreakHyphen/><w:t>stop</w:t></w:r></w:p><w:p/>"
        "<w:p><w:moveFrom><w:r><w:t>moved away</w:t></w:r></w:moveFrom>"
        '<w:r><w:t xml:space="preserve">  stays </w:t></w:r></w:p>'
        f"<w:tbl><w:tr><w:tc>{_p('Region')}</w:tc><w:tc>{_p('Sales')}</w:tc></w:tr>"
        f"<w:tr><w:tc><w:p/></w:tc><w:tc>{_p('two')}"
        "<w:p><w:r><w:t>lines</w:t><w:tab/><w:t>here</w:t></w:r></w:p>"
        f"<w:tbl><w:tr><w:tc>{_p('inner')}</w:tc></w:tr></w:tbl></w:tc></w:tr>"
        "<w:tr><w:tc><w:p/></w:tc></w:tr></w:tbl>"
        # A text box hangs in a paragraph: its text follows what the paragraph says before it.
        f"<w:p><w:r><w:t>Before the box</w:t></w:r><w:r>{box}</w:r>"
        "<w:r><w:t>After the box</w:t></w:r></w:p>"
        "<w:t>outside any paragraph</w:t><w:tab/><w:tc/>"
    )
    text = (
        "Quarterly report\nRevenue\tgrew\nnon-stop\nstays\nRegion\tSales\n"
        "\ttwo lines here inner\nBefore the box\nBoxed\nAfter the box"
    )
    assert extract("report.docx", _docx(body)) == Extracted(text, (), "")
    # A Strict document names the same elements in another namespace.
    assert extract("strict.docx", _docx(_p("Strict"), STRICT_W_NS)) == Extracted("Strict", (), "")


def test_docx_main_part_from_the_package_and_what_belongs_to_it() -> None:
    """The package names the main part; header, footnotes and comments follow its body."""
    kinds = ("styles", "header", "footnotes", "comments", "footer", "endnotes")
    footnote = f"<w:footnote>{_p('See B')}{_p('and C')}</w:footnote>"
    data = _zip(
        {
            "_rels/.rels": _rels(
                ("rId1", "extended-properties", "docProps/app.xml"),
                ("rId2", "officeDocument", "/word/document2.xml"),
            ),
            "word/document2.xml": _word("document", f"<w:body>{_p('Body')}</w:body>"),
            "word/_rels/document2.xml.rels": _rels(
                *((f"rId{n}", kind, f"{kind}.xml") for n, kind in enumerate(kinds, 1))
            ),
            "word/header.xml": _word("hdr", _p("ACME, draft 3")),
            "word/footnotes.xml": _word("footnotes", footnote),
            "word/comments.xml": _word("comments", f"<w:comment>{_p('Check this')}</w:comment>"),
            "word/footer.xml": _word("ftr", "<w:p/>"),  # no text: no section
            # No word/endnotes.xml: a relationship to a missing part is passed over.
        }
    )
    text = (
        "Body\n--- header ---\nACME, draft 3\n--- footnotes ---\nSee B\nand C\n"
        "--- comments ---\nCheck this"
    )
    assert extract("letter.docx", data) == Extracted(text, (), "")


def test_pptx_slides_in_presentation_order_with_notes() -> None:
    """Slide order from the slide list, tables as rows, notes without the number field."""
    text = (
        "--- slide 1 ---\nWelcome\n"
        "\f--- slide 2 ---\nRoadmap\nShip\nit\nQ1\t10\n--- notes ---\nMention the delay"
    )
    assert extract("deck.pptx", _pptx()) == Extracted(text, (), "")


def test_xlsx_one_table_per_sheet(
    recwarn: pytest.WarningsRecorder, capsys: pytest.CaptureFixture[str]
) -> None:
    """First non-empty row as columns, typed cells, ISO dates, no empty rows or sheets."""
    orders: list[list[object]] = [
        [],
        ["id", "item", "price", "when", "ok", None, "id"],
        [1, "pen", 1.5, datetime.datetime(2024, 1, 2, 3, 4, 5), True],
        [2, "ink", 20, datetime.date(2024, 5, 6), False, "extra"],
        [],
        [3, None, None, datetime.time(10, 30), None, None, "=SUM(A3:A4)"],
        [*[None] * 9, datetime.timedelta(hours=1, minutes=30)],
    ]
    data = _xlsx({"Orders": orders, "Empty": [], "Notes": [[], [None, "only cell"]]})
    columns = ("id", "item", "price", "when", "ok", "c6", "id_2", "c8", "c9", "c10")
    rows: Rows = [
        (1, "pen", 1.5, "2024-01-02T03:04:05", 1, None, None, None, None, None),
        (2, "ink", 20, "2024-05-06T00:00:00", 0, "extra", None, None, None, None),
        (3, None, None, "10:30:00", None, None, None, None, None, None),
        (None,) * 9 + ("1:30:00",),
    ]
    tables = (Table("Orders", columns, rows, 4), Table("Notes", ("c1", "only cell"), [], 0))
    assert extract("book.xlsx", data) == Extracted("", tables, "")
    state = (sys.stdout, list(warnings.filters))  # the filters with the one for openpyxl
    assert extract("book.xlsm", data) == Extracted("", tables, "")
    # A sheet that declares the whole grid is read by the cells it holds.
    grid = _edited(data, "xl/worksheets/sheet1.xml", b'ref="A2:J7"', b'ref="A1:XFD1048576"')
    assert _extract("grid.xlsx", grid).tables == tables
    # openpyxl drops every sheet of a Strict workbook, whose r:id is in another
    # namespace, with a warning: the caller gets a note and no warning.
    strict = _edited(data, "xl/workbook.xml", R_NS.encode(), STRICT_R_NS.encode())
    note = "xlsx: no sheet found (Strict Open XML is not read)"
    assert extract("strict.xlsx", strict) == Extracted("", (), note)
    # It prints one line about a named style that points at no format, then gives up.
    lost = _edited(data, "xl/styles.xml", b'xfId="0" builtinId', b'xfId="9" builtinId')
    note = "xlsx: IndexError: list index out of range"
    assert extract("lost.xlsx", lost) == Extracted("", (), note)
    # While the rows are read it warns about a date beyond the calendar: an error value.
    serial = b"<v>45293.12783564815</v>"  # 2024-01-02 03:04:05
    dated = _edited(data, "xl/worksheets/sheet1.xml", serial, b"<v>1e20</v>")
    assert _extract("dated.xlsx", dated).tables[0].rows[0][3] == "#VALUE!"
    assert not recwarn.list and capsys.readouterr().out == "9 is out of range\n"
    # The first workbook left the filter on the warnings of openpyxl, for good; the
    # others changed nothing: its entry is still the first, and no equal one put there anew.
    assert (sys.stdout, list(warnings.filters)) == state
    assert warnings.filters[0] is state[1][0]
    warnings.warn_explicit("late", UserWarning, "reader.py", 1, module="openpyxl.reader.excel")
    assert not recwarn.list
    # A module whose name only begins like the package is not openpyxl: its warning arrives.
    warnings.warn_explicit("other", UserWarning, "export.py", 1, module="openpyxl_export")
    assert [str(warning.message) for warning in recwarn.list] == ["other"]
    # A filter that the application puts in front of it later does not end a reading.
    warnings.simplefilter("error")
    assert _extract("dated.xlsx", dated).tables[0].rows[0][3] == "#VALUE!"


def test_pdf_pages_text_layer_and_refusals(caplog: pytest.LogCaptureFixture) -> None:
    """Page headers and form feeds; a scan, a password and damage each give a note."""
    # In Helvetica the code \256 is the ligature of f and i; \000 has no Unicode value.
    pdf = _pdf(["Hello world\nSecond line", "", "con\\256g \\000 x"])
    text = (
        "--- page 1 ---\nHello world\nSecond line\n"
        "\f--- page 2 ---\n\f--- page 3 ---\nconfig \ufffd x"
    )
    assert extract("paper.pdf", pdf) == Extracted(text, (), "")
    assert extract("scan.pdf", _pdf(["", ""])) == Extracted("", (), "pdf: no text layer")
    assert extract("locked.pdf", _pdf(["Secret"], "pw")) == Extracted("", (), "pdf: encrypted")
    # pypdf logs a warning about what it misses in the cut file; the caller gets the note
    # alone, because the logger of pypdf has the level ERROR from the first PDF on.
    cut = pdf[: len(pdf) // 2]
    note = "pdf: PdfStreamError: Stream has ended unexpectedly"
    assert extract("cut.pdf", cut) == Extracted("", (), note)
    assert not caplog.records and logging.getLogger("pypdf").level == logging.ERROR
    # That level is given once: one that the application chooses is left alone.
    caplog.set_level(logging.WARNING, logger="pypdf")
    assert extract("cut.pdf", cut) == Extracted("", (), note)
    assert caplog.records and all(record.name.startswith("pypdf.") for record in caplog.records)
    assert logging.getLogger("pypdf").level == logging.WARNING


def test_sqlite_schema_and_ordinary_tables(tmp_path: Path) -> None:
    """Schema as text; one table per ordinary table of a WAL-mode database."""
    data = _sqlite(
        tmp_path,
        '''PRAGMA journal_mode=WAL;
        CREATE TABLE "order ""items""" (id INTEGER PRIMARY KEY AUTOINCREMENT, name, raw BLOB);
        INSERT INTO "order ""items""" (name, raw) VALUES ('pen', x'00ff'), (1.5, NULL),
            (CAST(x'ff41' AS TEXT), NULL);
        CREATE TABLE empty (a, b);
        CREATE VIEW pens AS SELECT id FROM "order ""items""" WHERE name = 'pen';
        CREATE VIRTUAL TABLE docs USING fts5(body);
        INSERT INTO docs VALUES ('hello');''',
    )
    extracted = _extract("shop.db", data)
    assert extracted.text.split("\n")[:4] == [
        'CREATE TABLE "order ""items""" (id INTEGER PRIMARY KEY AUTOINCREMENT, name, raw BLOB);',
        "CREATE TABLE empty (a, b);",
        'CREATE VIEW pens AS SELECT id FROM "order ""items""" WHERE name = \'pen\';',
        "CREATE VIRTUAL TABLE docs USING fts5(body);",
    ]
    assert "sqlite_sequence" not in extracted.text and extracted.note == ""
    items: Rows = [(1, "pen", "00ff"), (2, 1.5, None), (3, "\ufffdA", None)]
    assert extracted.tables == (
        Table("empty", ("a", "b"), [], 0),
        Table('order "items"', ("id", "name", "raw"), items, 3),
    )


def test_which_files_have_an_extractor() -> None:
    """The documented suffixes in any letter case; a database suffix only on a SQLite file."""
    suffixes = ".csv .tsv .json .jsonl .ndjson .ipynb .docx .pptx .xlsx .xlsm .pdf"
    assert sorted(gke.EXTRACTORS) == sorted(f"{suffixes} .sqlite .sqlite3 .db".split())
    assert extract("notes.txt", b"a,b\n1,2\n") is None
    assert extract("backup.csv.gz", b"a,b\n1,2\n") is None
    upper = Table("rows", ("a",), [("x",)], 1)
    assert extract("dir.d/DATA.CSV", b"a\nx\n") == Extracted("", (upper,), "")
    assert extract("Thumbs.db", b"\xd0\xcf\x11\xe0 an OLE file") is None
    assert extract("empty.sqlite3", b"") is None
    # SQLite by its first bytes, but unreadable: an extractor, and its note.
    note = "sqlite: DatabaseError: file is not a database"
    assert extract("cut.sqlite", gke.SQLITE_MAGIC) == Extracted("", (), note)


def test_damaged_and_locked_documents_give_a_note() -> None:
    """Not a zip, a zip of something else, XML that does not parse, a password: a reason.

    The password-protected file is its signature alone (the OLE magic and the name of
    the ``EncryptedPackage`` stream, zeros between them), not a file that Office
    encrypted: the test checks that this marker is recognised, not that anything is
    decrypted.
    """
    not_a_zip = "BadZipFile: File is not a zip file"
    assert extract("a.docx", b"PK\x03\x04 cut") == Extracted("", (), f"docx: {not_a_zip}")
    assert extract("a.xlsx", b"") == Extracted("", (), f"xlsx: {not_a_zip}")
    missing = "KeyError: \"There is no item named 'ppt/presentation.xml' in the archive\""
    assert extract("a.pptx", _docx(_p("x"))) == Extracted("", (), f"pptx: {missing}")
    broken = _zip({"word/document.xml": "<w:document>"})
    note = "docx: ParseError: unbound prefix: line 1, column 0"
    assert extract("a.docx", broken) == Extracted("", (), note)
    # A password-protected Office file is an OLE container with a stream
    # EncryptedPackage; an OLE file without it (a .doc renamed) is just no zip.
    ole = gke.OLE_MAGIC + bytes(504)
    locked = ole + "EncryptedPackage".encode("utf-16-le")
    for suffix in ("docx", "pptx", "xlsx"):
        assert extract(f"locked.{suffix}", locked) == Extracted("", (), f"{suffix}: encrypted")
    assert extract("old.docx", ole) == Extracted("", (), f"docx: {not_a_zip}")


def test_zip_member_that_declares_too_many_bytes_is_refused() -> None:
    """A decompression bomb is refused from the directory of the archive, unread."""
    buffer = io.BytesIO()
    mebibyte = bytes(1 << 20)
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        with archive.open("word/docu\x1bment.xml", "w") as member:  # a name with an escape
            for _ in range(gke.MAX_MEMBER_BYTES >> 20):
                member.write(mebibyte)
            member.write(b"\0")
    size = gke.MAX_MEMBER_BYTES + 1
    for suffix in ("docx", "pptx", "xlsx"):
        note = f"{suffix}: word/docu\ufffdment.xml is too large ({size} bytes)"
        assert extract(f"bomb.{suffix}", buffer.getvalue()) == Extracted("", (), note)


def test_tables_keep_the_first_rows_and_columns_and_count_the_rest(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Rows beyond the cap are counted in ``total_rows``, columns beyond theirs in
    ``dropped_columns`` and in the note."""
    monkeypatch.setattr(gke, "MAX_TABLE_ROWS", 2)
    monkeypatch.setattr(gke, "MAX_TABLE_COLUMNS", 2)
    script = "CREATE TABLE rows (n, m, k, j); INSERT INTO rows VALUES "
    files = {  # in each the last row, beyond the row cap, is the first to show two more columns
        "n.csv": b"n,m\n1,2\n3,4\n5,6,7,8\n",
        "n.json": b'[{"n": 1, "m": 2}, {"n": 3, "m": 4}, {"n": 5, "k": 7, "j": 8}]',
        "n.jsonl": b'{"n": 1, "m": 2}\n{"n": 3, "m": 4}\n{"n": 5, "k": 7, "j": 8}\n',
        "n.xlsx": _xlsx({"rows": [["n", "m"], [1, 2], [3, 4], [5, 6, 7, 8]]}),
        "n.sqlite": _sqlite(tmp_path, script + "(1, 2, 0, 0), (3, 4, 0, 0), (5, 6, 7, 8);"),
    }
    table = Table("rows", ("n", "m"), [(1, 2), (3, 4)], 3, 2)
    dropped = "table rows: columns beyond the first 2 dropped: 2"
    for name, data in files.items():
        extracted = _extract(name, data)
        assert (extracted.tables, extracted.note) == ((table,), f"{name[2:]}: {dropped}"), name
    # A key that first appears beyond the row cap is a column all the same.
    late = (Table("rows", ("a", "b"), [(1, None), (2, None)], 3),)
    only = (Table("rows", ("b",), [(None,), (None,)], 3),)
    assert _extract("late.json", b'[{"a": 1}, {"a": 2}, {"b": 3}]').tables == late
    assert _extract("late.jsonl", b'{"a": 1}\n{"a": 2}\n{"b": 3}\n').tables == late
    assert _extract("late.json", b'[{}, {}, {"b": 3}]').tables == only
    assert _extract("late.jsonl", b'{}\n{}\n{"b": 3}\n').tables == only
    # A row holds the cells of the columns that are kept.  The note is one line of bounded
    # length whatever the label of a table, and it names every cut of a file.
    document = {"a\nlong key " * 30: [{"c": 3, "b": 2, "a": 1}]}
    labelled = _extract("x.json", json.dumps(document).encode())
    assert labelled.tables[0].rows == [(3, 2)]
    assert labelled.note == "json: " + ("table " + "a long key " * 30)[:200]
    monkeypatch.setattr(gke, "MAX_TEXT_CHARS", 20)
    note = f"sqlite: text cut at 20 characters; {dropped}"
    assert _extract("n.sqlite", files["n.sqlite"]).note == note
    # The cells are capped too, by one rule for every kind of file: a row is kept while the
    # kept rows and it hold no more cells than the cap, and all rows are counted.  The first
    # row is kept even where the cap is less than its width.
    monkeypatch.setattr(gke, "MAX_TABLE_ROWS", 3)  # room for every row of the files
    capped: list[tuple[int, Rows]] = [(4, [(1, 2), (3, 4)]), (3, [(1, 2)]), (1, [(1, 2)])]
    for cells, rows in capped:
        monkeypatch.setattr(gke, "MAX_TABLE_CELLS", cells)
        for name, data in files.items():
            assert _extract(name, data).tables == (Table("rows", ("n", "m"), rows, 3, 2),), name
    # A late wide row cannot make the earlier narrow ones fill more cells than the cap.
    monkeypatch.setattr(gke, "MAX_TABLE_CELLS", 3)
    ragged = _extract("r.jsonl", b'{"a": 1}\n{"a": 2, "b": 3}\n').tables
    assert ragged == (Table("rows", ("a", "b"), [(1, None)], 2),)
    # Nor are the rows that are not kept held while a file is read: kept until the end of it
    # they took 20 MB of these objects, which show 1,000 keys in turn, and 16 MB of this database.
    monkeypatch.setattr(gke, "MAX_TABLE_ROWS", 3000)
    monkeypatch.setattr(gke, "MAX_TABLE_COLUMNS", 1000)
    monkeypatch.setattr(gke, "MAX_TABLE_CELLS", 1000)
    sparse = b"".join(b'{"k%d": 1}\n' % (n % 1000) for n in range(3000))
    numbers = ", ".join(f"i * 1000 + {n}" for n in range(200))
    folder = tmp_path / "dense"
    folder.mkdir()
    dense = _sqlite(
        folder,
        f"CREATE TABLE rows ({', '.join(f'c{n}' for n in range(200))});"
        "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n WHERE i < 2000)"
        f" INSERT INTO rows SELECT {numbers} FROM n;",
    )
    cut = {"s.jsonl": (sparse, (1, 1000, 3000)), "d.sqlite": (dense, (5, 200, 2000))}
    for name, (data, shape) in cut.items():
        extracted, peak = _peak(name, data)
        (found,) = extracted.tables
        assert (len(found.rows), len(found.columns), found.total_rows) == shape, name
        assert peak < 2 << 20, name


def test_text_is_cut_at_the_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    """Text over the cap is cut, the note says so, and the rest of the file is not read."""
    monkeypatch.setattr(gke, "MAX_TEXT_CHARS", 20)
    cells = [{"cell_type": "code", "source": f"line {n}"} for n in range(4)]
    paragraphs = _p("first paragraph") + _p("second paragraph") + _p("third")
    files = {
        "a.docx": (_docx(paragraphs), "first paragraph\nseco"),
        "a.pptx": (_pptx(), "--- slide 1 ---\nWelc"),
        "a.pdf": (_pdf(["one", "two", "three"]), "--- page 1 ---\none\n\f"),
        "a.ipynb": (json.dumps({"cells": cells}).encode(), "# %% [code]\nline 0\n\n"),
    }
    for name, (data, text) in files.items():
        note = f"{name[2:]}: text cut at 20 characters"
        assert extract(name, data) == Extracted(text, (), note), name


def _chatter(rounds: int) -> None:
    """Print, warn and log through two loggers, *rounds* times, as a thread beside a reader may."""
    loggers = (logging.getLogger("pypdf.elsewhere"), logging.getLogger("elsewhere"))
    for number in range(rounds):
        print("chatter")
        warnings.warn(f"chatter {number}", UserWarning, stacklevel=1)  # each one is new
        for logger in loggers:
            logger.warning("chatter")
        time.sleep(0.001)


def test_other_threads_keep_their_output_while_a_file_is_extracted(
    capsys: pytest.CaptureFixture[str],
    recwarn: pytest.WarningsRecorder,
    caplog: pytest.LogCaptureFixture,
    tmp_path: Path,
) -> None:
    """No format redirects, filters or silences while it is read, a PDF and a workbook neither."""
    book = _xlsx({"s": [["a"], [1]]})
    pdf = _pdf(["x"])
    files = {
        "a.csv": b"a,b\n1,2\n",
        "a.tsv": b"a\tb\n1\t2\n",
        "a.json": b'[{"a": 1}]',
        "a.jsonl": b'{"a": 1}\n',
        "a.ipynb": b'{"cells": []}',
        "a.docx": _docx(_p("x")),
        "a.pptx": _pptx(),
        "a.db": _sqlite(tmp_path, "CREATE TABLE t (a);"),
        # Files that the libraries complain of: pypdf logs a warning, openpyxl warns four times.
        "a.pdf": pdf[: len(pdf) // 2],
        "a.xlsx": _edited(book, "xl/workbook.xml", R_NS.encode(), STRICT_R_NS.encode()),
    }
    # The first PDF and the first workbook make the two permanent settings of the module.
    assert extract("first.pdf", pdf) is not None and extract("first.xlsx", book) is not None
    # A logger below the one of pypdf, at WARNING itself: the ERROR above does not silence it.
    caplog.set_level(logging.WARNING, logger="pypdf.elsewhere")
    state = (sys.stdout, logging.getLogger("pypdf").level, list(warnings.filters))
    thread = threading.Thread(target=_chatter, args=(50,))
    thread.start()
    while thread.is_alive():
        for name, data in files.items():
            assert extract(name, data) is not None
    thread.join()
    heard = (capsys.readouterr().out.count("chatter"), len(recwarn.list), len(caplog.records))
    assert heard == (50, 50, 100)
    assert (sys.stdout, logging.getLogger("pypdf").level, list(warnings.filters)) == state


# What an application does around a reader in an interpreter whose warning filters are
# local to a context: its own filter turns every warning into an error.
CONTEXT_AWARE = """
import sys
import warnings
from pathlib import Path

from kiss.agents.seas.git_extract_knowledge.git_knowledge_extract import extract
from kiss.agents.seas.git_extract_knowledge.git_knowledge_index import python_symbols

before = list(warnings.filters)
with warnings.catch_warnings():
    warnings.simplefilter("error")
    book = extract("dated.xlsx", Path(sys.argv[1]).read_bytes())
    parsed = python_symbols("escape.py", 'def pattern():\\n    return "\\\\d"\\n')
    try:
        warnings.warn("its own", UserWarning)
    except UserWarning as error:
        raised = str(error)
print(book.tables[0].rows, [found.qualname for found in parsed[0]], raised)
print(sys.flags.context_aware_warnings, list(warnings.filters) == before)
"""


def test_warnings_are_ignored_in_the_context_alone_where_filters_are_local(tmp_path: Path) -> None:
    """With ``-X context_aware_warnings`` a workbook and a Python source are read under an
    application's ``error`` filter, which still stands, and no filter is left for good."""
    book = _xlsx({"s": [["when"], [datetime.datetime(2024, 1, 2, 3, 4, 5)]]})
    serial = b"<v>45293.12783564815</v>"  # that date; openpyxl warns about 1e20
    dated = tmp_path / "dated.xlsx"
    dated.write_bytes(_edited(book, "xl/worksheets/sheet1.xml", serial, b"<v>1e20</v>"))
    command = [sys.executable, "-X", "context_aware_warnings=1", "-c", CONTEXT_AWARE, str(dated)]
    child = subprocess.run(command, capture_output=True, text=True, check=False)
    assert (child.stdout, child.stderr) == ("[('#VALUE!',)] ['pattern'] its own\n1 True\n", "")
