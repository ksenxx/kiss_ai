# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Document and data extractors behind the ``/git_extract_knowledge`` SEA.

:func:`extract` turns the bytes of a document or data file into readable text
and tables, so the knowledge memory can search a PDF, a Word file, a slide deck
or a notebook and run SQL over a spreadsheet, a CSV or JSON file or a SQLite
database without the file.  One extractor per format, picked by the lower-case
suffix of the path (:data:`EXTRACTORS`).

The work is bounded: a zip archive (docx, pptx, xlsx) that declares a member
larger than :data:`MAX_MEMBER_BYTES` is refused, XML is read as a stream that
keeps only the open elements, the text is cut at :data:`MAX_TEXT_CHARS` and a
table keeps at most :data:`MAX_TABLE_ROWS` rows, :data:`MAX_TABLE_COLUMNS`
columns and :data:`MAX_TABLE_CELLS` cells while counting all of its rows and
columns.

The module makes three settings of the process, for good and only where they
are not in force: the logger ``pypdf`` gets the level ``ERROR`` when a PDF is
read and the logger has no level; the warnings filter gets a first entry that
ignores the ``UserWarning`` of the package ``openpyxl`` (of no other module)
when a workbook is read and that entry is not the first, so it also stands
before a filter that the application set for that package
(:func:`ignored_warnings`, which sets nothing for good in an interpreter
whose warning filters are local to a context); and the field limit of ``csv``
is raised to the length of a CSV file that is longer.  Both libraries report
by a log record or a warning each repair that they make to a file and each
part of it that they skip, which is of no use where a whole repository is
read, and a setting that is made for one read and restored after it is not
safe in a process whose threads read files at the same time.
"""

from __future__ import annotations

import codecs
import csv
import io
import itertools
import json
import logging
import math
import posixpath
import re
import sqlite3
import sys
import tempfile
import threading
import warnings
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import closing, contextmanager
from dataclasses import dataclass, replace
from datetime import date, time
from pathlib import Path, PurePosixPath
from typing import IO

MAX_TABLE_ROWS = 200_000
"""Rows kept per table; the rows beyond are counted in ``Table.total_rows``."""

MAX_TABLE_COLUMNS = 1000
"""Columns kept per table (SQLite allows 2,000); the note counts the columns beyond."""

MAX_TABLE_CELLS = 5_000_000
"""Cells kept per table: a wide table keeps fewer rows than :data:`MAX_TABLE_ROWS`.

One row is always kept: a table whose rows are wider than this cap still has its
first row.  A table cut by this cap or by :data:`MAX_TABLE_ROWS` is recognised by
``len(rows) < total_rows`` (the store records it as ``truncated``); no note says so.
"""

MAX_MEMBER_BYTES = 256 << 20
"""Largest uncompressed size a member of a zip archive may declare."""

MAX_TEXT_CHARS = 20_000_000
"""Characters of extracted text kept per file."""

SNIFF_CHARS = 64 << 10
"""Characters at the start of a CSV file that the delimiter is detected from."""

SQLITE_MAGIC = b"SQLite format 3\x00"

# A password-protected Office file is no zip archive: it is an OLE container
# whose stream ``EncryptedPackage`` holds the encrypted archive.
OLE_MAGIC = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"
ENCRYPTED_PACKAGE = "EncryptedPackage".encode("utf-16-le")

Value = int | float | str | None
"""What a table cell holds."""

_INT64 = range(-(1 << 63), 1 << 63)  # the integers SQLite stores
_INT_RE = re.compile(r"-?(?:0|[1-9][0-9]*)")
_NUMBER_RE = re.compile(
    r"-?(?:(?:0|[1-9][0-9]*)(?:\.[0-9]*)?|\.[0-9]+)(?:e[+-]?[0-9]+)?", re.IGNORECASE
)
# What a cell of a first row looks like when the row is data and no header: a
# number however it is written (007 and +1 count here, though they stay text).
_DATA_RE = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:e[+-]?[0-9]+)?", re.IGNORECASE)
# Control characters do not belong in text: a PDF has them where a font maps a
# glyph to no Unicode character, a damaged archive in the names of its members.
_CONTROLS = {code: "\ufffd" for code in (*range(32), *range(127, 160)) if chr(code) not in "\t\n\r"}


@dataclass(frozen=True)
class Table:
    """One table of a data file.

    Attributes:
        label: What the table is in its file: a sheet title, the name of a
            SQLite table, the key of a JSON array, or ``rows``.
        columns: Column names, non-empty and unique in any letter case; at
            most :data:`MAX_TABLE_COLUMNS`.
        rows: One tuple per row with one value per column, each ``None``,
            ``int``, ``float`` or ``str``; at most :data:`MAX_TABLE_ROWS` rows
            and :data:`MAX_TABLE_CELLS` cells, but always the first row.
        total_rows: Rows of the table in the file, kept or not.  Where the
            reading of a CSV file stopped at a record that cannot be read,
            that record is the last one counted: the rows after it are not.
        dropped_columns: Columns of the table in the file beyond those kept.
    """

    label: str
    columns: tuple[str, ...]
    rows: list[tuple[Value, ...]]
    total_rows: int
    dropped_columns: int = 0


@dataclass(frozen=True)
class Extracted:
    """What an extractor read from one file.

    Attributes:
        text: Readable text, ``''`` when the format has none.  Pages and
            slides each start with a ``--- page N ---`` / ``--- slide N ---``
            line, a form feed in front of every one but the first.
        tables: The tables of the file.
        note: ``''``, or why nothing or only a part was extracted and how a
            table was read (a CSV file without a header row).
    """

    text: str
    tables: tuple[Table, ...]
    note: str


class _UnreadableError(Exception):
    """A file that an extractor refuses; the message is the reason given in the note."""


class _Text:
    """Lines of extracted text, joined by newlines and cut at MAX_TEXT_CHARS."""

    def __init__(self) -> None:
        self.lines: list[str] = []
        self.chars = 0  # length of the joined lines

    @property
    def full(self) -> bool:
        """Whether the text is over the cap, so that no more input need be read."""
        return self.chars > MAX_TEXT_CHARS

    def add(self, line: str) -> None:
        """Append one line."""
        self.chars += len(line) + bool(self.lines)
        self.lines.append(line)

    def extend(self, lines: Iterable[str]) -> None:
        """Append *lines*, reading no further once the text is over the cap."""
        for line in lines:
            if self.full:
                break
            self.add(line)

    def extracted(self) -> Extracted:
        """The collected text, cut at the cap with a note saying so."""
        text = "\n".join(self.lines)
        if len(text) <= MAX_TEXT_CHARS:
            return Extracted(text, (), "")
        return Extracted(text[:MAX_TEXT_CHARS], (), f"text cut at {MAX_TEXT_CHARS} characters")


# ----- tables ---------------------------------------------------------------


def _json_text(value: object) -> str:
    """*value*, a nested value of a JSON document, as compact JSON text.

    The text is strict JSON: :func:`_json` reads a number that is not finite as
    the text of its literal, so *value* holds none.
    """
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _cell(value: object) -> Value:
    """Reduce *value* to what a table cell holds: None, int, float or str."""
    if value is None or isinstance(value, (float, str)):
        return value
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value if value in _INT64 else str(value)  # keep every digit as text
    if isinstance(value, (date, time)):
        return value.isoformat()
    if isinstance(value, bytes):
        return value.hex()
    if isinstance(value, (dict, list)):
        return _json_text(value)
    return str(value)  # the timedelta of a spreadsheet duration


def _column_names(header: Sequence[object]) -> tuple[str, ...]:
    """Unique, non-empty names for the columns headed by *header*.

    A blank name becomes ``cN`` (N counts the columns from 1).  A name used
    before gets ``_2``, ``_3``...; letter case does not make a name new,
    because SQL compares column names without it.
    """
    names: list[str] = []
    taken: set[str] = set()
    for position, value in enumerate(header, 1):
        base = " ".join(str("" if value is None else _cell(value)).split()) or f"c{position}"
        name = base
        count = 1
        while name.lower() in taken:
            count += 1
            name = f"{base}_{count}"
        taken.add(name.lower())
        names.append(name)
    return tuple(names)


def _blank(value: object) -> bool:
    """Whether a cell holds nothing: None, or text without a visible character."""
    return value is None or (isinstance(value, str) and not value.strip())


def _filled[Row: Sequence[object]](rows: Iterable[Row]) -> Iterator[Row]:
    """The rows that hold a value: a row of blank cells carries no data."""
    return (row for row in rows if not all(_blank(value) for value in row))


class _Rows:
    """The rows of a table while it is read: the first are kept, all are counted.

    A row is kept while fewer than MAX_TABLE_ROWS rows are kept and their cells
    and its own are at most MAX_TABLE_CELLS; the first row is kept whatever its
    width.  After a row that is not kept no other is, so the kept rows are the
    first of the table and never more than MAX_TABLE_CELLS cells and one row.
    """

    def __init__(self) -> None:
        self.kept: list[tuple[Value, ...]] = []
        self.total = 0  # rows of the table, kept or not
        self.cells = 0  # cells of the kept rows
        self.open = True  # False from the first row that is not kept

    def takes(self, width: int) -> bool:
        """Count one more row; whether the caller is to append it, *width* cells, to ``kept``."""
        self.total += 1
        self.open = (
            self.open
            and len(self.kept) < MAX_TABLE_ROWS
            and (not self.kept or self.cells + width <= MAX_TABLE_CELLS)
        )
        if self.open:
            self.cells += width
        return self.open


def _rectangle(
    label: str,
    header: Sequence[object],
    width: int,
    rows: list[tuple[Value, ...]],
    total: int,
    notes: list[str],
) -> Table | None:
    """The table *label* of *width* columns and *total* rows; None when it has no column.

    The first MAX_TABLE_COLUMNS columns are kept and *notes* counts the others.
    *header* names the columns, ``cN`` where it has no name.  *rows* are the
    rows that are kept, none wider than the table: a shorter one is filled
    with None, in this list and not in a copy of it, and the rows beyond
    MAX_TABLE_CELLS cells are dropped from it first (*total* still counts
    them), so the filled table is bounded whatever the shape of its rows.
    """
    kept = min(width, MAX_TABLE_COLUMNS)
    if not kept:
        return None
    if width > kept:
        notes.append(f"table {label}: columns beyond the first {kept} dropped: {width - kept}")
    del rows[max(1, MAX_TABLE_CELLS // kept) :]
    for index, row in enumerate(rows):
        if len(row) < kept:
            rows[index] = row + (None,) * (kept - len(row))
    columns = _column_names([*header[:kept], *[None] * (kept - len(header))])
    return Table(label, columns, rows, total, width - kept)


def _table(
    label: str, header: Sequence[object], rows: Iterable[Sequence[object]], notes: list[str]
) -> Table | None:
    """Build a table from a header and rows of any width; None when it has no column.

    The table is as wide as the widest of the rows, kept or not: the first of
    them are kept, as many as :class:`_Rows` takes, and all are counted.
    """
    table = _Rows()
    width = len(header)
    for row in rows:
        width = max(width, len(row))
        if table.takes(min(len(row), MAX_TABLE_COLUMNS)):
            table.kept.append(tuple(_cell(value) for value in row[:MAX_TABLE_COLUMNS]))
    return _rectangle(label, header, width, table.kept, table.total, notes)


def _int64(literal: str) -> int | None:
    """The value of the integer *literal* when the 64 bits of SQLite hold it, else None.

    A literal longer than 19 digits and a sign is beyond them and is not
    converted at all: Python refuses to convert one of more than 4,300 digits.
    """
    if len(literal) > 20:
        return None
    value = int(literal)
    return value if value in _INT64 else None


def _integer(text: str) -> int | None:
    """The integer that *text*, a stripped cell, is and SQLite stores, else None.

    ``007`` and ``+1`` are no integers here: a code, a phone number.
    """
    return _int64(text) if _INT_RE.fullmatch(text) else None


def _real(text: str) -> float | None:
    """The float that *text*, a stripped cell, is without a change of its value, else None.

    Changed would be an integer that a float rounds (9007199254740993), a
    number beyond the range of a float (``1e400`` would be infinity) and one
    too small for it (``1e-400`` would be zero).
    """
    if not _NUMBER_RE.fullmatch(text):
        return None
    value = float(text)
    if _INT_RE.fullmatch(text):
        return value if _int64(text) == value else None
    if math.isinf(value):
        return None
    if not value and text.lower().partition("e")[0].strip("-0."):
        return None  # zero, from digits that are not all zero
    return value


Number = Callable[[str], int | float | None]
"""Makes a number of the text of a cell, or None when the text is no such number."""

_NUMBERS: tuple[Number, ...] = (_integer, _real)


def _number_type(column: Iterable[Value]) -> Number | None:
    """What makes a number of every text in *column*: the first of _NUMBERS that does, else None.

    White space around a text does not count, and a blank cell is no text.
    """
    texts = [str(cell).strip() for cell in column if not _blank(cell)]
    for number in _NUMBERS:
        if all(number(text) is not None for text in texts):
            return number
    return None


def _typed(cell: Value, number: Number | None) -> Value:
    """*cell* of a column that *number* types: None when blank, text as written without one."""
    if _blank(cell):
        return None
    return number(str(cell).strip()) if number else cell


def _type_columns(rows: list[tuple[Value, ...]]) -> None:
    """Type the text cells of *rows* column by column, in place; a blank cell becomes None.

    A column is int when every value is an integer that SQLite stores and
    float when every value is a number that a float keeps; otherwise it stays
    text as written.
    """
    numbers = [_number_type(column) for column in zip(*rows)]
    for index, row in enumerate(rows):
        rows[index] = tuple(_typed(cell, number) for cell, number in zip(row, numbers))


# ----- csv, tsv ---------------------------------------------------------------


def _decoded(data: bytes) -> str:
    """*data* as text, without its byte order mark.

    UTF-32 or UTF-16 when it starts with that mark (the "Unicode text" that
    spreadsheet and reporting tools export), else UTF-8, else Latin-1, which
    maps any byte.
    """
    # UTF-32 first: its little-endian mark starts with the UTF-16 one.
    if data.startswith((codecs.BOM_UTF32_LE, codecs.BOM_UTF32_BE)):
        return data.decode("utf-32", errors="replace")
    if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return data.decode("utf-16", errors="replace")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("latin-1")


def _csv_records(
    text: str, dialect: type[csv.Dialect], notes: list[str], stopped: list[int]
) -> Iterator[list[str]]:
    """Yield the records of the CSV *text* that have a field; a blank line has none.

    The reader is strict: text after a closing quote, or the end of the file
    inside a quoted field, ends the reading.  *notes* says at which line, and
    *stopped* gets that line: the record that starts there is a row of the
    file that is not yielded.  A lenient reader would take the rest of such a
    file for one field.
    """
    # The sniffer reports doublequote=False when its sample has no doubled quote.
    reader = csv.reader(io.StringIO(text, newline=""), dialect, doublequote=True, strict=True)
    line = 1  # where the next record starts
    try:
        for record in reader:
            line = reader.line_num + 1
            if record:
                yield record
    except csv.Error as error:
        stopped.append(line)
        notes.append(f"line {line}: {error}; the rows from there on are not read")


_FIELD_LIMIT_LOCK = threading.Lock()


def _allow_csv_cells(chars: int) -> None:
    """Let the csv module read a cell of *chars* characters, from now on.

    The module refuses a cell over a process-wide limit (131,072 characters
    unless changed).  A cell here is bounded by its file, so the limit is raised
    to the file's length and never lowered again: lowering it after the read
    would refuse the cells of a file that another thread is still reading.
    """
    with _FIELD_LIMIT_LOCK:
        if csv.field_size_limit() < chars:
            csv.field_size_limit(chars)


def _delimited(data: bytes, delimiters: str) -> Extracted:
    """One table ``rows`` from delimiter-separated text.

    The delimiter is the one of *delimiters* that ``csv.Sniffer`` detects, else
    the first of them.  The table starts at the first record that holds a
    value.  That record names the columns unless one of its cells looks like a
    number: such a record is data, the columns are ``c1..cN`` and the note
    says so.  A record that the reader cannot read ends the table: it is
    counted in ``total_rows`` and not kept, so the table is known to hold less
    than its file.
    """
    text = _decoded(data)
    sample = text[:SNIFF_CHARS]
    if len(text) > SNIFF_CHARS:
        sample = sample[: sample.rfind("\n") + 1] or sample  # whole lines only
    try:
        dialect: type[csv.Dialect] = csv.Sniffer().sniff(sample, delimiters)
    except csv.Error:  # one column or no line: no delimiter to detect
        dialect = csv.excel_tab if delimiters[0] == "\t" else csv.excel
    notes: list[str] = []
    stopped: list[int] = []  # the line of the record that ended the reading, if one did
    records: Iterator[list[str]] = _csv_records(text, dialect, notes, stopped)
    _allow_csv_cells(len(text))
    header = next(_filled(records), [])  # records of empty fields above it are no rows
    if any(_DATA_RE.fullmatch(cell.strip()) for cell in header):
        records = itertools.chain([header], records)
        header = []
        notes.append("no header row, columns named c1..cN")
    table = _table("rows", header, records, notes)
    if table:
        _type_columns(table.rows)
        table = replace(table, total_rows=table.total_rows + len(stopped))
    return Extracted("", (table,) if table else (), "; ".join(notes))


def extract_csv(data: bytes) -> Extracted:
    """Extract the table of a CSV file (comma, semicolon, tab or bar separated).

    Args:
        data: The bytes of the file.

    Returns:
        No text and one table ``rows`` with typed columns; no table for an empty file.
    """
    return _delimited(data, ",;\t|")


def extract_tsv(data: bytes) -> Extracted:
    """Extract the table of a tab-separated file.

    Args:
        data: The bytes of the file.

    Returns:
        No text and one table ``rows`` with typed columns; no table for an empty file.
    """
    return _delimited(data, "\t")


# ----- json, jsonl, ipynb -----------------------------------------------------


def _json_integer(literal: str) -> int | str:
    """An integer literal of a JSON document: its value, or its text beyond 64 bits."""
    value = _int64(literal)
    return literal if value is None else value


class _JsonFloats:
    """Reads the numbers of one JSON file that are no integers; counts those beyond a double.

    Beyond a double are a literal whose float is not finite (``1e400``) and the
    constants ``NaN``, ``Infinity`` and ``-Infinity`` that Python reads in JSON.
    """

    def __init__(self) -> None:
        self.beyond = 0  # numbers beyond a double, read so far

    def read(self, literal: str) -> float | str:
        """The float of *literal*, or *literal* itself, counted, where that float is not finite."""
        value = float(literal)
        if math.isfinite(value):
            return value
        self.beyond += 1
        return literal


def _json(data: bytes, floats: _JsonFloats) -> object:
    """The value of the JSON document *data*; a number that no cell holds is its literal as text.

    Such a number is an integer beyond the 64 bits of SQLite (the parser
    refuses, with an error for the whole document, to convert a literal of
    more than 4,300 digits) and a number beyond a double, which *floats*
    counts: the JSON text of a nested value has no spelling for it but null.
    """
    return json.loads(
        data, parse_int=_json_integer, parse_float=floats.read, parse_constant=floats.read
    )


def _records(label: str, objects: Iterable[dict[str, object]], notes: list[str]) -> Table | None:
    """Build a table from JSON objects: the union of their keys as columns, a missing key as None.

    The keys count in order of first appearance, those of the objects that are
    not kept too: of the objects the first are kept, as many as :class:`_Rows`
    takes, and all are counted.  A row is filled from the keys of its object,
    so the work grows with the input and not with the number of columns.
    """
    columns: dict[str, int] = {}  # key -> position of its column
    table = _Rows()
    for item in objects:
        for key in item:
            if key not in columns:
                columns[key] = len(columns)
        width = min(len(columns), MAX_TABLE_COLUMNS)
        if table.takes(width):
            row: list[Value] = [None] * width
            for key, value in item.items():
                position = columns[key]
                if position < MAX_TABLE_COLUMNS:
                    row[position] = _cell(value)
            table.kept.append(tuple(row))
    return _rectangle(label, list(columns), len(columns), table.kept, table.total, notes)


def _is_records(value: object) -> bool:
    """Whether *value* is a non-empty JSON array holding only objects."""
    return isinstance(value, list) and bool(value) and all(isinstance(v, dict) for v in value)


def _json_extracted(
    tables: Iterable[Table | None], floats: _JsonFloats, notes: list[str]
) -> Extracted:
    """What a JSON or JSON Lines file gives: those of *tables* that are tables, and *notes*.

    With a table the note counts, once for the file, the numbers beyond a
    double that *floats* read in it.
    """
    found = tuple(table for table in tables if table)
    if found and floats.beyond:
        notes.append(f"numbers beyond a double kept as text: {floats.beyond}")
    return Extracted("", found, "; ".join(notes))


def extract_json(data: bytes) -> Extracted:
    """Extract the arrays of objects of a JSON document as tables.

    Args:
        data: The bytes of the file.

    Returns:
        No text; a table ``rows`` for a top-level array of objects, or one
        table per key of the top-level object whose value is such an array,
        labelled with the key.  A nested value is compact JSON text.  An
        integer beyond 64 bits and a number beyond a double (``1e400``;
        ``NaN`` and ``Infinity``, which Python reads) are the text of their
        literal, nested or not, and never null; with a table the note counts
        the numbers beyond a double of the whole document, in a table or not:
        ``numbers beyond a double kept as text: N``.
    """
    floats = _JsonFloats()
    document = _json(data, floats)
    if isinstance(document, list):
        document = {"rows": document}
    if not isinstance(document, dict):
        return Extracted("", (), "")
    notes: list[str] = []
    tables = [_records(key, value, notes) for key, value in document.items() if _is_records(value)]
    return _json_extracted(tables, floats, notes)


def _object_lines(
    data: bytes, floats: _JsonFloats, notes: list[str]
) -> Iterator[dict[str, object]]:
    """Yield the objects of the JSON Lines *data*; *notes* counts the lines that are none.

    *floats* counts the numbers beyond a double of the objects, not of the other lines.
    """
    skipped = 0
    for line in data.splitlines():  # bytes: U+2028 inside a JSON string is no line end
        if not line.strip():
            continue
        beyond = floats.beyond
        try:
            value = _json(line, floats)
        except ValueError:
            value = None
        if isinstance(value, dict):
            yield value
        else:
            skipped += 1
            floats.beyond = beyond  # nothing of a skipped line is kept
    if skipped:
        notes.append(f"non-object lines skipped: {skipped}")


def extract_jsonl(data: bytes) -> Extracted:
    """Extract the objects of a JSON Lines file as one table.

    Args:
        data: The bytes of the file.

    Returns:
        No text and one table ``rows`` whose columns are the union of the keys;
        the note counts the lines that are not JSON objects, which are skipped,
        and with a table the numbers beyond a double of the objects, which are
        the text of their literal as in :func:`extract_json`.
    """
    notes: list[str] = []
    floats = _JsonFloats()
    table = _records("rows", _object_lines(data, floats, notes), notes)
    return _json_extracted([table], floats, notes)


def _multiline(value: str | list[str]) -> str:
    """The text of a notebook field, which is a string or a list of lines."""
    text = value if isinstance(value, str) else "".join(value)
    return text.rstrip("\n")


def extract_ipynb(data: bytes) -> Extracted:
    """Extract the cells of a Jupyter notebook as text.

    Args:
        data: The bytes of the file.

    Returns:
        The cells in order, separated by blank lines: a ``# %% [markdown]``,
        ``# %% [code]`` or ``# %% [raw]`` line and the source of the cell,
        then ``# %% [output]`` and the text of each stream and ``text/plain``
        output.  Images and tracebacks are left out.  No table.  A notebook
        older than nbformat 4 (2015), which keeps its cells elsewhere, gets
        a note instead.
    """
    notebook = _json(data, _JsonFloats())  # a notebook has no table to count a number for
    cells = notebook.get("cells") if isinstance(notebook, dict) else None
    if not isinstance(cells, list):
        raise _UnreadableError("not a notebook of nbformat 4 or later (no cells)")
    out = _Text()
    for cell in cells:
        if out.full:
            break
        if out.lines:
            out.add("")
        out.add(f"# %% [{cell.get('cell_type', 'code')}]")
        source = _multiline(cell.get("source", ""))
        if source:
            out.add(source)
        for output in cell.get("outputs", ()):
            # A stream carries its text, a result its text/plain form.
            text = _multiline(output.get("text") or output.get("data", {}).get("text/plain", ""))
            if text:
                out.add("# %% [output]")
                out.add(text)
    return out.extracted()


# ----- docx, pptx -------------------------------------------------------------

_BREAKS = {"tab": "\t", "br": "\n", "cr": "\n", "noBreakHyphen": "-"}
# Not content: the legacy copy of a drawing, text moved away, tab stop
# definitions (their <tab> is no tab character) and generated fields (slide number, date).
_SKIPPED = frozenset({"Fallback", "moveFrom", "tabs", "tabLst", "fld"})
# Relationship type of a part that belongs to a slide or a document -> its title in the text.
_ANNEXES = {
    "notesSlide": "notes",
    "header": "header",
    "footer": "footer",
    "footnotes": "footnotes",
    "endnotes": "endnotes",
    "comments": "comments",
}


def _archive(data: bytes) -> zipfile.ZipFile:
    """Open the zip archive of an Office file, refusing one that could decompress without bound.

    ``zipfile`` never returns more bytes of a member than the member declares,
    so the declared sizes bound what reading the archive can allocate.
    """
    if data.startswith(OLE_MAGIC) and ENCRYPTED_PACKAGE in data:
        raise _UnreadableError("encrypted")
    archive = zipfile.ZipFile(io.BytesIO(data))
    for info in archive.infolist():
        if info.file_size > MAX_MEMBER_BYTES:
            archive.close()
            raise _UnreadableError(f"{info.filename} is too large ({info.file_size} bytes)")
    return archive


def _xml_events(source: IO[bytes]) -> Iterator[tuple[str, ET.Element]]:
    """Yield the ``start`` and ``end`` events of the XML document in *source*.

    An element leaves its parent once its end event was consumed, so the tree
    holds only the open elements and what the parser read ahead: memory does
    not grow with the document.
    """
    open_elements: list[ET.Element] = []
    # The stdlib parser (expat) does not fetch external entities or DTDs, so a
    # hostile document cannot make it read a file or a URL.
    for event, element in ET.iterparse(source, events=("start", "end")):
        yield event, element
        if event == "start":
            open_elements.append(element)
        else:
            open_elements.pop()
            if open_elements:
                open_elements[-1].remove(element)


def _local(tag: str) -> str:
    """The name of an XML tag or attribute without its ``{namespace}``."""
    return tag.rpartition("}")[2]


def _office_lines(source: IO[bytes]) -> Iterator[str]:
    """Yield the paragraphs and table rows of a Word or PowerPoint XML part.

    A paragraph is one line, a table row one line of tab-separated cells; a
    table inside a cell is part of that cell.  A paragraph inside another (a
    text box) is a line between what the outer one says before and after it.
    Elements are matched by local name: WordprocessingML and DrawingML share
    ``p``, ``t``, ``br``, ``tr`` and ``tc``, and a Strict document differs
    from a Transitional one only in its namespace URIs.
    """
    text: list[str] = []  # what the innermost open paragraph says and no line holds yet
    paragraphs = 0  # open paragraphs: a text box nests them
    cells: list[list[str]] = []  # the words in each cell of the open outermost table row
    depth = 0  # open table rows, one per level of nested tables
    skipping = 0  # depth inside _SKIPPED elements
    for event, element in _xml_events(source):
        name = _local(element.tag)
        line = ""
        if name in _SKIPPED:
            skipping += 1 if event == "start" else -1
        elif skipping:
            continue
        elif name == "p":
            # The text read so far is a line where a paragraph ends and where one
            # starts: a text box follows what its paragraph says before it.
            paragraphs += 1 if event == "start" else -1
            line = "".join(text).strip()
            text.clear()
            if cells:  # inside a table cell, at any depth: part of the row's line
                cells[-1].extend(line.split())
                line = ""
        elif event == "start":
            if name == "tr":
                depth += 1
            elif name == "tc" and depth == 1:
                cells.append([])
        elif name == "t" and paragraphs:
            text.append(element.text or "")
        elif name in _BREAKS and paragraphs:
            text.append(_BREAKS[name])
        elif name == "tr":
            depth -= 1
            if not depth:
                line = "\t".join(" ".join(cell) for cell in cells)
                cells = []
        if line.strip():
            yield line


def _relationships(archive: zipfile.ZipFile, part: str) -> dict[str, tuple[str, str]]:
    """Map the relationship ids of *part* to (last segment of the type, target part).

    *part* ``''`` is the package itself; a part without relationships has none.
    """
    folder, name = posixpath.split(part)
    found: dict[str, tuple[str, str]] = {}
    try:
        source = archive.open(posixpath.join(folder, "_rels", f"{name}.rels"))
    except KeyError:  # no such member
        return found
    with source:
        for event, element in _xml_events(source):
            if event == "start" and _local(element.tag) == "Relationship":
                target = posixpath.normpath(posixpath.join(folder, element.get("Target", "")))
                kind = element.get("Type", "").rpartition("/")[2]
                found[element.get("Id", "")] = (kind, target.lstrip("/"))
    return found


def _main_part(archive: zipfile.ZipFile, usual: str) -> str:
    """The main part of an Office package: the one its relationships name, else *usual*.

    Word and PowerPoint write ``word/document.xml`` and ``ppt/presentation.xml``;
    other writers pick other names (Word Online: ``word/document2.xml``).
    """
    for kind, part in _relationships(archive, "").values():
        if kind == "officeDocument":
            return part
    return usual


def _part_lines(archive: zipfile.ZipFile, part: str) -> Iterator[str]:
    """The text lines of the XML part *part*."""
    with archive.open(part) as source:
        yield from _office_lines(source)


def _annex_lines(archive: zipfile.ZipFile, part: str) -> Iterator[str]:
    """The text of the parts that belong to *part*, each after a ``--- <title> ---`` line.

    These are the speaker notes of a slide and the headers, footers, footnotes,
    endnotes and comments of a document, in the order of the relationships of
    *part*; one without text, or missing from the archive, gives nothing.
    """
    for kind, annex in _relationships(archive, part).values():
        if kind in _ANNEXES and annex in archive.NameToInfo:
            lines = _part_lines(archive, annex)
            first = next(lines, None)
            if first is not None:
                yield f"--- {_ANNEXES[kind]} ---"
                yield first
                yield from lines


def extract_docx(data: bytes) -> Extracted:
    """Extract the text of a Word document.

    Args:
        data: The bytes of the file.

    Returns:
        The paragraphs of the main part (``word/document.xml``, unless the
        package names another) in document order, one per line (headings are
        paragraphs), each table row as one line of tab-separated cells; then
        its headers, footers, footnotes, endnotes and comments, each after a
        line such as ``--- header ---`` or ``--- footnotes ---``.  No table.
    """
    out = _Text()
    with _archive(data) as archive:
        document = _main_part(archive, "word/document.xml")
        out.extend(_part_lines(archive, document))
        out.extend(_annex_lines(archive, document))
    return out.extracted()


def _slide_parts(archive: zipfile.ZipFile) -> list[str]:
    """The slide parts of a presentation in the order of its slide list."""
    presentation = _main_part(archive, "ppt/presentation.xml")
    relationships = _relationships(archive, presentation)
    slides: list[str] = []
    with archive.open(presentation) as source:
        for event, element in _xml_events(source):
            if event == "start" and _local(element.tag) == "sldId":
                for attribute, value in element.attrib.items():
                    if attribute.endswith("}id"):  # r:id; the plain id is a number
                        slides.append(relationships[value][1])
    return slides


def _page_header(kind: str, number: int) -> str:
    """The first line of page or slide *number*; a form feed parts it from the one before."""
    return ("\f" if number > 1 else "") + f"--- {kind} {number} ---"


def extract_pptx(data: bytes) -> Extracted:
    """Extract the text of a PowerPoint presentation.

    Args:
        data: The bytes of the file.

    Returns:
        Per slide, in presentation order: a ``--- slide N ---`` line, the
        paragraphs of the slide (a table row as one tab-separated line) and,
        after a ``--- notes ---`` line, its speaker notes.  A form feed
        starts every slide but the first.  No table.
    """
    out = _Text()
    with _archive(data) as archive:
        for number, slide in enumerate(_slide_parts(archive), 1):
            if out.full:
                break
            out.add(_page_header("slide", number))
            out.extend(_part_lines(archive, slide))
            out.extend(_annex_lines(archive, slide))
    return out.extracted()


# ----- xlsx, pdf, sqlite ------------------------------------------------------

_OPENPYXL_MODULES = r"openpyxl(\.|$)"  # the package and the modules below it, no other module


@contextmanager
def ignored_warnings(module: str, category: type[Warning] = Warning) -> Iterator[None]:
    """Ignore, while the body runs, the warnings of *category* that are raised under a
    module name matching the regular expression *module* from its start.

    In an interpreter whose warning filters are local to a context (the
    free-threaded build, ``-X context_aware_warnings``) the filter is set inside a
    ``warnings.catch_warnings`` and is gone after the body.  Elsewhere
    ``catch_warnings`` swaps the filter list of the whole process, under the threads
    beside the caller too, which then lose their warnings or leave the swapped list
    in place: there the filter is put first in ``warnings.filters``, where it is
    not the first already, and stays.

    Args:
        module: Regular expression for the name of the module that warns.
        category: The class of the warnings to ignore.
    """
    if sys.flags.context_aware_warnings:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=category, module=module)
            yield
        return
    # (action, message, category, module, line number): what filterwarnings puts first.
    if warnings.filters[:1] != [("ignore", None, category, re.compile(module), 0)]:
        warnings.filterwarnings("ignore", category=category, module=module)
    yield


def extract_xlsx(data: bytes) -> Extracted:
    """Extract the sheets of an Excel workbook as tables.

    openpyxl warns about every part of a workbook that it skips and, while the
    rows are read, about a cell that it cannot read (a date beyond the
    calendar): these warnings are ignored, for good (see the module
    docstring), so that none of them, raised as an error by a filter of the
    application, ends the reading.  Before it gives up on a damaged workbook
    in which a cell style points at no format, it prints one line, ``<index>
    is out of range`` (``openpyxl/styles/cell_style.py``).  That line on
    stdout is accepted: keeping it away would take the output of the other
    threads with it.

    Args:
        data: The bytes of the file.

    Returns:
        No text; one table per worksheet that holds a value, labelled with the
        sheet title.  The first non-empty row names the columns, empty rows
        are dropped, formulas give their stored results and dates and times
        are ISO text.  A workbook in which openpyxl finds no sheet gets a
        note: it reads a Strict Open XML workbook as an empty one.
    """
    with ignored_warnings(_OPENPYXL_MODULES, UserWarning):
        return _workbook(data)


def _workbook(data: bytes) -> Extracted:
    """What :func:`extract_xlsx` returns, read with openpyxl."""
    import openpyxl  # type: ignore[import-untyped]  # deferred: few runs meet a workbook

    notes: list[str] = []
    tables = []
    with _archive(data):  # it refuses an oversized member before openpyxl reads it
        book = openpyxl.load_workbook(io.BytesIO(data), read_only=True, data_only=True)
    with closing(book):
        if not book.sheetnames:
            notes.append("no sheet found (Strict Open XML is not read)")
        for sheet in book.worksheets:
            # The dimensions a sheet declares can be wrong (A1:XFD1048576 pads
            # every row to 16,384 cells): read the cells that exist.
            sheet.reset_dimensions()
            rows = _filled(sheet.iter_rows(values_only=True))
            header = next(rows, ())
            tables.append(_table(sheet.title, header, rows, notes))
    return Extracted("", tuple(table for table in tables if table), "; ".join(notes))


# What the fonts of a PDF leave in its text: ligatures (U+FB01 is "fi" in one
# character, so a search for "config" misses the word) and the codes of glyphs
# without a Unicode mapping, which come out as control characters, NUL among them.
_PDF_REPAIRS = _CONTROLS | dict(
    zip(range(0xFB00, 0xFB07), ("ff", "fi", "fl", "ffi", "ffl", "st", "st"))
)


def extract_pdf(data: bytes) -> Extracted:
    """Extract the text layer of a PDF file.

    pypdf logs every repair that it makes to a PDF as a warning, through
    loggers below ``pypdf``: that logger gets the level ``ERROR``, for good
    (see the module docstring), unless it has a level of its own.

    Args:
        data: The bytes of the file.

    Returns:
        Per page a ``--- page N ---`` line and the text of the page, a form
        feed starting every page but the first; no table.  Ligatures are
        spelled out (U+FB01 as ``fi``) and a control character, which stands
        for a glyph the font does not map to Unicode, is U+FFFD.  The note is
        ``no text layer`` when no page has text (a scan) and ``encrypted``
        when the file needs a password; the text is then empty.
    """
    from pypdf import PdfReader  # deferred: few runs meet a PDF
    from pypdf.errors import FileNotDecryptedError

    logger = logging.getLogger("pypdf")
    if logger.level == logging.NOTSET:  # the permanent setting, where the logger has no level
        logger.setLevel(logging.ERROR)
    out = _Text()
    has_text = False
    try:
        for number, page in enumerate(PdfReader(io.BytesIO(data)).pages, 1):
            if out.full:
                break
            out.add(_page_header("page", number))
            text = page.extract_text().translate(_PDF_REPAIRS).strip()
            if text:
                has_text = True
                out.add(text)
    except FileNotDecryptedError:
        return Extracted("", (), "encrypted")
    return out.extracted() if has_text else Extracted("", (), "no text layer")


def _lenient_text(raw: bytes) -> str:
    """Decode a SQLite TEXT value; bytes that are not UTF-8 become U+FFFD."""
    return raw.decode("utf-8", errors="replace")


def extract_sqlite(data: bytes) -> Extracted:
    """Extract the schema and the tables of a SQLite database.

    The bytes are written to a temporary file that SQLite opens read-only.

    Args:
        data: The bytes of the file.

    Returns:
        The ``CREATE`` statements as text and one table per ordinary table,
        labelled with its name, a BLOB as hexadecimal text.  Views, virtual
        tables and their shadow tables appear in the schema only.
    """
    out = _Text()
    notes: list[str] = []
    tables = []
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder, "database.sqlite")
        path.write_bytes(data)
        # immutable: nothing else writes this private copy, so SQLite takes no
        # lock and creates no -wal or -shm file beside a WAL-mode database.
        uri = f"{path.as_uri()}?mode=ro&immutable=1"
        with closing(sqlite3.connect(uri, uri=True)) as connection:
            connection.text_factory = _lenient_text
            schema = connection.execute(
                "SELECT name, sql FROM sqlite_master WHERE sql IS NOT NULL ORDER BY rowid"
            ).fetchall()
            out.extend(f"{sql};" for name, sql in schema if not name.startswith("sqlite_"))
            names = connection.execute(
                "SELECT name FROM pragma_table_list"
                " WHERE schema = 'main' AND type = 'table' ORDER BY name"
            ).fetchall()
            for (name,) in names:
                if name.startswith("sqlite_"):
                    continue
                quoted = name.replace('"', '""')
                cursor = connection.execute(f'SELECT * FROM "{quoted}"')
                header = [column[0] for column in cursor.description]
                tables.append(_table(name, header, cursor, notes))
    schema_text = out.extracted()
    note = "; ".join(note for note in (schema_text.note, *notes) if note)
    return Extracted(schema_text.text, tuple(table for table in tables if table), note)


# ----- entry point ------------------------------------------------------------

EXTRACTORS: dict[str, Callable[[bytes], Extracted]] = {
    ".csv": extract_csv,
    ".tsv": extract_tsv,
    ".json": extract_json,
    ".jsonl": extract_jsonl,
    ".ndjson": extract_jsonl,
    ".ipynb": extract_ipynb,
    ".docx": extract_docx,
    ".pptx": extract_pptx,
    ".xlsx": extract_xlsx,
    ".xlsm": extract_xlsx,
    ".pdf": extract_pdf,
    ".sqlite": extract_sqlite,
    ".sqlite3": extract_sqlite,
    ".db": extract_sqlite,
}
"""Lower-case file suffix -> extractor.  An extractor raises on a damaged file
and words its note without the suffix; :func:`extract` handles both."""


def _note(suffix: str, reason: str) -> str:
    """The note ``<suffix>: <reason>``, the reason as one line of at most 200 characters.

    A reason can quote the file (the label of a table, the message of a
    parser), so its control characters are replaced too.
    """
    return f"{suffix[1:]}: " + " ".join(reason.split()).translate(_CONTROLS)[:200]


def extract(path: str, data: bytes) -> Extracted | None:
    """Extract the text and the tables of a document or data file.

    Never raises for bad input: damaged or malformed bytes give no text, no
    table and a note that says why.  The libraries stay quiet about a file but
    for what pypdf logs as an error, which the permanent settings of the
    module docstring let through, and one line that openpyxl prints for a
    workbook with a damaged style table (:func:`extract_xlsx`).  No setting
    of the process is changed for the time of one read and restored after it,
    so threads may extract files at the same time.

    Args:
        path: The path of the file; its lower-cased suffix picks the extractor.
        data: The bytes of the file.

    Returns:
        What was extracted, its note (if any) as ``<suffix>: <reason>``, one
        line; None when no extractor reads the suffix, or when a file with a
        database suffix (``.db``, ``.sqlite``, ``.sqlite3``) is not a SQLite
        database.
    """
    suffix = PurePosixPath(path).suffix.lower()
    extractor = EXTRACTORS.get(suffix)
    if extractor is None:
        return None
    if extractor is extract_sqlite and not data.startswith(SQLITE_MAGIC):
        return None
    try:
        extracted = extractor(data)
    except Exception as error:  # whatever a parser raises, the file is damaged
        kind = "" if isinstance(error, _UnreadableError) else f"{type(error).__name__}: "
        return Extracted("", (), _note(suffix, f"{kind}{error}"))
    if not extracted.note:
        return extracted
    return replace(extracted, note=_note(suffix, extracted.note))
