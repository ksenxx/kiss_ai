# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
# ruff: noqa: F811  (the `harness` module fixture is imported from
#   kiss.tests.server.test_explorer_scm_commands and is intentionally
#   shadowed by test parameters of the same name)
"""End-to-end tests: ``officeConvert``, a legacy office file converted for KISS Office.

The tests run the real LibreOffice (:func:`kiss.server.office_convert.find_soffice`;
``KISS_SOFFICE`` names one that is not installed in a standard place) on
real legacy files, which the same LibreOffice makes here from a text, a
table and a slide, and talk to a real daemon
(:class:`~kiss.tests.server.test_explorer_scm_commands.ExplorerHarness`)
over a real wss:// connection.  A test that needs LibreOffice is skipped
on a machine without it, and on one whose LibreOffice is refused as older
than 26.8; the tests of a machine without LibreOffice and of what is
refused before LibreOffice is looked for run everywhere.  How a
LibreOffice is refused for its version, and where it is looked for, is
shown with shell scripts that stand in for its launcher and say what
such a build says of itself: those tests are skipped on Windows.

What a legacy file links to is not read by its conversion: that is shown
with files that link to a text and to a picture of this machine, each by
its whole path, and to a real web server of the test, in the ways their
formats have.  A link that was followed would show as the text in the
result, as a part of the result that is no markup, or as a request at
the web server.  That it would is shown for the file a Word file
inserts: the same links, read by a LibreOffice that is let follow them,
put the text into the result and a request to the web server.

Not covered here, with the reason:

* A conversion for a guest of the machine.  A guest exists only where the
  private ``multiuser`` module is installed, and the released tests have
  no harness that makes one.  The code is the same for a guest:
  :func:`kiss.core.guest.helper` and :func:`kiss.core.guest.helper_env`,
  whose owner forms these tests run, take their multiuser forms.
* A converted file beyond the 24 MiB limit.  No legacy file within the
  limit is known to grow past it; the check is the one a file that
  arrives too large is refused by, which is tested.
* The install places outside the KISS home and the program folders
  (``/opt``, ``/usr/lib``, ``/Applications``): they are entries of the
  list the tested places are looked up from, and a test cannot write
  there.
* That a followed link of a table or of a slide, or to a picture, would
  show in the result: no setting was found under which LibreOffice
  follows one of those when it converts, so there is nothing to compare
  with.  A macro in a file, and what a reader of LibreOffice does with a
  file made to mislead it: the test has no such file.
* The 20 seconds a launcher has to tell its version where its conversion
  has more: a test of them would wait that long.  That an answer is cut
  at its time limit is shown with a conversion that has less.
* Windows itself.  That ``soffice.exe`` tells its version in a window of
  its own there, and ``soffice.com`` to who asks, is read in LibreOffice's
  source; which of the two is asked is shown with stand-ins of those names.
"""

from __future__ import annotations

import asyncio
import base64
import glob
import http.server
import io
import json
import os
import re
import subprocess
import tempfile
import threading
import time
import urllib.parse
import zipfile
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any

import psutil
import pytest
from websockets.asyncio.client import connect

from kiss.server import office_convert
from kiss.server.office_convert import ConvertError
from kiss.tests.conftest import posix_only
from kiss.tests.server.conftest import no_verify_ssl
from kiss.tests.server.test_explorer_scm_commands import (
    ExplorerHarness,
    _request,
    harness,  # noqa: F401  (module fixture used by param name)
)

# A flat OpenDocument file: {kind} is "text", "spreadsheet" or "presentation", {body} what it holds.
_FLAT = (
    '<?xml version="1.0" encoding="UTF-8"?>\n'
    '<office:document xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0"'
    ' xmlns:draw="urn:oasis:names:tc:opendocument:xmlns:drawing:1.0"'
    ' xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0"'
    ' xmlns:table="urn:oasis:names:tc:opendocument:xmlns:table:1.0"'
    ' xmlns:svg="urn:oasis:names:tc:opendocument:xmlns:svg-compatible:1.0"'
    ' xmlns:xlink="http://www.w3.org/1999/xlink"'
    ' xmlns:of="urn:oasis:names:tc:opendocument:xmlns:of:1.2"'
    ' office:version="1.3" office:mimetype="application/vnd.oasis.opendocument.{kind}">'
    "<office:body><office:{kind}>{body}</office:{kind}></office:body></office:document>\n"
)
_SLIDE = _FLAT.format(kind="presentation", body=(
    '<draw:page draw:name="page1">'
    '<draw:frame svg:x="2cm" svg:y="2cm" svg:width="10cm" svg:height="2cm"><draw:text-box>'
    "<text:p>SlideSentinel7c1e</text:p></draw:text-box></draw:frame></draw:page>"
))
# A picture that a file links to and does not hold: {at} is its place, {href} what it shows.
_PICTURE = (
    '<draw:frame {at} svg:width="1cm" svg:height="1cm"><draw:image xlink:href="{href}"'
    ' xlink:type="simple" xlink:show="embed" xlink:actuate="onLoad"/></draw:frame>'
)
# A cell of a table whose content is what {formula} gives; until that is worked out, "kept".
_CELL = (
    '<table:table-row><table:table-cell table:formula="of:={formula}" office:value-type="string"'
    ' office:string-value="kept"><text:p>kept</text:p></table:table-cell></table:table-row>'
)
# The settings of a LibreOffice that is let follow the links of a text in {folder}; one that is
# given no settings, as the one that converts, follows none.
_LET = (
    '<?xml version="1.0" encoding="UTF-8"?>\n'
    '<oor:items xmlns:oor="http://openoffice.org/2001/registry">'
    '<item oor:path="/org.openoffice.Office.Writer/Content/Update">'
    '<prop oor:name="Link" oor:op="fuse"><value>2</value></prop></item>'
    '<item oor:path="/org.openoffice.Office.Common/Security/Scripting">'
    '<prop oor:name="SecureURL" oor:op="fuse"><value><it>{folder}</it></value></prop></item>'
    "</oor:items>\n"
)
# The settings of a LibreOffice that writes a link to a file of this machine as the file's whole
# path; one that is given no settings writes the way to it from the file that it writes, which
# leads nowhere from the folder a conversion reads that file in.
_WHOLE = (
    '<?xml version="1.0" encoding="UTF-8"?>\n'
    '<oor:items xmlns:oor="http://openoffice.org/2001/registry">'
    '<item oor:path="/org.openoffice.Office.Common/Save/URL">'
    '<prop oor:name="FileSystem" oor:op="fuse"><value>false</value></prop></item>'
    "</oor:items>\n"
)
_SECRET, _FETCHED = "SecretSentinel8e1f", "FetchedSentinel2c6a"
# A picture of one pixel: what a file links to as a picture.
_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR42mMQfFcOAAKKAXelTO2tAAAAAElFTkSuQmCC"
)

# What each legacy file is made from: the source file, and the LibreOffice filter that writes it.
_SOURCES = {
    "a.txt": "TextSentinel4f2a\n", "b.csv": "name,qty\nCellSentinel9d3b,3\n", "c.fodp": _SLIDE,
}
_MADE = {
    "doc": ("a.txt", "MS Word 97"),
    "dot": ("a.txt", "MS Word 97 Vorlage"),
    "xls": ("b.csv", "MS Excel 97"),
    "xlt": ("b.csv", "MS Excel 97 Vorlage/Template"),
    "ppt": ("c.fodp", "MS PowerPoint 97"),
    "pps": ("c.fodp", "MS PowerPoint 97 AutoPlay"),
    "pot": ("c.fodp", "MS PowerPoint 97 Vorlage"),
}

# Legacy ending -> (the new ending, the part of the new file that holds the text, the text).
_BECOMES = {
    "doc": ("docx", "word/document.xml", "TextSentinel4f2a"),
    "dot": ("docx", "word/document.xml", "TextSentinel4f2a"),
    "xls": ("xlsx", "xl/sharedStrings.xml", "CellSentinel9d3b"),
    "xlt": ("xlsx", "xl/sharedStrings.xml", "CellSentinel9d3b"),
    "ppt": ("pptx", "ppt/slides/slide1.xml", "SlideSentinel7c1e"),
    "pps": ("pptx", "ppt/slides/slide1.xml", "SlideSentinel7c1e"),
    "pot": ("pptx", "ppt/slides/slide1.xml", "SlideSentinel7c1e"),
}

_BUSY = "Too many files are being converted; try again in a moment."
_NO_VERSION = "the version of the one it has could not be read."
# How a stand-in ends that prints on behind its answer, beyond the 64 KiB that are read of it.
_PRINTS_ON = "(sleep 0.2; head -c 100000 /dev/zero) & exit 0"
# How a stand-in ends that an update comes over while it is asked: a copy of it takes its place.
_REPLACED = 'cp "$0" "$0.new" && mv "$0.new" "$0"; exit 0'
# What tells a program where its account keeps its files; the fixture `account` sets the last four.
_ACCOUNT = (
    "HOME", "TMPDIR", "TMP", "TEMP", "XDG_CACHE_HOME",
    "XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_STATE_HOME", "XDG_RUNTIME_DIR",
)
_FAILED = (
    "This file could not be converted: it may be damaged or of another kind than its name says."
)


@pytest.fixture(scope="module")
def soffice() -> str:
    """The LibreOffice launcher of this machine.

    The test is skipped on a machine without one, and on a machine whose LibreOffice is
    refused as too old: with the sentence of that refusal, which names the version found.
    """
    found = office_convert.find_soffice()
    if found is None:
        pytest.skip("LibreOffice is not installed here (KISS_SOFFICE names its launcher)")
    try:
        office_convert.convert("empty.doc", b"")  # no file: refused by any LibreOffice
    except ConvertError as refused:
        if refused.code == "old_converter":
            pytest.skip(refused.text)
    return found


def _written(soffice: str, source: Path, to: str, settings: str = "") -> Path:
    """Have *soffice* write *source* anew as *to* (an ending, or ``ending:filter``) beside it.

    In a profile of its own, which has *settings* (a ``registrymodifications.xcu``) when given.

    Returns:
        The new file.
    """
    ending = to.partition(":")[0]
    profile = source.parent / f"profile-{source.stem}-{ending}"
    if settings:
        (profile / "user").mkdir(parents=True)
        (profile / "user" / "registrymodifications.xcu").write_text(settings, encoding="utf-8")
    subprocess.run(
        [
            soffice, f"-env:UserInstallation={profile.as_uri()}",
            "--headless", "--norestore", "--nologo", "--nolockcheck",
            "--convert-to", to, "--outdir", str(source.parent), str(source),
        ],
        check=True, capture_output=True, timeout=120,
    )
    return source.with_suffix(f".{ending}")


def _made(soffice: str, folder: Path, ending: str) -> bytes:
    """Have *soffice* write the legacy file of *ending* from its source in *folder*; return it."""
    source, written_by = _MADE[ending]
    return _written(soffice, folder / source, f"{ending}:{written_by}").read_bytes()


@pytest.fixture(scope="module")
def legacy(soffice: str, tmp_path_factory: pytest.TempPathFactory) -> dict[str, bytes]:
    """A real legacy file of every ending, by its ending."""
    folder = tmp_path_factory.mktemp("legacy")
    for name, text in _SOURCES.items():
        (folder / name).write_text(text, encoding="utf-8")
    with ThreadPoolExecutor(len(_MADE)) as pool:
        return dict(zip(_MADE, pool.map(partial(_made, soffice, folder), _MADE), strict=True))


def _part(data: bytes, name: str) -> str:
    """The text of the part *name* of the zipped office file *data*."""
    with zipfile.ZipFile(io.BytesIO(data)) as parts:
        return parts.read(name).decode("utf-8")


class _Web(http.server.ThreadingHTTPServer):
    """A web server of this machine that notes what it is asked for.

    Attributes:
        asked: The requests that came, each as its method and its path.
    """

    def __init__(self) -> None:
        """Listen on a free port of this machine alone."""
        super().__init__(("127.0.0.1", 0), _Page)
        self.asked: list[str] = []


class _Page(http.server.BaseHTTPRequestHandler):
    """Answers what a :class:`_Web` is asked for."""

    def answer(self) -> None:
        """Note the request; give a GET the text, a HEAD its length, and refuse anything else."""
        assert isinstance(self.server, _Web)
        self.server.asked.append(f"{self.command} {self.path}")
        body = _FETCHED.encode() if self.command in ("GET", "HEAD") else b""
        self.send_response(200 if body else 405)
        self.send_header("Content-Type", "text/plain")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.command == "GET":
            self.wfile.write(body)

    do_GET = do_HEAD = do_OPTIONS = do_PROPFIND = answer  # noqa: N815  (names that are looked up)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002  (the name it has)
        """Write no line of its own for a request: it is noted at the server."""


@pytest.fixture
def web() -> Iterator[_Web]:
    """A web server of this machine, which answers until the test is over."""
    server = _Web()
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


def _linking(text: Path, picture: Path, site: str) -> dict[str, str]:
    """Flat OpenDocument files, by name, that link to the files *text* and *picture* and to *site*.

    In the ways their formats have: a text and a slide by pictures that they do not hold,
    a table by such pictures, by a cell of another file, by a web service and by a DDE
    link.  ``inserted.fodt`` links to *text* as to a picture: the Word file made of it is
    rewritten to insert what it links to (:func:`_inserting`).
    """
    in_line, placed = 'text:anchor-type="as-char"', 'svg:x="1cm" svg:y="4cm"'
    other = f"&apos;{text.as_uri()}&apos;#"
    # A tab of the path as a character reference: as it is, it is read as a space.
    path = text.as_posix().replace("\t", "&#9;")
    formulas = (
        f"COM.MICROSOFT.WEBSERVICE(&quot;{site}/cell.txt&quot;)",
        f"DDE(&quot;soffice&quot;;&quot;{path}&quot;;&quot;A1&quot;)",
        f"[{other}$other.A1]",
    )
    return {
        "text.fodt": _FLAT.format(kind="text", body="".join(
            f"<text:p>{_PICTURE.format(at=in_line, href=href)}</text:p>"
            for href in (picture.as_uri(), f"{site}/text.png")
        )),
        "inserted.fodt": _FLAT.format(kind="text", body="".join(
            f"<text:p>{_PICTURE.format(at=in_line, href=href)}</text:p>"
            for href in (text.as_uri(), f"{site}/text.txt")
        )),
        "table.fods": _FLAT.format(kind="spreadsheet", body=(
            '<table:table table:name="Sheet1"><table:shapes>'
            + "".join(
                _PICTURE.format(at=placed, href=href)
                for href in (picture.as_uri(), f"{site}/table.png")
            )
            + "</table:shapes><table:table-column/>"
            + "".join(_CELL.format(formula=formula) for formula in formulas)
            + "</table:table>"
            # The sheet of the other file, as LibreOffice keeps it beside a cell that refers to it.
            + f'<table:table table:name="{other}other"><table:table-source xlink:type="simple"'
            f' xlink:href="{text.as_uri()}" table:table-name="other"'
            ' table:mode="copy-results-only"/><table:table-column/><table:table-row>'
            '<table:table-cell office:value-type="string" office:string-value="kept">'
            "<text:p>kept</text:p></table:table-cell></table:table-row></table:table>"
        )),
        "slide.fodp": _FLAT.format(kind="presentation", body=(
            '<draw:page draw:name="page1">'
            + "".join(
                _PICTURE.format(at=placed, href=href)
                for href in (picture.as_uri(), f"{site}/slide.png")
            )
            + "</draw:page>"
        )),
    }


def _names(legacy: bytes, linked: Path) -> bool:
    """Whether the legacy file *legacy* holds the whole path of the file *linked*.

    As it is written or in UTF-16: the two ways a legacy file keeps a text.  The path as it
    is, or as a link spells it: a space of it as ``%20``.
    """
    spellings = {linked.as_posix(), urllib.parse.quote(linked.as_posix())}
    return any(
        spelling.encode(coding) in legacy
        for spelling in spellings for coding in ("latin-1", "utf-16-le")
    )


def _inserting(doc: bytes) -> bytes:
    """Return the Word file *doc* with each picture it links to made a file that it inserts.

    An ``INCLUDETEXT`` field, which Word writes and LibreOffice does not: the instruction
    of each ``INCLUDEPICTURE`` field is rewritten in place (a Word file keeps its text in
    UTF-16), and so is the kind of the field in the table of the field marks, where 0x13
    begins a field of the kind that follows it (67 a linked picture, 68 an inserted file),
    0x14 parts it and 0x15 ends it.
    """
    old, new = " INCLUDEPICTURE ".encode("utf-16-le"), " INCLUDETEXT    ".encode("utf-16-le")
    return re.sub(rb"\x13\x43(?=\x14.\x15)", b"\x13\x44", doc.replace(old, new), flags=re.DOTALL)


def _folders(kind: str = "convert") -> list[str]:
    """The private folders of the conversions that run in this process, or that one left behind.

    With the *kind* ``version``, those a launcher is asked for its version in.
    """
    return glob.glob(os.path.join(tempfile.gettempdir(), f"kiss-office-{kind}-*"))


def _stand_in(launcher: Path, says: str, ends: str = "exit 0") -> None:
    """Write the program *launcher*, which says *says* for its version and then does *ends*.

    Each time it is asked for its version it notes in the file ``asked`` of its name its
    home, the folder it works in and what it was started with (:func:`_questions`).  Started
    for anything else, it writes what it was started with to ``handed`` and lasts while the
    file ``hold`` is there.  Its environment of the last time is in ``env``.
    """
    launcher.write_text(
        "#!/bin/sh\n"
        'env > "$0.env"\n'
        'case " $* " in *" --version "*)\n'
        '    printf "%s\\0%s\\0%s\\0" "$HOME" "$(pwd -P)" "$*" >> "$0.asked"\n'
        f'    echo "{says}"; {ends};;\n'
        "esac\n"
        'echo "$*" > "$0.handed"\n'
        'while [ -e "$0.hold" ]; do sleep 0.01; done\n',
        encoding="utf-8",
    )
    launcher.chmod(0o755)


def _questions(launcher: Path) -> list[tuple[str, str, str]]:
    """What the stand-in *launcher* noted each time it was asked for its version.

    Its home, the folder it worked in and what it was started with: each ended in the file
    by a NUL, which no path holds.
    """
    noted = Path(f"{launcher}.asked").read_text(encoding="utf-8").split("\0")
    return list(zip(noted[0::3], noted[1::3], noted[2::3], strict=False))


@pytest.fixture
def account(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A daemon whose environment names folders of its account for settings, data and sockets."""
    for name in _ACCOUNT[-4:]:
        monkeypatch.setenv(name, str(tmp_path))


def _told(launcher: Path) -> set[str]:
    """The folders that the stand-in *launcher* was told its account has, when it last ran."""
    lines = Path(f"{launcher}.env").read_text(encoding="utf-8").splitlines()
    told = dict(line.split("=", 1) for line in lines if "=" in line)
    return {told[name] for name in _ACCOUNT}


def _processes() -> list[str]:
    """The command lines of the programs that work in a private folder of this process."""
    mark = os.path.join(tempfile.gettempdir(), "kiss-office-convert-")
    lines = (" ".join(p.info["cmdline"] or []) for p in psutil.process_iter(["cmdline"]))
    return [line for line in lines if mark in line]


def _until(count: int, counted: Callable[[], list[str]], seconds: float = 30.0) -> bool:
    """Whether *counted* gave *count* items within *seconds*, asked every 10 ms."""
    end = time.monotonic() + seconds
    while len(counted()) != count:
        if time.monotonic() > end:
            return False
        time.sleep(0.01)
    return True


def _converted_into(
    results: list[Any], together: threading.Barrier, name: str, data: bytes,
) -> None:
    """Convert *data* once every thread of *together* is here; append the new name, or the error."""
    together.wait(30)
    try:
        results.append(office_convert.convert(name, data)[0])
    except ConvertError as error:
        results.append(error)


def _asked(harness: ExplorerHarness, name: str, data: bytes, request: str) -> dict[str, Any]:
    """Send ``officeConvert`` for *data* to the daemon; return its ``officeConverted``.

    Without what the transport stamps on every event (when it was sent, to whom).
    """
    reply = _request(
        harness,
        {
            "type": "officeConvert", "request": request, "name": name,
            "data": base64.b64encode(data).decode("ascii"),
        },
        "officeConverted",
    )
    return {key: value for key, value in reply.items() if key not in ("ts", "connId")}


async def _order(
    harness: ExplorerHarness, commands: list[dict[str, Any]], kinds: set[str],
) -> list[str]:
    """Send *commands* on one connection at once.

    Returns:
        The *kinds* of events in the order they came.
    """
    async with asyncio.timeout(60), connect(harness.ws_url, ssl=no_verify_ssl()) as ws:
        await ws.send(json.dumps({"type": "auth", "password": ""}))
        while json.loads(await ws.recv()).get("type") != "auth_ok":
            pass
        for command in commands:
            await ws.send(json.dumps(command))
        came: list[str] = []
        while len(came) < len(commands):
            kind = json.loads(await ws.recv()).get("type")
            if kind in kinds:
                came.append(kind)
        return came


@pytest.mark.parametrize("ending", list(_MADE))
def test_every_legacy_ending_becomes_the_format_kiss_office_opens(
    legacy: dict[str, bytes], ending: str,
) -> None:
    new_ending, part, text = _BECOMES[ending]
    name, data = office_convert.convert(f"report.{ending}", legacy[ending])
    assert name == f"report.{new_ending}"
    assert text in _part(data, part)
    assert _folders() == []  # the private folder is gone


def test_the_ending_counts_in_any_case_and_the_stem_is_kept(legacy: dict[str, bytes]) -> None:
    name, data = office_convert.convert("Year end. Final v2.XLS", legacy["xls"])
    assert name == "Year end. Final v2.xlsx"
    assert "CellSentinel9d3b" in _part(data, "xl/sharedStrings.xml")


def test_the_daemon_answers_the_asking_connection_with_the_converted_file(
    harness: ExplorerHarness, legacy: dict[str, bytes],
) -> None:
    reply = _asked(harness, "notes.doc", legacy["doc"], "r-1")
    assert set(reply) == {"type", "request", "name", "data"}
    assert (reply["request"], reply["name"]) == ("r-1", "notes.docx")
    assert "TextSentinel4f2a" in _part(base64.b64decode(reply["data"]), "word/document.xml")


def test_the_daemon_answers_a_refusal_with_its_sentence_and_code(harness: ExplorerHarness) -> None:
    reply = _asked(harness, "notes.txt", b"plain", "r-2")
    assert reply == {
        "type": "officeConverted", "request": "r-2", "code": "invalid",
        "error": "Only .doc, .dot, .xls, .xlt, .ppt, .pps and .pot files are converted.",
    }


def test_a_conversion_does_not_hold_up_the_senders_next_command(
    harness: ExplorerHarness, legacy: dict[str, bytes],
) -> None:
    convert = {
        "type": "officeConvert", "request": "r-3", "name": "deck.ppt",
        "data": base64.b64encode(legacy["ppt"]).decode("ascii"),
    }
    listing = {"type": "listDir", "token": "after"}
    came = harness.run(_order(harness, [convert, listing], {"officeConverted", "dirListing"}))
    assert came == ["dirListing", "officeConverted"]


def test_a_machine_without_libreoffice_says_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("KISS_SOFFICE", str(tmp_path / "no-such-soffice"))
    assert office_convert.find_soffice() is None
    with pytest.raises(ConvertError) as refused:
        office_convert.convert("sheet.XLS", b"anything")
    assert refused.value.code == "no_converter"
    assert refused.value.text == "Opening .xls files needs LibreOffice on this machine."
    assert office_convert.reply("memo.doc", base64.b64encode(b"anything").decode("ascii")) == {
        "error": "Opening .doc files needs LibreOffice on this machine.", "code": "no_converter",
    }


@posix_only("the launcher that stands in for LibreOffice is a shell script")
@pytest.mark.parametrize(
    ("says", "ends", "has", "asked"),
    [
        ("LibreOffice 24.2.7.2 420(Build:2)", "exit 0", "it has 24.2.", 1),
        ("LibreOffice 26.2.7.3 620(Build:3)", "exit 0", "it has 26.2.", 1),
        # No release has this number: it is the line just below the oldest that is let convert.
        ("LibreOffice 26.7.9.9 5c56e20be6e8", "exit 0", "it has 26.7.", 1),
        # No version is read: of another program, of a LibreOffice that ends with an error,
        # of one whose answer is cut where more is printed than is read, and of one whose
        # file is another after its answer than before.
        ("OpenOffice 4.1.15 9813", "exit 0", _NO_VERSION, 2),
        ("LibreOffice 26.8.4.1 5c56e20be6e8", "exit 3", _NO_VERSION, 2),
        ("LibreOffice 26.8.4.1 5c56e20be6e8", _PRINTS_ON, _NO_VERSION, 2),
        ("LibreOffice 26.8.4.1 5c56e20be6e8", _REPLACED, _NO_VERSION, 2),
    ],
    ids=[
        "24.2", "26.2", "26.7", "another program", "ends with an error", "prints on",
        "replaced while asked",
    ],
)
@pytest.mark.usefixtures("account")
def test_a_libreoffice_older_than_26_8_or_of_no_known_version_is_given_no_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, says: str, ends: str, has: str, asked: int,
) -> None:
    """It is refused by what it says of itself: asked once for a version, each time for none."""
    launcher = tmp_path / "soffice"
    _stand_in(launcher, says, ends)
    monkeypatch.setenv("KISS_SOFFICE", str(launcher))
    sentence = f"Opening .doc files needs LibreOffice 26.8 or later on this machine; {has}"
    with pytest.raises(ConvertError) as refused:
        office_convert.convert("memo.DOC", b"anything")
    assert (refused.value.code, refused.value.text) == ("old_converter", sentence)
    assert office_convert.reply("memo.doc", base64.b64encode(b"anything").decode("ascii")) == {
        "error": sentence, "code": "old_converter",
    }
    assert not (tmp_path / "soffice.handed").exists()
    questions = _questions(launcher)
    assert len(questions) == asked
    # Each was put as a conversion is started: in a folder of the question alone, the profile
    # there, which is gone with what was written there.
    for home, folder, started_with in questions:
        assert home.startswith(os.path.join(tempfile.gettempdir(), "kiss-office-version-"))
        assert folder == os.path.realpath(home)
        assert started_with == f"-env:UserInstallation={Path(home, 'profile').as_uri()} --version"
        assert not os.path.exists(home)
    # So was every folder of an account that it was told of.
    assert _told(launcher) == {questions[-1][0]}


@posix_only("the launcher that stands in for LibreOffice is a shell script")
def test_an_answer_that_is_cut_at_its_time_limit_tells_no_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A launcher has the time of its conversion at most; what it leaves running told nothing."""
    launcher = tmp_path / "soffice"
    _stand_in(launcher, "LibreOffice 26.8.4.1 5c56e20be6e8", "sleep 60 & exit 0")
    monkeypatch.setenv("KISS_SOFFICE", str(launcher))
    started = time.monotonic()
    with pytest.raises(ConvertError) as refused:
        office_convert.convert("a.doc", b"anything", timeout=0.5)
    assert refused.value.code == "old_converter" and refused.value.text.endswith(_NO_VERSION)
    assert time.monotonic() - started < 10
    assert not (tmp_path / "soffice.handed").exists()


@posix_only("the launcher that stands in for LibreOffice is a shell script")
def test_the_launcher_of_windows_has_the_one_for_a_command_line_asked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``soffice.exe`` tells who reads it no version: ``soffice.com`` beside it is asked.

    The file then goes to the launcher that was found.  Without ``soffice.com`` (it came
    with LibreOffice 6.3) that launcher is asked itself.  Its ending is in capitals here,
    as Windows spells the ending of a program it finds by its name.
    """
    launcher, console = tmp_path / "soffice.EXE", tmp_path / "soffice.com"
    monkeypatch.setenv("KISS_SOFFICE", str(launcher))
    _stand_in(launcher, "")
    with pytest.raises(ConvertError) as refused:
        office_convert.convert("a.doc", b"anything")
    assert refused.value.code == "old_converter" and refused.value.text.endswith(_NO_VERSION)
    assert len(_questions(launcher)) == 1
    _stand_in(console, "LibreOffice 26.8.4.1 5c56e20be6e8")
    with pytest.raises(ConvertError) as failed:
        office_convert.convert("a.doc", b"anything")
    # Let convert by what soffice.com told, soffice.exe gives no file: it is no LibreOffice.
    assert (failed.value.code, failed.value.text) == ("failed", _FAILED)
    assert (len(_questions(launcher)), len(_questions(console))) == (1, 1)
    assert "input.doc" in Path(f"{launcher}.handed").read_text(encoding="utf-8")
    assert not Path(f"{console}.handed").exists()


@posix_only("the launcher that stands in for LibreOffice is a shell script")
@pytest.mark.usefixtures("account")
def test_a_launcher_that_changes_is_asked_for_its_version_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An update of LibreOffice counts for the daemon that runs, whatever it leaves as it was."""
    launcher, handed = tmp_path / "soffice", tmp_path / "soffice.handed"
    monkeypatch.setenv("KISS_SOFFICE", str(launcher))
    refusals, seen = [], []
    # A build; one written over it an hour later; another file put in that one's place, with
    # the time that one was written.  All of one size, as LibreOffice's launcher is from build
    # to build.
    hour = 3600 * 10**9
    for says, written, over_it in (
        ("LibreOffice 24.2.7.2 420(Build:2)", hour, True),
        ("LibreOffice 26.2.7.3 620(Build:3)", 2 * hour, True),
        ("LibreOffice 27.2.0.3 920(Build:1)", 2 * hour, False),
    ):
        new = launcher if over_it else tmp_path / "another"
        _stand_in(new, says)
        os.utime(new, ns=(written, written))
        if not over_it:
            os.replace(new, launcher)
        seen.append((launcher.stat().st_size, launcher.stat().st_mtime_ns))
        for _ in range(2):
            with pytest.raises(ConvertError) as refused:
                office_convert.convert("a.doc", b"anything")
            refusals.append((refused.value.code, refused.value.text.rpartition("; ")[2]))
    assert seen[0][0] == seen[1][0] and seen[1] == seen[2]
    old = [("old_converter", "it has 24.2.")] * 2 + [("old_converter", "it has 26.2.")] * 2
    # The third, of a later year, is let convert, and gives no file: it is no LibreOffice.
    assert refusals == old + [("failed", _FAILED)] * 2
    assert len(_questions(launcher)) == 3
    assert "input.doc" in handed.read_text(encoding="utf-8")
    # The folder of the conversion was all it was told of the folders of an account.
    convert = os.path.join(tempfile.gettempdir(), "kiss-office-convert-")
    assert [folder.startswith(convert) for folder in _told(launcher)] == [True]


@posix_only("the launcher that stands in for LibreOffice is a shell script")
def test_a_launcher_is_asked_when_the_conversion_has_its_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A conversion that waited for its turn asks the launcher that is there then."""
    launcher, hold = tmp_path / "soffice", tmp_path / "soffice.hold"
    monkeypatch.setenv("KISS_SOFFICE", str(launcher))
    _stand_in(launcher, "LibreOffice 26.8.4.1 5c56e20be6e87f32")
    hold.touch()
    results: list[Any] = []
    together = threading.Barrier(3)
    threads = [
        threading.Thread(
            target=_converted_into, args=(results, together, "a.doc", b"anything"), daemon=True,
        )
        for _ in range(3)
    ]
    for thread in threads:
        thread.start()
    assert _until(2, _processes)  # two are let convert, the third waits for its turn
    _stand_in(tmp_path / "older", "LibreOffice 26.2.7.3 620(Build:3)")
    os.replace(tmp_path / "older", launcher)
    hold.unlink()
    for thread in threads:
        thread.join(30)
    # The two were let convert by 26.8 itself and gave no file; the third found the older one.
    assert sorted((error.code, error.text.rpartition("; ")[2]) for error in results) == (
        [("failed", _FAILED)] * 2 + [("old_converter", "it has 26.2.")]
    )


@posix_only("a program on PATH is found by its bare name and its execute bit")
def test_the_launcher_is_looked_for_in_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """KISS_SOFFICE alone when set; else PATH, the KISS home, the program folders; else none."""
    home, on_path, programs = tmp_path / "home", tmp_path / "bin", tmp_path / "Program Files [x]"
    opt = home / "libreoffice" / "opt"
    for folder in (
        on_path, programs / "LibreOffice" / "program", opt / "libreoffice26.8" / "program",
        opt / "libreoffice7.6" / "program", opt / "libreoffice9" / "program" / "soffice",
    ):
        folder.mkdir(parents=True)
    places = {
        "named": tmp_path / "named-soffice",
        "soffice": on_path / "soffice",
        "libreoffice": on_path / "libreoffice",
        "home": opt / "libreoffice7.6" / "program" / "soffice",
        "older by name": opt / "libreoffice26.8" / "program" / "soffice",
        "windows": programs / "LibreOffice" / "program" / "soffice.exe",
    }
    for place in places.values():
        place.write_text("#!/bin/sh\n")
        place.chmod(0o755)
    monkeypatch.setenv("KISS_HOME", str(home))
    monkeypatch.setenv("PATH", str(on_path))
    monkeypatch.setenv("ProgramFiles", str(programs))
    monkeypatch.delenv("ProgramFiles(x86)", raising=False)
    monkeypatch.setenv("KISS_SOFFICE", str(places["named"]))
    assert office_convert.find_soffice() == str(places["named"])
    monkeypatch.delenv("KISS_SOFFICE")
    assert office_convert.find_soffice() == str(places["soffice"])
    places["soffice"].unlink()
    assert office_convert.find_soffice() == str(places["libreoffice"])
    places["libreoffice"].unlink()
    # In the KISS home: the folder named soffice is passed over, the last version by name taken.
    assert office_convert.find_soffice() == str(places["home"])
    places["home"].unlink()
    assert office_convert.find_soffice() == str(places["older by name"])
    places["older by name"].unlink()
    found = office_convert.find_soffice()
    if found != str(places["windows"]):  # a LibreOffice of the machine, in /opt or /usr/lib
        assert found is not None and not found.startswith(str(tmp_path))
    places["windows"].unlink()
    found = office_convert.find_soffice()
    assert found is None or not found.startswith(str(tmp_path))


@posix_only("the launcher is reached through a symbolic link")
def test_a_launcher_named_relative_to_the_daemons_folder_is_started(
    soffice: str, legacy: dict[str, bytes], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """LibreOffice works in the private folder: its launcher's relative name is not read there."""
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin" / "soffice").symlink_to(soffice)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("KISS_SOFFICE", os.path.join("bin", "soffice"))
    assert office_convert.find_soffice() == str(tmp_path / "bin" / "soffice")
    assert office_convert.convert("a.doc", legacy["doc"])[0] == "a.docx"
    monkeypatch.delenv("KISS_SOFFICE")
    monkeypatch.setenv("PATH", "bin" + os.pathsep + os.environ["PATH"])
    assert office_convert.find_soffice() == str(tmp_path / "bin" / "soffice")
    assert office_convert.convert("b.xls", legacy["xls"])[0] == "b.xlsx"


def test_a_file_that_is_not_what_its_name_says_fails(legacy: dict[str, bytes]) -> None:
    """The filter of the ending is forced: LibreOffice does not guess what else the file may be."""
    _, modern = office_convert.convert("a.doc", legacy["doc"])
    for data in (os.urandom(4000), modern, legacy["xls"]):
        with pytest.raises(ConvertError) as refused:
            office_convert.convert("a.doc", data)
        assert (refused.value.code, refused.value.text) == ("failed", _FAILED)
    assert _folders() == []


def test_what_a_file_links_to_is_neither_read_nor_asked_for(
    soffice: str, web: _Web, tmp_path: Path,
) -> None:
    """A conversion gives back the file that it was sent, converted, and nothing else.

    Not a text or a picture of this machine and not a page of the web, however the file
    links to them: by a picture and by an inserted file (a text), by a picture, a cell of
    another file, a web service and a DDE link (a table), by pictures (a slide).  Each
    legacy file names the file of this machine by its whole path, which leads to it from
    the folder of the conversion too.  A link that was followed would leave the text in
    the result, a part there that is no markup (a picture), or a request at the web
    server.  For the inserted file that is shown: a LibreOffice that is let follow links,
    and reads them where it does (in an OpenDocument text), puts the text of this machine
    into its result and asks the web server; the conversion refuses that text under the
    name of a Word file, whose reader alone it uses.  For a table, a slide and a picture
    nothing here shows that a followed link would be seen.
    """
    text, picture = tmp_path / "secret.txt", tmp_path / "secret.png"
    text.write_text(_SECRET, encoding="utf-8")
    picture.write_bytes(_PNG)
    sources = _linking(text, picture, f"http://127.0.0.1:{web.server_port}")
    for name, source in sources.items():
        (tmp_path / name).write_text(source, encoding="utf-8")
    with ThreadPoolExecutor(len(sources)) as pool:
        doc, inserted, xls, ppt = pool.map(
            partial(_written, soffice), [tmp_path / name for name in sources],
            ("doc:MS Word 97", "doc:MS Word 97", "xls:MS Excel 97", "ppt:MS PowerPoint 97"),
            [_WHOLE] * len(sources),
        )
    inserts = tmp_path / "inserts.doc"
    inserts.write_bytes(_inserting(inserted.read_bytes()))
    # Each legacy file, with the files of this machine that it names by their whole path.
    probes = {doc: [picture], inserts: [text], xls: [picture, text], ppt: [picture]}
    results = {}
    for probe, linked_to in probes.items():
        legacy_file = probe.read_bytes()
        assert [path.name for path in linked_to if not _names(legacy_file, path)] == [], probe.name
        _, results[probe] = office_convert.convert(probe.name, legacy_file)
        with zipfile.ZipFile(io.BytesIO(results[probe])) as parts:
            told = [
                name for name in parts.namelist()
                if not name.endswith((".xml", ".rels")) or _SECRET.encode() in parts.read(name)
            ]
        assert (told, web.asked) == ([], []), probe.name
    # The cell of the other file is no dead link either: the new table still names that file.
    other = _part(results[xls], "xl/externalLinks/_rels/externalLink1.xml.rels")
    assert f'{tmp_path.name}/{text.name}" TargetMode="External"' in other
    # What LibreOffice reads out of the Word file that inserts: two sections that are linked.
    linked = _written(soffice, inserts, "fodt")
    assert linked.read_text(encoding="utf-8").count("<text:section-source ") == 2
    with pytest.raises(ConvertError) as refused:
        office_convert.convert("inserts.doc", linked.read_bytes())
    assert (refused.value.code, web.asked) == ("failed", [])
    let = _written(soffice, linked, "docx", _LET.format(folder=tmp_path.as_uri()))
    followed = _part(let.read_bytes(), "word/document.xml")
    if _SECRET not in followed or "GET /text.txt" not in web.asked:
        pytest.skip("this LibreOffice follows no link even where it is let: nothing is shown here")


def test_a_conversion_is_killed_at_its_time_limit(legacy: dict[str, bytes]) -> None:
    started = time.monotonic()
    with pytest.raises(ConvertError) as refused:
        office_convert.convert("a.doc", legacy["doc"], timeout=0.05)
    too_long = ("failed", "Converting this file took too long.")
    assert (refused.value.code, refused.value.text) == too_long
    assert time.monotonic() - started < 10
    assert _folders() == []
    assert _until(0, _processes, 10), _processes()  # LibreOffice died with its launcher


def test_a_launcher_that_cannot_be_started_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    not_a_program = tmp_path / "soffice"
    not_a_program.write_text("no program")
    monkeypatch.setenv("KISS_SOFFICE", str(not_a_program))
    with pytest.raises(ConvertError) as refused:
        office_convert.convert("a.doc", b"anything")
    assert (refused.value.code, refused.value.text) == ("failed", _FAILED)
    assert isinstance(refused.value.__cause__, OSError)
    assert _folders() == _folders("version") == []


def test_two_run_at_once_four_wait_and_the_rest_are_refused(legacy: dict[str, bytes]) -> None:
    results: list[Any] = []
    together = threading.Barrier(12)
    threads = [
        threading.Thread(
            target=_converted_into, args=(results, together, "a.doc", legacy["doc"]), daemon=True,
        )
        for _ in range(12)
    ]
    for thread in threads:
        thread.start()
    most = 0
    while any(thread.is_alive() for thread in threads):
        most = max(most, len(_folders()))
        time.sleep(0.01)
    refused = [result for result in results if isinstance(result, ConvertError)]
    assert len(results) == 12 and most == 2
    # Six were let in at once.  A seventh is only let in when one of those was done
    # before it asked, which the barrier makes a matter of milliseconds against a second.
    assert 1 <= len(refused) <= 6
    assert {(error.code, error.text) for error in refused} == {("failed", _BUSY)}
    assert [result for result in results if not isinstance(result, ConvertError)] == (
        ["a.docx"] * (12 - len(refused))
    )


def test_a_conversion_that_waits_past_its_limit_for_its_turn_is_refused(
    legacy: dict[str, bytes],
) -> None:
    results: list[Any] = []
    together = threading.Barrier(2)
    threads = [
        threading.Thread(
            target=_converted_into, args=(results, together, "b.xls", legacy["xls"]), daemon=True,
        )
        for _ in range(2)
    ]
    for thread in threads:
        thread.start()
    assert _until(2, _folders)  # both run
    with pytest.raises(ConvertError) as refused:
        office_convert.convert("a.doc", legacy["doc"], timeout=0.05)
    assert (refused.value.code, refused.value.text) == ("failed", _BUSY)
    for thread in threads:
        thread.join(120)
    assert results == ["b.xlsx", "b.xlsx"]


def test_a_file_beyond_the_limit_is_refused_before_it_is_read() -> None:
    too_large = {
        "error": "This file is too large to convert (the limit is 24 MiB).", "code": "too_large",
    }
    with pytest.raises(ConvertError) as refused:
        office_convert.convert("a.doc", bytes(office_convert.MAX_BYTES + 1))
    assert {"error": refused.value.text, "code": refused.value.code} == too_large
    # In base64: refused by its length, before the characters are looked at ("!" is none of base64).
    beyond = "!" * (office_convert.MAX_BYTES // 3 * 4 + 16)
    assert office_convert.reply("a.doc", beyond) == too_large


def test_fields_that_are_not_a_name_and_base64_are_refused() -> None:
    invalid = {
        "error": "Only .doc, .dot, .xls, .xlt, .ppt, .pps and .pot files are converted.",
        "code": "invalid",
    }
    assert office_convert.reply(7, "QUJD") == invalid
    assert office_convert.reply("a.doc", ["QUJD"]) == invalid
    assert office_convert.reply("doc", "QUJD") == invalid  # an ending needs its dot
    assert office_convert.reply("a.doc", "not base64!") == {
        "error": "The file did not arrive whole.", "code": "invalid",
    }
