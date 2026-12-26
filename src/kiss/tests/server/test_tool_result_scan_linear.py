# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end regression tests: scanning a tool result for image paths
must run in time linear in the result size.

On 2026-09-12 a sub-agent ``Read`` ``media/vosk.js`` — a 5.8 MB file
whose single line holds one 5.77-million-character base64 token.  The
original ``_IMAGE_PATH_RE`` tried a match at EVERY offset of that token
and backtracked to the token's end each time (quadratic: 80k chars
already took 38 s), so ``_collect_result_images`` would have needed
days.  Python's ``re`` never releases the GIL, so the whole ``kiss-web``
process froze: no log line, no websocket traffic, no new tasks, one
core at 100% for 83 minutes until the process was SIGKILLed.

The tests here drive the real scanner and the real ``JsonPrinter``
with a payload shaped like that file.  Every scan of a giant token runs
in a child interpreter with a hard timeout, because a GIL-holding regex
cannot be interrupted from inside the same interpreter: a regression to
super-linear behaviour fails the test instead of freezing pytest.
"""

import base64
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any

from kiss.tests.conftest import source_pinned_env

_VOSK_JS = (
    Path(__file__).resolve().parents[2] / "webapp" / "media" / "vosk.js"
)

# The scan must finish far below this on any machine; the quadratic
# scanner needs hours for the same input.
_MAX_SCAN_SECONDS = 10.0

_CHILD_PRELUDE = (
    "import json, time\n"
    "from kiss.server.json_printer import JsonPrinter, _extract_image_path_candidates\n"
    "from kiss.tests.server.test_tool_result_scan_linear import _giant_token_payload\n"
)


def _giant_token_payload(chars: int) -> str:
    """Return JS-like text with one *chars*-long base64 token in quotes.

    Mirrors the shape of ``vosk.js``: a minified bundle that embeds a
    web-worker as a base64 string literal, so the token contains no
    whitespace, quote, or punctuation that would end a path token.
    """
    token = base64.b64encode(os.urandom(chars)).decode("ascii")[:chars]
    return 'var worker_code = "' + token + '";\nexport default worker_code;\n'


def _run_in_child(body: str) -> Any:
    """Run *body* in a child interpreter with a 120 s hard timeout.

    Args:
        body: Python statements (after the module's imports) that end by
            printing one JSON value on stdout.

    Returns:
        The JSON value the child printed.
    """
    proc = subprocess.run(
        [sys.executable, "-c", _CHILD_PRELUDE + textwrap.dedent(body)],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
        env=source_pinned_env(),
    )
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout)


def test_giant_token_scan_is_fast():
    """A 2 M-char unbroken token is scanned in well under a second."""
    found, seconds = _run_in_child("""
        text = _giant_token_payload(2_000_000)
        t0 = time.process_time()
        found = _extract_image_path_candidates(text)
        print(json.dumps([found, time.process_time() - t0]))
    """)
    assert found == []
    assert seconds < _MAX_SCAN_SECONDS


def test_scan_time_grows_linearly_not_quadratically():
    """Doubling the token length must not quadruple the scan time.

    The measurement uses a token long enough (400k chars, ~1 s under
    the old regex per 40k, i.e. minutes here) that quadratic behaviour
    is unmistakable, while a linear scanner finishes both in
    milliseconds.  Each size is timed in CPU seconds, best of three, so
    a scheduler pause of the child does not count.
    """
    t_small, t_large = _run_in_child("""
        def best_cpu_seconds(text):
            samples = []
            for _ in range(3):
                t0 = time.process_time()
                _extract_image_path_candidates(text)
                samples.append(time.process_time() - t0)
            return min(samples)
        print(json.dumps([
            best_cpu_seconds(_giant_token_payload(200_000)),
            best_cpu_seconds(_giant_token_payload(400_000)),
        ]))
    """)
    assert t_large < _MAX_SCAN_SECONDS
    # Allow generous jitter for tiny timings; quadratic would be ~4x.
    assert t_large < max(3.0 * t_small, 0.5)


def test_image_paths_still_found_next_to_giant_token(tmp_path):
    """Linear scanning keeps the real detections intact.

    A fresh PNG named before and after the giant token, in quoted and
    bare form, is still embedded on the ``tool_result`` event.
    """
    shot = tmp_path / "shot.png"
    shot.write_bytes(
        base64.b64decode(
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGNg"
            "YGBgAAAABQABh6FO1AAAAABJRU5ErkJggg=="
        )
    )
    spaced = tmp_path / "a b.png"
    spaced.write_bytes(shot.read_bytes())
    paths, seconds = _run_in_child(f"""
        content = (
            'Saved "' + {str(spaced)!r} + '" then\\n'
            + _giant_token_payload(1_000_000)
            + '\\nalso wrote ' + {str(shot)!r} + '.\\n'
        )
        printer = JsonPrinter()
        printer._thread_local.task_id = "test-scan-linear-embed"
        printer.start_recording()
        t0 = time.process_time()
        printer.print("Bash", type="tool_call", tool_input={{"command": "cat x"}})
        import os
        for made in ({str(spaced)!r}, {str(shot)!r}):  # during the call, however late it began
            os.utime(made)
        printer.print(
            content, type="tool_result", tool_name="Bash",
            tool_input={{"command": "cat x"}}, is_error=False,
        )
        seconds = time.process_time() - t0
        events = [e for e in printer.stop_recording() if e["type"] == "tool_result"]
        assert len(events) == 1, events
        print(json.dumps([[img["path"] for img in events[0]["images"]], seconds]))
    """)
    assert seconds < _MAX_SCAN_SECONDS
    assert paths == [str(spaced), str(shot)]


def test_real_vosk_js_tool_result_does_not_hang():
    """Emitting a ``tool_result`` for the real ``vosk.js`` completes."""
    assert _VOSK_JS.is_file(), f"fixture missing: {_VOSK_JS}"
    has_images, seconds = _run_in_child(f"""
        text = open({str(_VOSK_JS)!r}, encoding='utf-8').read()
        assert max(len(line) for line in text.split('\\n')) > 1_000_000
        p = JsonPrinter()
        p._thread_local.task_id = 'vosk-scan'
        p.start_recording()
        t0 = time.process_time()
        p.print('Read', type='tool_call', tool_input={{'file_path': 'vosk.js'}})
        p.print(text, type='tool_result', tool_name='Read',
                tool_input={{'file_path': 'vosk.js'}}, is_error=False)
        seconds = time.process_time() - t0
        events = [e for e in p.stop_recording() if e['type'] == 'tool_result']
        assert len(events) == 1, events
        print(json.dumps(['images' in events[0], seconds]))
    """)
    assert has_images is False
    assert seconds < _MAX_SCAN_SECONDS
