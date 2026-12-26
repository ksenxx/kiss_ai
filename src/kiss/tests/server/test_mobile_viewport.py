# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Integration tests: the chat page fits mobile screens horizontally.

The viewport meta value is substituted by ``kiss.server.web_server``
itself (the ``{{VIEWPORT}}`` placeholder), so this test's dependency
closure is server-only; the file moved here from tests/webapp.
"""

import re


def test_viewport_meta_has_device_width_and_max_scale() -> None:
    """The viewport meta must set width=device-width and maximum-scale=1."""
    from kiss.server.web_server import _build_html

    meta = re.search(r'<meta\s+name="viewport"\s+content="([^"]+)"', _build_html())
    assert meta, "viewport meta tag not found"
    directives = dict(
        (key.strip(), value.strip())
        for key, _, value in (part.partition("=") for part in meta.group(1).split(","))
    )
    assert directives.get("width") == "device-width", directives
    assert float(directives.get("maximum-scale", "nan")) == 1.0, directives
