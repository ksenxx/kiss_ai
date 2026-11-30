# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The picture a streamed browser frame carries, for the Browser tab's tests."""

from __future__ import annotations

import base64
import io
from typing import Any

from PIL import Image


def picture(frame: dict[str, Any]) -> Image.Image:
    """Decode the picture of *frame*.

    Args:
        frame: A ``browserFrame`` event, or the result of a DevTools
            screenshot: its ``data`` is the picture in base64.

    Returns:
        The picture; its ``size`` is (width, height) in pixels.
    """
    return Image.open(io.BytesIO(base64.b64decode(frame["data"])))
