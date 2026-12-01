# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Turn the film's frames into the files people open: a GIF and an MP4.

Both are made by ``ffmpeg`` from the PNG frames that ``stage.Film``
photographed (``00000.png``, ``00001.png`` and so on).
"""

from __future__ import annotations

import subprocess
from pathlib import Path

from showcase import stage

# The GIF shows every other frame of the film: half the bytes, and a
# pointer still reads as moving.
GIF_FPS = stage.FPS // 2
# It is ``{width}`` pixels wide whatever the frames' size.  It has one
# palette of 256 colours for the whole film and no dithering: the
# interface is flat colour, which dithering would only speckle.  A frame
# stores the rectangle that changed since the frame before, so a still
# picture with a moving pointer costs a few hundred bytes a frame.
GIF_FILTER = (
    f"fps={GIF_FPS},"
    "scale={width}:-1:flags=lanczos,split[film][sample];"
    "[sample]palettegen=stats_mode=full[palette];"
    "[film][palette]paletteuse=dither=none:diff_mode=rectangle"
)


def ffmpeg(frames_dir: Path, *output_args: str) -> None:
    """Run ``ffmpeg`` over the frames in ``frames_dir`` at the film's speed.

    Args:
        frames_dir: Folder of the film's frames.
        output_args: The arguments after the input: filters, codec, output file.

    Raises:
        subprocess.CalledProcessError: ``ffmpeg`` failed; its message is printed.
    """
    frames = ["-framerate", str(stage.FPS), "-i", str(frames_dir / "%05d.png")]
    subprocess.run(["ffmpeg", "-v", "error", "-y", *frames, *output_args], check=True)


def gif(frames_dir: Path, out: Path, width: int) -> None:
    """Write the film as an endlessly looping GIF, ``width`` pixels wide, to ``out``."""
    ffmpeg(frames_dir, "-filter_complex", GIF_FILTER.format(width=width), "-loop", "0", str(out))


def mp4(frames_dir: Path, out: Path) -> None:
    """Write the film as an H.264 video that every browser plays to ``out``.

    Its pixel format takes even sizes only: frames of an odd width or
    height (a fractional ``--scale``) lose their last column or row.
    """
    ffmpeg(
        frames_dir,
        *("-vf", "crop=trunc(iw/2)*2:trunc(ih/2)*2"),
        *("-c:v", "libx264", "-preset", "slow", "-crf", "20"),
        *("-pix_fmt", "yuv420p", "-movflags", "+faststart"),
        str(out),
    )
