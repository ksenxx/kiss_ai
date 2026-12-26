# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""A registered machine tells this daemon's pages which brand is installed on it.

Two real daemons: this process's, the brand of the checkout, and "box",
a second one in its own process run from a re-branded copy of the
package (:mod:`kiss.tests.branded_package`) whose two welcome logos are
replaced as well.  The welcome screen of a chat whose tasks run on
"box" greets with the brand of "box" (``media/main.js``,
``paintWelcomeBrand``), which the page learns here: the name and the
tagline from the machine's row of the ``machines`` report, the two
pictures with ``getBrandLogos``.
"""

from __future__ import annotations

import asyncio
import base64
import json
import re
import shutil
import tempfile
from pathlib import Path

from kiss.core.brand import BRAND, PRODUCT_NAME
from kiss.server import machine_brand, web_server
from kiss.server.helpers import MEDIA_DIR
from kiss.tests import remote_daemon
from kiss.tests.branded_package import BRAND_ICON_PNG, SEAMLESS_LOOP, make_branded_package
from kiss.tests.server.test_remote_tabs import RemoteTabsHarness

DARK_LOGO_PNG = BRAND_ICON_PNG + b"dark"
"""The branded copy's dark logo: other bytes than its light one."""


def _data_url(png: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


class TestMachineBrand(RemoteTabsHarness):
    """The ``machines`` report and ``getBrandLogos`` carry each machine's own brand."""

    async def asyncSetUp(self) -> None:
        root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, root, ignore_errors=True)
        src = make_branded_package(root)
        self.box_media = src / "kiss" / "webapp" / "media"
        (self.box_media / "welcome-logo.png").write_bytes(BRAND_ICON_PNG)
        (self.box_media / "welcome-logo-dark.png").write_bytes(DARK_LOGO_PNG)
        # The daemon's entry point is a test module, which the copy leaves out.
        (src / "kiss" / "tests").mkdir()
        (src / "kiss" / "tests" / "__init__.py").write_text("", encoding="utf-8")
        shutil.copy(remote_daemon.__file__, src / "kiss" / "tests" / "remote_daemon.py")
        self.remote_env = {"PYTHONPATH": str(src)}
        await super().asyncSetUp()

    async def _box(self) -> dict[str, object]:
        """The row of "box" in a fresh ``machines`` report: the one that echoes the ``generation``.

        Not the first ``machines`` frame: the daemon's registry watch
        pushes one of its own for the set-up's ``add`` (it echoes no
        generation), which says how "box" answered when the watch
        pinged it.  A test that had stopped "box" or replaced its logo
        since took that push for its report: "box" was still reachable
        in it, and its logo the old one.
        """
        report = await self._ask(
            {"type": "getMachines", "refresh": True, "generation": 1}, "machines",
        )
        while report.get("generation") != 1:
            report = await self._until("machines")
        row: dict[str, object] = next(m for m in report["machines"] if m["name"] == "box")
        return row

    async def test_a_machine_names_its_brand_and_serves_its_logos(self) -> None:
        own = machine_brand.brand_info()
        self.assertEqual(
            {k: own[k] for k in ("productName", "tagline")},
            {"productName": PRODUCT_NAME, "tagline": BRAND["tagline"]},
        )
        # The page is told the version of its own logos, to compare a machine's with.
        served = re.search(r"window\.__BRAND__ = (\{.*?\});</script>", web_server._build_html())
        assert served is not None
        self.assertEqual(json.loads(served.group(1))["logos"], own["logos"])

        box = await self._box()
        self.assertEqual(box["status"], "reachable")
        brand = box["brand"]
        assert isinstance(brand, dict)
        self.assertEqual(
            {k: brand[k] for k in ("productName", "tagline")},
            {"productName": "Seamless Loop", "tagline": SEAMLESS_LOOP["tagline"]},
        )
        self.assertNotEqual(brand["logos"], own["logos"], "other pictures, another version")

        # The pictures of "box" come from "box".
        logos = await self._ask({"type": "getBrandLogos", "machine": "box"}, "brandLogos")
        self.assertEqual(
            logos,
            {
                "type": "brandLogos", "machine": "box",
                "logo": _data_url(BRAND_ICON_PNG), "logoDark": _data_url(DARK_LOGO_PNG),
                # The version of these very pictures, which the page keeps them as.
                "digest": brand["logos"],
            },
        )
        # Asked without a machine, a daemon answers with its own.
        mine = await self._ask({"type": "getBrandLogos"}, "brandLogos")
        self.assertEqual(
            mine,
            {
                "type": "brandLogos",
                "logo": _data_url((MEDIA_DIR / "welcome-logo.png").read_bytes()),
                "logoDark": _data_url((MEDIA_DIR / "welcome-logo-dark.png").read_bytes()),
                "digest": own["logos"],
            },
        )

        # An installer replaces a brand's files under the running daemon:
        # the version follows, so a page fetches the new pictures.
        (self.box_media / "welcome-logo.png").write_bytes(DARK_LOGO_PNG + b"er")
        replaced = (await self._box())["brand"]
        assert isinstance(replaced, dict)
        self.assertNotEqual(replaced["logos"], brand["logos"])
        self.assertEqual(replaced["productName"], "Seamless Loop")

    async def test_a_machine_that_is_down_names_no_brand_and_refuses_its_logos(self) -> None:
        await asyncio.to_thread(self.remote.stop)
        box = await self._box()
        self.assertEqual(box["status"], "unreachable")
        self.assertNotIn("brand", box)
        logos = await self._ask({"type": "getBrandLogos", "machine": "box"}, "brandLogos")
        self.assertEqual(logos["machine"], "box")
        self.assertTrue(logos["error"])
        self.assertNotIn("logo", logos)
