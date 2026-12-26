# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Manual example: log in to Gmail using the zero-JS-injection WebUseTool.

Run it by hand with the account in ``KISS_GMAIL_ADDRESS`` and
``KISS_GMAIL_PASSWORD``.  The browser profile lives in a temporary folder
deleted when the run ends, never the user's own ``~/.kiss`` profile.  Only
the step names and the final URL are printed, not the (private) pages; a
screenshot of the result is saved only to the path in
``KISS_GMAIL_SCREENSHOT``, when that is set.
"""

import os
import re
import sys
import tempfile
import time
from pathlib import Path

from kiss.agents.sorcar.web_use_tool import WebUseTool


def find_id(tree: str, pattern: str) -> int:
    match = re.search(pattern, tree)
    assert match, f"Pattern not found on the page: {pattern}"
    return int(match.group(1))


def step(title: str) -> None:
    print("=" * 70)
    print(title)
    print("=" * 70)


def log_in(web: WebUseTool, address: str, password: str) -> None:
    step("Step 1: Navigate to Gmail")
    tree = web.go_to_url("https://mail.google.com")
    if "Choose an account" in tree:
        step("Step 2: Select account from account chooser")
        acct_id = find_id(tree, rf"\[(\d+)\].*link.*{re.escape(address.split('@')[0])}")
        web.click(acct_id)
        time.sleep(2)
        tree = web.get_page_content()
    elif "textbox" in tree and ("Email" in tree or "phone" in tree):
        step("Step 2: Enter email address")
        email_id = find_id(tree, r"\[(\d+)\].*textbox")
        web.type_text(email_id, address, press_enter=True)
        time.sleep(3)
        tree = web.get_page_content()
    if "textbox" in tree and ("assword" in tree or "Enter your password" in tree):
        step("Step 3: Enter password")
        pw_id = find_id(tree, r"\[(\d+)\].*textbox")
        web.type_text(pw_id, password, press_enter=True)
        time.sleep(5)
    screenshot = os.environ.get("KISS_GMAIL_SCREENSHOT", "")
    if screenshot:
        step("Step 4: Screenshot")
        print(web.screenshot(str(Path(screenshot).expanduser())))
    url = web._page.url if web._page else "unknown"
    if "mail.google.com" in url and "inbox" in url.lower():
        print("SUCCESS - Logged into Gmail inbox!")
    elif "mail.google.com/mail" in url:
        print("SUCCESS - Reached Gmail!")
    else:
        print(f"Current URL: {url}")
        print("Login may have hit CAPTCHA or other verification.")


def main() -> None:
    address = os.environ.get("KISS_GMAIL_ADDRESS", "")
    password = os.environ.get("KISS_GMAIL_PASSWORD", "")
    if not address or not password:
        sys.exit("Set KISS_GMAIL_ADDRESS and KISS_GMAIL_PASSWORD to run this example.")
    with tempfile.TemporaryDirectory(prefix="kiss-gmail-") as run_dir:
        web = WebUseTool(user_data_dir=str(Path(run_dir) / "profile"))
        try:
            log_in(web, address, password)
        finally:
            web.close()  # before the signed-in profile is deleted


if __name__ == "__main__":
    main()
