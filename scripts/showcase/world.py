# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The made-up world every area of the showcase draws its data from.

One person, Maya, leads a small team that runs an online store.  She
uses KISS Sorcar for the store's code (the ``storefront`` repository),
for the team's work (an offsite in Lisbon, invoices, support) and for
her own errands.  Nothing here is anybody's real data.

The data modules (``data_<area>.py``) import these names instead of
repeating them, so the sidebar, the transcript and the side panels tell
one story.
"""

from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

# The page's clock and time zone while the showcase is rendered: a
# Tuesday morning, so "Today", "Yesterday" and "next run" read naturally.
TIMEZONE = "America/Los_Angeles"
NOW = datetime(2026, 12, 1, 10, 24, tzinfo=ZoneInfo(TIMEZONE))
NOW_MS = int(NOW.timestamp() * 1000)

USER = "maya"
HOME = f"/Users/{USER}"
MACHINE = "Mayas-MacBook-Pro"

# Other computers registered with Maya's daemon: (name, address, what it is).
MACHINES = (
    ("studio-gpu", "maya@studio-gpu.local", "Linux workstation with two GPUs"),
    ("office-mini", "maya@office-mini.local", "Mac mini at the office"),
    ("cloud-builder", "maya@203.0.113.24", "cloud VM that runs the builds"),
)

# The store's repository: the working directory of the developer tasks.
STOREFRONT = f"{HOME}/work/storefront"
OFFSITE = f"{HOME}/Documents/offsite-2027"
FINANCE = f"{HOME}/Documents/finance"
WORK_DIRS = (STOREFRONT, OFFSITE, FINANCE, HOME)

# Projects of the Chats sidebar: (id, name, default working directory).
PROJECTS = (
    ("p-storefront", "Storefront", STOREFRONT),
    ("p-offsite", "Team offsite", OFFSITE),
    ("p-finance", "Finance and admin", FINANCE),
)

# Models named in the transcripts and the side panels: all are entries
# of src/kiss/core/models/MODEL_INFO.json.
MODEL = "claude-fable-5-2"
ROUTER = "bestrouter"
REVIEW_MODEL = "gpt-6-astra"
FAST_MODEL = "gemini-3.8-flash"

# The task Maya types on the welcome page: a general task that is split
# among parallel sub-agents and researched in the browser.
OFFSITE_TASK = (
    "Plan a 3-day team offsite in Lisbon for 12 people, March 9 to 13: compare "
    "flights from SFO and JFK, shortlist three hotels near Alfama under $220 a "
    "night, and build the budget as a spreadsheet."
)
OFFSITE_FOLLOWUP = (
    "Email the shortlist to the team, hold the top hotel for 48 hours, and "
    "watch the SFO fare until it drops under $780."
)
# The ids the daemon gives that task and its chat when it is submitted.
OFFSITE_TASK_ID = 4232
OFFSITE_CHAT_ID = "c0ffee5a11e04b0f9d2a6c1e7b3f4232"
# The hotel search its sub-agent opens, and the Browser tab shows.
STAYS_URL = (
    "https://stays.example.com/lisbon/alfama"
    "?checkin=2027-03-09&checkout=2027-03-13&rooms=12&max=220"
)
# The card issuer's page that asks for a texted code before the docks are paid
# for: the page an agent shows Maya, live, in the Browser tab.
BANK_URL = "https://secure.examplebank.com/card-check?payment=4821-31998"

# The developer task whose chat is opened from the sidebar.  The flaky
# test: a coupon that expires "today" is compared with the wall clock,
# so the test fails when it runs just before midnight UTC.
CHECKOUT_TASK = "Fix the flaky checkout test and open a pull request"
CHECKOUT_TEST = "tests/checkout/test_coupons.py::test_coupon_valid_on_its_last_day"
CHECKOUT_FILE = "storefront/checkout/coupons.py"
CHECKOUT_BRANCH = "fix/coupon-last-day"
CHECKOUT_COMMIT = "Keep a coupon valid through its last day and take the time as an argument"
CHECKOUT_PR = 517
# The ids of that task and its chat in the Chats sidebar and in the
# stored transcript.
CHECKOUT_TASK_ID = 4217
CHECKOUT_CHAT_ID = "5ca1ab1e7e574c0da11ce0ffee004217"
