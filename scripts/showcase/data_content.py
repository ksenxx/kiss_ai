# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Made-up data of the showcase's ``content`` area.

The ``storefront`` repository (its files and its commit history, which
ends in the fix of ``world.CHECKOUT_TASK``), the web page of the Browser tab and the shell
session of the Terminal tab.  ``build`` returns what
``daemon_content.js`` answers the Explorer, Source Control, editor,
Browser and Terminal commands from.

The repository is described once, as it is checked out
(``_HEAD_TREE``).  Every commit of ``HISTORY`` lists the
snippets it changed; undoing them from the newest commit back gives the
files of every older commit, so each diff the page can ask for is real.
"""

from __future__ import annotations

import base64
import hashlib
import re
from datetime import timedelta
from pathlib import Path, PurePosixPath
from typing import Any, NamedTuple

from playwright.sync_api import Browser
from showcase import world

WEB_DIR = Path(__file__).parent / "web"
TEST_FILE = world.CHECKOUT_TEST.partition("::")[0]

# The Browser tab's pages: file name under web/ -> the address the tab shows.
BROWSER_URLS = {
    "stays": world.STAYS_URL,
    "bank": world.BANK_URL,
    "admin": world.ADMIN_URL,
}
# The pages the tab shows as one picture (``render_browser_frames``); the bank's
# page and the admin are live ones, whose pictures ``remote_browser.RemotePage`` streams.
STILLS = ("stays",)


def _file(text: str) -> str:
    """The content of a made-up file, written below with a leading line break."""
    return text.removeprefix("\n")


_CHANGELOG_280 = """## 2.8.0 (2026-11-30)

- Orders ship free from $150.00 after discounts.
- The confirmation e-mail shows the discount line.
- One product is capped at 20 units per order.
- Refunds above the charged amount are refused.
- CI runs the suite nightly, a few minutes before midnight UTC.

"""
_CHANGELOG_270 = """## 2.7.0 (2026-11-23)

- Search folds common synonyms: "beans" finds the coffee.
- Webhook signatures are compared in constant time.

"""
_CHANGELOG_260 = """## 2.6.0 (2026-11-09)

- Coupons: a percentage off the subtotal, valid through a last day.
"""
_CI_SCHEDULE = """  schedule:
    # Nightly, a few minutes before midnight UTC.
    - cron: "55 23 * * *"
"""
_PRICING_LINK = "\nThe rules, with a worked example, are in [docs/pricing.md](docs/pricing.md).\n"

_PRICING_MD = _file(r'''
# Pricing rules

How the checkout turns a cart into an order total. The code is in `storefront/checkout`;
every rule below has a test in `tests/checkout`.

## Order of operations

| Step | Rule | Module |
| --- | --- | --- |
| 1. Subtotal | The sum of price times quantity over the cart lines | `cart.py` |
| 2. Coupon | A percentage off the subtotal | `coupons.py` |
| 3. Shipping | $6.00 flat, free when the discounted subtotal is $150.00 or more | `totals.py` |
| 4. Tax | 8.5% of the discounted subtotal; shipping is not taxed | `taxes.py` |

Amounts are `Decimal` dollars. Each step rounds to cents once, halves up.

## Worked example

A pour-over kettle ($64.00), a ceramic dripper ($28.00) and two bags of house blend
($16.50 each), with the coupon `WINTER15`:

| Line | Amount |
| --- | ---: |
| Subtotal | $125.00 |
| Coupon WINTER15, 15% off | -$18.75 |
| Shipping | $6.00 |
| Tax, 8.5% of $106.25 | $9.03 |
| **Total** | **$121.28** |

`tests/checkout/test_totals.py` checks these numbers.

## Coupons

- A coupon has a code, a percentage, a last day and an optional minimum subtotal.
- It is valid through the end of its last day **on the store's calendar**
  (`STORE_TIMEZONE`, America/Los_Angeles). A customer in Lisbon and a server in UTC get
  the same last day as the warehouse.
- One coupon per order. A coupon does not reduce shipping.

## Changing a rate

Rates live in `storefront/config.py`. Change the constant, update the worked example above
and run `uv run pytest tests/checkout`.
''')

COUPONS_HEAD = _file(r'''
"""Coupon codes: who may redeem one, and what it takes off."""

from dataclasses import dataclass
from datetime import date, datetime, time
from decimal import Decimal

from storefront.money import round_cents


@dataclass(frozen=True)
class Coupon:
    """A percentage off the subtotal, redeemable through ``expires_on``."""

    code: str
    percent_off: int
    expires_on: date
    minimum_subtotal: Decimal = Decimal("0")


class CouponError(Exception):
    """Raised with the message the checkout page shows under the coupon field."""


def is_expired(coupon: Coupon) -> bool:
    """Whether the coupon's last day is over."""
    last_moment = datetime.combine(coupon.expires_on, time(23, 59))
    return datetime.now() > last_moment


def check(coupon: Coupon, subtotal: Decimal) -> None:
    """Raise :class:`CouponError` unless *coupon* can be redeemed on *subtotal*."""
    if is_expired(coupon):
        raise CouponError(f"{coupon.code} expired on {coupon.expires_on.isoformat()}")
    if subtotal < coupon.minimum_subtotal:
        raise CouponError(f"{coupon.code} needs a subtotal of ${coupon.minimum_subtotal:.2f}")


def discount(coupon: Coupon, subtotal: Decimal) -> Decimal:
    """The amount *coupon* takes off *subtotal*, rounded to cents."""
    check(coupon, subtotal)
    return round_cents(subtotal * coupon.percent_off / 100)
''')

COUPONS_FIXED = _file(r'''
"""Coupon codes: who may redeem one, and what it takes off."""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime
from decimal import Decimal

from storefront.config import STORE_TIMEZONE
from storefront.money import round_cents

Clock = Callable[[], datetime]


def utc_now() -> datetime:
    """The clock the store runs on: the current moment, time zone aware."""
    return datetime.now(UTC)


@dataclass(frozen=True)
class Coupon:
    """A percentage off the subtotal, redeemable through ``expires_on``."""

    code: str
    percent_off: int
    expires_on: date
    minimum_subtotal: Decimal = Decimal("0")


class CouponError(Exception):
    """Raised with the message the checkout page shows under the coupon field."""


def is_expired(coupon: Coupon, clock: Clock = utc_now) -> bool:
    """Whether the coupon's last day is over on the store's calendar.

    A coupon is good through the end of ``expires_on`` in the store's time
    zone, whatever zone the server runs in.
    """
    today = clock().astimezone(STORE_TIMEZONE).date()
    return today > coupon.expires_on


def check(coupon: Coupon, subtotal: Decimal, clock: Clock = utc_now) -> None:
    """Raise :class:`CouponError` unless *coupon* can be redeemed on *subtotal*."""
    if is_expired(coupon, clock):
        raise CouponError(f"{coupon.code} expired on {coupon.expires_on.isoformat()}")
    if subtotal < coupon.minimum_subtotal:
        raise CouponError(f"{coupon.code} needs a subtotal of ${coupon.minimum_subtotal:.2f}")


def discount(coupon: Coupon, subtotal: Decimal, clock: Clock = utc_now) -> Decimal:
    """The amount *coupon* takes off *subtotal*, rounded to cents."""
    check(coupon, subtotal, clock)
    return round_cents(subtotal * coupon.percent_off / 100)
''')

TEST_COUPONS_HEAD = _file(r'''
"""Coupons: expiry, minimum subtotal and the discount amount."""

from datetime import date, timedelta
from decimal import Decimal

import pytest

from storefront.checkout.coupons import Coupon, CouponError, check, discount, is_expired


def winter15(expires_on: date) -> Coupon:
    return Coupon("WINTER15", 15, expires_on, minimum_subtotal=Decimal("50"))


def test_coupon_valid_on_its_last_day() -> None:
    assert not is_expired(winter15(date.today()))


def test_coupon_expired_after_its_last_day() -> None:
    assert is_expired(winter15(date.today() - timedelta(days=1)))


def test_check_rejects_an_expired_coupon() -> None:
    yesterday = date.today() - timedelta(days=1)
    with pytest.raises(CouponError, match=f"WINTER15 expired on {yesterday.isoformat()}"):
        check(winter15(yesterday), Decimal("80.00"))


def test_check_rejects_a_subtotal_under_the_minimum() -> None:
    with pytest.raises(CouponError, match=r"needs a subtotal of \$50.00"):
        check(winter15(date.today()), Decimal("49.99"))


@pytest.mark.parametrize(
    ("subtotal", "expected"),
    [
        ("50.00", "7.50"),
        ("125.00", "18.75"),  # the worked example of docs/pricing.md
        ("56.30", "8.45"),  # 8.445: a half rounds up
    ],
)
def test_discount_is_rounded_to_cents(subtotal: str, expected: str) -> None:
    assert discount(winter15(date.today()), Decimal(subtotal)) == Decimal(expected)
''')

TEST_COUPONS_FIXED = _file(r'''
"""Coupons: expiry, minimum subtotal and the discount amount."""

from datetime import date, datetime
from decimal import Decimal

import pytest

from storefront.checkout.coupons import Clock, Coupon, CouponError, check, discount, is_expired

LAST_DAY = date(2026, 12, 1)
WINTER15 = Coupon("WINTER15", 15, LAST_DAY, minimum_subtotal=Decimal("50"))


def clock_at(moment: str) -> Clock:
    """A clock stopped at *moment*, an ISO 8601 time with its UTC offset."""
    stopped = datetime.fromisoformat(moment)

    def clock() -> datetime:
        return stopped

    return clock


NOON = clock_at("2026-12-01T12:00:00-08:00")


@pytest.mark.parametrize(
    "moment",
    [
        "2026-12-01T00:00:00-08:00",  # the first minute of the last day
        "2026-12-01T23:59:30-08:00",  # the last minute, where the old check failed
        "2026-12-02T07:59:59+00:00",  # the same minute on a server that runs in UTC
    ],
)
def test_coupon_valid_on_its_last_day(moment: str) -> None:
    assert not is_expired(WINTER15, clock_at(moment))


@pytest.mark.parametrize(
    "moment",
    [
        "2026-12-02T00:00:00-08:00",  # midnight in the store
        "2026-12-02T08:00:00+00:00",  # the same moment in UTC
        "2027-01-15T12:00:00-08:00",
    ],
)
def test_coupon_expired_after_its_last_day(moment: str) -> None:
    assert is_expired(WINTER15, clock_at(moment))


def test_expiry_follows_the_store_calendar() -> None:
    # Midnight UTC is 4 pm in the store: the coupon still has eight hours.
    assert not is_expired(WINTER15, clock_at("2026-12-02T00:00:00+00:00"))


def test_check_rejects_an_expired_coupon() -> None:
    with pytest.raises(CouponError, match="WINTER15 expired on 2026-12-01"):
        check(WINTER15, Decimal("80.00"), clock_at("2026-12-02T09:00:00-08:00"))


def test_check_rejects_a_subtotal_under_the_minimum() -> None:
    with pytest.raises(CouponError, match=r"needs a subtotal of \$50.00"):
        check(WINTER15, Decimal("49.99"), NOON)


@pytest.mark.parametrize(
    ("subtotal", "expected"),
    [
        ("50.00", "7.50"),
        ("125.00", "18.75"),  # the worked example of docs/pricing.md
        ("56.30", "8.45"),  # 8.445: a half rounds up
    ],
)
def test_discount_is_rounded_to_cents(subtotal: str, expected: str) -> None:
    assert discount(WINTER15, Decimal(subtotal), NOON) == Decimal(expected)
''')

# Tests that later commits appended to a test module (see HISTORY).
_SEARCH_TEST = r'''

def test_synonyms_find_the_catalog_word() -> None:
    assert skus("beans") == ["BLD-12"]
    assert skus("pourover kettle") == ["KET-34"]
'''
_WEBHOOK_TEST = r'''

def test_a_call_signed_with_another_secret_is_refused() -> None:
    with pytest.raises(BadSignature):
        parse_event(PAYLOAD, sign(PAYLOAD, "another-secret"), SECRET)
'''
_CART_TESTS = r'''

def test_one_product_is_capped_per_order(kettle: Product) -> None:
    cart = Cart()
    cart.add(kettle, MAX_QUANTITY)
    with pytest.raises(ValueError, match="at most 20"):
        cart.add(kettle)


def test_the_cap_counts_per_product(kettle: Product, dripper: Product) -> None:
    cart = Cart()
    cart.add(kettle, MAX_QUANTITY)
    cart.add(dripper, MAX_QUANTITY)
    assert cart.item_count == 40
'''
_THRESHOLD_TEST = r'''

def test_the_threshold_counts_after_the_discount(kettle: Product, dripper: Product) -> None:
    cart = Cart()
    cart.add(kettle, 2)
    cart.add(dripper)  # $156.00, or $132.60 after 15% off
    assert compute(cart).shipping == Decimal("0.00")
    assert compute(cart, WINTER15).shipping == Decimal("6.00")
'''
_REFUND_TEST = r'''

def test_a_refund_above_the_charge_is_refused() -> None:
    with pytest.raises(ValueError, match=r"only \$100.00 left to refund"):
        validate_refund(CHARGE, Decimal("21.28"), Decimal("100.01"))
'''
_EMAIL_TESTS = r'''

def test_the_discount_line_is_shown_when_a_coupon_was_used() -> None:
    assert "Discount  -$18.75" in confirmation(order("18.75"))


def test_no_discount_line_without_a_coupon() -> None:
    assert "Discount" not in confirmation(order("0"))
'''

# The repository as its newest commit has it: path -> content.
_HEAD_TREE: dict[str, str] = {
    ".github/workflows/ci.yml": _file('''
name: CI

on:
  pull_request:
  push:
    branches: [main]
''' + _CI_SCHEDULE + '''
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: astral-sh/setup-uv@v5
      - run: uv sync
      - run: make lint
      - run: make test
'''),
    ".gitignore": ".venv/\n__pycache__/\n.pytest_cache/\n.ruff_cache/\n*.egg-info/\n.env\n",
    "CHANGELOG.md": "# Changelog\n\n" + _CHANGELOG_280 + _CHANGELOG_270 + _CHANGELOG_260,
    "Makefile": (
        ".PHONY: dev test lint seed\n\n"
        "dev:\n\tuv run python -m storefront.app --port 8000\n\n"
        "test:\n\tuv run pytest\n\n"
        "lint:\n\tuv run ruff check storefront tests\n"
        "\tuv run ruff format --check storefront tests\n\n"
        "seed:\n\tuv run python scripts/seed_catalog.py\n"
    ),
    "README.md": _file('''
# Storefront

The service behind the store: catalog, checkout, payments and orders. Python 3.12, standard
library only at run time.

## Quick start

```bash
uv sync
make dev     # the API on http://localhost:8000
make test    # the whole suite
```

The web front end lives in its own repository and talks to this service over HTTP;
`docs/mockups/checkout.html` is the reference for the checkout page.

## Layout

| Package | What it does |
| --- | --- |
| `storefront/catalog` | Products, stock levels and search |
| `storefront/checkout` | Cart, coupons, tax and the order total |
| `storefront/payments` | Charges, refunds and the provider's webhooks |
| `storefront/orders` | Order states and confirmation e-mails |

## How an order is priced

1. The subtotal is the sum of the cart lines.
2. A coupon takes a percentage off the subtotal.
3. Shipping is $6.00, free from $150.00 after discounts.
4. Tax is 8.5% of the discounted subtotal; shipping is not taxed.
''' + _PRICING_LINK + '''
## Time

The store keeps one calendar: `STORE_TIMEZONE` in `storefront/config.py`. Coupons, sales and
reports follow it, wherever the servers run.

## Tests

```bash
uv run pytest                    # everything
uv run pytest tests/checkout -q  # one package
```

CI runs the suite on every pull request and nightly at 23:55 UTC.
'''),
    "docs/architecture.md": _file('''
# Architecture

One Python package, four parts. A part may import the parts above it in this list, never
the ones below.

1. `catalog`: products, stock levels and search.
2. `checkout`: the cart and the order total (coupon, shipping, tax).
3. `payments`: charges, refunds and the provider's webhooks.
4. `orders`: order states and the e-mails sent when they change.

`app.py` is the only module that knows about HTTP. `config.py` holds the rates and the
store's time zone; `money.py` holds the rounding.

## Rules of thumb

- Amounts are `Decimal` dollars, rounded to cents once per step (`money.round_cents`).
- Dates that customers see follow `STORE_TIMEZONE`, not the server's clock.
- A module that talks to the outside world takes what it talks to as an argument, so that
  a test can pass a stand-in.
'''),
    "docs/pricing.md": _PRICING_MD,
    "pyproject.toml": _file('''
[project]
name = "storefront"
version = "2.8.0"
description = "The service behind the store: catalog, checkout, payments and orders"
requires-python = ">=3.12"
dependencies = []

[dependency-groups]
dev = ["pytest>=8.3", "ruff>=0.8"]

[tool.pytest.ini_options]
testpaths = ["tests"]
pythonpath = ["."]

[tool.ruff]
line-length = 100
'''),
    "scripts/seed_catalog.py": _file(r'''
"""Print the starter catalog as JSON, for a fresh development database."""

import json
from decimal import Decimal

from storefront.catalog.models import Product

CATALOG = [
    Product("KET-34", "Pour-over kettle", Decimal("64.00"), ("kettle", "pour-over")),
    Product("DRP-02", "Ceramic dripper", Decimal("28.00"), ("dripper", "pour-over")),
    Product("BLD-12", "House blend, whole bean", Decimal("16.50"), ("coffee",)),
    Product("FLT-02", "Paper filters, size 02, 100 count", Decimal("9.00"), ("filters",)),
    Product("CUP-10", "Stoneware cup, 10 oz", Decimal("18.00"), ("cup",)),
]


def main() -> None:
    rows = [
        {"sku": product.sku, "name": product.name, "price": str(product.price)}
        for product in CATALOG
    ]
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
'''),
    "storefront/__init__.py": _file('''
"""The service behind the store: catalog, checkout, payments and orders."""

__version__ = "2.8.0"
'''),
    "storefront/app.py": _file(r'''
"""The HTTP API: a small WSGI application.  ``make dev`` serves it on port 8000."""

import argparse
import json
from collections.abc import Callable, Iterable
from decimal import Decimal
from typing import Any
from wsgiref.simple_server import make_server

from storefront.catalog.models import Product
from storefront.checkout.cart import Cart
from storefront.checkout.totals import compute

StartResponse = Callable[[str, list[tuple[str, str]]], Any]
JSON = [("Content-Type", "application/json")]


def quote(payload: dict[str, Any]) -> dict[str, str]:
    """Price the cart of a ``POST /checkout/quote`` call."""
    cart = Cart()
    for line in payload["lines"]:
        product = Product(line["sku"], line["name"], Decimal(line["price"]))
        cart.add(product, line["quantity"])
    totals = compute(cart)
    return {
        "subtotal": str(totals.subtotal),
        "discount": str(totals.discount),
        "shipping": str(totals.shipping),
        "tax": str(totals.tax),
        "total": str(totals.total),
    }


def application(environ: dict[str, Any], start_response: StartResponse) -> Iterable[bytes]:
    """Answer ``POST /checkout/quote``; everything else is not found."""
    if (environ["REQUEST_METHOD"], environ["PATH_INFO"]) != ("POST", "/checkout/quote"):
        start_response("404 Not Found", JSON)
        return [b'{"error": "not found"}']
    size = int(environ.get("CONTENT_LENGTH") or 0)
    body = json.dumps(quote(json.loads(environ["wsgi.input"].read(size))))
    start_response("200 OK", JSON)
    return [body.encode()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    port = parser.parse_args().port
    with make_server("127.0.0.1", port, application) as server:
        print(f"Serving the store API on http://localhost:{port}")
        server.serve_forever()


if __name__ == "__main__":
    main()
'''),
    "storefront/config.py": _file('''
"""Store-wide settings."""

from decimal import Decimal
from zoneinfo import ZoneInfo

# The store's calendar: coupons, sales and reports follow this time zone,
# wherever the servers run.
STORE_TIMEZONE = ZoneInfo("America/Los_Angeles")

CURRENCY = "USD"
TAX_RATE = Decimal("0.085")
SHIPPING_FLAT = Decimal("6.00")
FREE_SHIPPING_FROM = Decimal("150.00")
'''),
    "storefront/money.py": _file('''
"""Money: every amount is a Decimal of dollars, rounded to cents."""

from decimal import ROUND_HALF_UP, Decimal

CENT = Decimal("0.01")


def round_cents(amount: Decimal) -> Decimal:
    """Round *amount* to cents, halves up, as the receipts do."""
    return amount.quantize(CENT, rounding=ROUND_HALF_UP)


def format_usd(amount: Decimal) -> str:
    """Format *amount* for a receipt: ``$1,234.50``."""
    return f"${round_cents(amount):,.2f}"
'''),
    "storefront/catalog/__init__.py": '"""Products, stock levels and search."""\n',
    "storefront/catalog/inventory.py": _file('''
"""Stock levels, with reservations for the carts in checkout."""


class OutOfStock(Exception):
    """Raised when a reservation asks for more units than are free."""


class Inventory:
    """Units in the warehouse by SKU, minus the ones set aside for open carts."""

    def __init__(self, stock: dict[str, int]) -> None:
        self._stock = dict(stock)
        self._reserved: dict[str, int] = {}

    def available(self, sku: str) -> int:
        """Units of *sku* that can still be sold."""
        return self._stock.get(sku, 0) - self._reserved.get(sku, 0)

    def reserve(self, sku: str, quantity: int) -> None:
        """Set *quantity* units aside for a cart in checkout."""
        if quantity > self.available(sku):
            raise OutOfStock(f"{sku}: wanted {quantity}, {self.available(sku)} left")
        self._reserved[sku] = self._reserved.get(sku, 0) + quantity

    def release(self, sku: str, quantity: int) -> None:
        """Give back the units of an abandoned cart."""
        self._reserved[sku] = max(0, self._reserved.get(sku, 0) - quantity)

    def ship(self, sku: str, quantity: int) -> None:
        """Turn a reservation into a sale."""
        self.release(sku, quantity)
        self._stock[sku] -= quantity
'''),
    "storefront/catalog/models.py": _file('''
"""Products as the catalog stores them."""

from dataclasses import dataclass
from decimal import Decimal


@dataclass(frozen=True)
class Product:
    """One thing the store sells; ``tags`` are what search matches besides the name."""

    sku: str
    name: str
    price: Decimal
    tags: tuple[str, ...] = ()
'''),
    "storefront/catalog/search.py": _file('''
"""Catalog search: every word of the query must match the name or a tag."""

from operator import attrgetter

from storefront.catalog.models import Product

# What customers type, and the word the catalog uses for it.
SYNONYMS = {"beans": "coffee", "mug": "cup", "pourover": "pour-over"}


def normalize(query: str) -> list[str]:
    """Lower-case the words of *query* and fold the synonyms."""
    return [SYNONYMS.get(word, word) for word in query.lower().split()]


def matches(product: Product, words: list[str]) -> bool:
    """Whether every word occurs in the product's name or tags."""
    haystack = " ".join((product.name.lower(), *product.tags))
    return all(word in haystack for word in words)


def search(products: list[Product], query: str) -> list[Product]:
    """The products matching *query*, cheapest first."""
    words = normalize(query)
    return sorted((p for p in products if matches(p, words)), key=attrgetter("price"))
'''),
    "storefront/checkout/__init__.py": '"""The cart and the order total."""\n',
    "storefront/checkout/cart.py": _file('''
"""The cart: lines of a product and a quantity."""

from dataclasses import dataclass, field
from decimal import Decimal

from storefront.catalog.models import Product

MAX_QUANTITY = 20


@dataclass
class CartLine:
    """One product of the cart and how many units of it."""

    product: Product
    quantity: int

    @property
    def total(self) -> Decimal:
        return self.product.price * self.quantity


@dataclass
class Cart:
    """What a customer is about to buy."""

    lines: list[CartLine] = field(default_factory=list)

    def add(self, product: Product, quantity: int = 1) -> None:
        """Add *quantity* units of *product*, merging with its line if it has one."""
        if quantity < 1:
            raise ValueError("quantity must be at least 1")
        line = self._line(product.sku)
        wanted = quantity + (line.quantity if line else 0)
        if wanted > MAX_QUANTITY:
            raise ValueError(f"at most {MAX_QUANTITY} of one product per order")
        if line:
            line.quantity = wanted
        else:
            self.lines.append(CartLine(product, quantity))

    def remove(self, sku: str) -> None:
        """Drop the line of product *sku*; a missing line is ignored."""
        self.lines = [line for line in self.lines if line.product.sku != sku]

    @property
    def subtotal(self) -> Decimal:
        """The sum of the lines, before discounts, shipping and tax."""
        return sum((line.total for line in self.lines), Decimal("0"))

    @property
    def item_count(self) -> int:
        return sum(line.quantity for line in self.lines)

    def _line(self, sku: str) -> CartLine | None:
        for line in self.lines:
            if line.product.sku == sku:
                return line
        return None
'''),
    world.CHECKOUT_FILE: COUPONS_FIXED,
    "storefront/checkout/taxes.py": _file('''
"""Sales tax: one rate on the discounted subtotal; shipping is not taxed."""

from decimal import Decimal

from storefront.config import TAX_RATE
from storefront.money import round_cents

ZERO = Decimal("0")


def taxable_amount(subtotal: Decimal, discount: Decimal = ZERO) -> Decimal:
    """What the tax is computed on: the discounted subtotal, never below zero."""
    return max(ZERO, subtotal - discount)


def sales_tax(subtotal: Decimal, discount: Decimal = ZERO, rate: Decimal = TAX_RATE) -> Decimal:
    """The tax on *subtotal* after *discount*, rounded to cents."""
    return round_cents(taxable_amount(subtotal, discount) * rate)
'''),
    "storefront/checkout/totals.py": _file('''
"""The order total: subtotal, coupon, shipping and tax, in that order."""

from dataclasses import dataclass
from decimal import Decimal

from storefront.checkout import coupons
from storefront.checkout.cart import Cart
from storefront.checkout.taxes import sales_tax
from storefront.config import FREE_SHIPPING_FROM, SHIPPING_FLAT

ZERO = Decimal("0.00")


@dataclass(frozen=True)
class Totals:
    """The amounts of an order, as the checkout page lists them."""

    subtotal: Decimal
    discount: Decimal
    shipping: Decimal
    tax: Decimal

    @property
    def total(self) -> Decimal:
        return self.subtotal - self.discount + self.shipping + self.tax


def shipping_for(discounted_subtotal: Decimal) -> Decimal:
    """Flat shipping; free for an empty cart and from the threshold up."""
    if discounted_subtotal == 0 or discounted_subtotal >= FREE_SHIPPING_FROM:
        return ZERO
    return SHIPPING_FLAT


def compute(cart: Cart, coupon: coupons.Coupon | None = None) -> Totals:
    """Price *cart*, with *coupon* applied when one is given."""
    subtotal = cart.subtotal
    discount = coupons.discount(coupon, subtotal) if coupon else ZERO
    return Totals(
        subtotal=subtotal,
        discount=discount,
        shipping=shipping_for(subtotal - discount),
        tax=sales_tax(subtotal, discount),
    )
'''),
    "storefront/orders/__init__.py": '"""Order states and the e-mails sent when they change."""\n',
    "storefront/orders/emails.py": _file(r'''
"""The order confirmation e-mail, as plain text."""

from storefront.money import format_usd
from storefront.orders.models import Order


def confirmation(order: Order) -> str:
    """The body of the e-mail sent once an order is paid."""
    totals = order.totals
    lines = [
        f"Thank you for your order {order.id}.",
        "",
        f"Subtotal   {format_usd(totals.subtotal)}",
    ]
    if totals.discount:
        lines.append(f"Discount  -{format_usd(totals.discount)}")
    lines += [
        f"Shipping   {format_usd(totals.shipping)}",
        f"Tax        {format_usd(totals.tax)}",
        f"Total      {format_usd(totals.total)}",
    ]
    return "\n".join(lines)
'''),
    "storefront/orders/models.py": _file('''
"""Orders and the states they move through."""

from dataclasses import dataclass
from enum import Enum

from storefront.checkout.totals import Totals


class Status(Enum):
    PENDING = "pending"
    PAID = "paid"
    SHIPPED = "shipped"
    REFUNDED = "refunded"


# The states an order may move to from each state.
NEXT: dict[Status, set[Status]] = {
    Status.PENDING: {Status.PAID},
    Status.PAID: {Status.SHIPPED, Status.REFUNDED},
    Status.SHIPPED: {Status.REFUNDED},
    Status.REFUNDED: set(),
}


@dataclass
class Order:
    """A priced cart that a customer has checked out."""

    id: str
    email: str
    totals: Totals
    status: Status = Status.PENDING

    def move_to(self, status: Status) -> None:
        """Change the order's state; an order cannot skip a state or go back."""
        if status not in NEXT[self.status]:
            raise ValueError(f"order {self.id}: {self.status.value} cannot become {status.value}")
        self.status = status
'''),
    "storefront/payments/__init__.py": '"""Charges, refunds and the provider\'s webhooks."""\n',
    "storefront/payments/gateway.py": _file('''
"""Charging an order through the payment provider."""

from dataclasses import dataclass
from decimal import Decimal
from typing import Protocol


@dataclass(frozen=True)
class Charge:
    """A charge the provider accepted."""

    id: str
    order_id: str
    amount: Decimal


class Provider(Protocol):
    """What the store needs from a payment provider's client."""

    def charge(self, token: str, cents: int, idempotency_key: str) -> str: ...


def charge_order(provider: Provider, order_id: str, token: str, amount: Decimal) -> Charge:
    """Charge *amount* for an order; a retry of the same order is not charged twice."""
    if amount <= 0:
        raise ValueError("nothing to charge")
    charge_id = provider.charge(token, int(amount * 100), idempotency_key=f"order-{order_id}")
    return Charge(charge_id, order_id, amount)
'''),
    "storefront/payments/refunds.py": _file('''
"""Refunds: full or partial, never more than was charged."""

from decimal import Decimal

from storefront.payments.gateway import Charge


def refundable(charge: Charge, refunded: Decimal) -> Decimal:
    """What can still be refunded on *charge* after *refunded* went back."""
    return charge.amount - refunded


def validate_refund(charge: Charge, refunded: Decimal, amount: Decimal) -> None:
    """Raise ValueError unless *amount* can be refunded on *charge*."""
    if amount <= 0:
        raise ValueError("a refund must be positive")
    if amount > refundable(charge, refunded):
        raise ValueError(f"only ${refundable(charge, refunded):.2f} left to refund")
'''),
    "storefront/payments/webhooks.py": _file('''
"""Webhook calls from the payment provider, checked by their signature."""

import hashlib
import hmac
import json
from typing import Any


class BadSignature(Exception):
    """The call was not signed with the store's webhook secret."""


def sign(payload: bytes, secret: str) -> str:
    """The signature the provider sends with *payload*."""
    return hmac.new(secret.encode(), payload, hashlib.sha256).hexdigest()


def parse_event(payload: bytes, signature: str, secret: str) -> dict[str, Any]:
    """Return the event of a webhook call after checking its signature."""
    if not hmac.compare_digest(sign(payload, secret), signature):
        raise BadSignature("the webhook signature does not match")
    return json.loads(payload)
'''),
    "tests/conftest.py": _file('''
"""Fixtures shared by the suite: three products and a cart that holds them."""

from decimal import Decimal

import pytest

from storefront.catalog.models import Product
from storefront.checkout.cart import Cart


@pytest.fixture
def kettle() -> Product:
    return Product("KET-34", "Pour-over kettle", Decimal("64.00"), ("kettle", "pour-over"))


@pytest.fixture
def dripper() -> Product:
    return Product("DRP-02", "Ceramic dripper", Decimal("28.00"), ("dripper", "pour-over"))


@pytest.fixture
def beans() -> Product:
    return Product("BLD-12", "House blend, whole bean", Decimal("16.50"), ("coffee",))


@pytest.fixture
def cart(kettle: Product, dripper: Product, beans: Product) -> Cart:
    """The cart of the worked example in docs/pricing.md: a subtotal of $125.00."""
    cart = Cart()
    cart.add(kettle)
    cart.add(dripper)
    cart.add(beans, 2)
    return cart
'''),
    "tests/catalog/test_inventory.py": _file('''
"""Stock levels and reservations."""

import pytest

from storefront.catalog.inventory import Inventory, OutOfStock


@pytest.fixture
def inventory() -> Inventory:
    return Inventory({"KET-34": 5, "BLD-12": 40})


def test_reserving_reduces_what_is_available(inventory: Inventory) -> None:
    inventory.reserve("KET-34", 2)
    assert inventory.available("KET-34") == 3


def test_reserving_more_than_available_is_refused(inventory: Inventory) -> None:
    with pytest.raises(OutOfStock, match="wanted 6, 5 left"):
        inventory.reserve("KET-34", 6)


def test_releasing_gives_the_units_back(inventory: Inventory) -> None:
    inventory.reserve("BLD-12", 10)
    inventory.release("BLD-12", 4)
    assert inventory.available("BLD-12") == 34


def test_shipping_turns_a_reservation_into_a_sale(inventory: Inventory) -> None:
    inventory.reserve("KET-34", 2)
    inventory.ship("KET-34", 2)
    assert inventory.available("KET-34") == 3


def test_an_unknown_product_has_no_stock(inventory: Inventory) -> None:
    assert inventory.available("NO-SUCH-SKU") == 0
'''),
    "tests/catalog/test_search.py": _file('''
"""Catalog search."""

from decimal import Decimal

from storefront.catalog.models import Product
from storefront.catalog.search import search

CATALOG = [
    Product("KET-34", "Pour-over kettle", Decimal("64.00"), ("kettle", "pour-over")),
    Product("DRP-02", "Ceramic dripper", Decimal("28.00"), ("dripper", "pour-over")),
    Product("BLD-12", "House blend, whole bean", Decimal("16.50"), ("coffee",)),
]


def skus(query: str) -> list[str]:
    return [product.sku for product in search(CATALOG, query)]


def test_results_are_cheapest_first() -> None:
    assert skus("pour-over") == ["DRP-02", "KET-34"]


def test_every_word_must_match() -> None:
    assert skus("ceramic pour-over") == ["DRP-02"]


def test_no_match_is_an_empty_list() -> None:
    assert skus("grinder") == []
''') + _SEARCH_TEST,
    "tests/checkout/test_cart.py": _file('''
"""The cart: adding, merging and removing lines."""

from decimal import Decimal

import pytest

from storefront.catalog.models import Product
from storefront.checkout.cart import MAX_QUANTITY, Cart


def test_empty_cart_has_no_subtotal() -> None:
    assert Cart().subtotal == Decimal("0")


def test_subtotal_sums_the_lines(cart: Cart) -> None:
    assert cart.subtotal == Decimal("125.00")


def test_item_count_adds_the_quantities(cart: Cart) -> None:
    assert cart.item_count == 4


def test_adding_a_product_twice_merges_its_line(cart: Cart, beans: Product) -> None:
    cart.add(beans)
    assert len(cart.lines) == 3
    assert cart.item_count == 5


def test_remove_drops_the_line(cart: Cart, kettle: Product) -> None:
    cart.remove(kettle.sku)
    assert cart.subtotal == Decimal("61.00")


def test_removing_a_missing_line_changes_nothing(cart: Cart) -> None:
    cart.remove("NO-SUCH-SKU")
    assert cart.item_count == 4


@pytest.mark.parametrize("quantity", [0, -1])
def test_quantity_must_be_positive(kettle: Product, quantity: int) -> None:
    with pytest.raises(ValueError, match="at least 1"):
        Cart().add(kettle, quantity)
''') + _CART_TESTS,
    TEST_FILE: TEST_COUPONS_FIXED,
    "tests/checkout/test_taxes.py": _file('''
"""Sales tax on the discounted subtotal."""

from decimal import Decimal

import pytest

from storefront.checkout.taxes import sales_tax, taxable_amount


@pytest.mark.parametrize(
    ("subtotal", "discount", "expected"),
    [
        ("125.00", "18.75", "9.03"),  # the worked example of docs/pricing.md
        ("125.00", "0", "10.63"),  # 10.625: a half rounds up
        ("0.06", "0", "0.01"),
        ("0.05", "0", "0.00"),
        ("19.99", "5.00", "1.27"),
    ],
)
def test_tax_is_rounded_to_cents(subtotal: str, discount: str, expected: str) -> None:
    assert sales_tax(Decimal(subtotal), Decimal(discount)) == Decimal(expected)


def test_a_discount_above_the_subtotal_is_not_taxed() -> None:
    assert taxable_amount(Decimal("10.00"), Decimal("12.00")) == Decimal("0")


def test_the_rate_can_be_overridden() -> None:
    assert sales_tax(Decimal("100.00"), rate=Decimal("0.10")) == Decimal("10.00")


def test_no_tax_on_an_empty_cart() -> None:
    assert sales_tax(Decimal("0")) == Decimal("0.00")
'''),
    "tests/checkout/test_totals.py": _file('''
"""The order total, end to end: the numbers the checkout page shows."""

from datetime import date
from decimal import Decimal

import pytest

from storefront.catalog.models import Product
from storefront.checkout.cart import Cart
from storefront.checkout.coupons import Coupon
from storefront.checkout.totals import compute, shipping_for

WINTER15 = Coupon("WINTER15", 15, expires_on=date(2099, 12, 31))


def test_worked_example_of_the_pricing_rules(cart: Cart) -> None:
    totals = compute(cart, WINTER15)
    assert totals.subtotal == Decimal("125.00")
    assert totals.discount == Decimal("18.75")
    assert totals.shipping == Decimal("6.00")
    assert totals.tax == Decimal("9.03")
    assert totals.total == Decimal("121.28")


def test_total_without_a_coupon(cart: Cart) -> None:
    totals = compute(cart)
    assert totals.discount == Decimal("0.00")
    assert totals.total == Decimal("141.63")


@pytest.mark.parametrize(
    ("discounted_subtotal", "expected"),
    [("149.99", "6.00"), ("150.00", "0.00"), ("320.00", "0.00"), ("0", "0.00")],
)
def test_shipping_is_free_from_the_threshold(discounted_subtotal: str, expected: str) -> None:
    assert shipping_for(Decimal(discounted_subtotal)) == Decimal(expected)
''') + _THRESHOLD_TEST + '''

def test_an_empty_cart_costs_nothing() -> None:
    assert compute(Cart()).total == Decimal("0.00")
''',
    "tests/orders/test_emails.py": _file('''
"""The order confirmation e-mail."""

from decimal import Decimal

from storefront.checkout.totals import Totals
from storefront.orders.emails import confirmation
from storefront.orders.models import Order


def order(discount: str) -> Order:
    totals = Totals(Decimal("125.00"), Decimal(discount), Decimal("6.00"), Decimal("9.03"))
    return Order("A-1042", "customer@example.com", totals)


def test_the_total_is_on_the_last_line() -> None:
    assert confirmation(order("18.75")).splitlines()[-1] == "Total      $121.28"
''') + _EMAIL_TESTS,
    "tests/orders/test_models.py": _file('''
"""Order states."""

from decimal import Decimal

import pytest

from storefront.checkout.totals import Totals
from storefront.orders.models import Order, Status

TOTALS = Totals(Decimal("125.00"), Decimal("18.75"), Decimal("6.00"), Decimal("9.03"))


def test_a_paid_order_can_ship() -> None:
    order = Order("A-1042", "customer@example.com", TOTALS)
    order.move_to(Status.PAID)
    order.move_to(Status.SHIPPED)
    assert order.status is Status.SHIPPED


def test_an_order_cannot_ship_before_it_is_paid() -> None:
    order = Order("A-1042", "customer@example.com", TOTALS)
    with pytest.raises(ValueError, match="pending cannot become shipped"):
        order.move_to(Status.SHIPPED)
'''),
    "tests/payments/test_gateway.py": _file('''
"""Charging an order through the payment provider."""

from decimal import Decimal

import pytest

from storefront.payments.gateway import charge_order


class RecordingProvider:
    """Stands in for the provider's client: keeps the calls, numbers the charges."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, int, str]] = []

    def charge(self, token: str, cents: int, idempotency_key: str) -> str:
        self.calls.append((token, cents, idempotency_key))
        return f"ch_{len(self.calls):04d}"


def test_the_amount_is_sent_in_cents() -> None:
    provider = RecordingProvider()
    charge = charge_order(provider, "A-1042", "tok_test", Decimal("121.28"))
    assert provider.calls == [("tok_test", 12128, "order-A-1042")]
    assert charge.id == "ch_0001"


def test_nothing_is_charged_for_an_empty_order() -> None:
    with pytest.raises(ValueError, match="nothing to charge"):
        charge_order(RecordingProvider(), "A-1043", "tok_test", Decimal("0.00"))
'''),
    "tests/payments/test_refunds.py": _file('''
"""Refund limits."""

from decimal import Decimal

import pytest

from storefront.payments.gateway import Charge
from storefront.payments.refunds import refundable, validate_refund

CHARGE = Charge("ch_0001", "A-1042", Decimal("121.28"))


def test_a_partial_refund_leaves_the_rest_refundable() -> None:
    assert refundable(CHARGE, Decimal("21.28")) == Decimal("100.00")
''') + _REFUND_TEST + '''

def test_a_refund_must_be_positive() -> None:
    with pytest.raises(ValueError, match="must be positive"):
        validate_refund(CHARGE, Decimal("0"), Decimal("0"))
''',
    "tests/payments/test_webhooks.py": _file('''
"""Webhook signatures."""

import pytest

from storefront.payments.webhooks import BadSignature, parse_event, sign

SECRET = "test-webhook-secret"
PAYLOAD = b'{"type": "charge.refunded", "order": "A-1042"}'


def test_a_signed_call_is_parsed() -> None:
    event = parse_event(PAYLOAD, sign(PAYLOAD, SECRET), SECRET)
    assert event == {"type": "charge.refunded", "order": "A-1042"}


def test_a_tampered_payload_is_refused() -> None:
    signature = sign(PAYLOAD, SECRET)
    with pytest.raises(BadSignature):
        parse_event(PAYLOAD.replace(b"A-1042", b"A-1043"), signature, SECRET)
''') + _WEBHOOK_TEST,
}


class Commit(NamedTuple):
    """One commit of the made-up history.

    ``ago`` is how long before ``world.NOW`` it was made.  ``edits``
    maps each file it changed to the ``(before, after)`` snippets of the
    change, or to ``None`` for a file it added; a merge has none of its
    own, and the first commit adds whatever exists by then.
    """

    key: str
    author: str
    ago: timedelta
    subject: str
    body: str
    parents: tuple[str, ...]
    refs: tuple[str, ...]
    edits: dict[str, list[tuple[str, str]] | None]


# Newest first, in the order ``git log --date-order`` lists them.  The fix
# branch was cut from the fetched main branch of the remote, which has
# moved on since, while the local ``main`` still stands on the release
# its owner made.  Its newest commit is the fix of ``world.CHECKOUT_TASK``,
# which that task committed an hour ago.  One ref on it leaves its row
# room for the subject: a ref chip is up to 90 px wide.
HISTORY = (
    Commit(
        "last-day", "Maya Okafor", timedelta(hours=1, minutes=6),
        world.CHECKOUT_COMMIT,
        "The expiry check compared the server's clock, in UTC, with the last day's 23:59, so "
        "a coupon ended hours early for the store. It now compares dates in the store's time "
        "zone and takes the clock as an argument, which the tests set.",
        ("half-up",),
        (f"HEAD -> {world.CHECKOUT_BRANCH}",),
        {
            world.CHECKOUT_FILE: [(COUPONS_HEAD, COUPONS_FIXED)],
            TEST_FILE: [(TEST_COUPONS_HEAD, TEST_COUPONS_FIXED)],
        },
    ),
    Commit(
        "half-up", "Priya Raman", timedelta(hours=17, minutes=36),
        "Round the coupon discount half up, like the receipt",
        "15% of $56.30 is $8.445. The receipt showed $8.45 and the order was charged $8.44.",
        ("release-280",),
        (),
        {
            world.CHECKOUT_FILE: [
                ("from storefront.money import CENT", "from storefront.money import round_cents"),
                (
                    "    return (subtotal * coupon.percent_off / 100).quantize(CENT)",
                    "    return round_cents(subtotal * coupon.percent_off / 100)",
                ),
            ],
            TEST_FILE: [("", '        ("56.30", "8.45"),  # 8.445: a half rounds up\n')],
        },
    ),
    Commit(
        "release-280", "Maya Okafor", timedelta(hours=23, minutes=19),
        "Release 2.8.0", "", ("nightly",), ("tag: v2.8.0", "main"),
        {
            "CHANGELOG.md": [("", _CHANGELOG_280)],
            "pyproject.toml": [('version = "2.7.0"', 'version = "2.8.0"')],
            "storefront/__init__.py": [('__version__ = "2.7.0"', '__version__ = "2.8.0"')],
        },
    ),
    Commit(
        "nightly", "Tomas Lind", timedelta(days=3, hours=19, minutes=4),
        "Run the suite nightly, before midnight UTC",
        "A scheduled run catches what depends on the date before customers do.",
        ("email-discount",), (),
        {
            ".github/workflows/ci.yml": [("", _CI_SCHEDULE)],
            "README.md": [
                (
                    "CI runs the suite on every pull request.\n",
                    "CI runs the suite on every pull request and nightly at 23:55 UTC.\n",
                ),
            ],
        },
    ),
    Commit(
        "email-discount", "Priya Raman", timedelta(days=4, minutes=12),
        "Show the discount line in the confirmation e-mail", "", ("merge",), (),
        {
            "storefront/orders/emails.py": [
                (
                    "",
                    "    if totals.discount:\n"
                    '        lines.append(f"Discount  -{format_usd(totals.discount)}")\n',
                ),
            ],
            "tests/orders/test_emails.py": [("", _EMAIL_TESTS)],
        },
    ),
    Commit(
        "merge", "Maya Okafor", timedelta(days=5, hours=17, minutes=54),
        "Merge branch 'feature/free-shipping'", "", ("refunds", "shipping-docs"), (), {},
    ),
    Commit(
        "shipping-docs", "Tomas Lind", timedelta(days=5, hours=20, minutes=19),
        "Document the pricing rules, with free shipping", "", ("free-shipping",), (),
        {
            "README.md": [
                (
                    "3. Shipping is $6.00.\n",
                    "3. Shipping is $6.00, free from $150.00 after discounts.\n",
                ),
                ("", _PRICING_LINK),
            ],
            "docs/pricing.md": None,
        },
    ),
    Commit(
        "refunds", "Maya Okafor", timedelta(days=5, hours=22, minutes=44),
        "Refuse refunds above the charged amount",
        "Support could refund an order twice; the provider then rejected the second call.",
        ("cap",), (),
        {
            "storefront/payments/refunds.py": [
                (
                    "",
                    "    if amount > refundable(charge, refunded):\n        raise ValueError("
                    'f"only ${refundable(charge, refunded):.2f} left to refund")\n',
                ),
            ],
            "tests/payments/test_refunds.py": [("", _REFUND_TEST)],
        },
    ),
    Commit(
        "free-shipping", "Tomas Lind", timedelta(days=6, hours=17, minutes=9),
        "Ship free from $150 after discounts", "", ("threshold",), (),
        {
            "storefront/checkout/totals.py": [
                (
                    "from storefront.config import SHIPPING_FLAT",
                    "from storefront.config import FREE_SHIPPING_FROM, SHIPPING_FLAT",
                ),
                (
                    '    """Flat shipping; free for an empty cart."""\n'
                    "    return SHIPPING_FLAT if discounted_subtotal else ZERO\n",
                    '    """Flat shipping; free for an empty cart and from the threshold up."""\n'
                    "    if discounted_subtotal == 0 or discounted_subtotal >= "
                    "FREE_SHIPPING_FROM:\n"
                    "        return ZERO\n"
                    "    return SHIPPING_FLAT\n",
                ),
            ],
            "tests/checkout/test_totals.py": [
                ("", "from storefront.catalog.models import Product\n"),
                (
                    '    [("149.99", "6.00"), ("0", "0.00")],\n)\ndef test_shipping_is_flat(',
                    '    [("149.99", "6.00"), ("150.00", "0.00"), ("320.00", "0.00"), '
                    '("0", "0.00")],\n)\ndef test_shipping_is_free_from_the_threshold(',
                ),
                ("", _THRESHOLD_TEST),
            ],
        },
    ),
    Commit(
        "cap", "Priya Raman", timedelta(days=6, hours=20, minutes=54),
        "Cap one product at 20 units per order",
        "A cart with 4,000 kettles reserved the whole stock for an hour.",
        ("release-270",), (),
        {
            "storefront/checkout/cart.py": [
                ("", "\nMAX_QUANTITY = 20\n"),
                (
                    "        line = self._line(product.sku)\n"
                    "        if line:\n"
                    "            line.quantity += quantity\n",
                    "        line = self._line(product.sku)\n"
                    "        wanted = quantity + (line.quantity if line else 0)\n"
                    "        if wanted > MAX_QUANTITY:\n"
                    "            raise ValueError("
                    'f"at most {MAX_QUANTITY} of one product per order")\n'
                    "        if line:\n"
                    "            line.quantity = wanted\n",
                ),
            ],
            "tests/checkout/test_cart.py": [
                (
                    "from storefront.checkout.cart import Cart\n",
                    "from storefront.checkout.cart import MAX_QUANTITY, Cart\n",
                ),
                ("", _CART_TESTS),
            ],
        },
    ),
    Commit(
        "threshold", "Tomas Lind", timedelta(days=7, minutes=34),
        "Add the free shipping threshold to the config", "", ("release-270",), (),
        {"storefront/config.py": [("", 'FREE_SHIPPING_FROM = Decimal("150.00")\n')]},
    ),
    Commit(
        "release-270", "Maya Okafor", timedelta(days=7, hours=19, minutes=24),
        "Release 2.7.0", "", ("webhooks",), ("tag: v2.7.0",),
        {
            "CHANGELOG.md": [("", _CHANGELOG_270)],
            "pyproject.toml": [('version = "2.6.0"', 'version = "2.7.0"')],
            "storefront/__init__.py": [('__version__ = "2.6.0"', '__version__ = "2.7.0"')],
        },
    ),
    Commit(
        "webhooks", "Tomas Lind", timedelta(days=8, minutes=4),
        "Compare webhook signatures in constant time", "", ("synonyms",), (),
        {
            "storefront/payments/webhooks.py": [
                (
                    "    if sign(payload, secret) != signature:",
                    "    if not hmac.compare_digest(sign(payload, secret), signature):",
                ),
            ],
            "tests/payments/test_webhooks.py": [("", _WEBHOOK_TEST)],
        },
    ),
    Commit(
        "synonyms", "Priya Raman", timedelta(days=10, hours=19, minutes=44),
        "Fold common synonyms in catalog search",
        'A search for "beans" found nothing: the catalog says "coffee".',
        ("import",), (),
        {
            "storefront/catalog/search.py": [
                (
                    "",
                    "\n# What customers type, and the word the catalog uses for it.\n"
                    'SYNONYMS = {"beans": "coffee", "mug": "cup", "pourover": "pour-over"}\n',
                ),
                (
                    '    """Lower-case the words of *query*."""\n'
                    "    return query.lower().split()\n",
                    '    """Lower-case the words of *query* and fold the synonyms."""\n'
                    "    return [SYNONYMS.get(word, word) for word in query.lower().split()]\n",
                ),
            ],
            "tests/catalog/test_search.py": [("", _SEARCH_TEST)],
        },
    ),
    Commit(
        "import", "Maya Okafor", timedelta(days=11, hours=18, minutes=14),
        "Move the store service out of the monolith",
        "The history before this commit stays in the monolith's repository.",
        (), (), {},
    ),
)
_COMMITS = {commit.key: commit for commit in HISTORY}


def _mockup() -> str:
    """The checkout page as the repository keeps it: without the showcase's own comments."""
    html = (WEB_DIR / "checkout.html").read_text(encoding="utf-8")
    return re.sub(r"<!--.*?-->\n", "", html, flags=re.DOTALL)


def _undo(text: str, edits: list[tuple[str, str]]) -> str:
    """Return *text* as it was before a commit's *edits* of that file."""
    for before, after in reversed(edits):
        if text.count(after) != 1:
            raise ValueError(f"an edit must match once: {after!r}")
        text = text.replace(after, before)
    return text


def _ancestors(key: str) -> set[str]:
    """The commit *key* and every commit it descends from."""
    seen: set[str] = set()
    todo = [key]
    while todo:
        commit = _COMMITS[todo.pop()]
        if commit.key not in seen:
            seen.add(commit.key)
            todo.extend(commit.parents)
    return seen


def _tree_at(key: str, head: dict[str, str]) -> dict[str, str]:
    """The files of commit *key*: *head* with every commit that is not in it undone."""
    kept = _ancestors(key)
    tree = dict(head)
    for commit in HISTORY:
        if commit.key in kept:
            continue
        for path, edits in commit.edits.items():
            if edits is None:
                del tree[path]
            else:
                tree[path] = _undo(tree[path], edits)
    return tree


def _date(commit: Commit) -> str:
    """The commit's author date as ``git log --format=%aI`` prints it."""
    return (world.NOW - commit.ago).isoformat(timespec="seconds")


def _sides(before: str | None, after: str) -> dict[str, Any]:
    """Both sides of one file's change, as ``explorer.git_file_diff`` reports them."""
    return {
        "original": before or "",
        "modified": after,
        "originalMissing": before is None,
        "modifiedMissing": False,
    }


def _git(head: dict[str, str]) -> dict[str, Any]:
    """Everything Source Control asks for: status, log and both sides of each diff.

    The working tree is clean: every file is as the newest commit has it.
    """
    shas: dict[str, str] = {}
    for commit in reversed(HISTORY):
        seed = [*(shas[parent] for parent in commit.parents), commit.author, _date(commit),
                commit.subject]
        shas[commit.key] = hashlib.sha1("\n".join(seed).encode()).hexdigest()
    head_sha = shas[HISTORY[0].key]
    rows = []
    diffs: dict[str, dict[str, dict[str, Any]]] = {}
    for commit in HISTORY:
        sha = shas[commit.key]
        tree = _tree_at(commit.key, head)
        base = _tree_at(commit.parents[0], head) if commit.parents else {}
        changed = sorted(path for path in tree if tree[path] != base.get(path))
        diffs[sha] = {path: _sides(base.get(path), tree[path]) for path in changed}
        rows.append({
            "sha": sha,
            "shortSha": sha[:7],
            "parents": [shas[parent] for parent in commit.parents],
            "author": commit.author,
            "date": _date(commit),
            "refs": list(commit.refs),
            "subject": commit.subject,
            "message": "\n\n".join(filter(None, (commit.subject, commit.body))),
            "files": [
                {"path": path, "status": "M" if path in base else "A"} for path in changed
            ],
        })
    checkout = {
        "path": world.STOREFRONT,
        "name": PurePosixPath(world.STOREFRONT).name,
        "head": head_sha,
        "branch": world.CHECKOUT_BRANCH,
        "detached": False,
        "bare": False,
        "locked": False,
        "prunable": False,
        "current": True,
    }
    return {
        "repo": world.STOREFRONT,
        "branch": world.CHECKOUT_BRANCH,
        "head": head_sha,
        "changes": [],
        "worktree": checkout,
        "commits": rows,
        "diffs": diffs,
    }


def _typed(command: str) -> list[dict[str, Any]]:
    """The keystrokes of *command* as the shell echoes them, two a frame, then the Enter."""
    keys = [{"data": command[at : at + 2], "ms": 50} for at in range(0, len(command), 2)]
    return [*keys, {"data": "\r\n", "ms": 200}]


def _terminal() -> dict[str, Any]:
    """The shell session of the Terminal tab: its first prompt, then what follows it.

    Every chunk is the ``data`` of one ``terminalData`` event; ``ms`` is
    the pause before it, for a typing effect.
    """
    green, red, plain = "\x1b[32m", "\x1b[31m", "\x1b[0m"
    prompt = (
        f"\x1b[1;34m~/work/storefront\x1b[0m \x1b[35m{world.CHECKOUT_BRANCH}{plain}\r\n"
        f"{green}\u276f{plain} "
    )
    # pytest prints a dot per test, here in one burst per test module,
    # and ends the line with the percentage one column before the edge:
    # the cursor goes to the last column, then six columns back.
    dots = (10, 12, 8, 8)
    progress = [
        {"data": f"{green}{'.' * count}{plain}", "ms": pause}
        for count, pause in zip(dots, (300, 200, 250, 150), strict=True)
    ]
    chunks = [
        *_typed(f"uv run pytest {PurePosixPath(TEST_FILE).parent} -q"),
        *progress,
        {"data": f"\x1b[999C\x1b[6D{green}[100%]{plain}\r\n", "ms": 200},
        {"data": f"{green}\x1b[1m{sum(dots)} passed{plain}{green} in 2.41s{plain}\r\n", "ms": 40},
        {"data": "\r\n" + prompt, "ms": 120},
        *_typed("git status -sb"),
        {
            "data": (
                f"## {green}{world.CHECKOUT_BRANCH}{plain}..."
                f"{red}origin/{world.CHECKOUT_BRANCH}{plain}\r\n"
            ),
            "ms": 90,
        },
        {"data": "\r\n" + prompt, "ms": 120},
    ]
    return {"prompt": prompt, "chunks": chunks}


def browser_page(name: str) -> dict[str, str]:
    """Return the Browser tab's page ``name``: its ``html``, its ``url`` and its ``title``."""
    html = (WEB_DIR / f"{name}.html").read_text(encoding="utf-8")
    title = re.search(r"<title>(.*?)</title>", html)
    return {"html": html, "url": BROWSER_URLS[name], "title": title.group(1) if title else name}


def _browser() -> dict[str, Any]:
    """The Browser tab's pages; ``frames`` waits for ``render_browser_frames``."""
    pages = {}
    for name in BROWSER_URLS:
        page = browser_page(name)
        pages[name] = {"url": page["url"], "title": page["title"]}
    return {"name": "Chromium", "home": "stays", "pages": pages, "frames": {}}


def render_browser_frames(
    browser: Browser, scale: float, width: int, height: int
) -> dict[str, str]:
    """Photograph the Browser tab's still pages as the JPEG frames the daemon streams.

    Args:
        browser: A running Playwright browser.
        scale: Device pixels per CSS pixel of the film (the ``scale`` of
            ``app_page.new_context``), so that a frame has one pixel per
            pixel of the picture.
        width: Width of the Browser tab's screen in CSS pixels, as its
            ``browserViewport`` command reports it.
        height: Height of that screen.

    Returns:
        The base64 JPEG of each page by its name (``stays``): the
        ``data`` of its ``browserFrame`` event, and
        what ``daemon_content.js`` serves once the dict is stored as
        ``window.__daemon.data.content.browser.frames``.
    """
    context = browser.new_context(
        viewport={"width": width, "height": height}, device_scale_factor=scale
    )
    page = context.new_page()
    frames = {}
    for name in STILLS:
        page.goto((WEB_DIR / f"{name}.html").as_uri())
        picture = page.screenshot(type="jpeg", quality=92)
        frames[name] = base64.b64encode(picture).decode("ascii")
    context.close()
    return frames


def build() -> dict[str, Any]:
    """Return the area's data, read by ``daemon_content.js`` as ``window.__daemon.data.content``."""
    head = {**_HEAD_TREE, "docs/mockups/checkout.html": _mockup()}
    return {
        "home": world.HOME,
        "root": world.STOREFRONT,
        "files": {f"{world.STOREFRONT}/{path}": text for path, text in head.items()},
        "folders": list(world.WORK_DIRS),
        "git": _git(head),
        "browser": _browser(),
        "terminal": _terminal(),
    }
