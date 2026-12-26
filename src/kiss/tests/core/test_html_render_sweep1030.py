# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The console HTML renderer keeps the spacing the HTML has around inline tags.

``html_to_rich`` used to strip every text node and then put one space in
front of it whenever the text so far did not end in a space, so
punctuation after ``<code>``/``<b>``/``<a>`` was pushed away
(``Run pytest , then commit .``), ``foo<b>bar</b>baz`` gained spaces,
and the space before a link was lost.  It renders every ``finish``
summary in the CLI Result panel.
"""

from __future__ import annotations

from time import thread_time

from kiss.core.html_render import html_to_rich
from kiss.tests.core.test_finish_summary_html_e2e import render_result_panel


def test_result_panel_keeps_punctuation_next_to_inline_tags() -> None:
    out = render_result_panel("<p>Run <code>pytest</code>, then <b>commit</b>.</p>")
    assert "Run pytest, then commit." in out


def test_space_before_a_link_survives_and_none_is_invented_after_it() -> None:
    assert html_to_rich('<p>see <a href="http://x">docs</a>.</p>').plain == (
        "see [http://x] docs."
    )


def test_adjacent_inline_runs_are_not_split_by_invented_spaces() -> None:
    assert html_to_rich("<p>foo<b>bar</b>baz</p>").plain == "foobarbaz"


def test_styled_span_covers_exactly_the_styled_word() -> None:
    text = html_to_rich("<p>a <b>bold</b> tail</p>")
    assert text.plain == "a bold tail"
    bold = [(span.start, span.end) for span in text.spans if "bold" in str(span.style)]
    assert bold == [(2, 6)]


def test_whitespace_at_line_and_cell_ends_is_dropped() -> None:
    assert html_to_rich("<p>x <br> y</p>").plain == "x\ny"
    assert html_to_rich("<p>hello <b>world</b> </p><p>next</p>").plain == (
        "hello world\n\nnext"
    )
    pretty = "<h3>Title</h3>\n<p>text\n</p>\n<ul>\n  <li>\n    item one\n  </li>\n</ul>"
    assert html_to_rich(pretty).plain == "Title\n\ntext\n\n• item one"


def test_pretty_printed_cells_keep_a_two_space_gap_and_empty_cells_keep_theirs() -> None:
    html = (
        "<table>\n<tr>\n<td>\n a \n</td>\n<td> b </td>\n</tr>\n"
        "<tr><td>c</td><td></td><td>d</td></tr>\n</table>"
    )
    assert html_to_rich(html).plain == "a  b\nc    d"
    # Cell and row end tags are optional: a new cell, row or the table's end closes the
    # open cell (and a header's bold), here and in a nested table alike.
    text = html_to_rich("<table><tr><th>Passed<th>Failed<tr><td>14<td>3</table><p>Next</p>")
    assert text.plain == "Passed  Failed\n14  3\n\nNext"
    assert [(s.start, s.end) for s in text.spans] == [(0, 6), (8, 14)]
    nested = "<table><tr><td>a<table><tr><td>x<td>y</table>b<td>c</table>"
    assert html_to_rich(nested).plain == "a\nx  y\nb  c"


def test_preformatted_spaces_survive_line_breaks_and_the_closing_tag() -> None:
    """Only spaces left by whitespace collapsing are cropped, never ``<pre>`` text."""
    assert html_to_rich("<pre>a  <br>b</pre><p>after</p>").plain == "a  \nb\n\nafter"
    assert html_to_rich("<pre>a  </pre><p>after</p>").plain == "a  \n\nafter"
    assert html_to_rich("<pre>x</pre>y <br>z").plain == "x\ny\nz"
    # A result that ends in preformatted text keeps its spaces too.
    assert html_to_rich("<pre>a  </pre>").plain == "a  "
    assert html_to_rich("<p>a </p>\n\n").plain == "a"


def test_an_image_shows_its_alternative_text() -> None:
    """The console showed nothing of an image-only result; the Markdown converter shows its alt."""
    assert html_to_rich('<img alt="Output" src="image.png">').plain == "Output"
    html = 'Before<br><img alt="Chart" src="chart.png"><br>After<img src="x.png">'
    assert html_to_rich(html).plain == "Before\nChart\nAfter"


def test_many_paragraphs_render_in_linear_time() -> None:
    """Every block boundary joined the whole text so far: a 1 MB result took seconds."""
    paragraph = "<p>" + "short paragraph text " * 3 + "</p>\n<table><tr><td>a <td>b </table>"
    times = []
    for count in (1000, 8000):
        # CPU time of this thread: time it spends descheduled under load is not work.
        start = thread_time()
        result = html_to_rich(paragraph * count).plain
        times.append(thread_time() - start)
        assert result == "\n\n".join([("short paragraph text " * 3).strip() + "\n\na  b"] * count)
    # Eight times the input permits 16x time plus scheduler noise, not the quadratic 64x.
    assert times[1] < times[0] * 16 + 0.2, times


def test_an_ordered_list_counts_from_its_start_attribute() -> None:
    """``<ol start="5">`` renders steps 5, 6, 7 on the console, as the web page shows them."""
    html = (
        '<ol start="5"><li>five</li><li>six<ol start="3"><li>three</li></ol></li>'
        '<li>seven</li></ol><ol start="x"><li>one</li></ol>'
    )
    assert html_to_rich(html).plain == "5. five\n6. six\n  3. three\n7. seven\n1. one"


def test_a_block_that_opens_a_list_item_stays_on_the_markers_line() -> None:
    """``<li><p>`` renders ``• text``: the bullet sat alone, its text unindented below."""
    assert html_to_rich("<ul><li><p>one</p></li></ul>").plain == "• one"
    html = "<ul><li><p>one</p><p>two</p></li><li><pre>l1\n  l2</pre></li></ul><p>after</p>"
    assert html_to_rich(html).plain == "• one\n\ntwo\n\n• l1\n  l2\n\nafter"
    html = "<ol><li><div>d</div>tail</li><li><h3>H</h3></li></ol>"
    assert html_to_rich(html).plain == "1. d\ntail\n2. H"
    # A nested list still starts below its item's marker; an empty item still ends its line.
    html = "<ul><li><ul><li>b</li></ul></li><li></li></ul><p>x</p>"
    assert html_to_rich(html).plain == "•\n  • b\n•\n\nx"
