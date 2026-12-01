"""Part 2: theory solvers for conjunctions of literals (congruence closure, Simplex, difference graphs)."""

# Slide text stays one line per item so the source reads like the slide.
# ruff: noqa: E501

from __future__ import annotations

from pptx.enum.text import PP_ALIGN
from pptx.presentation import Presentation as Deck

from slidekit import (
    BLUE,
    GREY,
    LIGHT,
    NAVY,
    ORANGE,
    TEAL,
    WHITE,
    arrow,
    block,
    bullets,
    callout,
    code_box,
    formula,
    frame,
    line,
    node,
    reveal,
    section_slide,
    tag,
    text_box,
)

PART2 = "Part 2  \u00b7  Theory solvers"


def slide_part2(prs: Deck) -> None:
    section_slide(prs, "Part 2  \u00b7  minutes 20 to 34", "Theory solvers",
                  "One theory at a time, conjunctions only: congruence closure, Simplex, difference graphs",
                  "[20:00] Transition: we now build the components. Each one decides conjunctions of literals of a "
                  "single theory. Part 3 makes them talk to each other.")


def slide_contract(prs: Deck) -> None:
    slide = frame(prs, "What we ask of a theory solver", PART2,
                  "[20:00] The contract. Input is a set of literals of one theory, read as a conjunction. Output is "
                  "satisfiable or unsatisfiable. The three extra properties look like implementation details today; they "
                  "are what makes a solver usable inside Simplify (which pushes and pops contexts all the time) and inside "
                  "DPLL(T) (which also wants explanations).")
    block(slide, 0.8, 1.7, 3.3, 1.1, "set of T-literals\nread as a conjunction", LIGHT, NAVY, size=17)
    arrow(slide, 4.1, 2.25, 5.2, 2.25)
    block(slide, 5.2, 1.7, 2.6, 1.1, "T-solver", NAVY, size=20)
    arrow(slide, 7.8, 2.05, 8.9, 1.75)
    arrow(slide, 7.8, 2.45, 8.9, 2.8)
    block(slide, 8.9, 1.4, 3.9, 0.7, "satisfiable, with a model", TEAL, size=16)
    block(slide, 8.9, 2.45, 3.9, 0.7, "unsatisfiable, with an explanation", ORANGE, size=16)
    bullets(slide, 0.5, 3.6, 12.3, 3.3, [
        "Only conjunctions. The search over \u2228 belongs to another component",
        "Three extras that Parts 3 and 4 depend on",
        "  incremental: adding one more literal is cheap",
        "  backtrackable: return to an earlier state without starting over",
        "  talkative: report the equalities it has deduced, and which literals caused a conflict",
    ], size=19)


def slide_cc_algorithm(prs: Deck) -> None:
    slide = frame(prs, "Equality and uninterpreted functions: congruence closure", PART2,
                  "[22:00] The theory says only that = is an equivalence relation and that functions map equal arguments "
                  "to equal results. The decision procedure keeps the subterms in equivalence classes (union-find), merges "
                  "the classes of asserted equations, and closes under congruence. If a disequation ends up inside one "
                  "class the set is unsatisfiable; otherwise the classes themselves are a model. With the methods of "
                  "Downey, Sethi and Tarjan the cost is O(n log n) expected time.")
    formula(slide, 0.5, 1.45, 5.9, 2.2, [
        "x = x",
        "x = y  \u21d2  y = x",
        "x = y \u2227 y = z  \u21d2  x = z",
        "x1 = y1 \u2227 \u2026 \u2227 xn = yn",
        "    \u21d2  f(x1, \u2026, xn) = f(y1, \u2026, yn)",
    ], size=16)
    bullets(slide, 0.5, 3.95, 5.9, 2.9, [
        "Equal arguments give equal results; nothing else is known about f",
        "Unsatisfiable iff a disequation lands inside one class",
        "Otherwise the classes are a model",
        "O(n log n) expected time (Downey, Sethi, Tarjan 1980)",
    ], size=17)
    code_box(slide, 6.8, 1.45, 6.03, 4.6, """
# input: equations s = t, disequations s \u2260 t
put every subterm in a class of its own

for each equation s = t:
    merge the classes of s and t
    repeat until nothing changes:
        # congruence
        if f(s1..sn) and f(t1..tn) have
           si ~ ti for every i:
            merge their classes

if some s \u2260 t has s ~ t: return unsat
return sat
""", size=15, lang="pseudo")
    text_box(slide, 6.8, 6.2, 6.0, 0.5, ["s ~ t  means: s and t are in the same class"], size=14, color=GREY)


CC_TERMS = ["a", "f(a)", "f\u00b2(a)", "f\u00b3(a)", "f\u2074(a)", "f\u2075(a)"]

# One row per step of the worked example: caption and the class (as a colour) of each of the six terms.
CC_ROWS = [
    ("Start: every term is alone", [LIGHT] * 6),
    ("Assert f\u00b3(a) = a.  Congruence: f(a) ~ f\u2074(a), then f\u00b2(a) ~ f\u2075(a)", [TEAL, BLUE, GREY, TEAL, BLUE, GREY]),
    ("Assert f\u2075(a) = a: its class merges with the class of a", [TEAL, BLUE, TEAL, TEAL, BLUE, TEAL]),
    ("Congruence: f\u00b2(a) ~ a gives f\u00b3(a) ~ f(a). One class is left", [TEAL] * 6),
]


def slide_cc_by_hand(prs: Deck) -> None:
    slide = frame(prs, "Congruence closure by hand", PART2,
                  "[24:00] Do this on the board in parallel; each click adds one row. Colours are equivalence classes. "
                  "Row 2: a ~ f3(a) makes f(a) and f(f3(a)) = f4(a) congruent; then f(f(a)) and f(f4(a)) are congruent. "
                  "Row 3: f5(a) = a joins two classes. Row 4: now a ~ f2(a), so f(a) ~ f(f2(a)) = f3(a), and f3(a) is in the "
                  "class of a. Everything is one class, including f(a) and a, which contradicts f(a) \u2260 a.")
    tag(slide, "WORKED EXAMPLE", TEAL)
    formula(slide, 0.5, 1.4, 12.33, 0.7, ["f(f(f(a))) = a   \u2227   f(f(f(f(f(a))))) = a   \u2227   f(a) \u2260 a"], size=18)
    for r, (caption, colors) in enumerate(CC_ROWS):
        y = 2.75 + 1.02 * r
        shapes = [text_box(slide, 0.5, y - 0.33, 4.6, 0.8, [caption], size=14, color=NAVY)]
        for k, (term, color) in enumerate(zip(CC_TERMS, colors, strict=True)):
            shapes.append(node(slide, 5.75 + 1.3 * k, y, 0.92, term, color, NAVY if color == LIGHT else WHITE, size=12))
        if r:
            reveal(slide, shapes)
    reveal(slide, text_box(slide, 0.5, 6.4, 12.3, 0.5, [("f(a) and a are in one class, but f(a) \u2260 a was asserted: unsatisfiable", {"bold": True})],
                           size=17, color=ORANGE))


def slide_egraph(prs: Deck) -> None:
    slide = frame(prs, "The E-graph: Simplify's central data structure", PART2,
                  "[27:00] The example is the one the Simplify paper uses. An E-graph is a term DAG (shared subterms) plus "
                  "an equivalence relation on its nodes that is kept congruence-closed. A node carries a function symbol "
                  "and has an edge to each argument. Follow the four steps: after step 3 the nodes a, f(a,b), f(f(a,b),b) "
                  "and c are one class (green). Step 4 wants to merge g(a) with g(c), which the disequality forbids (the "
                  "dashed line). In Simplify a disequality is literally a 'forbidden merge', predicates "
                  "are terms equal to a special node @true, and every merge is logged so that Pop can undo it.")
    formula(slide, 0.5, 1.4, 6.2, 0.7, ["f(a,b) = a  \u2227  f(f(a,b),b) = c  \u2227  g(a) \u2260 g(c)"], size=15)
    centers = {"a": (1.7, 6.05), "b": (3.5, 6.05), "c": (6.0, 6.05), "f1": (2.6, 4.95), "f2": (3.5, 3.95),
               "ga": (1.1, 3.0), "gc": (6.0, 3.0)}
    for parent, child in [("f1", "a"), ("f1", "b"), ("f2", "f1"), ("f2", "b"), ("ga", "a"), ("gc", "c")]:
        (x1, y1), (x2, y2) = centers[parent], centers[child]
        line(slide, x1, y1, x2, y2, GREY, 1.25)
    line(slide, 1.45, 3.0, 5.65, 3.0, ORANGE, 1.5, dashed=True)
    text_box(slide, 1.45, 2.5, 4.2, 0.35, ["congruence asks for this merge; g(a) \u2260 g(c) forbids it"], size=12, color=ORANGE,
             align=PP_ALIGN.CENTER)
    labels = {"a": ("a", TEAL), "b": ("b", GREY), "c": ("c", TEAL), "f1": ("f", TEAL), "f2": ("f", TEAL),
              "ga": ("g", ORANGE), "gc": ("g", ORANGE)}
    for key, (label, color) in labels.items():
        node(slide, *centers[key], 0.7, label, color, size=16)
    for x, y, term in [(3.9, 3.78, "f(f(a,b),b)"), (1.5, 4.25, "f(a,b)"), (0.4, 3.35, "g(a)"), (6.2, 3.35, "g(c)")]:
        text_box(slide, x, y, 1.8, 0.3, [term], size=12, color=GREY, font="Menlo")
    text_box(slide, 0.5, 6.5, 6.2, 0.3, ["green: one class after step 3.   grey: a class of its own."], size=12, color=GREY)
    bullets(slide, 7.1, 1.4, 5.73, 3.2, [
        "1.  f(a,b) = a: merge the two nodes",
        "2.  congruence: f(f(a,b),b) ~ f(a,b)",
        "3.  f(f(a,b),b) = c: merge, so a ~ c",
        "4.  congruence wants g(a) ~ g(c), but that merge is forbidden: unsatisfiable",
    ], size=17)
    callout(slide, 7.1, 4.6, 5.73, 2.25, "What Simplify stores", [
        "Term DAG + equivalence classes, always congruence-closed",
        "A disequality is a forbidden merge",
        "Every merge is logged, so backtracking is an undo",
    ], size=15)


def slide_simplex(prs: Deck) -> None:
    slide = frame(prs, "Linear arithmetic: Simplex as a satisfiability procedure", PART2,
                  "[29:30] We do not optimise anything; Simplex is used only to decide feasibility. The tableau writes "
                  "some unknowns as linear combinations of the others, every constraint is a bound on one unknown, and "
                  "pivoting repairs violated bounds until all hold or one row proves that they cannot. It is complete over "
                  "the rationals. Simplify's module is incomplete over the integers: it rewrites x < y to x \u2264 y \u2212 1 and adds "
                  "a few heuristics. The panel on the right matters for Part 3: an arithmetic solver can discover that two "
                  "unknowns must be equal.")
    bullets(slide, 0.5, 1.45, 6.4, 5.4, [
        "Each constraint becomes a bound on one unknown of a tableau",
        "Assert a literal: tighten a bound, then pivot until every bound holds",
        "No pivot possible: that row proves the constraints infeasible",
        "Complete over the rationals; exponential in the worst case, a few pivots per assertion in practice",
        "Integers need more (branch and bound, cuts). Simplify uses heuristics and is incomplete there",
    ], size=18)
    text_box(slide, 7.3, 1.4, 5.5, 0.4, [("Constraints can force equalities", {"bold": True})], size=17)
    formula(slide, 7.3, 1.9, 5.53, 0.75, ["x \u2264 y     y + z \u2264 x     0 \u2264 z"], size=17)
    formula(slide, 7.3, 2.85, 5.53, 2.0, [
        "y + z \u2264 x \u2264 y      so  z \u2264 0",
        "0 \u2264 z              so  z = 0",
        "y \u2264 x  and  x \u2264 y  so  x = y",
    ], size=16)
    callout(slide, 7.3, 5.1, 5.53, 1.6, "Keep in mind", [
        "x = y and z = 0 are consequences no single constraint states. Part 3 sends them to another solver.",
    ], accent=ORANGE, size=15)


def slide_difference(prs: Deck) -> None:
    slide = frame(prs, "Difference logic: a shortest-path problem", PART2,
                  "[32:30] A cheap fragment of linear arithmetic: every atom bounds the difference of two variables. Build "
                  "a graph with an edge from y to x of weight c for x \u2212 y \u2264 c. The constraints are satisfiable iff the "
                  "graph has no negative cycle; Bellman\u2013Ford finds one in O(V\u00b7E). In the example the cycle x, z, y has weight "
                  "1 \u2212 4 + 2 = \u22121: adding the three constraints gives 0 \u2264 \u22121. The cycle is also the explanation of the "
                  "conflict, which is the property DPLL(T) will ask for in Part 4. That finishes Part 2.")
    bullets(slide, 0.5, 1.45, 6.5, 3.6, [
        "Atoms x \u2212 y \u2264 c: scheduling, timing, many array-bound checks",
        "Graph: one node per variable, an edge y \u2192 x of weight c for x \u2212 y \u2264 c",
        "Satisfiable iff there is no negative cycle (Bellman\u2013Ford)",
        "A negative cycle is the explanation: exactly the literals that clash",
    ], size=18)
    formula(slide, 0.5, 5.1, 6.5, 1.6, [
        "x \u2212 y \u2264 2     y \u2212 z \u2264 \u22124     z \u2212 x \u2264 1",
        [("sum:  0 \u2264 \u22121   unsatisfiable", ORANGE)],
    ], size=16)
    arrow(slide, 11.25, 2.4, 8.75, 2.4, ORANGE, 2.0)
    arrow(slide, 8.5, 2.75, 9.75, 4.75, ORANGE, 2.0)
    arrow(slide, 10.25, 4.75, 11.5, 2.75, ORANGE, 2.0)
    for label, (cx, cy) in {"x": (8.3, 2.4), "y": (11.7, 2.4), "z": (10.0, 5.1)}.items():
        node(slide, cx, cy, 0.9, label, NAVY, size=20)
    text_box(slide, 9.75, 1.9, 0.6, 0.4, ["2"], size=18, color=ORANGE, font="Menlo")
    text_box(slide, 8.55, 3.65, 0.6, 0.4, ["1"], size=18, color=ORANGE, font="Menlo")
    text_box(slide, 11.05, 3.65, 0.8, 0.4, ["\u22124"], size=18, color=ORANGE, font="Menlo")
    text_box(slide, 7.6, 6.0, 5.2, 0.5, ["cycle weight  1 + (\u22124) + 2 = \u22121"], size=16, color=GREY)
