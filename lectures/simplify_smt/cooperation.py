"""Part 3: cooperating decision procedures (Nelson-Oppen equality sharing) and the Simplify prover.

The worked examples on the Simplify slides are the ones of Detlefs, Nelson and Saxe,
"Simplify: A Theorem Prover for Program Checking", J. ACM 52(3), 2005.
"""

# Slide text stays one line per item so the source reads like the slide.
# ruff: noqa: E501

from __future__ import annotations

from pptx.presentation import Presentation as Deck

from slidekit import (
    BLUE,
    GREY,
    LIGHT,
    NAVY,
    ORANGE,
    TEAL,
    arrow,
    block,
    bullets,
    callout,
    code_box,
    formula,
    frame,
    rect,
    reveal,
    section_slide,
    tag,
    text_box,
)

PART3 = "Part 3  \u00b7  Cooperation: Nelson\u2013Oppen and Simplify"


def slide_part3(prs: Deck) -> None:
    section_slide(prs, "Part 3  \u00b7  minutes 34 to 58", "Cooperating decision procedures",
                  "Nelson\u2013Oppen equality sharing, and how Simplify builds a prover around it",
                  "[34:00] Transition: we have solvers for single theories. Verification conditions mix theories, so the "
                  "solvers must be combined. This part is the core of the lecture.")


def slide_combination_problem(prs: Deck) -> None:
    slide = frame(prs, "One formula, two theories", PART3,
                  "[34:00] This is the example the Simplify paper uses to explain equality sharing. Green symbols belong to "
                  "the theory of equality with uninterpreted functions, blue ones to linear arithmetic. The formula is "
                  "unsatisfiable, but each solver sees only part of the reason. Nelson and Oppen's idea (TOPLAS 1979, and "
                  "Nelson's thesis of the same year): keep the solvers separate and let them exchange the equalities they "
                  "deduce between shared variables.")
    formula(slide, 0.5, 1.45, 12.33, 1.0, [
        [("f(f(x)", TEAL), (" \u2212 ", BLUE), ("f(y)) \u2260 f(z)", TEAL), ("   \u2227   ", NAVY),
         ("x \u2264 y   \u2227   y + z \u2264 x   \u2227   0 \u2264 z", BLUE)],
    ], size=21)
    block(slide, 0.5, 2.8, 5.9, 0.6, "Equality solver (E-graph)", TEAL, size=17)
    bullets(slide, 0.5, 3.55, 5.9, 1.6, [
        "knows that f is a function",
        "has no idea what \u2212, + and \u2264 mean",
    ], size=17)
    block(slide, 6.93, 2.8, 5.9, 0.6, "Arithmetic solver (Simplex)", BLUE, size=17)
    bullets(slide, 6.93, 3.55, 5.9, 1.6, [
        "knows \u2212, + and \u2264",
        "treats f(x), f(y), f(z) as unrelated unknowns",
    ], size=17)
    callout(slide, 0.5, 5.2, 12.33, 1.55, "Nelson and Oppen, 1979: simplification by cooperating decision procedures", [
        "Each procedure works on its own part of the formula and tells the others every equality between shared variables that its part implies. Simplify calls this equality sharing.",
    ], accent=ORANGE, size=16)


def slide_purify(prs: Deck) -> None:
    slide = frame(prs, "Step 1: purify the formula", PART3,
                  "[35:30] An alien subterm is one whose function symbol belongs to the other theory. Give each a fresh "
                  "name, starting from the inside: g2 and g3 name the f-terms under the minus, g1 names the difference under "
                  "f. The two parts together are satisfiable iff the original formula is. The shared variables are the only "
                  "channel between the solvers. Simplify does not rewrite the formula; it creates an E-node for every term "
                  "and links arithmetic terms to Simplex unknowns, which has the same effect.")
    tag(slide, "WORKED EXAMPLE", TEAL)
    text_box(slide, 0.5, 1.4, 12.3, 0.5, ["Name every alien subterm (its function symbol belongs to the other theory) with a fresh variable:"], size=17)
    formula(slide, 0.5, 1.95, 12.33, 0.75, ["g1 = f(x) \u2212 f(y)        g2 = f(x)        g3 = f(y)"], size=18)
    block(slide, 0.5, 3.0, 5.9, 0.55, "Equality part E", TEAL, size=16)
    formula(slide, 0.5, 3.55, 5.9, 1.95, ["f(g1) \u2260 f(z)", "f(x) = g2", "f(y) = g3"], size=18)
    block(slide, 6.93, 3.0, 5.9, 0.55, "Arithmetic part R", BLUE, size=16)
    formula(slide, 6.93, 3.55, 5.9, 1.95, ["g1 = g2 \u2212 g3", "x \u2264 y        y + z \u2264 x", "0 \u2264 z"], size=18)
    callout(slide, 0.5, 5.75, 12.33, 1.05, "Shared variables: x, y, z, g1, g2, g3", [
        "E \u2227 R is satisfiable iff the original formula is. Each part is now pure: one theory, one solver.",
    ], size=15)


# The message sequence of the worked example: (lane, deduction, equality sent to the other lane).
EXCHANGE = [
    (0, "x \u2264 y,  y + z \u2264 x,  0 \u2264 z  force  x = y", "x = y"),
    (1, "x = y  gives  f(x) = f(y),  so  g2 = g3", "g2 = g3"),
    (0, "g1 = g2 \u2212 g3 = 0  and  z = 0,  so  g1 = z", "g1 = z"),
    (1, "g1 = z  gives  f(g1) = f(z),  but  f(g1) \u2260 f(z)", ""),
]


def slide_propagate(prs: Deck) -> None:
    slide = frame(prs, "Step 2: exchange equalities until someone objects", PART3,
                  "[37:30] One click per step. Arithmetic deduces x = y (we derived it on the Simplex slide) and sends it. "
                  "Congruence then gives g2 = g3, which goes back. Arithmetic now knows g1 = 0 and z = 0, so g1 = z. The "
                  "E-graph merges g1 with z, congruence merges f(g1) with f(z), and that merge is forbidden. Four local "
                  "deductions and three messages; neither solver ever saw the other's symbols.")
    tag(slide, "WORKED EXAMPLE", TEAL)
    block(slide, 0.5, 1.4, 5.3, 0.55, "Arithmetic part R  (Simplex)", BLUE, size=16)
    block(slide, 7.53, 1.4, 5.3, 0.55, "Equality part E  (E-graph)", TEAL, size=16)
    for k, (lane, deduction, message) in enumerate(EXCHANGE):
        y = 2.2 + 1.08 * k
        last = not message
        shapes = [block(slide, 0.5 if lane == 0 else 7.53, y, 5.3, 0.8, deduction, ORANGE if last else LIGHT,
                        LIGHT if last else NAVY, size=13, bold=False, font="Menlo")]
        if message:
            x1, x2 = (5.8, 7.53) if lane == 0 else (7.53, 5.8)
            shapes.append(arrow(slide, x1, y + 0.4, x2, y + 1.48, BLUE if lane == 0 else TEAL, 2.25))
            shapes.append(text_box(slide, 5.85, y + 0.02, 1.65, 0.4, [(message, {"bold": True})], size=14,
                                   color=BLUE if lane == 0 else TEAL, font="Menlo"))
        reveal(slide, shapes)
    reveal(slide, text_box(slide, 0.5, 6.45, 12.3, 0.45, [("Unsatisfiable: four local deductions, three messages", {"bold": True})],
                           size=17, color=ORANGE))


def slide_no_procedure(prs: Deck) -> None:
    slide = frame(prs, "Nelson\u2013Oppen: the procedure and its fine print", PART3,
                  "[40:00] The loop on the left is the whole method for two theories. It is a decision procedure for the "
                  "union of the theories under three conditions. Stably infinite: every satisfiable formula has a model "
                  "with an infinite universe (fixed-width bitvectors are not). Convex: next slide. History worth telling: "
                  "the 1979 paper stated completeness with only the first condition; Oppen's 1980 paper added stable "
                  "infiniteness and gave the first correct proof. For convex theories with polynomial solvers the "
                  "combination is polynomial too.")
    code_box(slide, 0.5, 1.45, 6.1, 4.75, """
purify F into F1 (theory T1) and F2 (theory T2)

loop:
    if F1 is T1-unsat or F2 is T2-unsat:
        return unsat
    if F1 implies a new equality u = v
       between shared variables:
        add u = v to F2
    elif F2 implies a new u = v:
        add u = v to F1
    else:
        return sat
""", size=15, lang="pseudo")
    callout(slide, 6.9, 1.45, 5.93, 3.3, "Complete when", [
        "1.  the signatures share nothing but =",
        "2.  both theories are stably infinite: every satisfiable formula has an infinite model",
        "3.  both theories are convex (otherwise: next slide)",
    ], size=16)
    callout(slide, 6.9, 4.95, 5.93, 1.8, "History", [
        "Condition 2 is missing from the 1979 paper. Oppen (1980) added it and gave the first correct completeness proof.",
    ], accent=ORANGE, size=15)
    text_box(slide, 0.5, 6.35, 6.1, 0.5, ["Polynomial if both solvers are, in the convex case"], size=15, color=GREY)


def slide_convexity(prs: Deck) -> None:
    slide = frame(prs, "Convexity: when one equality is not enough", PART3,
                  "[42:30] Definition first, then the exercise. Over the integers, 1 \u2264 x \u2264 2 implies x = 1 or x = 2 but "
                  "neither equality on its own, so the arithmetic solver has no single equality to send, and the loop of "
                  "the previous slide would wrongly answer sat. The repair: propagate the disjunction and split on it. Each "
                  "branch closes by congruence. With case splits the combination is NP-hard, and somebody has to organise "
                  "the search. In Simplify that is the backtracking procedure Sat, coming up.")
    tag(slide, "TRY IT")
    callout(slide, 0.5, 1.45, 6.1, 1.75, "Convex theory", [
        "If a conjunction of literals implies u1 = v1 \u2228 \u2026 \u2228 un = vn, then it implies one of the ui = vi.",
    ], size=16)
    block(slide, 0.5, 3.4, 3.0, 0.5, "convex", TEAL, size=14)
    block(slide, 3.6, 3.4, 3.0, 0.5, "not convex", ORANGE, size=14)
    rect(slide, 0.5, 3.9, 3.0, 1.2, LIGHT)
    rect(slide, 3.6, 3.9, 3.0, 1.2, LIGHT)
    text_box(slide, 0.6, 3.98, 2.8, 1.1, ["equality + functions", "linear real arithmetic"], size=14)
    text_box(slide, 3.7, 3.98, 2.8, 1.1, ["linear integer arithmetic", "arrays"], size=14)
    text_box(slide, 6.9, 1.4, 5.9, 0.4, [("x is an integer. Which equality can arithmetic send?", {"bold": True})], size=17)
    formula(slide, 6.9, 1.9, 5.93, 1.3, ["1 \u2264 x  \u2227  x \u2264 2", "\u2227  f(x) \u2260 f(1)  \u2227  f(x) \u2260 f(2)"], size=17)
    reveal(slide, callout(slide, 6.9, 3.4, 5.93, 3.35, "Answer: none, and yet it is unsatisfiable", [
        "Arithmetic implies x = 1 \u2228 x = 2, but neither equality alone.",
        "Send the disjunction and split:",
        ("x = 1   contradicts  f(x) \u2260 f(1)", {"font": "Menlo", "size": 14}),
        ("x = 2   contradicts  f(x) \u2260 f(2)", {"font": "Menlo", "size": 14}),
        "Case splits need a search procedure.",
    ], accent=ORANGE, size=15))
    text_box(slide, 0.5, 5.4, 6.1, 1.3, ["Non-convex theories force the combination to branch. Simplify's search does the branching."], size=15, color=GREY)


def slide_simplify_intro(prs: Deck) -> None:
    slide = frame(prs, "Simplify: the prover behind extended static checking", PART3,
                  "[45:00] Who, where, what for. David Detlefs, Greg Nelson and James Saxe built Simplify at the Systems "
                  "Research Center in Palo Alto (DEC, then Compaq, then HP Labs) as the proof engine of the extended static "
                  "checkers ESC/Modula-3 and ESC/Java. It is written in Modula-3. The journal paper appeared in 2005 and is "
                  "109 pages long; it describes the prover in enough detail to reimplement it. The scale number is from "
                  "the paper's performance section. Outside ESC it was used by SLAM, KeY and the Denali superoptimizer.")
    bullets(slide, 0.5, 1.45, 7.3, 5.4, [
        "Detlefs, Nelson and Saxe, Systems Research Center (DEC, Compaq, HP Labs); written in Modula-3",
        "Proof engine of ESC/Modula-3 and ESC/Java; also used by SLAM, KeY and the Denali superoptimizer",
        "Input: an untyped first-order formula with quantifiers",
        "Output: valid, or a counterexample context with labels",
        "Complete for equality and for linear rational arithmetic",
        "Heuristic, and incomplete, for integers and for quantifiers",
    ], size=18)
    callout(slide, 8.2, 1.45, 4.63, 2.2, "The paper", [
        "Simplify: A Theorem Prover for Program Checking",
        "J. ACM 52(3), 2005, pages 365\u2013473",
    ], size=15)
    callout(slide, 8.2, 3.85, 4.63, 2.6, "Scale", [
        "ESC/Java checked its own front end with Simplify:",
        "2331 routines, 29431 proof obligations, 91 minutes.",
    ], accent=ORANGE, size=15)


def slide_simplify_architecture(prs: Deck) -> None:
    slide = frame(prs, "Inside Simplify", PART3,
                  "[46:30] Read the picture left to right, then top to bottom. The conjecture is negated and Skolemized; "
                  "clauses are produced lazily. The context holds literals and clauses. Literals live in the theory "
                  "modules: the E-graph and the Simplex tableau, which share equalities. The search procedure Sat picks a "
                  "literal of some clause, pushes, asserts it, and recurses; a contradiction closes the branch. The matcher "
                  "looks for trigger instances in the E-graph and feeds instances of quantified facts back as new clauses. "
                  "If every branch closes the conjecture is valid; an open branch is reported as a counterexample context.")
    block(slide, 0.5, 1.45, 2.3, 0.8, "conjecture G", LIGHT, NAVY, size=16)
    arrow(slide, 2.8, 1.85, 3.4, 1.85)
    block(slide, 3.4, 1.45, 3.9, 0.8, "query \u00acG\nSkolemized, clauses built lazily", LIGHT, NAVY, size=16)
    arrow(slide, 5.35, 2.25, 5.35, 2.75)
    rect(slide, 0.5, 2.75, 8.6, 3.95, LIGHT)
    text_box(slide, 0.65, 2.8, 4.0, 0.3, [("CONTEXT  =  LITERALS  +  CLAUSES", {"bold": True})], size=10, color=GREY)
    block(slide, 0.85, 3.3, 3.2, 1.15, "E-graph\nequality, uninterpreted functions", TEAL, size=17)
    block(slide, 5.55, 3.3, 3.2, 1.15, "Simplex\nlinear arithmetic", BLUE, size=17)
    arrow(slide, 4.05, 3.7, 5.55, 3.7, TEAL, 2.0)
    arrow(slide, 5.55, 4.1, 4.05, 4.1, BLUE, 2.0)
    text_box(slide, 4.1, 3.3, 1.45, 0.3, ["equalities"], size=11, color=GREY)
    block(slide, 0.85, 5.3, 3.2, 1.1, "Matcher\nquantified facts, triggers", NAVY, size=17)
    block(slide, 5.55, 5.3, 3.2, 1.1, "Clause set", GREY, size=17)
    arrow(slide, 2.45, 4.45, 2.45, 5.3)
    text_box(slide, 2.55, 4.68, 2.0, 0.3, ["terms to match"], size=11, color=GREY)
    arrow(slide, 4.05, 5.85, 5.55, 5.85)
    text_box(slide, 4.12, 5.5, 1.4, 0.3, ["instances"], size=11, color=GREY)
    block(slide, 9.6, 2.75, 3.23, 1.5, "Sat: backtracking search\ncase split, Push, AssertLit, Pop", ORANGE, size=16)
    arrow(slide, 9.6, 3.5, 9.1, 3.5, ORANGE, 2.0)
    arrow(slide, 11.2, 4.25, 11.2, 4.75)
    block(slide, 9.6, 4.75, 3.23, 0.8, "all branches refuted\nG is valid", TEAL, size=15)
    block(slide, 9.6, 5.7, 3.23, 1.0, "an open branch\ncounterexample context, labels", NAVY, size=15)


def slide_simplify_search(prs: Deck) -> None:
    slide = frame(prs, "The search: case splits over a context", PART3,
                  "[48:30] The code is the paper's first version of Sat, lightly reformatted. lits and cls are the literal "
                  "set and the clause set of the context; Refine does unit propagation and removes false literals; refuted "
                  "is set by AssertLit when a theory module finds a contradiction. The example is the paper's own. The "
                  "query has one clause with two literals. Each case is refuted by the arithmetic module, so the query is "
                  "unsatisfiable and the conjecture valid. In the paper's words: the paths are chosen by the propositional "
                  "structure, the consistency test on each path is domain-specific.")
    tag(slide, "WORKED EXAMPLE", TEAL)
    code_box(slide, 0.5, 1.45, 6.2, 4.6, """
proc Sat():
    Refine()
    if refuted: return
    if cls is empty:
        output lits        # a counterexample
        return
    choose a clause c in cls
       and a literal l in c
    Push()
    AssertLit(l); delete c from cls
    Sat()                  # case: l holds
    Pop()
    delete l from c
    Sat()                  # the other cases
""", size=14, lang="pseudo")
    text_box(slide, 0.5, 6.2, 6.2, 0.6, ["Paths follow the propositional structure; each path is checked by the theory modules."], size=14, color=GREY)
    formula(slide, 7.0, 1.45, 5.83, 1.25, ["conjecture   x < y \u21d2 (x \u2212 1 < y \u2227 x < y + 2)", "query        x < y \u2227 (x \u2212 1 \u2265 y \u2228 x \u2265 y + 2)"], size=13)
    block(slide, 8.7, 2.95, 2.4, 0.6, "assert  x < y", NAVY, size=14, font="Menlo")
    left = [arrow(slide, 9.4, 3.55, 8.4, 4.1), block(slide, 7.0, 4.1, 2.8, 0.6, "case  x \u2212 1 \u2265 y", LIGHT, NAVY, size=14, font="Menlo"),
            block(slide, 7.0, 4.8, 2.8, 0.6, "inconsistent", ORANGE, size=14)]
    right = [arrow(slide, 10.4, 3.55, 11.4, 4.1), block(slide, 10.03, 4.1, 2.8, 0.6, "case  x \u2265 y + 2", LIGHT, NAVY, size=14, font="Menlo"),
             block(slide, 10.03, 4.8, 2.8, 0.6, "inconsistent", ORANGE, size=14)]
    reveal(slide, left)
    reveal(slide, right)
    reveal(slide, block(slide, 7.0, 5.7, 5.83, 0.7, "every case refuted: the conjecture is valid", TEAL, size=16))


def slide_simplify_sharing(prs: Deck) -> None:
    slide = frame(prs, "Equality sharing inside Simplify", PART3,
                  "[51:00] How the Nelson\u2013Oppen loop looks in a real prover. There is no purification pass. Every ground "
                  "term has an E-node; if its function symbol is arithmetic, the node and its arguments also get Simplex "
                  "unknowns, and one tableau row relates them (the code is the paper's fragment for a term q + r with "
                  "E-node p). Two invariants keep the modules in step: equivalent E-nodes with unknowns are equal in the "
                  "tableau, and unknowns the tableau forces equal have their E-nodes merged. Each module's AssertLit "
                  "checks consistency, propagates, and records enough to undo.")
    bullets(slide, 0.5, 1.45, 6.5, 5.4, [
        "No purification pass: every ground term gets an E-node",
        "A term with an arithmetic operator also gets a Simplex unknown, linked to its E-node",
        "E-graph to Simplex: two classes with unknowns merge, so assert the equality in the tableau",
        "Simplex to E-graph: the tableau forces two unknowns equal, so merge their E-nodes",
        "A contradiction in either module sets refuted",
        "Each module keeps an undo stack for Push and Pop",
    ], size=17)
    text_box(slide, 7.4, 1.4, 5.4, 0.4, [("The paper's code for a term  q + r  with E-node p", {"bold": True})], size=15)
    code_box(slide, 7.4, 1.9, 5.43, 2.0, """
var u = Simplex.UnknownForEnode(p.root),
    v = Simplex.UnknownForEnode(q.root),
    w = Simplex.UnknownForEnode(r.root)
in  Simplex.AssertLit(u = v + w)
""", size=13, lang="pseudo")
    block(slide, 7.4, 4.3, 2.2, 0.9, "E-graph", TEAL, size=17)
    block(slide, 10.63, 4.3, 2.2, 0.9, "Simplex", BLUE, size=17)
    arrow(slide, 9.6, 4.55, 10.63, 4.55, TEAL, 2.0)
    arrow(slide, 10.63, 4.95, 9.6, 4.95, BLUE, 2.0)
    text_box(slide, 7.4, 5.4, 5.43, 1.3, [
        "Non-convex facts (integers, select and store) show up as clauses, so the search splits on them.",
    ], size=15, color=GREY)


def slide_triggers(prs: Deck) -> None:
    slide = frame(prs, "Quantifiers: instantiate by matching in the E-graph", PART3,
                  "[52:30] Verification conditions come with background axioms, so the prover cannot ignore quantifiers, "
                  "and no decision procedure exists. Simplify instantiates a quantified fact only when one of its triggers "
                  "matches a term represented in the E-graph. Matching is modulo the equalities known so far, which finds "
                  "instances a syntactic matcher misses: in step 2 the term g(g(a)) was never written down, but g(f(g(a))) "
                  "is, and f(g(a)) equals g(a). Trigger choice is a trade: the liberal trigger cons(x, y) proves "
                  "cons(a,b) = cons(c,d) implies a = c, the conservative car(cons(x, y)) does not. Too liberal and the "
                  "prover drowns in instances or loops.")
    tag(slide, "WORKED EXAMPLE", TEAL)
    bullets(slide, 0.5, 1.45, 6.3, 5.4, [
        "Background axioms are quantified: \u2200x, y. car(cons(x, y)) = x",
        "A trigger is a term (or set of terms) containing the bound variables",
        "Instantiate only where a trigger matches a term in the E-graph, modulo its equalities",
        "Liberal trigger cons(x, y): more instances. Conservative car(cons(x, y)): fewer, and some proofs are missed",
        "Sound but incomplete; a bad trigger causes a matching loop",
    ], size=17)
    formula(slide, 7.1, 1.45, 5.73, 1.65, [
        "\u2200x. f(x) = x          trigger f(x)",
        "\u2200x. g(g(x)) = x       trigger g(g(x))",
        "prove   g(f(g(a))) = a",
    ], size=14)
    steps = [
        "1.  f(g(a)) is in the E-graph: match x := g(a), add f(g(a)) = g(a)",
        "2.  now g(f(g(a))) ~ g(g(a)): the trigger g(g(x)) matches with x := a",
        "3.  add g(g(a)) = a, so g(f(g(a))) ~ a: proved",
    ]
    for k, step in enumerate(steps):
        reveal(slide, block(slide, 7.1, 3.3 + 0.95 * k, 5.73, 0.82, step, LIGHT, NAVY, size=14, bold=False))
    text_box(slide, 7.1, 6.2, 5.73, 0.6, ["Step 2 needs matching modulo equality: g(g(a)) was never written."], size=14, color=ORANGE)


def slide_labels(prs: Deck) -> None:
    slide = frame(prs, "When the proof fails: counterexample contexts and labels", PART3,
                  "[55:00] A prover for program checking fails often, because programs have bugs and specifications are "
                  "incomplete. What it says then matters as much as its proofs. Simplify can print the counterexample "
                  "context, but for a ten-page conjecture that is a ten-page answer. Labels fix this: L : P means P, and "
                  "asks the prover to print L when P is true and relevant in the counterexample; L* : P prints L when P is "
                  "false there. ESC names its labels after the source line and the kind of check, so the user sees a "
                  "warning about line 10, not a formula. Because the prover is incomplete, the warning is a potential "
                  "error, not a certain one.")
    bullets(slide, 0.5, 1.45, 6.3, 3.6, [
        "An open branch is a counterexample context: the literals Simplify could not refute",
        "A label is a name attached to a subformula; it is printed when that subformula matters to the counterexample",
        "ESC labels every check with its source line and the kind of error",
    ], size=17)
    formula(slide, 7.1, 1.45, 5.73, 1.9, [
        "Precondition \u21d2",
        "    |Null@10|* : p \u2260 null",
        "  \u2227 |IndexNegative@11|* : i \u2265 0",
        "  \u2227 \u2026",
    ], size=15)
    text_box(slide, 7.1, 3.45, 5.73, 0.7, ["A dereference of p on line 10 and an access a[i] on line 11, as labelled by ESC"], size=13, color=GREY)
    callout(slide, 0.5, 5.0, 12.33, 1.75, "Detlefs, Nelson and Saxe", [
        "\u201cIf a ten-page conjecture includes the unprovable conjunct i \u2265 0, a ten-page error context that includes the formula i < 0 is not a very specific indication of the problem. We would rather have an output like \u2018Can\u2019t prove i \u2265 0 (page 10, line 30)\u2019.\u201d",
    ], accent=ORANGE, size=15)
    callout(slide, 7.1, 4.2, 5.73, 0.7, "Today: models, unsat cores, proofs", [], size=12)


def slide_simplify_lessons(prs: Deck) -> None:
    slide = frame(prs, "What Simplify got right, and what it left open", PART3,
                  "[56:30] The left column is still how SMT solvers work. The right column is the authors' own assessment "
                  "at the end of the paper, and the quotations are theirs. Point 1: SAT solvers of the Chaff generation "
                  "search far better than Simplify's backtracking. Point 2: when a theory module finds a contradiction deep "
                  "in the search, Simplify only knows that the last case split was involved. If the module named the few "
                  "literals responsible, the search could learn a clause and never repeat the mistake. Three groups built "
                  "that architecture around 2002 and 2003 under three names. That is Part 4.")
    block(slide, 0.5, 1.45, 5.9, 0.55, "Got right", TEAL, size=16)
    bullets(slide, 0.5, 2.15, 5.9, 3.3, [
        "Equality sharing around one E-graph: incremental and undoable",
        "Matching in the E-graph makes quantified axioms usable",
        "Labels turn a failed proof into a message about the program",
        "Automatic: no user guidance per proof",
    ], size=17)
    block(slide, 6.93, 1.45, 5.9, 0.55, "Left open, in the authors' words", ORANGE, size=16)
    bullets(slide, 6.93, 2.15, 5.9, 3.3, [
        "The backtracking search \u201chad been far surpassed by recently developed fast SAT solvers\u201d",
        "On a conflict the decision procedures \u201csupply no information about which of the other assertions in the context contributed to the inconsistency\u201d",
    ], size=17)
    callout(slide, 0.5, 5.55, 12.33, 1.25, "The repair has three names", [
        "explicated clauses (Flanagan, Joshi, Ou, Saxe 2003)  \u00b7  conflict clauses (Barrett, Dill, Stump 2002)  \u00b7  lemmas on demand (de Moura, Rue\u00df 2002)",
    ], size=15)
