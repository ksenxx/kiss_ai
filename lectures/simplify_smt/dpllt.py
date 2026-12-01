"""Part 4 and the wrap-up: lazy SMT, DPLL(T), SMT-LIB, Z3, then comparison, take-aways and exercises."""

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
    line,
    node,
    reveal,
    section_slide,
    table,
    tag,
    text_box,
)

PART4 = "Part 4  \u00b7  Modern SMT solvers"
WRAP = "Wrap-up"


def slide_part4(prs: Deck) -> None:
    section_slide(prs, "Part 4  \u00b7  minutes 58 to 72", "Modern SMT solvers",
                  "A SAT solver in the driver's seat: lazy SMT, DPLL(T), SMT-LIB, Z3",
                  "[58:00] Transition: keep the cooperating theory solvers of Part 3, replace the search on top of them.")


# (year, event, colour); markers alternate above and below the time line.
TIMELINE = [
    ("1979", "Nelson\u2013Oppen: cooperating decision procedures", NAVY),
    ("1980", "Fast congruence closure", NAVY),
    ("1984", "Shostak: canonizers and solvers", NAVY),
    ("1990s", "Simplify drives ESC/Modula-3, then ESC/Java", ORANGE),
    ("2001", "Chaff: SAT solvers become fast", TEAL),
    ("2002\u201303", "SAT search + theory checks, under three names", TEAL),
    ("2003", "SMT-LIB initiative starts", TEAL),
    ("2004\u201306", "DPLL(T)", TEAL),
    ("2005", "Simplify paper in J. ACM; first SMT-COMP", ORANGE),
    ("2008", "Z3", TEAL),
    ("2022", "cvc5", TEAL),
]


def slide_timeline(prs: Deck) -> None:
    slide = frame(prs, "From cooperating procedures to SMT solvers", PART4,
                  "[58:00] One minute. The ideas of Part 3 are from 1979 to 1984. Simplify applied them to program checking "
                  "through the 1990s. Chaff (2001) made propositional search fast, and within two years three groups put a "
                  "SAT solver on top of theory solvers. DPLL(T) (CAV 2004, J. ACM 2006) gave the architecture its name and "
                  "its interface. SMT-LIB (2003) and SMT-COMP (2005) gave the field a common language and a yearly "
                  "competition. Orange marks Simplify.")
    line(slide, 0.6, 4.0, 12.75, 4.0, GREY, 2.0)
    for k, (year, event, color) in enumerate(TIMELINE):
        x = 0.95 + 1.145 * k
        above = k % 2 == 0
        node(slide, x, 4.0, 0.26, "", color)
        line(slide, x, 3.87 if above else 4.13, x, 3.35 if above else 4.65, color, 1.25)
        text_box(slide, x - 1.05, 1.75 if above else 4.7, 2.1, 1.6, [
            (year, {"bold": True, "size": 17, "color": color, "space": 2}), event,
        ], size=12, color=NAVY)
    text_box(slide, 0.5, 6.45, 12.3, 0.4, ["Orange: Simplify.  Green: SAT and SMT solvers."], size=13, color=GREY)


def slide_eager_lazy(prs: Deck) -> None:
    slide = frame(prs, "Two ways to put a SAT solver to work", PART4,
                  "[59:00] Eager: compile the theory away. Bitvectors are bit-blasted into gates, equality can be removed "
                  "with Ackermann's reduction, and one SAT call decides the result. It reuses SAT solvers unchanged, but "
                  "the translation can be large and the SAT solver must rediscover facts such as x + y = y + x bit by bit; "
                  "the 32-bit multiplier of Part 1 is the standard casualty. Lazy: the SAT solver sees each atom as an "
                  "opaque Boolean variable and theory solvers check what it proposes. Every solver named on this slide is "
                  "lazy at its core; they still bit-blast bitvectors.")
    block(slide, 0.5, 1.45, 5.9, 0.55, "Eager: translate everything to SAT", GREY, size=16)
    bullets(slide, 0.5, 2.15, 5.9, 3.6, [
        "Bit-blast bitvectors; remove equality by Ackermann's reduction; one SAT call",
        "Uses the SAT solver unchanged",
        "The translation can explode, and it hides structure: x + y = y + x must be rediscovered bit by bit",
    ], size=17)
    block(slide, 6.93, 1.45, 5.9, 0.55, "Lazy: SAT solver + theory solvers", TEAL, size=16)
    bullets(slide, 6.93, 2.15, 5.9, 3.6, [
        "Atoms stay opaque: the SAT solver sees Boolean variables",
        "Theory solvers check the assignments it proposes",
        "Each theory keeps its own algorithm; the cooperation of Part 3 is reused",
    ], size=17)
    callout(slide, 0.5, 5.75, 12.33, 1.05, "In practice", [
        "Z3, cvc5, Yices 2 and MathSAT are lazy at the core; for bitvectors they still bit-blast.",
    ], size=15)


# Rounds of the lazy loop: (the SAT solver proposes, the theory solver answers, clause learned).
LAZY_ROUNDS = [
    ("p1, \u00acp2, \u00acp4", "conflict:  g(a) = c  forces  f(g(a)) = f(c)", "\u00acp1 \u2228 p2"),
    ("p1, p2, p3, \u00acp4", "conflict:  g(a) = c  and  g(a) = d  force  c = d", "\u00acp1 \u2228 \u00acp3 \u2228 p4"),
    ("no assignment left", "", "unsatisfiable"),
]


def slide_lazy_example(prs: Deck) -> None:
    slide = frame(prs, "Lazy SMT on an example", PART4,
                  "[60:30] Name the atoms p1 to p4; the SAT solver sees only the skeleton. Round 1: it proposes p1 true, p2 "
                  "false, p4 false. The equality solver objects: g(a) = c forces f(g(a)) = f(c). The objection becomes the "
                  "clause not-p1 or p2. Round 2: p1 forces p2, the second clause forces p3, and p4 is false; now g(a) equals "
                  "both c and d while c differs from d. Learn not-p1 or not-p3 or p4. Round 3: unit propagation alone "
                  "refutes the skeleton plus the two learned clauses. Each learned clause is valid in the theory, so the "
                  "SAT solver never returns to that region.")
    tag(slide, "WORKED EXAMPLE", TEAL)
    formula(slide, 0.5, 1.4, 12.33, 0.65, ["g(a) = c   \u2227   (f(g(a)) \u2260 f(c)  \u2228  g(a) = d)   \u2227   c \u2260 d"], size=17)
    formula(slide, 0.5, 2.15, 7.6, 0.95, ["p1: g(a) = c        p2: f(g(a)) = f(c)", "p3: g(a) = d        p4: c = d"], size=14)
    formula(slide, 8.3, 2.15, 4.53, 0.95, [[("skeleton   ", GREY), ("p1 \u2227 (\u00acp2 \u2228 p3) \u2227 \u00acp4", NAVY)]], size=14)
    for x, w, head in [(0.5, 3.2, "SAT solver proposes"), (3.85, 5.9, "theory solver answers"), (9.9, 2.93, "clause learned")]:
        text_box(slide, x, 3.3, w, 0.35, [(head.upper(), {"bold": True})], size=11, color=GREY)
    for k, (proposal, answer, learned) in enumerate(LAZY_ROUNDS):
        y = 3.75 + 0.95 * k
        last = not answer
        shapes = [block(slide, 0.5, y, 3.2, 0.8, proposal, LIGHT, NAVY, size=15, bold=False, font="Menlo"),
                  block(slide, 9.9, y, 2.93, 0.8, learned, TEAL if last else NAVY, size=15, font="Menlo")]
        if answer:
            shapes.append(block(slide, 3.85, y, 5.9, 0.8, answer, ORANGE, size=14, bold=False, font="Menlo"))
        reveal(slide, shapes)
    text_box(slide, 0.5, 6.55, 12.3, 0.4, ["Every learned clause is valid in the theory, so it prunes all assignments that repeat the mistake."], size=14, color=GREY)


def slide_dpllt_architecture(prs: Deck) -> None:
    slide = frame(prs, "DPLL(T): the architecture", PART4,
                  "[63:00] Left: an ordinary conflict-driven SAT engine. It treats every literal as propositional. Right: "
                  "the theory solver, which knows the current assignment but not the clauses. They talk through four "
                  "messages. Compared with the naive loop of the previous slide there are two refinements: the theory "
                  "solver is consulted while the assignment is being built, not only at the end, and it may tell the engine "
                  "about literals that are implied (theory propagation). The formal version is the Abstract DPLL "
                  "Modulo Theories calculus of Nieuwenhuis, Oliveras and Tinelli.")
    block(slide, 0.5, 1.5, 4.0, 0.6, "CDCL SAT engine", NAVY, size=18)
    formula(slide, 0.5, 2.1, 4.0, 2.6, ["decide", "unit-propagate", "analyze conflict, learn", "backjump, restart"], size=15)
    block(slide, 8.83, 1.5, 4.0, 0.6, "Theory solver T", TEAL, size=18)
    formula(slide, 8.83, 2.1, 4.0, 2.6, ["E-graph", "Simplex", "arrays, bitvectors, \u2026", "equality sharing inside"], size=15)
    messages = [(2.45, "assert literal l", True), (3.0, "undo the last n literals", True),
                (3.75, "conflict, with an explanation", False), (4.3, "implied literal, with a reason", False)]
    for y, label, to_theory in messages:
        x1, x2 = (4.5, 8.83) if to_theory else (8.83, 4.5)
        arrow(slide, x1, y, x2, y, NAVY if to_theory else TEAL, 2.0)
        text_box(slide, 4.7, y - 0.4, 4.0, 0.35, [label], size=14, color=NAVY if to_theory else TEAL)
    callout(slide, 0.5, 5.05, 12.33, 1.75, "DPLL(T) = DPLL(X) + Solver_T", [
        "The engine treats literals and clauses as purely propositional. All theory reasoning is inside the solver, which knows the assignment but not the clauses.",
        ("Nieuwenhuis, Oliveras, Tinelli, J. ACM 2006", {"size": 12, "color": GREY}),
    ], size=15)


def slide_interface(prs: Deck) -> None:
    slide = frame(prs, "What the T in DPLL(T) must provide", PART4,
                  "[65:00] The five services of the J. ACM paper, set against what Simplify's modules already did. Three "
                  "were there in the 1990s: AssertLit, the refuted bit and Push/Pop. Two are new. Explanations: a small "
                  "inconsistent subset of the asserted literals, which the engine turns into a learned clause. Theory "
                  "propagation: literals the assignment implies, each with a reason for later conflict analysis. Simplex "
                  "was redesigned for this interface by Dutertre and de Moura (CAV 2006): the tableau never changes shape, "
                  "asserting a literal only tightens a bound, and backtracking only restores bounds.")
    table(slide, 0.5, 1.45, [
        ["The theory solver must", "Why the engine needs it", "In Simplify"],
        ["accept a literal incrementally", "check partial assignments, not only complete ones", "AssertLit"],
        ["check consistency", "close a branch as soon as the theory objects", "the refuted bit"],
        ["undo the last n literals", "the engine backtracks all the time", "Push and Pop, undo stacks"],
        ["explain a conflict", "a small inconsistent subset becomes a learned clause", "missing"],
        ["propagate implied literals", "fewer decisions; reasons feed conflict analysis", "equalities between modules only"],
    ], [3.6, 5.4, 3.33], size=15, row_h=0.62)
    callout(slide, 0.5, 5.45, 12.33, 1.35, "Simplex, redesigned for this interface (Dutertre, de Moura 2006)", [
        "The tableau is fixed up front. Asserting a literal tightens one bound; backtracking restores bounds and needs no pivoting.",
    ], accent=BLUE, size=15)


def slide_explanations(prs: Deck) -> None:
    slide = frame(prs, "Small explanations make strong lemmas", PART4,
                  "[66:30] The example is from the DPLL(T) paper. The assignment may hold thousands of literals; four of "
                  "them clash. Derivation: b = c and f(b) = c give f(c) = c = b, so g(f(c)) = g(b), and with g(f(c)) = a we "
                  "get a = g(b), against a \u2260 g(b). Negating the whole assignment excludes one assignment. The four-literal "
                  "clause excludes every assignment that contains these four literals. Better still, with theory "
                  "propagation the solver reports a = g(b) as soon as the first three are asserted and the conflict never "
                  "arises. Good explanations fall out of the data structures of Part 2.")
    tag(slide, "WORKED EXAMPLE", TEAL)
    formula(slide, 0.5, 1.4, 12.33, 1.0, [
        "the assignment contains   b = c    f(b) = c    g(f(c)) = a    a \u2260 g(b)",
        [("and a few thousand literals that have nothing to do with the conflict", GREY)],
    ], size=15)
    block(slide, 0.5, 2.65, 3.9, 0.55, "Naive lemma", GREY, size=15)
    formula(slide, 0.5, 3.2, 3.9, 1.75, ["\u00ac(whole assignment)", "", [("excludes one assignment", GREY)]], size=14)
    block(slide, 4.6, 2.65, 4.1, 0.55, "Explanation", TEAL, size=15)
    formula(slide, 4.6, 3.2, 4.1, 1.75, ["b \u2260 c \u2228 f(b) \u2260 c", "\u2228 g(f(c)) \u2260 a \u2228 a = g(b)", [("excludes every assignment with these four", GREY)]], size=14)
    block(slide, 8.9, 2.65, 3.93, 0.55, "Theory propagation", BLUE, size=15)
    formula(slide, 8.9, 3.2, 3.93, 1.75, ["after the first three:", "a = g(b) is implied", [("the conflict never happens", GREY)]], size=14)
    callout(slide, 0.5, 5.2, 12.33, 1.6, "Where explanations come from", [
        "E-graph: the merges that connect two nodes.   Simplex: the row that cannot be repaired.   Difference logic: the negative cycle.",
    ], size=15)


def slide_combination_dpllt(prs: Deck) -> None:
    slide = frame(prs, "Nelson\u2013Oppen under DPLL(T)", PART4,
                  "[68:00] One minute. Combination did not go away; it moved under the SAT engine. Purify once. An "
                  "equality between two shared variables is called an interface equality and is treated as one more atom. "
                  "For convex theories the solvers propagate implied interface equalities as in Part 3. For non-convex ones "
                  "the SAT engine decides them, which is called delayed theory combination. The case splits that "
                  "Simplify's Sat procedure made are now made by a search that learns from each failure.")
    bullets(slide, 0.5, 1.45, 6.6, 5.3, [
        "Purify once, before the search starts",
        "Interface equalities (between shared variables) are atoms like any other",
        "Convex theories: solvers propagate implied equalities, as in Part 3",
        "Non-convex theories: the SAT engine decides the interface equalities (delayed theory combination)",
        "The case splits of Simplify's Sat are now made by a search that learns",
    ], size=18)
    block(slide, 8.4, 1.6, 3.6, 0.9, "SAT engine", NAVY, size=18)
    block(slide, 7.5, 4.6, 2.4, 0.9, "E-graph", TEAL, size=17)
    block(slide, 10.43, 4.6, 2.4, 0.9, "Simplex", BLUE, size=17)
    arrow(slide, 9.5, 2.5, 8.7, 4.6)
    arrow(slide, 10.9, 2.5, 11.63, 4.6)
    block(slide, 8.55, 3.2, 3.3, 0.6, "x = y ?     g1 = z ?", LIGHT, NAVY, size=14, font="Menlo")
    arrow(slide, 9.9, 4.9, 10.43, 4.9, TEAL, 2.0)
    arrow(slide, 10.43, 5.2, 9.9, 5.2, BLUE, 2.0)
    text_box(slide, 7.5, 5.7, 5.33, 0.8, ["interface equalities are decided above and propagated below"], size=13, color=GREY)


def slide_smtlib(prs: Deck) -> None:
    slide = frame(prs, "Talking to a solver: SMT-LIB", PART4,
                  "[69:00] The cooperation example of Part 3 as an SMT-LIB script. distinct is SMT-LIB for \u2260. Run it live "
                  "if there is a terminal: z3 nelson_oppen.smt2 prints unsat. Then delete the last assertion and add "
                  "(get-model): the answer becomes sat and the solver prints values for x, y, z and a table for f. The same "
                  "file runs unchanged on cvc5, Yices 2 and MathSAT. SMT-LIB started in 2003; the current standard is "
                  "version 2.7.")
    tag(slide, "HANDS-ON")
    code_box(slide, 0.5, 1.45, 7.0, 4.3, """
(set-logic QF_UFLIA)
(declare-fun f (Int) Int)
(declare-const x Int)
(declare-const y Int)
(declare-const z Int)
(assert (distinct (f (- (f x) (f y))) (f z)))
(assert (<= x y))
(assert (<= (+ y z) x))
(assert (<= 0 z))
(check-sat)                ; unsat
""", size=15, lang="smt")
    bullets(slide, 7.8, 1.45, 5.03, 4.5, [
        "One input language for every solver",
        "set-logic names the fragment: quantifier-free, uninterpreted functions, linear integer arithmetic",
        "declare, assert, check-sat, get-model; push and pop expose backtracking",
        "Runs on Z3, cvc5, Yices 2, MathSAT",
    ], size=17)
    callout(slide, 0.5, 5.95, 12.33, 0.9, "Try it: delete the last assertion and add (get-model). The answer becomes sat.", [], accent=ORANGE)


def slide_z3py(prs: Deck) -> None:
    slide = frame(prs, "The same from Python: program equivalence in Z3", PART4,
                  "[70:30] The program-equivalence example of Part 1, runnable. pip install z3-solver. sq is declared but "
                  "never defined, which is what uninterpreted means. The solver answers unsat at once. Then break fun1: "
                  "replace x1 == z1 by x1 == y1, so the function squares the uninitialised x. The answer becomes sat and "
                  "s.model() gives values of x0 and y0, and a function sq, for which the results differ. examples.py in the "
                  "lecture folder checks every formula of this deck the same way.")
    tag(slide, "HANDS-ON")
    code_box(slide, 0.5, 1.45, 8.4, 4.0, """
from z3 import *

y0, x0, z1, y1, x1, r1, r2 = Ints("y0 x0 z1 y1 x1 r1 r2")
sq = Function("sq", IntSort(), IntSort())   # stands for x * x

s = Solver()
s.add(z1 == y0, y1 == x0, x1 == z1, r1 == sq(x1))   # fun1
s.add(r2 == sq(y0))                                 # fun2
s.add(r1 != r2)                 # can the results differ?
print(s.check())                # unsat: equivalent
""", size=14, lang="python")
    bullets(slide, 9.2, 1.45, 3.63, 4.0, [
        "pip install z3-solver",
        "sq is declared, never defined: uninterpreted",
        "examples.py checks every formula of this deck",
    ], size=16)
    callout(slide, 0.5, 5.65, 12.33, 1.15, "Break it", [
        "Replace x1 == z1 by x1 == y1. The answer becomes sat, and s.model() is a counterexample: inputs and a function sq for which the results differ.",
    ], accent=ORANGE, size=15)


def slide_comparison(prs: Deck) -> None:
    slide = frame(prs, "Simplify and a DPLL(T) solver, side by side", WRAP,
                  "[72:00] One minute. Read the table by rows. Rows 2 and 3 barely changed in thirty years: the theory "
                  "modules and the way they cooperate are Simplify's. Rows 1 and 4 are the SAT revolution: a search that "
                  "learns, fed by theory solvers that explain their conflicts. Quantifiers are still instantiated by "
                  "matching triggers in the E-graph; Z3 adds model-based instantiation. A failed proof now comes back as a "
                  "model, and a successful one can come with an unsatisfiable core or a proof.")
    table(slide, 0.5, 1.4, [
        ["", "Simplify (1990s)", "DPLL(T) solver (Z3, cvc5)"],
        ["Boolean search", "backtracking over case splits (Sat)", "conflict-driven clause learning"],
        ["Theory modules", "E-graph and Simplex", "the same, plus bitvectors, arrays, datatypes, strings"],
        ["Cooperation", "equality sharing", "equality sharing, with splits decided by the SAT engine"],
        ["On a conflict", "close the branch", "explain it, learn a clause, backjump"],
        ["Integers", "heuristics, incomplete", "branch and bound, cutting planes"],
        ["Quantifiers", "matching with triggers", "matching with triggers, model-based instantiation"],
        ["A failed proof", "counterexample context, labels", "a model; for a proof: unsat core, proof object"],
        ["Input", "Lisp-style S-expressions", "SMT-LIB 2"],
    ], [2.3, 4.2, 5.83], size=14, row_h=0.5)
    callout(slide, 0.5, 6.0, 12.33, 0.85, "What carried over: the theory modules and their cooperation. What changed: the search above them.", [],
            accent=ORANGE)


# The five points of the summary slide: (headline, one sentence).
TAKEAWAYS = [
    ("Prove by refuting", "A verification condition G is valid iff \u00acG is unsatisfiable. A model of \u00acG is a counterexample for the programmer."),
    ("Theories give symbols their meaning", "Each theory has its own solver for conjunctions of literals: congruence closure, Simplex, negative cycles."),
    ("Solvers cooperate through equalities", "Nelson\u2013Oppen: purify, then exchange equalities between shared variables. Non-convex theories force case splits."),
    ("Simplify is the template", "E-graph, Simplex, matching for quantifiers, a backtracking search and labels, put together for program checking."),
    ("SMT solvers replaced the search and kept the rest", "A clause-learning SAT engine on top; theory solvers that explain conflicts and propagate literals below."),
]


def slide_takeaways(prs: Deck) -> None:
    slide = frame(prs, "Five things to remember", WRAP,
                  "[73:00] One minute. One sentence per point, in the order of the lecture: the question (Part 1), the "
                  "components (Part 2), their cooperation and Simplify (Part 3), and the modern architecture (Part 4). If "
                  "there is time, ask the room which of the five they could now explain to a colleague.")
    for k, (head, body) in enumerate(TAKEAWAYS):
        y = 1.5 + 1.05 * k
        node(slide, 0.85, y + 0.38, 0.6, str(k + 1), TEAL if k < 4 else ORANGE, size=18)
        text_box(slide, 1.45, y, 11.3, 0.95, [
            (head, {"bold": True, "size": 20, "space": 3}),
            (body, {"color": GREY}),
        ], size=15)


# Take-home exercises: (title, formula, task, answer). examples.py checks the three answers.
EXERCISES = [
    ("1  Congruence closure", "f(a,b) = a  \u2227  f(f(a,b),b) \u2260 a",
     "Satisfiable? Draw the E-graph and close it under congruence.",
     "Unsatisfiable. f(a,b) ~ a makes f(f(a,b),b) congruent to f(a,b), so it joins the class of a."),
    ("2  Equality sharing", "x \u2212 y = 0  \u2227  h(x) \u2212 h(y) \u2260 0",
     "Purify, then list the equalities the two solvers exchange.",
     "g1 = h(x), g2 = h(y). Arithmetic sends x = y, the E-graph answers g1 = g2, and arithmetic is left with g1 \u2212 g2 \u2260 0: unsatisfiable."),
    ("3  Difference logic", "x < y  \u2227  y < z  \u2227  z < x",
     "Over the integers: rewrite each atom as u \u2212 v \u2264 c, draw the graph, find the cycle.",
     "x \u2212 y \u2264 \u22121, y \u2212 z \u2264 \u22121, z \u2212 x \u2264 \u22121. The cycle through x, y and z has weight \u22123: unsatisfiable."),
]


def slide_exercises(prs: Deck) -> None:
    slide = frame(prs, "Three exercises to take home", WRAP,
                  "[74:00] One minute, or homework. Each exercise repeats one technique of the lecture on a fresh "
                  "formula: congruence closure (Part 2), equality sharing (Part 3), difference graphs (Part 2). Every "
                  "click shows one answer. For exercise 3 the integers matter: x < y becomes x \u2212 y \u2264 \u22121. examples.py "
                  "checks the three answers with Z3. End of the lecture at 75:00.")
    tag(slide, "TRY IT")
    for k, (title, problem, task, answer) in enumerate(EXERCISES):
        y = 1.45 + 1.74 * k
        callout(slide, 0.5, y, 6.0, 1.58, title, [(problem, {"font": "Menlo", "size": 15, "space": 8}), task], size=14)
        reveal(slide, callout(slide, 6.75, y, 6.08, 1.58, "Answer", [answer], accent=ORANGE, size=14))
    text_box(slide, 0.5, 6.68, 12.3, 0.35, ["Further reading: sections 3 to 6 of the Simplify paper (search, decision procedures, quantifiers, error reporting)."],
             size=13, color=GREY)


def slide_references(prs: Deck) -> None:
    slide = frame(prs, "Sources", WRAP,
                  "[75:00] Not presented; leave it up during questions. The first two entries are the basis of the "
                  "lecture: Part 1 follows Torlak's slides, and the Simplify examples, code fragments and quotations "
                  "are from the Detlefs, Nelson and Saxe paper. The SMT-LIB standard, the list of logics and the "
                  "benchmark library are at smt-lib.org.")
    table(slide, 0.5, 1.35, [
        ["Used in", "Source"],
        ["Part 1", "E. Torlak. Satisfiability Modulo Theories. CSE 507 lecture slides, University of Washington, 2014"],
        ["Parts 2, 3", "D. Detlefs, G. Nelson, J. Saxe. Simplify: A Theorem Prover for Program Checking. J. ACM 52(3):365\u2013473, 2005"],
        ["Part 2", "P. Downey, R. Sethi, R. Tarjan. Variations on the Common Subexpression Problem. J. ACM 27(4):758\u2013771, 1980"],
        ["Part 3", "G. Nelson, D. Oppen. Simplification by Cooperating Decision Procedures. ACM TOPLAS 1(2):245\u2013257, 1979"],
        ["Part 3", "D. Oppen. Complexity, Convexity and Combinations of Theories. Theoretical Computer Science 12:291\u2013302, 1980"],
        ["Part 4", "R. Nieuwenhuis, A. Oliveras, C. Tinelli. Solving SAT and SAT Modulo Theories: From an Abstract Davis\u2013Putnam\u2013Logemann\u2013Loveland Procedure to DPLL(T). J. ACM 53(6):937\u2013977, 2006"],
        ["Part 4", "B. Dutertre, L. de Moura. A Fast Linear-Arithmetic Solver for DPLL(T). CAV 2006, LNCS 4144, pages 81\u201394"],
        ["Part 4", "L. de Moura, N. Bj\u00f8rner. Z3: An Efficient SMT Solver. TACAS 2008, LNCS 4963, pages 337\u2013340"],
        ["Part 4", "H. Barbosa et al. cvc5: A Versatile and Industrial-Strength SMT Solver. TACAS 2022, LNCS 13243, pages 415\u2013442"],
        ["Survey", "C. Barrett, R. Sebastiani, S. Seshia, C. Tinelli. Satisfiability Modulo Theories. Handbook of Satisfiability, 2009"],
    ], [1.4, 10.93], size=12, row_h=0.47)
    text_box(slide, 0.5, 6.68, 12.3, 0.35, ["SMT-LIB standard, logics and benchmarks: smt-lib.org.   Every formula of this deck is checked by examples.py."],
             size=13, color=GREY)
