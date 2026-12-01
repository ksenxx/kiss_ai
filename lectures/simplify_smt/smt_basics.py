"""Opening slides and Part 1: the SMT problem (logic, structures, theories, three encodings).

Part 1 follows Emina Torlak's CSE 507 lecture "Satisfiability Modulo Theories"
(University of Washington, 2014); every formula on these slides is checked by examples.py.
"""

# Slide text stays one line per item so the source reads like the slide.
# ruff: noqa: E501

from __future__ import annotations

import re

from pptx.dml.color import RGBColor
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
    rect,
    reveal,
    section_slide,
    table,
    tag,
    text_box,
    title_slide,
)

OPENING = "Opening"
PART1 = "Part 1  \u00b7  The SMT problem"
SUN, CLOUD = "\u2600", "\u2601"    # the two elements of the universe on the semantics slide
SKY_FONT = "Hiragino Sans"            # its sun and cloud are large and solid; the formula font's are tiny


def slide_title(prs: Deck) -> None:
    title_slide(
        prs, "Tutorial lecture  \u00b7  75 minutes", "Cooperating Decision Procedures",
        "From the Simplify theorem prover to modern SMT solvers",
        "Part 1 follows E. Torlak, CSE 507 \u201cSatisfiability Modulo Theories\u201d (University of Washington, 2014). "
        "Simplify material follows Detlefs, Nelson and Saxe (J. ACM 2005).",
        "[0:00] One sentence on the goal: by the end of the lecture everybody can explain how a prover for program "
        "checking is put together from small decision procedures that talk to each other, first in Simplify and then "
        "in today's SMT solvers. Slides marked TRY IT hide the answer until the next click.")


def slide_agenda(prs: Deck) -> None:
    slide = frame(prs, "Plan for the next 75 minutes", OPENING,
                  "[0:30] Walk through the five parts. Say that Parts 1 and 2 are the vocabulary, Part 3 is the heart of "
                  "the lecture (how decision procedures cooperate, and how Simplify packaged that), and Part 4 shows what "
                  "changed when SAT solvers became fast. Keep this under a minute.")
    table(slide, 0.5, 1.45, [
        ["Part", "What we do", "Minutes"],
        ["Opening", "Why program checkers need a prover", "0 \u2013 4"],
        ["1", "The SMT problem: formulas, structures, theories, three encodings", "4 \u2013 20"],
        ["2", "Theory solvers: congruence closure, Simplex, difference graphs", "20 \u2013 34"],
        ["3", "Cooperation: Nelson\u2013Oppen and the Simplify prover", "34 \u2013 58"],
        ["4", "Modern SMT solvers: lazy SMT, DPLL(T), SMT-LIB, Z3", "58 \u2013 72"],
        ["Wrap-up", "Comparison, take-aways, exercises", "72 \u2013 75"],
    ], [1.2, 5.6, 1.2], size=15, row_h=0.62)
    callout(slide, 8.95, 1.45, 3.88, 4.35, "By the end you can", [
        "Encode a program question as a formula over theories",
        "Run congruence closure by hand",
        "Combine two theory solvers by exchanging equalities",
        "Explain how a SAT solver drives theory solvers",
        "Write a small SMT-LIB script and run it",
    ], size=15)
    text_box(slide, 0.5, 6.2, 12.3, 0.5, ["Slides marked TRY IT hold the answer back until the next click. examples.py checks every formula in the deck with Z3."],
             size=14, color=GREY)


def slide_motivation(prs: Deck) -> None:
    slide = frame(prs, "Program checkers ask logic questions", OPENING,
                  "[1:30] Read the code, then the verification condition (VC). Point out which symbols belong to "
                  "arithmetic and which to arrays. The VC is valid over the mathematical integers. Over 32-bit ints it is "
                  "not: old = INT_MAX makes old + 1 wrap around. So the choice of theory is part of the model of the "
                  "program. Extended static checkers (ESC/Modula-3, ESC/Java) generated thousands of such VCs and sent "
                  "them to Simplify; Boogie and Dafny send them to Z3 today.")
    code_box(slide, 0.5, 1.45, 5.6, 2.5, """
void bump(int a[], int n, int i) {
  if (0 <= i && i < n) {
    int old = a[i];
    a[i] = old + 1;
    assert(a[i] > old);   // can it fail?
  }
}
""", size=15, lang="c")
    text_box(slide, 6.5, 1.4, 6.3, 0.4, [("Verification condition: is this formula valid?", {"bold": True})], size=17)
    formula(slide, 6.5, 1.85, 6.33, 2.1, [
        [("0 \u2264 i \u2227 i < n", BLUE)],
        [("\u2227 ", NAVY), ("old = read(a, i)", TEAL)],
        [("\u2227 ", NAVY), ("a' = write(a, i, ", TEAL), ("old + 1", BLUE), (")", TEAL)],
        [("\u21d2 ", NAVY), ("read(a', i)", TEAL), (" > old", BLUE)],
    ], size=18)
    block(slide, 6.5, 4.08, 2.3, 0.36, "linear arithmetic", BLUE, size=12)
    block(slide, 8.95, 4.08, 1.5, 0.36, "arrays", TEAL, size=12)
    bullets(slide, 0.5, 4.75, 7.6, 2.2, [
        "A checker (ESC/Java, Boogie, Dafny) emits one such formula per assertion",
        "The prover must answer alone, in seconds, and explain a failure",
        "The formula mixes theories: no single decision procedure covers it",
    ], size=18)
    callout(slide, 8.45, 4.75, 4.38, 1.95, "Which integers?", [
        "Valid over the mathematical integers.",
        "Over 32-bit ints it fails for old = INT_MAX.",
    ], accent=ORANGE, size=15)


def slide_part1(prs: Deck) -> None:
    section_slide(prs, "Part 1  \u00b7  minutes 4 to 20", "The SMT problem",
                  "Formulas, structures, theories, and three small encodings",
                  "[4:00] Transition: before we look inside a prover we need to say precisely what question it answers.")


def slide_smt_picture(prs: Deck) -> None:
    slide = frame(prs, "Satisfiability modulo theories in one picture", PART1,
                  "[4:00] Atoms come from theories; Boolean connectives glue them into a formula; the solver answers "
                  "satisfiable (with a model: values for x, y, a, b, c, i) or unsatisfiable. The grey panel is a preview of "
                  "Part 4: a SAT core that drives one solver per theory. Simplify has the same theory solvers but a "
                  "different search on top.")
    atoms = [("x = g(y)", "equality + functions", TEAL), ("2x + y > 5", "linear arithmetic", BLUE),
             ("(b >> 2) = c", "bitvectors", GREY), ("a[i] = x", "arrays", GREY)]
    for k, (atom, theory, color) in enumerate(atoms):
        y = 1.5 + 0.95 * k
        block(slide, 0.6, y, 2.9, 0.75, f"{atom}\n{theory}", color, size=17, font="Menlo")
        arrow(slide, 3.5, y + 0.375, 4.55, 3.2)
    block(slide, 4.6, 2.35, 2.7, 1.7, "Boolean structure\n\u2227    \u2228    \u00ac", NAVY, size=19)
    arrow(slide, 7.3, 3.2, 8.35, 3.2)
    block(slide, 8.4, 2.7, 2.2, 1.0, "SMT solver", TEAL, size=20)
    arrow(slide, 10.6, 3.0, 11.2, 2.45)
    arrow(slide, 10.6, 3.4, 11.2, 3.95)
    block(slide, 11.2, 2.1, 1.63, 0.7, "sat\n+ model", LIGHT, NAVY, size=15)
    block(slide, 11.2, 3.6, 1.63, 0.7, "unsat", LIGHT, NAVY, size=15)
    rect(slide, 7.9, 4.75, 4.93, 1.55, LIGHT)
    text_box(slide, 8.05, 4.8, 3.0, 0.3, [("INSIDE (PART 4)", {"bold": True})], size=10, color=GREY)
    line(slide, 9.5, 3.7, 9.5, 4.75, dashed=True)
    block(slide, 8.1, 5.2, 1.7, 0.85, "SAT core", NAVY, size=15)
    block(slide, 10.75, 5.05, 1.9, 0.5, "equality solver", TEAL, size=12)
    block(slide, 10.75, 5.65, 1.9, 0.5, "arithmetic solver", BLUE, size=12)
    arrow(slide, 9.8, 5.5, 10.75, 5.3)
    arrow(slide, 10.75, 5.9, 9.8, 5.75)
    text_box(slide, 0.6, 5.55, 7.0, 1.3, [
        "Can the constants be given values that make the whole formula true, when =, +, >>, [ ] mean what their theories say?",
    ], size=17, color=GREY)


def slide_syntax(prs: Deck) -> None:
    slide = frame(prs, "Syntax: quantifier-free first-order logic", PART1,
                  "[5:30] Two kinds of symbols. Logical symbols have a fixed meaning. Non-logical symbols get their meaning "
                  "from a structure (next slide) or from a theory. We drop quantifiers and bound variables for now: a "
                  "'variable' in an SMT formula is a constant symbol whose value the solver is free to choose. Quantifiers "
                  "come back in Part 3, because verification conditions carry quantified axioms and Simplify has to cope.")
    bullets(slide, 0.5, 1.45, 5.7, 4.6, [
        "Logical symbols",
        "  connectives \u00ac  \u2227  \u2228  \u21d2  \u21d4 and parentheses",
        "Non-logical symbols",
        "  constants  x, y, z",
        "  n-ary functions  f, g",
        "  n-ary predicates  p, q",
        "No quantifiers, no bound variables (until Part 3)",
        "  a \u201cvariable\u201d is a constant whose value the solver may choose",
    ], size=19)
    formula(slide, 6.5, 1.45, 6.33, 2.35, [
        "term    ::=  c  |  f(t1, \u2026, tn)",
        "atom    ::=  \u22a4  |  \u22a5  |  p(t1, \u2026, tn)",
        "literal ::=  atom  |  \u00acatom",
        "formula ::=  literal  |  \u00acF  |  F \u2227 G",
        "          |  F \u2228 G  |  F \u21d2 G  |  F \u21d4 G",
    ], size=16)
    callout(slide, 6.5, 4.05, 6.33, 2.45, "Example", [
        ("isPrime(x) \u21d2 \u00ac isInteger(sqrt(x))", {"font": "Menlo", "size": 17, "space": 12}),
        "terms: x, sqrt(x)",
        "atoms: isPrime(x), isInteger(sqrt(x))",
        "literals: isPrime(x), \u00ac isInteger(sqrt(x))",
    ], size=15)


def sky(text: str) -> list[tuple[str, RGBColor] | tuple[str, RGBColor, str]]:
    """Split a formula line into segments, with every sun set in orange and every cloud in blue."""
    colors = {SUN: ORANGE, CLOUD: BLUE}
    return [(part, colors[part], SKY_FONT) if part in colors else (part, NAVY)
            for part in re.split(f"([{SUN}{CLOUD}])", text) if part]


def slide_semantics(prs: Deck) -> None:
    slide = frame(prs, "Semantics: a structure \u27e8U, I\u27e9 gives every symbol a meaning", PART1,
                  "[7:00] Define universe and interpretation, then let the room evaluate the example for a minute before "
                  "clicking. Answer: I[f(y)] = I[f](cloud) = sun. I[f(f(x))] = I[f](I[f](sun)) = I[f](cloud) = sun. The pair "
                  "(sun, sun) is in I[p], so the structure satisfies the atom. Stress that evaluation is purely "
                  "mechanical once U and I are fixed; the hard problem is finding a structure.")
    tag(slide, "TRY IT")
    bullets(slide, 0.5, 1.45, 6.1, 5.3, [
        "Universe U: a non-empty set of values, finite or infinite",
        "Interpretation I maps",
        "  a constant c to an element I[c] \u2208 U",
        "  an n-ary function f to a function I[f] : U\u207f \u2192 U",
        "  an n-ary predicate p to a relation I[p] \u2286 U\u207f",
        "Terms evaluate bottom-up",
        "  I[f(t1, \u2026, tn)] = I[f](I[t1], \u2026, I[tn])",
        "\u27e8U, I\u27e9 \u22a8 p(t1, \u2026, tn)  iff  \u27e8I[t1], \u2026, I[tn]\u27e9 \u2208 I[p]",
        "  connectives as in propositional logic",
    ], size=18)
    formula(slide, 6.9, 1.45, 5.93, 2.3, [
        sky("U    = {\u2600, \u2601}"),
        sky("I[x] = \u2600      I[y] = \u2601"),
        sky("I[f] = {\u2600 \u21a6 \u2601,  \u2601 \u21a6 \u2600}"),
        sky("I[p] = {\u27e8\u2600,\u2600\u27e9, \u27e8\u2600,\u2601\u27e9}"),
    ], size=19)
    text_box(slide, 6.9, 3.9, 5.93, 0.5, [("Does  \u27e8U, I\u27e9 \u22a8 p(f(y), f(f(x)))  hold?", {"bold": True})], size=19)
    answer = callout(slide, 6.9, 4.55, 5.93, 2.1, "Answer: yes", [], accent=ORANGE)
    answer.append(formula(slide, 7.0, 4.95, 5.8, 1.6, [
        sky("I[f(y)]    = I[f](\u2601) = \u2600"),
        sky("I[f(f(x))] = I[f](I[f](\u2600)) = I[f](\u2601) = \u2600"),
        sky("\u27e8\u2600, \u2600\u27e9 \u2208 I[p]"),
    ], size=15, fill=None))
    reveal(slide, answer)


def slide_sat_valid(prs: Deck) -> None:
    slide = frame(prs, "Satisfiable, valid, and why provers refute", PART1,
                  "[9:30] Two definitions and the duality between them. The duality is the reason a satisfiability "
                  "procedure is all we need: to prove a verification condition G, hand its negation to the procedure. "
                  "Simplify's paper uses exactly these words: the conjecture is G, the query is its negation, and a model of "
                  "the query is a counterexample to the conjecture. Everything after this slide is about satisfiability.")
    callout(slide, 0.5, 1.45, 5.6, 1.3, "Satisfiable", ["M \u22a8 F for some structure M = \u27e8U, I\u27e9"], size=18)
    callout(slide, 0.5, 2.95, 5.6, 1.3, "Valid", ["M \u22a8 F for all structures M = \u27e8U, I\u27e9"], size=18)
    callout(slide, 0.5, 4.45, 5.6, 1.3, "Duality", ["F is valid  iff  \u00acF is unsatisfiable"], accent=ORANGE, size=18)
    text_box(slide, 6.8, 1.4, 6.0, 0.4, [("How a prover uses the duality", {"bold": True})], size=17)
    block(slide, 7.6, 1.95, 4.4, 0.7, "conjecture G  (the verification condition)", LIGHT, NAVY, size=15)
    arrow(slide, 9.8, 2.65, 9.8, 3.05)
    block(slide, 7.6, 3.05, 4.4, 0.7, "query  \u00acG", LIGHT, NAVY, size=15)
    arrow(slide, 9.8, 3.75, 9.8, 4.15)
    block(slide, 7.6, 4.15, 4.4, 0.8, "satisfiability procedure", NAVY, size=17)
    arrow(slide, 8.7, 4.95, 8.1, 5.5)
    arrow(slide, 10.9, 4.95, 11.5, 5.5)
    block(slide, 6.8, 5.5, 2.9, 0.95, "unsat\nG is valid: proved", TEAL, size=16)
    block(slide, 9.95, 5.5, 2.88, 0.95, "sat\nthe model is a counterexample", ORANGE, size=16)
    text_box(slide, 0.5, 6.05, 5.9, 0.8, ["Simplify proves a conjecture by refuting its negation. So does every SMT-based verifier."],
             size=15, color=GREY)


def slide_theories(prs: Deck) -> None:
    slide = frame(prs, "Theories pin down the meaning of some symbols", PART1,
                  "[11:00] A theory restricts which structures count. Two equivalent views: a class of models, or a set of "
                  "axioms whose models they are. The example on the right shows what 'modulo' buys: the same formula is "
                  "satisfiable in pure logic and unsatisfiable once < has to be the order on numbers. Symbols outside the "
                  "signature stay uninterpreted, which is what makes abstraction possible later.")
    bullets(slide, 0.5, 1.45, 6.5, 5.2, [
        "Signature \u03a3T: the constant, function and predicate symbols the theory talks about",
        "T-models: the structures that give those symbols their intended meaning",
        "  listed directly (the integers with + and \u2264), or",
        "  described as the models of a set of axioms",
        "F is satisfiable modulo T  iff  M \u22a8 F for some T-model M",
        "F is valid modulo T  iff  M \u22a8 F for all T-models M",
        "Symbols outside \u03a3T stay uninterpreted: the solver picks their meaning",
    ], size=18)
    formula(slide, 7.4, 1.45, 5.43, 0.9, ["x < y  \u2227  y < x"], size=22)
    callout(slide, 7.4, 2.55, 5.43, 1.75, "Plain first-order logic: satisfiable", [
        "Nothing says < is an order.",
        ("U = {0}     I[x] = I[y] = 0", {"font": "Menlo", "size": 14, "space": 2}),
        ("I[<] = {\u27e80,0\u27e9}", {"font": "Menlo", "size": 14}),
    ], size=15)
    callout(slide, 7.4, 4.5, 5.43, 1.45, "Modulo linear arithmetic: unsatisfiable", [
        "Every T-model interprets < as the order on numbers.",
    ], accent=ORANGE, size=15)


def slide_common_theories(prs: Deck) -> None:
    slide = frame(prs, "The theories program checkers use", PART1,
                  "[12:30] One row per theory; the last column is the cost of deciding a conjunction of literals, which is "
                  "the job of a theory solver. Fine print: QF_BV is NP-complete when bit-widths are written in unary and "
                  "NEXPTIME-complete when they are written in binary. The SMT-LIB names decode as QF = quantifier-free, UF = "
                  "uninterpreted functions, L = linear, I/R = integers/reals, A = arithmetic or arrays, BV = bitvectors, "
                  "IDL/RDL = integer/real difference logic. The source lecture writes QF_DIA for difference logic; the "
                  "SMT-LIB names are QF_IDL and QF_RDL.")
    table(slide, 0.5, 1.45, [
        ["Theory", "Example atom", "SMT-LIB logic", "Deciding a conjunction of literals"],
        ["Equality + uninterpreted functions", "x = g(y)", "QF_UF", "polynomial: congruence closure"],
        ["Linear real arithmetic", "2x + y > 5", "QF_LRA", "polynomial; Simplex in practice"],
        ["Linear integer arithmetic", "2x + y > 5", "QF_LIA", "NP-complete"],
        ["Difference logic", "x \u2212 y \u2264 3", "QF_IDL, QF_RDL", "polynomial: negative-cycle detection"],
        ["Fixed-width bitvectors", "(b >> 1) = c", "QF_BV", "NP-complete"],
        ["Arrays", "read(a, i) = x", "QF_AX", "NP-complete"],
    ], [3.9, 2.3, 2.2, 3.93], size=15, row_h=0.58, mono_cols=(1, 2))
    callout(slide, 0.5, 5.75, 12.33, 1.1, "Add Boolean structure and every row is NP-hard", [
        "Propositional SAT is a special case. Theory solvers handle conjunctions; the search over the Boolean structure is a separate component (Parts 3 and 4).",
    ], accent=ORANGE, size=15)


def slide_equivalence(prs: Deck) -> None:
    slide = frame(prs, "Worked example 1: are these two functions equivalent?", PART1,
                  "[14:00] Example from Sanjit Seshia, used in the source lecture. Rename each assignment to a fresh "
                  "constant (static single assignment), then ask whether the two results can differ. Bit-precise, the "
                  "formula contains two 32-bit multipliers and the source lecture reports that a SAT solver gave no answer "
                  "in five minutes. Replace * by an uninterpreted function sq and congruence closure answers at once: "
                  "x1 = z1 = y0, so sq(x1) = sq(y0). Soundness: if no function sq at all can make the results differ, "
                  "multiplication cannot either.")
    tag(slide, "WORKED EXAMPLE", TEAL)
    code_box(slide, 0.5, 1.45, 4.3, 4.35, """
int fun1(int y) {
  int x, z;
  z = y;
  y = x;
  x = z;
  return x * x;
}

int fun2(int y) {
  return y * y;
}
""", size=16, lang="c")
    text_box(slide, 5.1, 1.4, 7.7, 0.4, [("Satisfiable iff the two results can differ", {"bold": True})], size=17)
    formula(slide, 5.1, 1.85, 7.73, 1.35, [
        "(z1 = y0 \u2227 y1 = x0 \u2227 x1 = z1 \u2227 r1 = x1 * x1)",
        "\u2227 (r2 = y0 * y0)  \u2227  \u00ac(r1 = r2)",
    ], size=16)
    text_box(slide, 5.1, 3.25, 7.7, 0.4, ["Bit-precise with 32-bit multipliers: a SAT solver gave no answer in 5 minutes"], size=14, color=ORANGE)
    arrow(slide, 6.0, 3.7, 6.0, 4.15)
    text_box(slide, 6.2, 3.72, 6.6, 0.4, ["abstract * by an uninterpreted function sq"], size=14, color=GREY)
    formula(slide, 5.1, 4.2, 7.73, 1.35, [
        "(z1 = y0 \u2227 y1 = x0 \u2227 x1 = z1 \u2227 r1 = sq(x1))",
        "\u2227 (r2 = sq(y0))  \u2227  \u00ac(r1 = r2)",
    ], size=16)
    text_box(slide, 5.1, 5.6, 7.7, 0.4, ["QF_UF: unsatisfiable in a fraction of a second, so the functions are equivalent"], size=14, color=TEAL)
    text_box(slide, 0.5, 6.25, 12.3, 0.6, ["Sound because unsatisfiable for every function sq includes unsatisfiable for multiplication.  Example from Sanjit Seshia."],
             size=14, color=GREY)


def slide_xor(prs: Deck) -> None:
    slide = frame(prs, "When the abstraction is too coarse", PART1,
                  "[16:00] Ask the question and wait. Answer: no. If ^ becomes an unknown function, the solver is free to "
                  "pick a function that does not swap, and reports a difference that no real execution shows: a spurious "
                  "counterexample. Abstraction errs on one side only. Unsatisfiable stays unsatisfiable; satisfiable may be "
                  "an artefact. The fix is to interpret ^ in the theory of bitvectors while multiplication stays abstract. "
                  "One formula, two theories: that is the combination problem of Part 3.")
    tag(slide, "TRY IT")
    code_box(slide, 0.5, 1.45, 4.3, 4.35, """
int fun1(int y) {
  int x;
  x = x ^ y;
  y = x ^ y;
  x = x ^ y;
  return x * x;
}

int fun2(int y) {
  return y * y;
}
""", size=16, lang="c")
    text_box(slide, 5.1, 1.45, 7.7, 0.9, [("Does the uninterpreted-function abstraction still work if we also abstract ^ ?", {"bold": True})], size=19)
    answer = callout(slide, 5.1, 2.55, 7.73, 1.95, "Answer: no", [
        "With ^ as an unknown function the solver reports a difference that no real xor produces: a spurious counterexample.",
        "Unsatisfiable answers survive abstraction. Satisfiable answers may not.",
    ], accent=ORANGE, size=15)
    fix = callout(slide, 5.1, 4.7, 7.73, 1.75, "Fix: interpret ^ as bitvector xor, keep * abstract", [
        ("x1 = x0 \u2295 y0   y1 = x1 \u2295 y0   x2 = x1 \u2295 y1", {"font": "Menlo", "size": 14}),
        ("sq(x2) \u2260 sq(y0)  is unsatisfiable in QF_UFBV", {"font": "Menlo", "size": 14}),
    ], size=15)
    reveal(slide, answer, fix)


def slide_lia(prs: Deck) -> None:
    slide = frame(prs, "Worked example 2: is this compiler optimization safe?", PART1,
                  "[17:30] The optimizer wants to read a[j] once, before the loop. That is safe if no iteration writes to "
                  "a[j], that is, if j + i = j has no solution with i between 1 and 10. The formula is unsatisfiable in "
                  "linear integer arithmetic, so the transformation is safe. Compilers that use the polyhedral model state "
                  "all loop bounds and subscripts as linear constraints like these.")
    tag(slide, "WORKED EXAMPLE", TEAL)
    code_box(slide, 0.5, 1.45, 5.3, 1.55, """
for (i = 1; i <= 10; i++) {
  a[j+i] = a[j];
}
""", size=16, lang="c")
    arrow(slide, 3.15, 3.1, 3.15, 3.75, width=2.5)
    code_box(slide, 0.5, 3.85, 5.3, 1.95, """
int v = a[j];
for (i = 1; i <= 10; i++) {
  a[j+i] = v;
}
""", size=16, lang="c")
    text_box(slide, 6.2, 1.4, 6.6, 0.8, [("Unsafe iff some iteration overwrites a[j]", {"bold": True})], size=17)
    formula(slide, 6.2, 1.95, 6.63, 1.05, ["(i \u2265 1) \u2227 (i \u2264 10) \u2227 (j + i = j)"], size=19)
    bullets(slide, 6.2, 3.3, 6.6, 1.9, [
        "QF_LIA: unsatisfiable, so no write a[j+i] ever hits a[j]",
        "Hoisting the read out of the loop is safe",
        "The polyhedral model of loop optimization states bounds and subscripts as linear constraints like these",
    ], size=18)
    callout(slide, 6.2, 5.45, 6.63, 1.25, "Why unsatisfiable", [
        "j + i = j forces i = 0, and the loop only runs for i from 1 to 10.",
    ], accent=ORANGE, size=15)


def slide_arrays(prs: Deck) -> None:
    slide = frame(prs, "Arrays: the theory of read and write", PART1,
                  "[18:30] McCarthy's two axioms plus extensionality. write does not update in place; it returns a new "
                  "array, so program states become values a formula can talk about. Verifiers model the heap this way. "
                  "Simplify calls the functions select and store and builds in the first two axioms; it has no decision "
                  "procedure for them and instantiates them by matching, which we will see in Part 3. Deciding conjunctions "
                  "is NP-complete because of the case split on i = j. That finishes Part 1.")
    text_box(slide, 0.5, 1.4, 6.0, 0.4, [("Signature  {read, write, =}", {"bold": True})], size=17)
    formula(slide, 0.5, 1.9, 7.0, 2.6, [
        "read(write(a, i, v), i) = v",
        "",
        "i \u2260 j  \u21d2  read(write(a, i, v), j) = read(a, j)",
        "",
        "(\u2200i. read(a, i) = read(b, i))  \u21d2  a = b",
    ], size=16)
    text_box(slide, 0.5, 4.6, 7.0, 0.4, ["read-over-write (two cases) and extensionality"], size=14, color=GREY)
    bullets(slide, 7.9, 1.45, 4.93, 5.3, [
        "write returns a new array: program states become values",
        "Models memory: the heap, object fields, arrays",
        "Simplify: select and store, first two axioms built in, instantiated by matching",
        "Conjunctions are NP-complete: the solver must split on i = j",
    ], size=18)
    callout(slide, 0.5, 5.2, 7.0, 1.5, "The assertion from the opening", [
        ("a' = write(a, i, old + 1)  \u21d2  read(a', i) = old + 1", {"font": "Menlo", "size": 14}),
        "First axiom, then arithmetic: old + 1 > old.",
    ], size=15)
