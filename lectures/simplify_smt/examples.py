"""Check every formula of the lecture deck with Z3, in slide order.

Usage (needs z3-solver)::

    python examples.py

Each line of output names the slide, the answer the slide claims and Z3's answer;
the script stops at the first disagreement.
"""

from __future__ import annotations

from z3 import (
    And,
    Array,
    BitVec,
    BitVecVal,
    BoolRef,
    Const,
    Consts,
    DeclareSort,
    ForAll,
    Function,
    Implies,
    Int,
    Ints,
    IntSort,
    Not,
    Or,
    Select,
    Solver,
    Store,
    parse_smt2_string,
)

SMTLIB_SCRIPT = """
(set-logic QF_UFLIA)
(declare-fun f (Int) Int)
(declare-const x Int)
(declare-const y Int)
(declare-const z Int)
(assert (distinct (f (- (f x) (f y))) (f z)))
(assert (<= x y))
(assert (<= (+ y z) x))
(assert (<= 0 z))
"""


def check(slide: str, expected: str, *constraints: BoolRef) -> None:
    """Print Z3's verdict on the conjunction of *constraints* and stop if it is not *expected*."""
    solver = Solver()
    solver.add(*constraints)
    verdict = str(solver.check())
    print(f"{slide:<46} expected {expected:<6} z3 {verdict}")
    if verdict != expected:
        raise SystemExit(f"MISMATCH on: {slide}")


def valid(slide: str, claim: BoolRef) -> None:
    """Check that *claim* is valid: its negation must be unsatisfiable."""
    check(slide, "unsat", Not(claim))


def part1() -> None:
    """Opening and Part 1: the verification condition, the structure, and the three encodings."""
    i, n, old = Ints("i n old")
    a = Array("a", IntSort(), IntSort())
    vc_body = Select(Store(a, i, old + 1), i) > old
    valid("opening: VC over mathematical integers", Implies(And(0 <= i, i < n, old == Select(a, i)), vc_body))
    old32 = BitVec("old32", 32)
    check("opening: old + 1 > old fails for 32-bit ints", "sat", Not(old32 + 1 > old32))
    valid("opening: the failing value is INT_MAX", Implies(Not(old32 + 1 > old32), old32 == BitVecVal(2**31 - 1, 32)))

    flip = {"sun": "cloud", "cloud": "sun"}
    holds = (flip["cloud"], flip[flip["sun"]]) in {("sun", "sun"), ("sun", "cloud")}
    print(f"{'semantics: p(f(y), f(f(x))) in the structure':<46} expected True   python {holds}")
    if not holds:
        raise SystemExit("MISMATCH on: semantics")

    x, y = Ints("x y")
    thing = DeclareSort("U")
    u, v = Consts("u v", thing)
    lt = Function("lt", thing, thing, IntSort())
    check("theories: x < y and y < x, < uninterpreted", "sat", lt(u, v) == 1, lt(v, u) == 1)
    check("theories: x < y and y < x, arithmetic", "unsat", x < y, y < x)

    y0, x0, z1, y1, x1, r1, r2 = Ints("y0 x0 z1 y1 x1 r1 r2")
    sq = Function("sq", IntSort(), IntSort())
    check("equivalence: * abstracted to sq", "unsat", z1 == y0, y1 == x0, x1 == z1, r1 == sq(x1), r2 == sq(y0), r1 != r2)
    xr = Function("xr", IntSort(), IntSort(), IntSort())
    s1, t1, s2 = Ints("s1 t1 s2")
    check("xor swap: ^ abstracted too (spurious)", "sat", s1 == xr(x0, y0), t1 == xr(s1, y0), s2 == xr(s1, t1), sq(s2) != sq(y0))
    bx, by = BitVec("bx", 32), BitVec("by", 32)
    bsq = Function("bsq", bx.sort(), bx.sort())
    b1 = bx ^ by
    b2 = b1 ^ (b1 ^ by)
    check("xor swap: ^ as bitvector xor, * abstract", "unsat", bsq(b2) != bsq(by))
    check("xor swap: bit-precise multiplication", "unsat", b2 * b2 != by * by)

    j = Int("j")
    check("compiler: (i >= 1) and (i <= 10) and (j+i = j)", "unsat", i >= 1, i <= 10, j + i == j)
    k, w = Ints("k w")
    valid("arrays: read-over-write, same index", Select(Store(a, k, w), k) == w)
    valid("arrays: read-over-write, other index", Implies(k != j, Select(Store(a, k, w), j) == Select(a, j)))


def part2() -> None:
    """Part 2: congruence closure, the E-graph example of the Simplify paper, Simplex, difference logic."""
    sort = DeclareSort("S")
    a, b, c = Consts("a b c", sort)
    f = Function("f", sort, sort)
    check("congruence closure by hand", "unsat", f(f(f(a))) == a, f(f(f(f(f(a))))) == a, f(a) != a)
    f2 = Function("f2", sort, sort, sort)
    g = Function("g", sort, sort)
    check("E-graph: f(a,b)=a, f(f(a,b),b)=c, g(a)!=g(c)", "unsat", f2(a, b) == a, f2(f2(a, b), b) == c, g(a) != g(c))
    x, y, z = Ints("x y z")
    valid("Simplex: constraints force x = y and z = 0", Implies(And(x <= y, y + z <= x, 0 <= z), And(x == y, z == 0)))
    check("difference logic: negative cycle", "unsat", x - y <= 2, y - z <= -4, z - x <= 1)


def part3() -> None:
    """Part 3: Nelson-Oppen on the Simplify paper's example, convexity, the search and matching examples."""
    x, y, z, g1, g2, g3 = Ints("x y z g1 g2 g3")
    f = Function("f", IntSort(), IntSort())
    arithmetic = [x <= y, y + z <= x, 0 <= z]
    check("combination: the mixed formula", "unsat", f(f(x) - f(y)) != f(z), *arithmetic)
    e_part = [f(g1) != f(z), f(x) == g2, f(y) == g3]
    r_part = [g1 == g2 - g3, *arithmetic]
    check("purified: E part alone", "sat", *e_part)
    check("purified: R part alone", "sat", *r_part)
    check("purified: E and R together", "unsat", *e_part, *r_part)
    valid("exchange 1: R implies x = y", Implies(And(*r_part), x == y))
    valid("exchange 2: E and x = y imply g2 = g3", Implies(And(*e_part, x == y), g2 == g3))
    valid("exchange 3: R and g2 = g3 imply g1 = z", Implies(And(*r_part, g2 == g3), g1 == z))
    check("exchange 4: E and g1 = z", "unsat", *e_part, g1 == z)

    bounds = And(1 <= x, x <= 2)
    valid("convexity: bounds imply x = 1 or x = 2", Implies(bounds, Or(x == 1, x == 2)))
    check("convexity: bounds do not imply x = 1", "sat", bounds, x != 1)
    check("convexity: bounds do not imply x = 2", "sat", bounds, x != 2)
    check("convexity: the exercise formula", "unsat", bounds, f(x) != f(1), f(x) != f(2))

    valid("Simplify search: x<y => (x-1<y and x<y+2)", Implies(x < y, And(x - 1 < y, x < y + 2)))
    sort = DeclareSort("T")
    a, v = Consts("a v", sort)
    ff = Function("ff", sort, sort)
    gg = Function("gg", sort, sort)
    axioms = [ForAll([v], ff(v) == v, patterns=[ff(v)]), ForAll([v], gg(gg(v)) == v, patterns=[gg(gg(v))])]
    check("matching: g(f(g(a))) = a from two axioms", "unsat", *axioms, gg(ff(gg(a))) != a)


def part4() -> None:
    """Part 4: the lazy SMT example, the explanation example, the SMT-LIB script, and the exercises."""
    sort = DeclareSort("V")
    a, b, c, d = Consts("a b c d", sort)
    f = Function("f", sort, sort)
    g = Function("g", sort, sort)
    p1, p2, p3, p4 = g(a) == c, f(g(a)) == f(c), g(a) == d, c == d
    check("lazy SMT: the example formula", "unsat", p1, Or(Not(p2), p3), Not(p4))
    valid("lazy SMT: learned clause 1 is theory-valid", Or(Not(p1), p2))
    valid("lazy SMT: learned clause 2 is theory-valid", Or(Not(p1), Not(p3), p4))
    valid("explanation: three literals imply a = g(b)", Implies(And(b == c, f(b) == c, g(f(c)) == a), a == g(b)))

    check("SMT-LIB script", "unsat", *parse_smt2_string(SMTLIB_SCRIPT))
    without_last = SMTLIB_SCRIPT.replace("(assert (<= 0 z))", "")
    check("SMT-LIB script without the last assertion", "sat", *parse_smt2_string(without_last))

    f2 = Function("f2", sort, sort, sort)
    check("exercise 1: f(a,b)=a and f(f(a,b),b)!=a", "unsat", f2(a, b) == a, f2(f2(a, b), b) != a)
    x, y, z = Ints("x y z")
    h = Function("h", IntSort(), IntSort())
    check("exercise 2: x - y = 0 and h(x) - h(y) != 0", "unsat", x - y == 0, h(x) - h(y) != 0)
    check("exercise 3: x < y, y < z, z < x", "unsat", x < y, y < z, z < x)


if __name__ == "__main__":
    part1()
    part2()
    part3()
    part4()
    print("All examples agree with the slides.")
