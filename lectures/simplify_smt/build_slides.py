"""Build the 75-minute tutorial lecture on the Simplify prover and SMT solvers.

Usage (needs python-pptx and pygments)::

    python build_slides.py            # writes Simplify_and_SMT_Solvers.pptx next to this file
    python examples.py                # checks every formula on the slides with Z3 (needs z3-solver)

The speaker notes of every slide start with the minute mark the slide should come up at;
the build prints that schedule and refuses to write a deck whose marks are out of order.
"""

from __future__ import annotations

import re
from pathlib import Path

import cooperation
import dpllt
import smt_basics
import theory_solvers
from slidekit import new_deck

OUT = Path(__file__).resolve().parent / "Simplify_and_SMT_Solvers.pptx"
LECTURE_MINUTES = 75
MINUTE_MARK = re.compile(r"\[(\d+):(\d\d)\]")

SLIDES = [
    smt_basics.slide_title,
    smt_basics.slide_agenda,
    smt_basics.slide_motivation,
    smt_basics.slide_part1,
    smt_basics.slide_smt_picture,
    smt_basics.slide_syntax,
    smt_basics.slide_semantics,
    smt_basics.slide_sat_valid,
    smt_basics.slide_theories,
    smt_basics.slide_common_theories,
    smt_basics.slide_equivalence,
    smt_basics.slide_xor,
    smt_basics.slide_lia,
    smt_basics.slide_arrays,
    theory_solvers.slide_part2,
    theory_solvers.slide_contract,
    theory_solvers.slide_cc_algorithm,
    theory_solvers.slide_cc_by_hand,
    theory_solvers.slide_egraph,
    theory_solvers.slide_simplex,
    theory_solvers.slide_difference,
    cooperation.slide_part3,
    cooperation.slide_combination_problem,
    cooperation.slide_purify,
    cooperation.slide_propagate,
    cooperation.slide_no_procedure,
    cooperation.slide_convexity,
    cooperation.slide_simplify_intro,
    cooperation.slide_simplify_architecture,
    cooperation.slide_simplify_search,
    cooperation.slide_simplify_sharing,
    cooperation.slide_triggers,
    cooperation.slide_labels,
    cooperation.slide_simplify_lessons,
    dpllt.slide_part4,
    dpllt.slide_timeline,
    dpllt.slide_eager_lazy,
    dpllt.slide_lazy_example,
    dpllt.slide_dpllt_architecture,
    dpllt.slide_interface,
    dpllt.slide_explanations,
    dpllt.slide_combination_dpllt,
    dpllt.slide_smtlib,
    dpllt.slide_z3py,
    dpllt.slide_comparison,
    dpllt.slide_takeaways,
    dpllt.slide_exercises,
    dpllt.slide_references,
]


def minute_mark(notes: str) -> float:
    """Return the minute mark ``[mm:ss]`` that opens the speaker *notes* of a slide, in minutes."""
    match = MINUTE_MARK.match(notes)
    if match is None:
        raise SystemExit(f"speaker notes without a minute mark: {notes[:60]!r}")
    return int(match.group(1)) + int(match.group(2)) / 60


def main() -> None:
    """Build every slide in lecture order, check the schedule in the notes, and save the deck."""
    prs = new_deck()
    marks = []
    for number, build in enumerate(SLIDES, start=1):
        build(prs)
        notes = prs.slides[number - 1].notes_slide.notes_text_frame.text
        marks.append(minute_mark(notes))
        print(f"{number:>3}  {notes[:notes.index(']') + 1]:>8}  {build.__name__}")
    if marks != sorted(marks) or marks[-1] > LECTURE_MINUTES:
        raise SystemExit(f"the minute marks are out of order or pass minute {LECTURE_MINUTES}")
    prs.save(str(OUT))
    print(f"{OUT.name}: {len(SLIDES)} slides for {LECTURE_MINUTES} minutes")


if __name__ == "__main__":
    main()
