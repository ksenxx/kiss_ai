# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Definiteness findings in patent claims: what an examiner rejects under 35 U.S.C. 112(b).

``check_patent`` prints these for ``/write_patent`` and ``/review_patent``.  A finding
is ``(claim number, category, words)``; the categories are the reasons examiners give
in the PEDANTIC corpus of 112(b) rejections (Knappich et al., arXiv 2505.21342), on
whose training split every rule here was measured: a rule stays only when the claims
it marks carry the examiner's rejection of that category at 1.5 times the rate of all
claims or more.
"""

from __future__ import annotations

import re

CATEGORIES = (
    "antecedent basis",
    "undefined term",
    "relative term",
    "exemplary phrasing",
    "functional claiming",
    "contradicting limitations",
    "omission of essential element or step",
)
"""The categories of a finding, in the order ``check_patent`` reports them."""

MAX_ANTECEDENT_WORK = 2_000_000
"""Characters the antecedent scan reads in one claim set (:func:`antecedent_findings`)."""

_STOP_WORDS = frozenset(
    "of to and or in for with that which wherein whereby by from at on is are being having "
    "comprising comprises including includes the a an said as into onto than then when where "
    "each any one more least plurality via per such between among through during before after "
    "under over not no first second third further also thereof therein thereto whether claim "
    "claims do does did will would can could may might shall should must has have had was were "
    "be been but while so up within without upon across along using based according "
    "comprise include consisting consists consist".split()
)
_INTRODUCERS = ("a", "an", "at least one", "one or more", "a plurality of", "plurality of", "each")
_DEFINITE_SKIP = frozenset(
    "following same other respective step steps claim claims invention art like foregoing "
    "above preceding".split()
)
_UNIQUE = frozenset(
    "largest smallest highest lowest greatest longest shortest nearest closest earliest latest "
    "newest oldest fastest slowest strongest weakest biggest best worst most least farthest "
    "furthest uppermost lowermost topmost outermost innermost leftmost rightmost maximum "
    "minimum maximal minimal entire whole".split()
)
"""First words of a thing that is one by its description: ``the largest score``, ``the entire
set``."""
_PHRASE_STOP = _STOP_WORDS - frozenset(
    "first second third each any one more least plurality further also no not".split()
)
"""Words that end the noun phrase after ``a``/``the`` (ordinals and quantifiers stay in it)."""
_TOKEN = re.compile(r"[A-Za-z][A-Za-z0-9'-]*|[,;:.()]")
_QUANTIFIERS = (("plurality", "of"), ("at", "least", "one"), ("one", "or", "more"), ("set", "of"))
_PREMODIFIERS = frozenset(
    "first second third fourth fifth selected identified predetermined predefined prescribed "
    "received determined generated extracted calculated computed detected obtained retrieved "
    "candidate target current new previous prior existing subsequent additional further another "
    "other particular specific respective corresponding associated given".split()
)
"""Words that qualify a term without naming it: ``a first node`` introduces no ``first key``."""
_ORDINALS = frozenset("first second third fourth".split())
_BARE_STOP = _STOP_WORDS - _ORDINALS
"""Words that open no bare term: ``first feature information`` stands bare, ``of`` does not."""
_NUMERALS = frozenset("one two three four five six seven eight nine ten".split())
_NOT_AN_INTRODUCTION = frozenset("is are was were be being been as into than or".split())
"""Words before ``a``/``an`` that describe a thing instead of introducing one (``is a first
node``)."""
_NO_QUALIFIER = _ORDINALS | frozenset(
    "another other additional further different new separate distinct alternative "
    "plurality set non-transitory tangible".split()
)
"""First words that name no property of the pair behind them: an ordinal (its own rule), a
word for one more of a kind (``a different receiver device`` leaves ``the receiver device``
to the earlier one), a quantity, the legal qualifier of a storage medium."""
_DROPPED_ORDINAL = " drops the 'first' or 'second' it was introduced with"
"""``the node`` after ``a first node`` and ``a second node``: it has no antecedent, and which
of the two it means is undefined too (examiners reject it under either reason)."""

_RELATIVE_TERMS = re.compile(
    r"\b(?:substantial(?:ly)?|approximately|essentially|generally|relatively|roughly"
    r"|similar(?! to (?:the|an?|said|each|that|one|at)\b)|optimized|optimal(?:ly)?|optimum"
    r"|intelligent(?:ly)?|relevant(?! to\b)"
    r"|effective amount|in (?:close )?proximity|(?<!to )close(?! (?:an?|the|said)\b)"
    r"|closest(?! to\b)|closely|near(?![ -]field communication)(?:by)?"
    r"|nearest(?! neighbou?r)(?! to\b)|(?<!most )(?<!least )(?:in)?frequent(?:ly)?|rare(?:ly)?"
    r"|major|minor"
    r"|(?!long[ -]short[ -]term memor"
    r"|(?:high|low)[ -]level (?:programming )?language|(?:high|low)[ -]pass filter"
    r"|large language model)(?:high|low|long|large|small)(?:-\w+)?"
    r"|(?:greater|less|fewer|larger|smaller|(?<!no )longer|shorter|higher|lower)"
    r"(?! (?:than|of)\b)"
    r"|(?:most|(?<!at )least) (?!(?:recent|frequent)(?:ly)?\b)[a-z]+(?:ly|ful|ant|ent|ive|al)"
    r"|(?:better|worse|faster|slower|easier|simpler|stronger|weaker|cheaper|safer|improved"
    r"|(?<!or )more [a-z]+(?:ate|ent|ant|ive|ful|al|ic|ble|ous|ar|ex|ise|ust|ly))(?! than\b)"
    r"|(?:in)?appropriate(?:ly)?|proper(?:ly)?(?! (?:nouns?|names?)\b)|(?:un)?important"
    r"|serious|favou?rite|simple|sharp|unclear|clearly|(?<!to )clear(?! (?:an?|the|said)\b)|widely"
    r"|popular|(?:un)?desirable|normal(?:ly)?(?! distribution)"
    r"|(?<!most )(?<!least )recent(?:ly)?|timely|quick(?:ly)?|rapid(?:ly)?|immediately|promptly"
    r"|about(?=\s+(?:\d+(?:\.\d+)?|one|two|three|four|five|six|seven|eight|nine|ten|eleven"
    r"|twelve|(?:thir|four|fif|six|seven|eigh|nine)teen|(?:twen|thir|for|fif|six|seven|eigh"
    r"|nine)ty|hundred|thousand|half|equal|the same)\b)"
    r")\b",
    re.IGNORECASE,
)
"""Terms of degree with no standard to measure them by (MPEP 2173.05(b)).  A word whose
reference the claim names is none: ``relevant to the query``, ``similar / closest to the node``,
``lower than the threshold``, ``the greater of``, nor a rank by a count or a time (``most
recent``, ``least frequently used``).  Nor is ``about`` before anything but a
quantity (``information about the user``), the verb in ``to close a window``, ``no longer``,
``at least partially`` or a name of the art (``long short-term memory``, ``low-pass
filter``, ``large language model``).  A comparative with no ``than`` (``better``, ``more
accurate``; not ``one or more relevant``), a word of opinion (``appropriate``, ``important``,
``simple``; not ``proper noun``, ``normal distribution``) and recency with no time bound
(``recent``, ``quickly``) are terms of degree too (MPEP 2173.05(b) IV).  ``and/or``,
``suitable``, ``sufficient`` and ``relevance`` are out: examiners did not reject for them."""
_SIMILARITY_MEASURE = re.compile(
    r"\bsimilarity (?:score|measure|metric|value|threshold|level|degree|index|coefficient)s?\b"
    r"|\bcosine\b",
    re.IGNORECASE,
)
"""The standard that makes ``similar`` definite in a claim that recites it (MPEP 2173.05(b))."""
_EXEMPLARY_PHRASES = re.compile(
    r"\b(?:such as|for example|for instance|e\.g|preferably|optionally|or the like|and the like"
    r"|if desired|when desired)\b",
    re.IGNORECASE,
)
"""Examples and preferences inside a claim (MPEP 2173.05(d))."""
_LINK = (
    r"(?: \(\d+[a-z]?\))?,? (?:(?:is|are|being) )?(?:further )?"
    r"(?:configured|adapted|operable|arranged|operative) (?:to|for)\b"
)
"""What joins a generic placeholder to its function: ``[(12)] [is] [further] configured to``."""
_LINKED = re.compile(_LINK + "$", re.IGNORECASE)
"""A finding that ends in the link.  In a method claim it is none: the step is the limitation,
and the unit that performs it is not an element claimed by its function (MPEP 2181 I)."""
_STRUCTURAL_AGENTS = (
    "processor|microprocessor|computer|server|sensor|receiver|transmitter|transceiver|encoder"
    "|decoder|router|scanner|printer|speaker|monitor|power|motor|laser|timer|counter|driver"
    "|parameter|layer|number|character|letter|vector|tensor|factor|cursor|pointer|header|buffer"
    "|register|cluster|folder|container|corner|border|center|paper|chapter|upper|lower|inner"
    "|outer|former|latter|interior|exterior|peer|further|other|another|either|neither"
    "|whether|after|under|order"
)
"""Words in ``-er``/``-or`` that name a structure, a thing that does nothing, or no thing."""
_MEANS_PLUS_FUNCTION = re.compile(
    r"\b(?:means|step) for\b"
    rf"|\b(?!processing\b)(?!(?:{_STRUCTURAL_AGENTS})\b)"
    r"(?:\w+(?:tion|sion|ment|sis|ance|ence|al|ing)|[A-Za-z-]{3,}(?:er|or)) (?:unit|module)\b"
    r"|\bcontrol (?:unit|module|portion|section|logic)\b"
    r"|\b(?:unit|module|controller|component|interface|subsystem|sub-system|element|mechanism"
    rf"|member|portion|section|part){_LINK}"
    rf"|\b(?!(?:{_STRUCTURAL_AGENTS})\b)[A-Za-z-]{{3,}}(?:er|or){_LINK}",
    re.IGNORECASE,
)
"""Functional claiming (MPEP 2181, Williamson v. Citrix): ``means for``, a unit or module
named after its function (``acquisition unit``, ``determining module``, ``analyzer
module``, ``control unit``), and a generic
placeholder or a coined agent noun (``determiner``, ``extractor``) that is ``configured
to`` do something.  ``processor configured to``, ``device configured to`` and a
``processing unit`` are out: examiners rarely reject them.  So is a plural (``recognition
modules``, ``units configured to``, ``steps for``): the test is put to one claimed element."""
_ACTING_PROCESSOR = re.compile(
    r"\bprocessors?,?(?: (?:is|are|being))?(?: further)? "
    r"(?:configured|programmed|operable|adapted|arranged) to\b"
)
"""A processor the claim makes act (``a processor configured to``): the units and modules recited
beside it are parts of that programmed device, no black boxes (MPEP 2181 I, Zeroclick v. Apple)."""
_PLACEHOLDER_ACTS = re.compile(
    r"\b(?:mechanism|module|unit|component|element|member|section|engine|logic|device|apparatus"
    r"|system|machine),? (?:that|which) "
    r"(?!is\b|are\b|has\b|have\b|was\b|comprises\b|includes\b|contains\b|consists\b)"
    r"[a-z]{3,}(?<!ss)s\b",
    re.IGNORECASE,
)
"""A generic placeholder (MPEP 2181 I.A) that a relative clause gives a function: ``a module
that determines``, ``a unit which stores``."""
_HARDWARE = re.compile(
    r"\b(?:processors?|microprocessors?|cpu|memory|memories|circuit\w*|hardware|computers?"
    r"|computing devices?|storage (?:device|medium|media)|non-transitory)\b"
)
"""Structure a claim names that its units and modules can be parts of."""
_TERM_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("relative term", _RELATIVE_TERMS),
    ("exemplary phrasing", _EXEMPLARY_PHRASES),
    ("functional claiming", _MEANS_PLUS_FUNCTION),
)

_SYMBOL = r"(?<![\w'’./(&-])(?:[b-hj-zB-HJ-Z]|[A-Za-z]\d)(?![\w'’.)/&-])"
"""A one-letter symbol (``N``, ``k``, ``x1``): not the words ``a``, ``A`` and ``I``, not a
list label (``b)``, ``(b)``, ``b.``), a possessive ``'s`` or a letter of ``R&D``."""
_SYMBOL_DEFINITION = re.compile(
    rf"({_SYMBOL})\s*(?:(?:is|are|denotes?|represents?|indicates?|stands for|refers to|means"
    r"|being|equals?)\b|=)"
)
"""``N is``, ``k denotes``, ``x1 =``: the claim says what the symbol stands for."""
_UNDEFINED_TERMS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(_SYMBOL), "a symbol the claims do not define"),
    (re.compile(r"\b[A-Z][a-z]+[A-Z][A-Za-z]*\b"), "a trade name or a coined name"),
    (
        re.compile(r"\b(?!and/or\b|input/output\b)[A-Za-z]+ ?/ ?[A-Za-z]+\b", re.IGNORECASE),
        "'/' reads as 'and', as 'or' or as both",
    ),
    (re.compile(r"[=<>≥≤×÷±∑√]"), "an equation: define each of its symbols in the claim"),
    (
        re.compile(
            r"(?<=[a-z,] )(?!(?:The|An?|And|Or|Claims?|Wherein|In|If|When|For|Each|Said|At|Where"
            r"|Which|That|Internet|Web|Boolean|Unicode|English|Chinese|Japanese|French|German"
            r"|Spanish|Latin|Arabic|Markov|Fourier|Bayes|Kalman|Viterbi|Hamming|Huffman|Poisson"
            r"|Laplace|Jaccard|Levenshtein|Dirichlet|Turing|Bernoulli|Pearson)\b)"
            r"[A-Z][a-z]{2,}\b(?<!ian)(?<!ean)(?! [A-Z(])"
            r"|\b(?:Microsoft|Google|Apple|Amazon|Facebook|Twitter|Wikipedia|Java|Python|Android"
            r"|Windows|Linux|Unix|Excel|Outlook|Word|Chrome|Firefox|Safari|Siri|Alexa|Cortana"
            r"|Skype|Zoom|Slack|Kafka|Hadoop|Spark|Docker|Kubernetes|Azure|Watson|Oracle|Adobe"
            r"|Salesforce|Bluetooth|Wi-Fi)\b(?= [A-Z(])"
        ),
        "a trade name or a coined name",
    ),
    (
        re.compile(
            r"\b(?:like|kinds? of|sorts? of|some|known|should|desired|certain|meaningful|useful"
            r"|smart(?! (?:contract|card|phone)s?\b)|approximate(?! (?:an?|the)\b))\b",
            re.IGNORECASE,
        ),
        "a word with no fixed meaning",
    ),
    (
        re.compile(r"\b[a-z]+\(s\)|\b(?:zero|etc|potentially|if any)\b", re.IGNORECASE),
        "leaves open what the claim covers",
    ),
    (
        re.compile(r"\biteratively\b", re.IGNORECASE),
        "a repetition: say what is repeated and when it ends",
    ),
    (
        re.compile(r"\bif\b", re.IGNORECASE),
        "a condition: what the claim requires when it is not met is open (MPEP 2111.04 II)",
    ),
    (re.compile(r"\b(?:they|them|their)\b", re.IGNORECASE), "a pronoun: name what it refers to"),
    (
        re.compile(
            r"\b(?:of|for|in|to|with|from|by|on|at|into|between) that (?!(?:is|are|was|were|has"
            r"|have|had|can|could|will|would|may|might|must|shall|should|do|does|did|the|an?|said"
            r"|each|any|all|some|no|not|one|it|they|there|when|where|if)\b)[a-z-]{3,}\b(?<!ed)"
            r"(?<!ing)(?<!ly)",
            re.IGNORECASE,
        ),
        "'that' for 'the' or 'said': name the term",
    ),
    (re.compile(r"\bthe another\b", re.IGNORECASE), "reads as 'the other' or as 'another'"),
    (
        re.compile(
            r"\b(?:an?|the|said) (?:an?|the|is|are|was|were|of|to|by|with|for|from|and|or)\b"
            r"(?![-‐‑])"
        ),
        "a word is missing after the article",
    ),
    (
        re.compile(
            # ``a value`` is a datum the claim introduces, broad but not unclear (MPEP 2173.04)
            r"\b(?!a value\b)(?:the|a) (?:score|value|level|degree|measure|metric)\b"
            r"(?! (?:of|for|indicating|indicative|representing|that|which)\b)",
            re.IGNORECASE,
        ),
        "does not say of what",
    ),
    (
        re.compile(
            r"\b(?:degrees?|extents?|prevalence) of (?:the |said |an? )?(?:[a-z-]+ ){0,2}"
            r"(?:similarity|difference|deviation|match|matching|overlap|errors?|change|variation"
            r"|closeness|proximity)\b(?![^;.]*\bbetween\b)",
            re.IGNORECASE,
        ),
        "a degree with no scale: say how it is measured and between what",
    ),
    (
        re.compile(
            r"\b(?:from|to|at|in|on) the outside\b|\boutside\b(?! (?:of )?(?:the|said|an?|each)\b)",
            re.IGNORECASE,
        ),
        "outside of what: name the boundary",
    ),
    (
        re.compile(r"\bin response\b(?! (?:to|thereto)\b)", re.IGNORECASE),
        "in response to what: name the event",
    ),
    (re.compile(r"\bthe same\b(?! (?:as|time)\b)", re.IGNORECASE), "the same as what"),
    (
        re.compile(r"\b(?:the|said) (?:respective|corresponding) ones?\b", re.IGNORECASE),
        "which one: name the thing and what it corresponds to",
    ),
)
"""What examiners call an undefined term (MPEP 2173.05(a), (u)), each with its reason.  A
capitalised word in mid-sentence (``Hadoop``) and a software trade name before another
capitalised word (``Microsoft Word``) are names; a language (``English``) and an eponym of
the art (``Markov``, ``Gaussian``) are not reported."""
_UNDERIVED = re.compile(
    r"\b(?P<made>(?:calculat|comput|determin|receiv|retriev|obtain|generat|deriv|measur|estimat)"
    r"[a-z]* )?(?:an?|one or more|at least one|a plurality of) "
    r"(?!(?:first|second|third|fourth|fifth|predetermined|threshold|given|certain|respective|new"
    r"|current|default|maximum|minimum|particular|single)\b)"
    r"(?P<term>(?:(?!(?:that|which|of|to|and|or|in|for|with|is|are|the|an?)\b)[a-z-]+(?<![^s]s) )"
    r"{1,3}(?P<head>score|degree)s?)\b"
    r"(?!,? (?:(?:that|which|wherein) )?(?:(?:is|are) )?(?:based on|indicat|represent|calculat"
    r"|comput|determined (?:by|using|from|as)|derived|obtained|corresponds to|defined as"
    r"|equal to|function of|reflect|measur|associated with|of the|for the|for each|between))",
    re.IGNORECASE,
)
"""``a similarity score``, ``a confidence degree`` with nothing behind it that says how it
is obtained (``based on``, ``indicating``, ``of the``): a parameter with no method of
measurement.  A ``first``, ``threshold`` or ``predetermined`` one is a given value."""
_ONE_OF_PAIR = re.compile(
    r"\b(?:at least one of|one or more of) (?:the |an? )?\w+(?: \w+)? and (?:the |an? )?\w+",
    re.IGNORECASE,
)
"""``at least one of the text and the image``: one of each (SuperGuide v. DirecTV, 358 F.3d
870) or one of either, so the claim has two scopes (MPEP 2173.02).  A list of three or
more members is not matched: examiners let it pass."""
_ONE_KIND = re.compile(
    r"at least one of (?:(?:the |a |an |said )?(?:[a-z0-9-]+ ){1,3}?([a-z0-9-]+?)s? (?:and|or) "
    r"(?:the |a |an |said )?(?:[a-z0-9-]+ ){1,3}?\1s?(?=[\s,.;:])"
    r"|(?:the |said )?first and (?:the )?second\b)"
)
"""``at least one of an extractive summary and an abstractive summary``, ``at least one of
the first and second nodes``: the two items share their head noun, so they are alternatives
of one kind, and SuperGuide's one-of-each reading (categories that each hold many values)
does not apply (Apple v. Evolved Wireless, IPR2016-01177; 3rd Eye Surveillance v. United
States, 140 Fed. Cl. 39)."""
_TIME_WORDS = (
    "current|previous|subsequent|last|next|preceding|latest|prior|successive|most recent"
    "|present|past"
)
_TIME_REFERENCE = re.compile(
    rf"\b(?:the|said) ({_TIME_WORDS})\b"
    r"(?! (?:steps?|operations?|acts?|disclosure|invention|application|claims?)\b)",
    re.IGNORECASE,
)
"""``the current node``, ``the previous one``: a point in time or in an order."""
_TIME_ANCHOR = re.compile(
    rf"\b(?:an?|one|each|another|every|any) (?:\w+ )?({_TIME_WORDS})\b", re.IGNORECASE
)
"""``a current node``: the claim introduces the thing the time word describes."""
_RESULT_CLAUSE = re.compile(
    r"\b(?:such that|so that|whereby|thereby [a-z]+ing|(?:so as|in order) to [a-z]+)\b([^,;:.]*)",
    re.IGNORECASE,
)
"""A clause of result or purpose; the group is its text up to the next punctuation mark."""
_ACRONYM = re.compile(
    r"(?<![\w-])(?!(?:CPU|GPU|RAM|ROM|API|URL|URI|HTML|HTTP|HTTPS|XML|GUI|ID|IP|TCP|UDP|USB|PC|AI"
    r"|ML|SQL|JSON|PDF|OS|IO|UI|LAN|WAN|DNA|RNA|GPS|RF|LED|LCD|DVD|CD|TV|FM|AM|AC|DC|IC|ASIC|FPGA"
    r"|SMS|[IVX]+)s?(?![\w-]))([A-Z]{2,6})s?(?![\w-])"
)
"""An acronym a reader may not know: 2 to 6 capitals, not an everyday one or a Roman numeral."""
_CONTENT_WORD = re.compile(r"\b(?!(?:of|for|and|or|to|in|the|an?|with|by|on|s)\b)[a-z]+")

_CLAIM_CLASS = re.compile(
    r"\b(?:(?P<medium>(?:storage|memory) device|program(?: product)?|medium|media)"
    r"|(?P<method>method|process)"
    r"|(?P<apparatus>system|apparatus|device|server|terminal|computer|processor|controller|circuit"
    r"|machine|equipment|platform|network|node|unit))(?:e?s)?\b",
    re.IGNORECASE,
)
_SUBJECT_END = re.compile(
    r"\b(?:of|for|to|by|at|from|via|into|onto|within|through|using|being|that|which|when|with"
    r"|having|storing|containing|comprising|comprises|including|includes|wherein|consisting"
    r"|configured|according|as|in|on)\b|[,:;]",
    re.IGNORECASE,
)
"""Where the subject of a claim ends: ``A computer-implemented method | of ...``."""
_CLAIM_REFERENCE = re.compile(
    r"(?:of|according to|as (?:claimed|recited|set forth|defined) in|as in|in) "
    r"(?:any (?:one )?of )?(?:the )?(?:preceding |previous )?claims? \d",
    re.IGNORECASE,
)
_ENVIRONMENT = re.compile(r"^In (?:a|an|the) [^:;]+?, (?=(?:a|an|the) )", re.IGNORECASE)
"""``In a digital medium environment, a method ...``: the claim is the method."""


def _singular(word: str) -> str:
    """Return a crude singular of *word* (``nodes``->``node``, ``entries``->``entry``)."""
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith(("ches", "shes", "sses", "xes")):
        return word[:-2]
    if word.endswith("s") and not word.endswith("ss") and len(word) > 3:
        return word[:-1]
    return word


def _phrase_after(lower: list[str], index: int) -> tuple[int, int]:
    """Return where the noun phrase after *index* starts and ends in the tokens *lower*.

    The phrase is up to four words until a stop word or punctuation.  A leading quantifier
    (``plurality of``, ``at least one``, ``one or more``, ``set of``) is skipped, so ``the
    plurality of nodes`` and ``a plurality of nodes`` both give ``nodes``.
    """
    for quantifier in _QUANTIFIERS:
        if tuple(lower[index : index + len(quantifier)]) == quantifier:
            index += len(quantifier)
            break
    end = index
    while end < min(index + 4, len(lower)) and lower[end][0].isalpha():
        if lower[end] in _PHRASE_STOP:
            break
        end += 1
    return index, end


def _spans(words: list[str]) -> set[str]:
    """Return every contiguous span of *words* (``first node`` -> ``{first, node, first node}``).

    An introduced phrase may carry a pre-modifier (``a first sorted run``) or a
    post-modifier (``a spindle substantially aligned``); registering every span lets
    ``the run``, ``the sorted run`` and ``the spindle`` all find their antecedent.
    """
    return {" ".join(words[i:j]) for i in range(len(words)) for j in range(i + 1, len(words) + 1)}


def _prefixes(words: list[str]) -> set[str]:
    """Return the prefixes of *words* that name a term (``sorted run`` -> ``{sorted, sorted run}``).

    A pre-modifier alone names none: ``the first key`` gives ``first key`` only, so ``a
    first node`` is no antecedent of it.
    """
    alone = len(words) > 1 and words[0] in _PREMODIFIERS
    return {" ".join(words[: i + 1]) for i in range(alone, len(words))}


def _bare(*words: str) -> str:
    """Return the key under which ``known`` holds *words* that stood without an article."""
    return "~" + " ".join(_singular(word) for word in words)


def _heads(words: list[str]) -> set[str]:
    """Return the keys under which ``known`` holds the phrases that end the term *words*.

    ``a text-input system`` names a ``text-input system`` and a ``system`` (keys in
    ``$``), not a ``text-input``.  ``a first signal`` names a ``first signal``; its
    ``signal`` is kept apart (a key in ``#``), because ``the signal`` may then be the
    second one.
    """
    ordinal = len(words) > 1 and words[0] in _ORDINALS
    return {("#" if ordinal and i else "$") + " ".join(words[i:]) for i in range(len(words))}


def _qualifiers(words: list[str], known: set[str]) -> set[str]:
    """Return the keys under which ``known`` counts how the term *words* qualifies its heads.

    ``an inbound sound`` names a ``sound`` qualified by ``inbound`` (key ``>sound<inbound``;
    ``%1sound`` for the first qualifier of ``sound``, ``%2sound`` once there are two); ``a
    sound`` names the ``sound`` itself (``%0sound``).  An ordinal alone is no qualifier:
    ``the signal`` after ``a first signal`` is reported through :func:`_heads`.
    """
    keys = {"%0" + " ".join(words)}
    for i in range(1, len(words)):
        head = " ".join(words[i:])
        key = f">{head}<{' '.join(words[:i])}"
        if key not in known and not all(word in _ORDINALS for word in words[:i]):
            keys |= {key, ("%2" if "%1" + head in known else "%1") + head}
    return keys


_AFTER_A_NOUN = frozenset(
    "is are was were has have had comprises comprise includes include of in on for with from by "
    "at and or wherein that which , ; . :".split()
)
"""What follows a noun, not a verb: ``the data structure is``, ``the trigger event,``."""
_AFTER_A_SUBJECT = frozenset("is are was were has have comprises includes .".split())
"""What ends the subject of a clause: its verb or the claim's period."""


def _new_compound(phrase: list[str], known: set[str], after: list[str]) -> bool:
    """Return whether *phrase* is a compound noun the claims never introduced as a whole.

    ``a message`` is no antecedent of ``the message duration parameter``, nor ``data`` of
    ``the data structure``.  The last word must read as a noun: no ending in ``s``,
    ``ed``, ``ing`` or ``ly`` in it or between the first word and it (``the processor
    determines``, ``the nodes store``).  It is one when a copula, a preposition, a
    conjunction or punctuation follows (*after*: the tokens behind the phrase), or when
    the claims never used it and the words before it only ever qualified another noun
    (``a text-input system`` ... ``the text-input article``, but not ``a user`` ... ``the
    user device selects``).
    """
    words = [_singular(word) for word in phrase]
    last = phrase[-1]
    if len(phrase) < 2 or " ".join(words) in known or len(last) < 4 or last in _STOP_WORDS:
        return False
    if last.endswith(("s", "ed", "ing", "ly")) or words[:-1] != phrase[:-1]:
        return False
    if any(word.endswith(("ed", "ing", "ly")) for word in phrase[1:-1]):
        return False
    if not after or after[0] in _AFTER_A_NOUN:
        return True
    if last in known or _bare(last) in known:
        return False
    return not any("$" + prefix in known for prefix in _prefixes(words))


def _stood_bare(phrase: list[str], known: set[str], before_of: bool, alone: str = "") -> bool:
    """Return whether the claims used the words of *phrase* earlier without an article.

    A mass noun or a bare plural introduces itself (``data comprising ...`` -> ``the
    data``, ``user data`` -> ``the user data``, ``operations comprising`` -> ``the
    operations``) and a step is introduced by its gerund (``determining a score`` ->
    ``the determining``).  A participle (``the selected node``), a numeral and a plural
    of which only the singular stood (``a user`` ... ``the users``, unless ``of``
    follows) are not read that way: examiners reject them.  Under ``=``, ``known`` holds
    the words as they stood; with ``alone="!"`` only the words that stood outside an
    introduced phrase count (``a digital control signal`` is no bare ``control signal``).
    """
    first, last = phrase[0], phrase[-1]
    if first.endswith("ed") or first in _NUMERALS:
        return False
    if _singular(last) != last and not before_of:
        return alone + "=" + " ".join(phrase[:2]) in known
    return alone + _bare(*phrase[:2]) in known


_ACT_NOUN = re.compile(
    r"([a-z]{4,}?)(?:ication|ation|ition|ution|tion|sion|ment|ysis|ison|(?<=v)al)"
    r"|([a-z]{5,}?)(?:ance|ence)"
)
"""A noun that names an act by the stem of its verb: ``determination``, ``removal``,
``comparison``, ``performance``."""
_VERB_ENDINGS = frozenset(
    " e es ed ing s y ies ied ying ate ates ated ating t ts ted ting ize izes ized izing "
    "yze yzes yzed yzing".split(" ")
)
"""What follows the stem in the forms of the verb: ``determin-e``, ``identif-ying``."""


def _act_recited(words: list[str], known: set[str]) -> bool:
    """Return whether the phrase *words* names an act that the claims recited by its verb.

    ``the determination`` after ``determining a score`` and ``the removal`` after ``to
    remove`` name that act, as ``the determining`` does after ``to determine``; the verb's
    bare stem names the act or what it yields (``the search`` after ``searching``, ``the
    score`` after ``to score``): a limitation need not stand in the same words where what
    it refers to is clear, and what a recited act yields is inherent (MPEP 2173.05(e)).
    Under ``=``, ``known`` holds the words as they stood.
    """
    named = [word for word in words if word not in ("step", "operation", "process")]
    if len(named) != 1:
        return False
    noun = named[0]
    if noun.endswith("ing"):
        return bool({"=to " + noun[:-3], "=to " + noun[:-3] + "e"} & known)
    match = _ACT_NOUN.fullmatch(noun)
    if not match:  # ``search``, ``update``, ``scan``: searching, updating, scanning
        stems = {noun, noun + noun[-1], noun[:-1] if noun.endswith("e") else noun}
        recited = {"=" + stem + "ing" for stem in stems} | {"=to " + noun}
        return len(noun) > 2 and noun not in _NUMERALS and bool(recited & known)
    stem = "=" + (match.group(1) or match.group(2)).rstrip("e")
    return any(
        word.startswith(stem) and word[len(stem) :] in _VERB_ENDINGS for word in known
    )


_ING_NOUNS = frozenset(
    "thing string setting ring spring building rating ranking timing pairing meaning heading "
    "marking reading recording listing training embedding mapping encoding processing matching "
    "routing indexing learning computing filtering parsing scheduling handling offering feeling "
    "wording opening spacing weighting sampling pooling morning evening warning ending posting "
    "booking drawing landing lighting framing padding clustering tracking sorting forecasting "
    "messaging labeling labelling tagging logging caching hashing streaming programming coding "
    "modeling modelling testing beginning thinking understanding planning meeting greeting "
    "crossing ceiling housing bearing coupling fitting casing wiring".split()
)
"""Nouns in ``-ing``: at the end of a phrase they name the term (``the text string``)."""


def _ends_in_verb(phrase: list[str]) -> bool:
    """Return whether *phrase* ran past its noun into a participle (``the matrix corresponding``).

    The scan cannot say where such a term ends, so it reports nothing for it.
    """
    last = phrase[-1]
    return (
        len(phrase) > 1
        and len(last) > 5
        and last.endswith("ing")
        and last.isalpha()
        and last not in _ING_NOUNS
    )


def _qualified_behind(phrase: list[str]) -> bool:
    """Return whether an introduced *phrase* ran into the participle that qualifies it.

    ``a value associated [with the node]``, ``a content card corresponding [to the
    query]``: what follows the participle is cut off, so the same words in a later claim
    need not name the same thing.
    """
    last = phrase[-1]
    past = len(last) > 4 and last.endswith("ed") and not last.endswith("eed")
    return past or _ends_in_verb(phrase)


_QUALIFIES = frozenset(
    "for in from with by into onto within through across along on at over under upon without "
    "per via between among that which where whereby".split()
)
"""A preposition or a relative pronoun behind an introduced phrase opens what qualifies it
(``of`` and a participle are read apart; ``to`` opens what a step is for, not which thing)."""
_NARROWS = frozenset("comprises comprise includes include consists consist".split())
"""What a claim says of a step it narrows: ``wherein determining a font comprises ...``."""
_RELATION = frozenset(
    "according corresponding corresponds similar belongs directed proportional relative "
    "compared prior subsequent due subject equal equivalent".split()
)
"""Words whose ``to a X`` says what a thing is held against, not that there is a new X."""


def _not_reintroduced(lower: list[str], i: int, end: int) -> bool:
    """Return whether ``a X`` at *i* (its phrase ends at *end*) introduces no second X.

    Four forms of a dependent claim that leave no doubt which X is meant.  A qualifier
    behind the phrase makes it another thing than the parent claim's (``a synonym list [for
    the third word]``, ``a suggestion [that completes a phrase]``, ``a data item [, to which
    ...]``), as the participle of :func:`_qualified_behind` does.  What something is held
    against describes it (``according to a rule``, ``similar to a first node``), as ``as a
    X`` does.  What a thing stands in or belongs to is named, not added (``stored in a
    pre-publication database``, ``the optimal characteristics of a browsing application``).
    A step the claim quotes in order to narrow it is the parent claim's step (``wherein
    determining a system font comprises ...``, ``wherein the determining a possible
    improvement is based on ...``; 35 U.S.C. 112(d)).
    """
    if lower[i - 1] in ("in", "of"):
        return True
    behind = lower[end : end + 3]
    if behind[:1] == [","]:
        qualified = behind[1:2] in (["where"], ["whereby"]) or "which" in behind
    else:
        qualified = bool(behind) and behind[0] in _QUALIFIES
    if qualified or (lower[i - 1] == "to" and lower[i - 2 : i - 1] and lower[i - 2] in _RELATION):
        return True
    first = next((k for k in range(i - 1, -1, -1) if lower[k] in ("wherein", ";", ":", ".")), 0)
    if not any(len(w) > 4 and w.endswith("ing") and w not in _STOP_WORDS for w in lower[first:i]):
        return False
    last = next((k for k in range(end, len(lower)) if not lower[k][0].isalpha()), len(lower))
    return not _NARROWS.isdisjoint(lower[end : min(last, end + 7)]) or (
        lower[first] == "wherein" and lower[end : end + 1] in (["is"], ["are"])
    )


_FEATURES = frozenset(
    "value size length width height depth number count amount position location state status "
    "type name id identifier address index order result output input end side surface part "
    "portion subset member element content rate level score degree weight probability distance "
    "duration speed frequency direction orientation shape color format structure configuration "
    "property characteristic attribute parameter feature region area edge boundary center top "
    "bottom front back left right start beginning rest remainder".split()
)
"""Nouns for a part or an attribute that a thing has without being given one."""
_SAME_IN_KIND = _FEATURES | frozenset("time manner way fashion kind sort nature form".split())
"""``the same time``, ``the same manner``, ``the same size``: sameness in kind, no element."""
def _past_state(word: str) -> bool:
    """Whether the qualifier *word* is a past participle (``a received control signal``).

    It records what happened to the thing and picks no one of several, so ``the control
    signal`` still names it (MPEP 2173.05(e): implicit antecedent basis); the prospective
    ``to-be-processed`` and the relational ``coordinate-based`` do tell things apart.
    """
    return word.endswith("ed") and not word.startswith("to-be-") and not word.endswith("-based")


_BROKEN_HYPHEN = re.compile(r"(?<=[A-Za-z])- (?=[a-z])(?!(?:and|or|to)\b)")
"""A hyphen that a line break parted from the rest of its word (``segment- specific``); not
the suspended hyphen of ``first- and second-order``."""


def antecedent_problems(text: str, known: set[str]) -> tuple[list[str], set[str]]:
    """Return the antecedent problems of claim *text* and what the claim leaves known.

    A problem is ``'the X' has no antecedent``, ``'the X' could be the 'inbound X' or the
    'outbound X'`` (a dependent claim whose chain introduced X only inside two differently
    qualified terms; ``could be more than one 'X' named before it`` where *known* holds no
    two of them: the alternative parents of a multiple dependent claim above qualify X
    differently), ``'a first X' is introduced a second time`` or ``'a sorted run' is
    introduced again after a claim this one depends from introduced it``, ``'the control
    signal' drops the 'digital' it was introduced with`` (only ``a digital control signal``
    was named and the phrase ends at the pair: is another signal meant?  Not asked of a
    past participle, :func:`_past_state`) (is it the same
    one?  Not asked of ``a value associated ...``, :func:`_qualified_behind`, of the forms
    of :func:`_not_reintroduced`, of ``a set of sorted runs``, a group, nor of the words
    that open the claim: ``A device as claimed in
    claim 1`` names the claim's subject, a form MPEP 608.01(n) accepts).  *known* holds what
    the parent claims said:
    every span of a phrase they introduced and, under its :func:`_bare` key, each word and
    word pair that stood there without an article; the returned set adds this claim's (and
    its definite phrases, so a dependent claim does not repeat its parent's problem).
    Introductions are ``a``,
    ``an``, ``at least one``, ``one or more``, ``a plurality of`` and ``each``.  A
    definite phrase resolves when one of its prefixes (``the compaction merges`` ->
    ``compaction``) is a span of an introduced phrase (``a compaction``, ``a first sorted
    run`` -> ``sorted run``, ``run``) or when its words stood bare (:func:`_stood_bare`).
    ``the X of the Y`` is an inherent feature of Y and needs no introduction of its own
    when X is one word, or two or three words that end in a feature noun
    (:data:`_FEATURES`) with a known Y (MPEP 2173.05(e): ``the outer surface of said
    sphere``; ``the ranking engine of the server`` does); the Y phrase is checked when
    the scan reaches it.
    ``the group consisting of`` is the Markush formula (MPEP 2173.05(h)).
    """
    tokens = _TOKEN.findall(_BROKEN_HYPHEN.sub("-", text))
    lower = [t.lower() for t in tokens]
    inherited = known
    known = set(known)
    problems: list[str] = []
    i = definite_end = introduced_end = 0
    while i < len(tokens):
        introducer = next((n for n in (3, 2, 1) if " ".join(lower[i : i + n]) in _INTRODUCERS), 0)
        if introducer:
            start, end = _phrase_after(lower, i + introducer)
            introduced_end = max(introduced_end, end)
            words = [_singular(word) for word in lower[start:end]]
            article = lower[i] in ("a", "an") and len(words) > 1
            if (
                article
                and lower[end : end + 1] != ["of"]
                and not (i and lower[i - 1] in _NOT_AN_INTRODUCTION)
            ):
                name = " ".join(tokens[i:end])
                if words[0] in _ORDINALS and " ".join(words) in known:
                    problems.append(f"'{name}' is introduced a second time")
                elif (
                    i  # ``A device as claimed in claim 1``: the claim's subject, no second one
                    and "@" + " ".join(words) in inherited
                    and start == i + introducer  # ``a set of X`` is a group, no second ``a X``
                    and not _qualified_behind(words)
                    and not _not_reintroduced(lower, i, end)
                ):
                    problems.append(
                        f"'{name}' is introduced again after a claim this one depends from "
                        "introduced it"
                    )
            known |= _spans(words) | _heads(words) | _qualifiers(words, known)
            if article:
                known.add("@" + " ".join(words))
            if article and len(words) == 3 and words[0] not in _NO_QUALIFIER:
                pair = " ".join(words[1:])  # ``a digital control signal``: one word before the pair
                known |= {"^" + pair, f"^{pair}^{words[0]}"}
            i += introducer
            continue
        if lower[i] in ("the", "said"):
            next_two = lower[i + 1 : i + 3]
            joined = len(next_two) == 2 and next_two[0] in ("another", "each", "all")
            if joined and next_two[1][0].isalpha():
                problems.append(
                    f"'{' '.join(tokens[i : i + 3])}' joins '{tokens[i]}' and '{tokens[i + 1]}': "
                    "name what is meant"
                )
            start, definite_end = _phrase_after(lower, i + 1)
            while definite_end > start + 1 and lower[definite_end - 1] in ("further", "also"):
                definite_end -= 1  # ``the operations further comprising``
            if (
                lower[start : start + 1] == ["same"]
                and definite_end > start + 1
                and not {lower[start + 1], _singular(lower[definite_end - 1])} & _SAME_IN_KIND
                and lower[definite_end : definite_end + 2] not in (["of", "the"], ["of", "said"])
            ):
                start += 1  # ``the same server``: a server must have been named
            if (
                lower[i - 1 : i] == ["wherein"]
                and definite_end > start + 1
                and lower[start].endswith("ing")
                and lower[start] not in _ING_NOUNS
                and lower[start + 1].endswith(("s", "ed"))
                and _bare(lower[start]) in known
            ):
                definite_end = start + 1  # ``wherein the extracting extracts``: a step, its verb
            phrase = lower[start:definite_end]
            words = [_singular(word) for word in phrase]
            after = lower[definite_end : definite_end + 2]
            term = _prefixes(words) & known
            if (
                len(phrase) == 4  # the scan reads four words: the fifth may be the head
                and term
                and after
                and words[0] not in _DEFINITE_SKIP
                and len(after[0]) > 3
                and after[0] not in _STOP_WORDS
                and not after[0].endswith(("ed", "ing", "ly", "s"))
                and (after[1:] == [] or after[1] in _AFTER_A_NOUN)
                and not {_singular(after[0]), _bare(after[0])} & known
            ):
                problems.append(f"'{' '.join(tokens[i : definite_end + 1])}' has no antecedent")
            if (
                words
                and words[0] not in _DEFINITE_SKIP
                and not (words == ["group"] and after[:1] in (["consisting"], ["comprising"]))
                and (not term or _new_compound(phrase, known, after))
            ):
                owner = _singular("".join(lower[definite_end + 2 : definite_end + 3]))
                inherent = after in (["of", "the"], ["of", "said"]) and (
                    len(words) == 1
                    or (len(words) in (2, 3) and words[-1] in _FEATURES and owner in known)
                )
                resolved = (
                    inherent
                    or phrase[0] in _UNIQUE
                    or _ends_in_verb(phrase)
                    or _act_recited(words, known)
                )
                before_of = after[:1] == ["of"]
                if not resolved and (
                    not _stood_bare(phrase, known, before_of)
                    or (
                        len(words) > 1  # ``the control signal is``: a subject never introduced,
                        and "whose" not in words  # its words stood in ``a digital control signal``
                        and after[:1]
                        and after[0] in _AFTER_A_SUBJECT
                        and not _stood_bare(phrase, known, before_of, "!")
                    )
                ):
                    problems.append(f"'{' '.join(tokens[i:definite_end])}' has no antecedent")
                known |= _spans(words) | _heads(words)
            elif "#" + " ".join(words) in known and "$" + " ".join(words) not in known:
                problems.append(f"'{' '.join(tokens[i:definite_end])}'{_DROPPED_ORDINAL}")
                known.add("$" + " ".join(words))
            elif (
                inherited
                and words
                and words[0] not in _DEFINITE_SKIP
                and after[:1] != ["of"]
                and "%2" + " ".join(words) in known
                and "%0" + " ".join(words) not in known
            ):
                name = " ".join(words)
                terms = sorted(key for key in known if key.startswith(f">{name}<"))[:2]
                which = (
                    " or ".join(f"the '{key.split('<')[1]} {name}'" for key in terms)
                    if len(terms) == 2
                    else f"more than one '{name}' named before it"
                )
                problems.append(f"'{' '.join(tokens[i:definite_end])}' could be {which}")
                known.add("%0" + name)
            elif (
                len(words) == 2
                and "^" + " ".join(words) in known
                and "@" + " ".join(words) not in known
                and "^^" + " ".join(words) not in known
                and after[:1]
                and after[0] in _AFTER_A_NOUN
            ):
                name = " ".join(words)
                dropped = sorted(key.split("^")[2] for key in known if key.startswith(f"^{name}^"))
                if len(dropped) == 1 and not _past_state(dropped[0]):
                    problems.append(
                        f"'{' '.join(tokens[i:definite_end])}' drops the '{dropped[0]}' "
                        "it was introduced with"
                    )
                known.add("^^" + name)
            if term and " ".join(words) not in known:  # ``the memory storing instructions``:
                definite_end = start + 1 + max(name.count(" ") for name in term)  # two bare words
        elif i >= definite_end and lower[i][0].isalpha() and lower[i] not in _BARE_STOP:
            bare = set() if lower[i] in _ORDINALS else {_bare(lower[i]), "=" + lower[i]}
            if lower[i - 1 : i] == ["to"]:
                known.add("=to " + lower[i])
            behind = "".join(lower[i + 1 : i + 2])
            if behind and behind[0].isalpha() and behind not in _STOP_WORDS:
                bare |= {_bare(lower[i], behind), f"={lower[i]} {behind}"}
            known |= bare
            if i >= introduced_end:  # not a word of ``a digital control signal``: it stood alone
                known |= {"!" + key for key in bare}
        i += 1
    return problems, known


_MASS_NOUNS = frozenset(
    "data information content media metadata feedback software hardware equipment text people "
    "children criteria phenomena personnel staff traffic knowledge evidence research advice "
    "music audio video speech imagery firmware middleware malware spam mail email news series "
    "species apparatus".split()
)
"""Nouns with no number of their own: ``the content`` after ``contents`` is the same thing."""
_BOTH_NUMBERS = re.compile(r"\b(?:at least one|one or more|zero or more)\b")
_ONE_OF_THEM = frozenset("one each any every respective".split())


def number_problems(text: str, earlier: list[str]) -> list[str]:
    """Return ``'the node' is singular, but ...`` for each ``the X`` of which only ``Xs`` stood.

    *earlier* holds the lower-case tokens of the claims that claim *text* depends from.
    ``the node`` is a problem when the claims introduced ``nodes`` (``a plurality of
    nodes``, a bare ``nodes``) and never used ``node``: with several nodes the reference
    does not say which one (MPEP 2173.05(e)).  It is none when the claims pick one out
    (``each of the nodes``, ``a respective one of the nodes``, ``the first node``), when
    they speak of ``at least one`` or ``one or more`` of anything (both numbers are in
    play), or when the word is a mass noun (``contents`` ... ``the content``).
    """
    tokens = _TOKEN.findall(text)
    lower = earlier + [token.lower() for token in tokens]
    if _BOTH_NUMBERS.search(" ".join(lower)):
        return []
    problems = []
    for i in range(len(earlier), len(lower)):
        if lower[i] not in ("the", "said"):
            continue
        start, end = _phrase_after(lower, i + 1)
        head = lower[end - 1]
        if (
            end == start
            or len(head) < 4
            or head in _MASS_NOUNS
            or head.endswith(("s", "ing", "ed", "ly"))
            or head in lower[:i]
            or lower[start] in _PREMODIFIERS
            or any(word.endswith("s") for word in lower[start : end - 1])  # ``the nodes store``
        ):
            continue
        plurals = [j for j in range(i) if _singular(lower[j]) == head]
        if any(not {"the", "said"} & set(lower[max(0, j - 4) : j]) for j in plurals) and not any(
            _ONE_OF_THEM & set(lower[max(0, j - 7) : j]) for j in plurals
        ):
            name = " ".join(tokens[i - len(earlier) : end - len(earlier)])
            problems.append(
                f"'{name}' is singular, but the claims introduced only '{lower[plurals[0]]}': "
                "say which one it is"
            )
    return problems


_NO_ANTECEDENT = re.compile(
    r"^'((?:the|said) ((?:[a-z0-9-]+ )*)([a-z0-9-]+))' has no antecedent$"
)
_INTRODUCED = "(?:an?|one or more|at least one|a plurality of|a set of)"


def _other_number(noun: str) -> set[str]:
    """Return *noun* in its other number: ``segments`` -> ``segment``, ``query`` -> ``queries``."""
    if noun.endswith("ies"):
        return {noun[:-3] + "y"}
    if noun.endswith("s") and not noun.endswith("ss"):
        return {noun[:-1]}
    return {noun + "s", noun + "es"} | ({noun[:-1] + "ies"} if noun.endswith("y") else set())


def _introduced_jointly(qualifiers: str, head: str, before: str) -> bool:
    """Return whether *before* introduced ``the <qualifiers> <head>`` inside a longer phrase.

    ``each of two constituents`` ... ``the two constituents``: the members named behind
    ``each / one / any / some / all / both / either of``.  ``a subject and associated
    knowledge level`` ... ``the associated knowledge level``: the second of two things one
    article introduces.  ``unstructured text extraction`` ... ``the unstructured text``: the
    words stood as the front of a longer compound.
    """
    heads = "|".join(re.escape(h) for h in {head, _singular(head)} | _other_number(head))
    named = (re.escape(qualifiers) + " " if qualifiers else "") + f"(?:{heads})"
    if re.search(rf"\b(?:each|one|any|some|all|both|either) of (?:[^.;:]+? )?{named}\b", before):
        return True
    if not qualifiers:
        return False
    if re.search(rf"\b[a-z0-9'-]+ (?:and|or) (?:(?:an?|each) )?{named}\b", before):
        return True
    compound = rf"(?<![a-z0-9'-]){re.escape(qualifiers + ' ' + head)} "
    stop = "|".join(_PHRASE_STOP)
    return _singular(head) == head and bool(
        re.search(rf"{compound}(?!(?:{stop})\b)[a-z0-9'-]+(?<!ed)(?<!ly)\b", before)
    )


def _named_around_of(qualifiers: str, head: str, before: str) -> bool:
    """Return whether *before* has ``<head> of <qualifiers>`` for ``the <qualifiers> <head>``.

    ``a length of the sentence`` ... ``the sentence length``: the same thing in the other
    word order.  The words behind ``of`` end there: ``a set of second values`` names no
    ``second set``.
    """
    words = qualifiers.split()
    if not words:
        return False
    heads = "|".join(re.escape(noun) for noun in {head} | _other_number(head))
    last = "|".join(re.escape(noun) for noun in {words[-1]} | _other_number(words[-1]))
    front = "".join(re.escape(word) + " " for word in words[:-1])
    article = r"(?:(?:the|said|an?|each|one or more|at least one|a plurality of) )?"
    end = rf"(?= (?:{'|'.join(sorted(_PHRASE_STOP))})\b| [,;:.()]|$)"
    return bool(re.search(rf"\b(?:{heads}) of {article}{front}(?:{last}){end}", before))


def _recited_otherwise(problem: str, earlier: list[str], here: list[str]) -> bool:
    """Return whether the claims recite what a ``has no antecedent`` *problem* names.

    *earlier* holds the words of the claims this one depends from and *here* its own; what
    stands before the phrase counts.  ``receiving a request`` ... ``the received request``:
    the step produced the thing.  ``encoding the image`` or ``encode the image`` ... ``the
    encoded image``: the act on the recited thing left it in that state.  ``generate one or
    more pairs`` ... ``the generated one or more pairs``: the group, which the scan cut at
    ``one``; so is ``the two or more nodes`` after ``two or more nodes``.  ``text segments``
    ... ``the text segment``: the same words in the other number.
    Or a longer phrase introduced it (:func:`_introduced_jointly`), or the words stood in the
    other order around ``of`` (:func:`_named_around_of`).
    In each the scope is reasonably ascertainable (MPEP 2173.05(e), Ex parte Porter: an
    antecedent need not be verbatim).
    """
    match = _NO_ANTECEDENT.match(problem.lower())
    if not match:
        return False
    phrase, qualifiers, head = match.groups()
    own = " ".join(here)
    at = own.find(phrase)
    before = " ".join(earlier) + " " + (own[:at] if at >= 0 else own)
    if at >= 0:
        behind = own[:at].count(" ") + phrase.count(" ") + 1  # the word behind the phrase
        end = _phrase_after(here, behind + 2)[1]
        whole = " ".join([qualifiers + head, *here[behind:end]])
        if (
            here[behind : behind + 2] == ["or", "more"]
            and end > behind + 2
            and re.search(rf"\b{re.escape(whole)}\b", before)
        ):
            return True
    first, _, rest = (qualifiers + head).partition(" ")
    if rest and first.isalpha() and first.endswith("ed"):
        thing = rf"(?:[a-z-]+ )?{re.escape(rest)}\b"
        stem = first[:-2]  # ``receiv``, ``stopp``
        if first.endswith("ied"):
            acts = f"{first[:-3]}(?:ying|y|ies)"
        else:
            plain = stem[:-1] if len(stem) > 2 and stem[-1] == stem[-2] else stem
            acts = f"{stem}(?:[a-z]{{0,2}}ing|e|es|s)?|{plain}s?"
        if re.search(
            rf"\b(?:{stem}[a-z]{{0,2}}ing {_INTRODUCED}|(?:{acts}) (?:the|said)) {thing}", before
        ):
            return True
    if rest == "one" and first.endswith("ed") and at >= 0:
        behind = own[:at].count(" ") + 3  # the words behind ``the generated one``
        start, end = _phrase_after(here, behind + 2)
        verb = re.escape(first[:-3] + "y" if first.endswith("ied") else first[:-2])
        group = re.escape(" ".join(here[start:end]))
        if here[behind : behind + 2] == ["or", "more"] and re.search(
            rf"\b{verb}(?:ing|e|es|s|ed)? one or more {group}\b", before
        ):
            return True
    return any(
        re.search(rf"\b{re.escape(qualifiers + other)}\b", before) for other in _other_number(head)
    ) or _introduced_jointly(qualifiers.strip(), head, before) or _named_around_of(
        qualifiers, head, before
    )


_ANY_INSTANCE = re.compile(
    r"\b(?:for|when|if|whenever|where|which|any|that|once|upon|before|after|until|in response to"
    r"|by)\s+$"
)
_MEMBER_OF = re.compile(r"\s+(?:of|from|among|in|within|selected from) (?:the|said|each of the) ")


_RUNS_ON = re.compile(rf"\s+(?!(?:{'|'.join(sorted(_PHRASE_STOP))})\b)[a-z]+\b")
_CONTINGENT = re.compile(
    r"\b(?:if|when|whether|optionally|in a case|in response to determining)\b[^;:]*$"
)


def _no_second_element(problem: str, text: str, earlier: list[str]) -> bool:
    """Return whether the phrase a *problem* calls introduced again names no second element.

    ``a corporate action swift generator sheet``: the scan read four words of a longer name,
    and the longer name is the element.  ``a written language`` after ``determine whether the
    images indicate a written language`` in the claims above (the words of *earlier*): they
    name it only inside a test or a contingency, which establishes no element (MPEP 2111.04
    II).  Else the last place claim *text* has the phrase decides.  ``in response to a user
    command`` after a parent's ``a user command``: behind ``for / when / if / upon / in
    response to / by`` the phrase names any instance that meets a condition or the means of
    an act.
    ``a first node among the first nodes``: one member of a recited group.  Double inclusion
    is indefinite only where a reasonable construction reads one element twice (MPEP
    2173.05(o), In re Kelly, 305 F.2d 909).
    """
    again = "is introduced again after" in problem
    if not again and "is introduced a second time" not in problem:
        return False
    lower = text.lower()
    phrase = re.escape(problem[1:].split("'")[0].lower())
    spots = list(re.finditer(rf"(?<![a-z-]){phrase}(?![a-z-])", lower))
    if spots and all(_RUNS_ON.match(lower[spot.end() :]) for spot in spots):
        return True
    above = " ".join(earlier)
    named = list(re.finditer(rf"(?<![a-z-]){phrase}(?![a-z-])", above)) if again else []
    if named and all(
        _CONTINGENT.search(above[max(0, spot.start() - 100) : spot.start()]) for spot in named
    ):
        return True
    return bool(spots) and bool(
        _ANY_INSTANCE.search(lower[: spots[-1].start()])
        or not again
        and _MEMBER_OF.match(lower[spots[-1].end() :])
    )


def _alternatives(found: dict[int, list[str]]) -> list[str]:
    """Return the findings of a claim whose parents (the keys) each gave the values.

    Each parent of a multiple dependent claim is an alternative (37 CFR 1.75(c)): a
    finding that only some of them give ends in ``via claim N``, one that every parent
    gives is returned once (``any of the preceding claims`` would repeat it for each).
    """
    if len(found) == 1:
        return next(iter(found.values()))
    given = [set(words) for words in found.values()]
    first = next(iter(found.values()))
    shared = [words for words in first if all(words in each for each in given)]
    common = set(shared)
    return shared + [
        f"{words} via claim {parent}"
        for parent, found_words in found.items()
        for words in found_words
        if words not in common
    ]


def _union(lists: list[list[str]]) -> list[str]:
    """Return the words of *lists* in order, each once."""
    return list(dict.fromkeys(words for each in lists for words in each))


_NO_PARENT = -1
"""The one alternative of an independent claim (claim numbers are not negative)."""


def _lineage(
    i: int, alternatives: list[int], lineage: dict[int, frozenset[int]]
) -> frozenset[int]:
    """Return the positions of claim *i* (a position in the claim order) and its ancestors.

    *alternatives* are the numbers of the claims it depends from and *lineage* the value
    of each of them: every claim of every chain above it, each once.
    """
    return frozenset({i}).union(*(lineage.get(p, frozenset()) for p in alternatives))


def _chains(
    i: int, alternatives: list[int], chains: dict[int, list[frozenset[int]]]
) -> list[frozenset[int]]:
    """Return the chains of claim *i*: the positions of the claims on each path above it.

    *alternatives* are the numbers of the claims it depends from and *chains* the value of
    each of them.  A chain that holds another is dropped: a rule that a claim above
    satisfies on the shorter chain is satisfied on the longer one too, so the shorter one
    alone decides whether some chain lacks it (``any preceding claim`` stays one chain).
    """
    kept: list[frozenset[int]] = []
    paths = {c | {i} for p in alternatives for c in chains.get(p, [frozenset()])}
    for chain in sorted(sorted(paths, key=sorted), key=len):
        if not any(shorter <= chain for shorter in kept):
            kept.append(chain)
    return kept


def antecedent_findings(
    claims: list[tuple[int, int, str]], parents: dict[int, list[int]]
) -> tuple[list[tuple[int, str]], int | None]:
    """Return the antecedent gaps of *claims* and the position the scan stopped at.

    *claims* holds ``(number, line, text)`` in claim order and *parents* the earlier
    claims each one depends from.  A gap is ``(claim number, problem)`` with a problem
    of :func:`antecedent_problems` or :func:`number_problems`, each parent of a multiple
    dependent claim an alternative (:func:`_alternatives`); the words said above a claim
    are read on each chain of its parent (:func:`_chains`) apart, and a problem stands
    when one chain leaves it open.  The second value is ``None``, or the position in
    *claims* of the first claim not read because the claims, their parents' phrases and
    the characters of their parents' chains passed ``MAX_ANTECEDENT_WORK``.
    """
    known: dict[int, set[str]] = {}
    chains: dict[int, list[frozenset[int]]] = {}
    size: dict[frozenset[int], int] = {frozenset(): 0}
    tokens: list[list[str]] = []
    gaps: list[tuple[int, str]] = []
    work = 0
    for i, (n, _, text) in enumerate(claims):
        alternatives = parents[n] or [_NO_PARENT]
        through = {p: chains.get(p, [frozenset()]) for p in alternatives}
        # Each chain through a parent reads the claim and the text of that chain, each
        # parent copies the phrases it introduced, and the chains are compared pairwise.
        count = sum(len(each) for each in through.values())
        work += count * count + sum(len(text) + len(known.get(p, ())) for p in alternatives)
        work += sum(size[chain] for each in through.values() for chain in each)
        if work > MAX_ANTECEDENT_WORK:
            return gaps, i
        results = {p: antecedent_problems(text, known.get(p, set())) for p in alternatives}
        known[n] = set.intersection(*(known_p for _, known_p in results.values()))
        here = [t.lower() for t in _TOKEN.findall(text)]
        tokens.append(here)
        chains[n] = _chains(i, alternatives, chains)
        for chain in chains[n]:
            size[chain] = size[chain - {i}] + len(text) + 1
        found: dict[int, list[str]] = {}
        for p, (problems, _) in results.items():
            saids = [[token for j in sorted(chain) for token in tokens[j]] for chain in through[p]]
            found[p] = _union(
                [
                    [
                        problem
                        for problem in problems
                        if not _recited_otherwise(problem, said, here)
                        and not _no_second_element(problem, text, said)
                    ]
                    + number_problems(text, said)
                    for said in saids
                ]
            )
        gaps += [(n, problem) for problem in _alternatives(found)]
    return gaps, None


_UNINTRODUCED = re.compile(r"'(.+)' has no antecedent")
"""The gap of a definite phrase that nothing introduced (not a step that no claim recites)."""


def _introduced_words(text: str) -> set[str]:
    """Return the words of the phrases claim *text* introduces, each in the singular.

    ``a first sorted run and one or more keys`` gives ``first``, ``sorted``, ``run`` and
    ``key``: what follows one of :data:`_INTRODUCERS`, read as the antecedent scan reads it.
    """
    lower = [token.lower() for token in _TOKEN.findall(_BROKEN_HYPHEN.sub("-", text))]
    words: set[str] = set()
    i = 0
    while i < len(lower):
        introducer = next((n for n in (3, 2, 1) if " ".join(lower[i : i + n]) in _INTRODUCERS), 0)
        if introducer:
            start, end = _phrase_after(lower, i + introducer)
            words.update(_singular(word) for word in lower[start:end])
        i += introducer or 1
    return words


def _chain(claims: list[int], parents: dict[int, list[int]]) -> set[int]:
    """Return *claims* and the claims they depend from, directly or through other claims.

    A number that *parents* does not hold is no claim of the set and depends from nothing.
    """
    chain: set[int] = set()
    todo = list(claims)
    while todo:
        claim = todo.pop()
        if claim not in chain:
            chain.add(claim)
            todo += parents.get(claim, [])
    return chain


def introducing_claims(
    claims: list[tuple[int, int, str]],
    parents: dict[int, list[int]],
    gaps: list[tuple[int, str, list[int]]],
) -> list[int]:
    """Return, for each of *gaps*, the claim outside its chain that introduces its phrase, or 0.

    A gap is ``(claim number, problem, alternatives)``: a problem of
    :func:`antecedent_findings` and, where a multiple dependent claim has it through some
    of its parents only, those parents (the problem then stands without its ``via claim
    N``); no alternatives say every parent.  ``5. The method of claim 1, wherein the filter
    is tuned`` after ``4. The method of claim 3, further comprising a filter``: ``the
    filter`` has no antecedent, and claim 4, which claim 5 does not depend from, introduces
    one.  The claim named is the first earlier claim that introduces every word of the
    phrase (:func:`_introduced_words`; stop words do not count) and stands outside the
    chain: the gap's parents and the claims those depend from, directly or through others
    (a parent number that *parents* does not hold depends from nothing).
    It may be a parent the gap is not had through.  It is looked for where a dependent
    claim's ``'the X' has no antecedent``: there the claims show which element is meant and
    that the dependency, or an introduction, is missing.  On the development split of
    PEDANTIC an examiner rejected 57% of the claims with such a gap for antecedent basis,
    against 36% of the claims with other antecedent gaps only.
    """
    introducing: dict[str, set[int]] = {}
    for n, _, text in claims:
        for word in _introduced_words(text):
            introducing.setdefault(word, set()).add(n)
    sources = []
    walked: tuple[list[int], set[int]] = ([], set())
    for n, problem, alternatives in gaps:
        gap = _UNINTRODUCED.fullmatch(problem)
        source = 0
        if gap and parents[n]:
            words = {_singular(token.lower()) for token in _TOKEN.findall(gap.group(1))}
            named = [introducing.get(word, set()) for word in words - _STOP_WORDS]
            earlier = {m for m in set.intersection(*named) if m < n} if named else set()
            through = alternatives or parents[n]
            if earlier and through != walked[0]:
                # The gaps of one claim follow each other: its chain is walked once.
                walked = (through, _chain(through, parents))
            source = min(earlier - walked[1], default=0)
        sources.append(source)
    return sources


_COMPARATIVES = frozenset(
    "higher lower larger smaller longer shorter greater less fewer better worse faster slower "
    "easier simpler stronger weaker cheaper safer more".split()
)
_SUPERLATIVES = frozenset("most least closest nearest".split())
_SCALES = frozenset(
    "score metric measure measurement threshold value rank ranking weight probability "
    "likelihood rate ratio percentage count number degree index coefficient distance dimension "
    "dimensionality resolution speed priority level size length duration frequency cost error "
    "accuracy confidence similarity relevance layer tier order".split()
)
"""Nouns that name a quantity or a rank: ``a higher score`` says what is compared."""
_PHRASE_BREAK = frozenset(
    ", is are was were be being been has have had can could will would may might shall "
    "should".split()
)
_SET_PREPOSITIONS = frozenset("to of among in from between".split())
_SORTING_TERMS = frozenset(
    "similar relevant appropriate inappropriate proper optimal optimized optimum".split()
)
_RESPECTS = frozenset(
    "semantically statistically syntactically structurally visually acoustically contextually "
    "topically phonetically lexically grammatically temporally spatially geographically "
    "clinically medically functionally logically mathematically numerically regionally globally "
    "locally first second third fourth each every".split()
)
"""Words before ``similar`` or ``relevant`` that say in what respect, or which ones of a set."""
_COLLECTIVES = frozenset(
    "group set plurality pair cluster list collection series class category type".split()
)
_PREPOSITIONS = frozenset(
    "by to at in into from on within through between among over under upon across".split()
)
_BEFORE_A_NOUN = frozenset("the a an said each every first second third one at".split())
_PHRASE_START = frozenset(
    ", ( ) wherein that which who where whereby when whenever if while comprising including "
    "having consisting configured adapted operable arranged operative".split()
)


def _around(text: str, match: re.Match[str]) -> tuple[list[str], list[str]]:
    """Return the lower-case tokens of the match's clause that stand before and behind it."""
    before = re.split("[;:.]", text[: match.start()])[-1]
    behind = re.split("[;:.]", text[match.end() :])[0]
    return _TOKEN.findall(before.lower()), _TOKEN.findall(behind.lower())


def _phrase(words: list[str]) -> list[str]:
    """Return *words* up to the first comma or finite verb."""
    for i, word in enumerate(words):
        if word in _PHRASE_BREAK:
            return words[:i]
    return words


def _named(word: str, nouns: frozenset[str]) -> bool:
    """Return whether *word* or its singular is one of *nouns*."""
    return word in nouns or _singular(word) in nouns


def _standard_named(text: str, match: re.Match[str]) -> bool:
    """Return whether the claim names what the term of degree *match* found is measured by.

    A comparative is no term of degree when the quantity it grades stands in its phrase
    (``a higher score``, ``a lower threshold``, ``a larger number of``); a superlative
    when its set or target follows (``most similar among``, ``closest in distance to``);
    ``near`` before its landmark (``near the cursor``); ``similar`` or ``relevant`` behind
    the respect or the set it sorts by (``semantically similar``, ``each relevant
    document``, ``a group of similar items``).  One inside a compound (``higher-order``,
    ``k-nearest``) stays a finding, as does ``a more prominent position than``: examiners
    reject it as often as they pass it.
    """
    head = match.group(0).lower().split()[0]
    before, behind = _around(text, match)
    compound = "-" in (text[match.start() - 1 : match.start()], text[match.end() : match.end() + 1])
    if head in _SUPERLATIVES and not compound:
        return any(word in _SET_PREPOSITIONS or _named(word, _SCALES) for word in behind[:5])
    if head in _COMPARATIVES and not compound:
        return any(
            _named(word, _SCALES) for word in _phrase(behind[:6]) + _phrase(before[:-4:-1])
        )
    if head in ("near", "nearby"):
        return behind[:1] in (["the"], ["said"], ["each"], ["to"])
    if head in _SORTING_TERMS and before:
        return (
            before[-1] in _RESPECTS
            or behind[:2] == ["or", "dissimilar"]
            or (before[-1] == "of" and _named("".join(before[-2:-1]), _COLLECTIVES))
        )
    return False


def _referred_to(text: str, match: re.Match[str]) -> bool:
    """Return whether the functional name *match* found stands behind a preposition.

    ``receiving, by the acquisition unit``, ``stored in the storage module``: the phrase
    says by whom or where; it does not recite the unit as an element known only by its
    function (MPEP 2181 I).  ``means for`` is always a finding.
    """
    if match.group(0).lower().startswith(("means for", "step for")):
        return False
    before = _around(text, match)[0][-5:]
    for i in range(len(before) - 1, -1, -1):
        if before[i] in _PHRASE_START:
            return False
        if before[i] in _PREPOSITIONS and (
            before[i] != "to" or i + 1 == len(before) or before[i + 1] in _BEFORE_A_NOUN
        ):
            return True
    return False


def term_findings(text: str) -> list[tuple[str, str]]:
    """Return ``(category, words)`` for the terms of claim *text* an examiner asks about.

    The terms come in the order they stand in the claim.  A term of degree whose standard
    the claim names (:func:`_standard_named`) and a functional name behind a preposition
    (:func:`_referred_to`) are none.
    """
    measured = bool(_SIMILARITY_MEASURE.search(text))
    found = [
        (match.start(), category, match.group(0))
        for category, pattern in _TERM_RULES
        for match in pattern.finditer(text)
        if not (measured and match.group(0).lower() == "similar")
        and not (category == "relative term" and _standard_named(text, match))
        and not (category == "functional claiming" and _referred_to(text, match))
    ]
    return [(category, words) for _, category, words in sorted(found)]


def spelled_out(text: str) -> set[str]:
    """Return the acronyms of *text* that stand next to the words they abbreviate.

    ``a k-nearest neighbor (KNN) search`` and ``KNN (k-nearest neighbor)`` spell ``KNN``
    out: the words before or after it start with its letters.
    """
    found = set()
    for match in _ACRONYM.finditer(text):
        letters = list(match.group(1).lower())
        before = _CONTENT_WORD.findall(text[max(0, match.start() - 80) : match.start()].lower())
        after = _CONTENT_WORD.findall(text[match.end(1) : match.end() + 80].lower())
        if letters in (
            [word[0] for word in before[-len(letters) :]],
            [word[0] for word in after[: len(letters)]],
        ):
            found.add(match.group(1))
    return found


def named_in_result_only(text: str, earlier: str) -> list[str]:
    """Return each ``a X`` of claim *text* that only a clause of result or purpose names.

    A claim that names a thing only in what is to be achieved (``so that a user account is
    synchronised``) never says what the thing is: a clause that states a result limits
    nothing (MPEP 2111.04), and a result without what achieves it leaves the boundary open
    (MPEP 2173.05(g)).  The phrase is read as the antecedent scan reads it; it counts when
    no other word of *text* or of *earlier* (the claims this one depends from) shares the
    stem of its last word.
    """
    stems = [_singular(word) for word in re.findall(r"[a-z]+", f"{earlier} {text}".lower())]
    found = []
    for clause in _RESULT_CLAUSE.finditer(text):
        tokens = _TOKEN.findall(clause.group(1))
        lower = [token.lower() for token in tokens]
        for index, word in enumerate(lower):
            if word not in ("a", "an"):
                continue
            start, end = _phrase_after(lower, index + 1)
            phrase = lower[start:end]
            if (
                phrase
                and not _ends_in_verb(phrase)
                and len(phrase[-1]) > 3
                and phrase[-1] not in _STOP_WORDS
                and stems.count(_singular(phrase[-1])) == 1
            ):
                found.append(" ".join(tokens[index:end]))
    return found


def undefined_terms(text: str, defined: frozenset[str], earlier: str = "") -> list[str]:
    """Return ``'<term>' (<reason>)`` for each undefined term of claim *text*, once each.

    *earlier* is the lower-case text of the claims this one depends from, empty for an
    independent claim.  A named score with no derivation (``a similarity score``) and
    ``at least one of A and B`` are reported in a dependent claim only: in independent
    claims examiners let them pass.  The score is none where the claim says that it is
    obtained (``calculating a similarity score``) or where *earlier* names it already:
    what a parent claim says of it holds in the claim (35 U.S.C. 112(d)).

    *defined* holds the symbols the claim or a claim it depends from gives a meaning
    (``wherein N is the number of nodes``), the acronyms they spell out
    (:func:`spelled_out`) and the time words they anchor (``a current node`` anchors
    ``current``); any other one-letter symbol, acronym or time reference (``the previous
    node``) is reported.  So is a thing that only a clause of result or purpose names
    (:func:`named_in_result_only`).
    """
    found: dict[str, str] = {}
    for pattern, reason in _UNDEFINED_TERMS:
        for match in pattern.finditer(text):
            term = match.group(0)
            if term not in defined and not (
                reason == "does not say of what"  # ``a similarity score`` ... ``the score``: its
                and re.search(  # kind is named, only breadth is left (MPEP 2173.04)
                    rf"\b(?:an?|the|said) [a-z-]+ {term.split()[-1].lower()}\b",
                    f"{earlier} {text.lower()}",
                )
            ):
                found.setdefault(term, reason)
    for match in _ACRONYM.finditer(text):
        if match.group(1) not in defined:
            found.setdefault(match.group(1), "an acronym the claims never spell out")
    for match in _UNDERIVED.finditer(text):
        term = match.group("term")
        if (
            not match.group("made")
            and term.lower() not in earlier
            and (earlier or match.group("head").lower() == "degree")
        ):
            found.setdefault(term, "the claim does not say how it is obtained")
    for match in _ONE_OF_PAIR.finditer(text) if earlier else ():
        if not _ONE_KIND.match(text[match.start() : match.start() + 200].lower()):
            found.setdefault(
                match.group(0), "one of each or one of either: write 'A, B, or both'"
            )
    for match in _TIME_REFERENCE.finditer(text):
        word = match.group(1).lower()
        if word not in defined:
            found.setdefault(
                match.group(0), f"{word} relative to what: no claim introduces 'a {word} ...'"
            )
    for term in named_in_result_only(text, earlier):
        found.setdefault(term, "only a clause of result or purpose names it: say what it is")
    return [f"'{term}' ({reason})" for term, reason in found.items()]


_SAME = re.compile(r"\bthe same\b(?! (?:as|time)\b)((?:\s+[\w-]+){0,3})", re.IGNORECASE)
_SAME_COMPARED = re.compile(
    r"(?:\s+[\w-]+){0,3}\s+as\b|\s+or\s+(?:a\s+)?different\b", re.IGNORECASE
)


def same_is_idiom(text: str, earlier: str) -> bool:
    """Return whether every ``the same X`` of claim *text* is the bare idiom.

    ``the same X`` asks ``the same as what`` when the claims introduced X (``a node`` ...
    ``the same node``; *earlier* is the lower-case text of the claims this one depends
    from) or compare it (``the same weight as``, ``the same or a different``).  Where
    neither holds (``in the same manner``, ``at the same level``), the sentence itself
    says what is alike, and examiners let it pass.
    """
    flat = " ".join(text.split())
    for match in _SAME.finditer(flat):
        words = match.group(1).lower().split()
        before = f"{earlier} {flat[: match.start()].lower()}"
        if _SAME_COMPARED.match(flat, match.end() - len(match.group(1))) or any(
            re.search(rf"\ban? (?:[\w-]+ )?{re.escape(' '.join(words[:k]))}\b", before)
            for k in (2, 1)
            if len(words) >= k
        ):
            return False
    return True


_GROUP_BEFORE = re.compile(
    r"\b(?:each|all|both|every|share[sd]?|sharing|common|plurality|multiple|two or more|pairs?"
    r"|are|have|represent|include)\b"
)


def same_among_group(text: str) -> bool:
    """Return whether every ``the same`` of claim *text* compares the members of a group.

    ``each label ... having the same number of symbols``: a group word stands in the 80
    characters before it (``each``, ``all``, ``both``, ``share``, a plurality, a plural
    verb) and no ``as`` or ``to`` within three words behind it names an outside
    comparator, so the members are the reference and the reader knows what must match
    (Nautilus v. Biosig: reasonable certainty; In re Kelly, 305 F.2d 909).
    """
    lower = text.lower()
    found = list(re.finditer(r"\bthe same\b", lower))
    return all(
        _GROUP_BEFORE.search(lower[max(0, match.start() - 80) : match.start()])
        and not re.match(
            r"(?:\s+[a-z-]+){0,3}\s+(?:as|to)\b", lower[match.end() : match.end() + 50]
        )
        for match in found
    )


def claim_class(text: str, dependent: bool) -> str:
    """Return ``method``, ``medium`` or ``apparatus``: what claim *text* says it claims.

    The class is the last class word of the claim's subject, which ends at the first
    preposition or ``comprising`` (``A computer-implemented method`` is a method, ``A
    computer program product`` a medium); ``""`` when the subject has none.  A
    *dependent* claim has a class only when it repeats its parent's subject (``The method
    of claim 1``): ``A method of operating the system of claim 1`` claims something else.
    """
    text = _ENVIRONMENT.sub("", " ".join(text.split()), count=1)
    end = _SUBJECT_END.search(text)
    if not end or (dependent and not _CLAIM_REFERENCE.match(text, end.start())):
        return ""
    classes = [str(match.lastgroup) for match in _CLAIM_CLASS.finditer(text[: end.start()])]
    return classes[-1] if classes else ""


_DETACHED_ACT = re.compile(
    r"(?:the|an?) (?:\w+ ){0,3}system\b"
    r"(?:(?!\b(?:comprising|method|process|operations?|actions?|acts?|steps?|instructions?"
    r"|execut\w*|configured|adapted)\b).)*"
    r"\bcomprising\s*[:,]?\s*[a-z]+ing(?=(?:,? by| to| the| an?| at least| one or more)\b)",
    re.IGNORECASE,
)
"""``A system for ranking, the system comprising: generating a ...``: an act right behind the
transition of a system claim that names no instructions, operations or configured element
before it (MPEP 2172.01, 2173.05(p) II)."""


def detached_acts(text: str) -> list[str]:
    """Return the act that system claim *text* comprises with no element that performs it.

    Asked of an independent claim only: a dependent claim has the elements of the claim it
    depends from (35 U.S.C. 112(d)), and ``The system of claim 5, further comprising:
    generating ...`` reads as one more function of them.
    """
    match = _DETACHED_ACT.match(" ".join(text.split()))
    reason = "a system cannot comprise an act: name the element that performs it"
    return [f"'{match.group(0)}' ({reason})"] if match else []


_WITHOUT = re.compile(
    r"\bwithout (?:the |an? |any |said |further |first |also |being |having )*"
    r"([a-z]{4,})(?: ([a-z]{4,}))?"
)
"""``without displaying the first page``: a negative limitation and the words it excludes."""


def excluded_but_recited(text: str, earlier: str) -> list[str]:
    """Return each ``without X`` of claim *text* whose X the claims recite elsewhere.

    *earlier* is the lower-case text of the claims that *text* depends from.  A negative
    limitation must not exclude what the claims require (MPEP 2173.05(i)): ``without
    displaying the page`` beside ``displaying the page`` leaves open which of the two holds.
    Not where a condition stands within 120 characters (``when the form has no error ...
    sends the form without errors``): the two govern different branches (MPEP 2111.04).
    """
    lower = " ".join(text.split()).lower()
    found = []
    for match in _WITHOUT.finditer(lower):
        if _TESTED.search(lower[max(0, match.start() - 120) : match.end() + 120]):
            continue
        rest = f"{earlier} {lower[: match.start()]} {lower[match.end() :]}"
        stems = [re.sub(r"(?:ing|ed|es|s)$", "", word) for word in match.groups() if word]
        if any(len(stem) >= 4 and re.search(rf"\b{re.escape(stem)}", rest) for stem in stems):
            found.append(
                f"'{match.group(0)}' excludes what the claims recite elsewhere: say how both hold"
            )
    return found


_USER_ACT = re.compile(
    r"(?<!of )(?<!from )(?<!with )(?<!to )(?<!by )(?<!for )"
    r"\b(?:the|said|a) (?:user|operator|customer|person|administrator|caller|speaker|participant"
    r"|patient|author|reader|viewer|player|driver|sender|recipient)s? "
    r"(?:(?:then|further|also|manually) )?"
    r"(?:selects|enters|inputs|clicks|provides|types|presses|taps|speaks|utters|chooses|submits"
    r"|performs|initiates|views|reads|moves|drags|touches|says|makes|uses|operates|interacts"
    r"|requests|sends|answers|responds|specifies|indicates|activates|accesses|uploads|downloads"
    r"|writes|draws|swipes|scrolls)\b",
    re.IGNORECASE,
)
"""A person who uses the claimed thing as the subject of a verb that says what the person
does (``the user provides``; not ``the identity of the user indicates``)."""
_CONDITION = re.compile(
    r"\b(?:when|if|as|while|once|after|before|until|whenever|unless|upon|in response to"
    r"|responsive to|in case)\b",
    re.IGNORECASE,
)
"""Words that make a clause a condition of what the claimed thing does."""
_CLAUSE_START = re.compile(r"[,;:]|\b(?:wherein|and|or)\b")


def user_acts(text: str, kind: str) -> list[str]:
    """Return the acts of a user that an apparatus or medium claim states as a fact.

    ``The system of claim 6, wherein the user provides weights``: the claim covers the
    system and a way of using it, so a reader cannot tell when it is infringed (IPXL
    Holdings v. Amazon, In re Katz; MPEP 2173.05(p) II).  A condition is none (``when the
    user selects the button, the processor ...`` says what the system does: the six words
    before the act, back to the start of its clause, hold no :data:`_CONDITION`), nor is a
    method claim, whose steps a user may perform.  *kind* is the class of the claim.
    """
    if kind not in ("apparatus", "medium"):
        return []
    found = []
    for match in _USER_ACT.finditer(text):
        clause = _CLAUSE_START.split(text[: match.start()])[-1].split()[-6:]
        if not _CONDITION.search(" ".join(clause)):
            found.append(
                f"'{match.group(0)}' (a user's act in {'an' if kind == 'apparatus' else 'a'} "
                f"{kind} claim, which then covers a thing and its use: say what the {kind} "
                "does when the user acts)"
            )
    return found


_IT = re.compile(
    r"\b(?<!whether )(?<!if )(?<!make )(?<!makes )(?<!making )(?:it|itself)\b"
    r"(?! (?:is|was|may be|can be|should be|will be|would be) "
    r"(?:determined|judged|decided|checked|verified|known|possible|necessary|clear|understood"
    r"|noted|appreciated|desired|preferred|required|assumed|expected|true|false)\b)",
    re.IGNORECASE,
)
"""``it`` that stands for a thing: not ``whether it``, ``makes it`` or ``it is determined``."""
_SINGULAR_THING = re.compile(
    r"\b(?:an?|the|said) (?:[a-z-]+ ){0,2}[a-z]{3,}(?<![^s]s)\b", re.IGNORECASE
)


def pronoun_problems(text: str) -> list[str]:
    """Return the first ``it`` of claim *text* that follows two or more singular things.

    A pronoun needs one clear antecedent (MPEP 2173.05(e)): after ``a server`` and ``a
    request`` the reader cannot tell which of them ``it`` is.  The acronym ``IT`` is no
    pronoun, and ``itself`` is bound to the subject of its own clause.
    """
    for match in _IT.finditer(text):
        if match.group(0) == "IT" or match.group(0).lower() == "itself":
            continue
        things = {thing.lower() for thing in _SINGULAR_THING.findall(text[: match.start()])}
        if len(things) >= 2:
            return [
                f"'{match.group(0)}' could be more than one thing named before it: name the thing"
            ]
    return []


_STEP_REFERENCE = re.compile(
    r"\bwherein (?:the |said )?([a-z]{3,}ing)\b(?: of)? (?:the|said) [a-z-]+"
    r"|\b(?:the|said) ([a-z]{3,}ing) step\b|\bthe step of ([a-z]{3,}ing)\b"
)
"""``wherein populating the table``, ``the selecting step``, ``the step of replacing``: a
claim that speaks of a step as one the claims already perform."""
_NOT_A_STEP = _ING_NOUNS | frozenset(
    "using having being including comprising following existing remaining corresponding "
    "incoming outgoing pending during according nothing something anything".split()
)


_IRREGULAR_FORMS = {
    "beginning": "began|begun",
    "bending": "bent",
    "binding": "bound",
    "breaking": "broke|broken",
    "bringing": "brought",
    "building": "built",
    "buying": "bought",
    "catching": "caught",
    "choosing": "chose|chosen",
    "dealing": "dealt",
    "digging": "dug",
    "drawing": "drew|drawn",
    "driving": "drove|driven",
    "falling": "fell|fallen",
    "feeding": "fed",
    "feeling": "felt",
    "finding": "found",
    "flying": "flew|flown",
    "forgetting": "forgot|forgotten",
    "freezing": "froze|frozen",
    "getting": "got|gotten",
    "giving": "gave|given",
    "growing": "grew|grown",
    "hanging": "hung",
    "hearing": "heard",
    "hiding": "hid|hidden",
    "holding": "held",
    "keeping": "kept",
    "knowing": "knew|known",
    "laying": "laid",
    "leading": "led",
    "leaving": "left",
    "lending": "lent",
    "lighting": "lit",
    "losing": "lost",
    "making": "made",
    "meaning": "meant",
    "paying": "paid",
    "riding": "rode|ridden",
    "rising": "rose|risen",
    "running": "ran",
    "seeing": "saw|seen",
    "seeking": "sought",
    "selling": "sold",
    "sending": "sent",
    "shaking": "shook|shaken",
    "shining": "shone",
    "shooting": "shot",
    "showing": "shown",
    "shrinking": "shrank|shrunk",
    "sinking": "sank|sunk",
    "sitting": "sat",
    "sleeping": "slept",
    "speaking": "spoke|spoken",
    "spending": "spent",
    "spinning": "spun",
    "standing": "stood",
    "stealing": "stole|stolen",
    "sticking": "stuck",
    "striking": "struck",
    "sweeping": "swept",
    "swinging": "swung",
    "taking": "took|taken",
    "teaching": "taught",
    "tearing": "tore|torn",
    "telling": "told",
    "thinking": "thought",
    "throwing": "threw|thrown",
    "wearing": "wore|worn",
    "winding": "wound",
    "writing": "wrote|written",
}
"""The past forms of the irregular verbs a step can be named by: ``a message is sent``
performs the step of sending."""
_VERB_PREFIXES = frozenset("co de dis fore mis out over pre re un under up with".split() + [""])
"""What may stand before an irregular verb: ``resent`` performs the step of resending,
``rebuilt`` that of rebuilding."""
_SHORT_CLOSED = re.compile(r"[^aeiou]*[aeiou][^aeiouwxy]")
"""A stem of one vowel closed by one consonant (``plan``, ``tap``): its verb doubles the
consonant (``planning``), so ``planing`` and ``taping`` are of ``plane`` and ``tape``."""


def _verb_forms(gerund: str) -> set[str]:
    """Return the words that are a form of the verb of *gerund*.

    ``storing``: store, stores, stored, storing; ``running``: run, runs, ran;
    ``copying``: copy, copies, copied; ``planing``: plane, planes, planed, not plan;
    ``resending``: resend, resent.  A shorter word of the stem (``bin`` for binding,
    ``file`` for filling, ``storage``) is not one.
    """
    stem = gerund[:-3]
    forms = {stem + ending for ending in ("e", "es", "ed", "ing")}
    if not _SHORT_CLOSED.fullmatch(stem):
        forms |= {stem, stem + "s"}
    if len(stem) > 3 and stem[-1] == stem[-2] and stem[-1] not in "aeiouy":
        forms |= {stem[:-1], stem[:-1] + "s"}  # running: run, runs
    if stem.endswith("y"):
        forms |= {stem[:-1] + "ies", stem[:-1] + "ied"}  # copying: copies, copied
    for verb, past in _IRREGULAR_FORMS.items():
        prefix = gerund.removesuffix(verb)
        if gerund.endswith(verb) and prefix in _VERB_PREFIXES:
            forms |= {prefix + form for form in past.split("|")}
    return forms


def unrecited_steps(
    text: str,
    parents: dict[int, list[int]],
    chain: list[tuple[int, str]],
    alternatives: list[int],
) -> dict[int, list[str]]:
    """Return, for each of *alternatives*, the steps of *text* that a chain through it lacks.

    *text* is a dependent claim and *alternatives* the claims it depends from; *chain*
    holds ``(number, lower-case text)`` of every claim above it, in claim order, and
    *parents* the claims each one depends from.  ``wherein populating the table comprises
    ...`` narrows a step of populating: where a chain of claims it depends from uses no
    form of the verb (:func:`_verb_forms`), the step has no antecedent (MPEP 2173.05(e)).
    A claim performs the step when it recites the verb or every claim it depends from
    performs it, so a claim below ``3. The method of claim 1 or 2`` lacks a step that only
    claim 2 recites: the finding says that a chain does not recite it.
    """
    found: dict[int, list[str]] = {p: [] for p in alternatives}
    reciting: dict[str, set[int]] = {}  # each word of the chain: the claims that use it
    for number, above in chain:
        for word in re.findall(r"\w+", above):
            reciting.setdefault(word, set()).add(number)
    why: dict[str, dict[int, str]] = {}
    lower = " ".join(text.split()).lower()
    for match in _STEP_REFERENCE.finditer(lower):
        gerund = next(group for group in match.groups() if group)
        if gerund in _NOT_A_STEP:
            continue
        if gerund not in why:
            why[gerund] = _missing_step(gerund, reciting, parents, chain, alternatives)
        for p, reason in why[gerund].items():
            found[p].append(f"'{match.group(0)}' has no antecedent: {reason}")
    return found


def _missing_step(
    gerund: str,
    reciting: dict[str, set[int]],
    parents: dict[int, list[int]],
    chain: list[tuple[int, str]],
    alternatives: list[int],
) -> dict[int, str]:
    """Return why each of *alternatives* whose chains do not all perform *gerund* lacks it.

    *reciting* maps each word of *chain* to the claims that use it (the rest as for
    :func:`unrecited_steps`).
    """
    here = set().union(*(reciting.get(form, ()) for form in _verb_forms(gerund)))
    performs: dict[int, bool] = {}  # on every chain down to the claim
    somewhere: dict[int, bool] = {}  # on one chain at least
    if here:
        for number, _ in chain:
            above_it = [p for p in parents[number] if p in performs]
            performs[number] = number in here or (
                bool(above_it) and all(performs[p] for p in above_it)
            )
            somewhere[number] = number in here or any(somewhere[p] for p in above_it)
    return {
        p: f"a chain of the claims above does not recite {gerund}"
        if somewhere.get(p)
        else f"no earlier claim recites {gerund}"
        for p in alternatives
        if not performs.get(p, False)
    }


def placeholder_acts(text: str, recited: str, kind: str) -> list[str]:
    """Return the placeholders of claim *text* that are claimed by what they do.

    ``a module that determines a score`` names no structure, as ``a module configured to
    determine`` does not (MPEP 2181 I, Williamson v. Citrix).  Asked of an apparatus or a
    medium claim (*kind*) when neither it nor a claim it depends from (*recited*, lower
    case) names hardware the placeholder could be a part of, and not of the words that open
    the claim (``A system that translates text, comprising``: its subject).
    """
    if kind not in ("apparatus", "medium") or _HARDWARE.search(recited):
        return []
    line = " ".join(text.split())
    return list(
        dict.fromkeys(
            match.group(0)
            for match in _PLACEHOLDER_ACTS.finditer(line)
            if re.search(r"[,:;]", line[: match.start()])
        )
    )


_TESTED = re.compile(r"\b(?:when|whenever|if|in response to|upon|whether|in a case)\b")
_PROGRAMMED = re.compile(
    r"(?:modules?|units?|components?|engines?)\b,?\s+"
    r"(?:that are |which are |being |are |is |each )?"
    r"(?:(?:stored|residing|recorded|maintained)\s+(?:in|on|within)\s+(?:the|a|said)\s+"
    r"(?:[a-z-]+\s+){0,2}(?:memory|memories|storage)"
    r"|(?:executable|executed|run)\s+by\s+(?:the|a|said|one or more|at least one)\s+"
    r"(?:[a-z-]+\s+){0,2}processors?)"
)
"""``modules stored in the memory and executable by the one or more processors``: the
placeholder names program code that a processor runs, the structure MPEP 2181 I.A and
2161.01 ask for."""
_IN_HARDWARE = re.compile(r"implemented (?:at least )?(?:partially |in part )?in hardware")
_PREAMBLE_END = re.compile(
    r"\b(?:comprising|comprises|including|includes|consisting|wherein|further)\b|:"
)
_POSTMODIFIER = re.compile(
    r"\s+(?:of|in|on|at|for|from|to|associated|corresponding|identified|selected|determined"
    r"|generated|received)\b"
)


def _uses(phrase: str, lower: str) -> list[re.Match[str]]:
    """Return every place lower-case text *lower* has *phrase* as whole words."""
    return list(re.finditer(rf"(?<![a-z0-9-]){re.escape(phrase.lower())}(?![a-z0-9])", lower))


def _preamble_only(term: str, text: str) -> bool:
    """Return whether claim *text* uses relative *term* in its preamble only.

    ``A system having improved functionality for ..., comprising``: before the first
    ``comprising``, ``including``, ``wherein`` or colon the term states a purpose or names
    the subject, and such a preamble sets no limit to be measured (MPEP 2111.02).
    """
    lower = text.lower()
    end = _PREAMBLE_END.search(lower)
    uses = _uses(term, lower)
    return bool(uses) and end is not None and all(use.start() < end.start() for use in uses)


def _tied_to_one(words: str, text: str) -> bool:
    """Return whether every use of the phrase quoted in *words* is tied to one thing.

    ``the position of the control``, ``the information included in the layer``: behind a
    phrase that dropped its ``first`` or ``second``, a preposition or a participle
    (``identified``, ``selected``) names the one that is meant in claim *text* (MPEP
    2173.05(e): the scope is reasonably ascertainable).
    """
    lower = text.lower()
    uses = _uses(words[1:].split("'")[0], lower)
    return bool(uses) and all(
        _POSTMODIFIER.match(lower[use.end() : use.end() + 20]) for use in uses
    )


def _undefined_on_chains(
    text: str, defined: list[frozenset[str]], chains: list[str], lineage: str
) -> list[str]:
    """Return the undefined terms of claim *text* on any of the *chains* above it.

    *chains* holds the lower-case text of each chain and *defined* what each chain
    defines (:func:`undefined_terms`).  ``the same X`` stands unless it is the bare
    idiom (:func:`same_is_idiom`) on every claim above (*lineage*) or names a group
    (:func:`same_among_group`): one claim that introduces X makes it ask ``the same as
    what``.
    """
    found = _union(
        [undefined_terms(text, words, above) for words, above in zip(defined, chains, strict=True)]
    )
    if any(words.lower().startswith("'the same'") for words in found) and (
        same_is_idiom(text, lineage) or same_among_group(text)
    ):
        return [words for words in found if not words.lower().startswith("'the same'")]
    return found


def findings(
    claims: list[tuple[int, int, str]], parents: dict[int, list[int]]
) -> tuple[list[tuple[int, str, str]], int | None]:
    """Return every ``(claim number, category, words)`` finding of *claims*.

    The second value is what :func:`antecedent_findings` returns as its second: ``None``,
    or the position of the claim from which the antecedent scan did not read; that claim
    and the claims after it get no findings.  The rules that read the claims above a
    claim read each parent's chains apart (:func:`_alternatives`).  A term that dropped its
    ``first`` or ``second`` is an undefined term as well.  A claim of another class than
    the claim it depends from contradicts it only where the words it opens with (``The
    system of claim 1`` under a method claim) have no antecedent: where the claims above
    name its subject, the claim continues it and one of the two classes is misread.  A
    user's act (:func:`user_acts`) is looked for in a claim whose own subject, or else the
    subject of a claim it depends from, is an apparatus or a medium.
    """
    gaps, unread = antecedent_findings(claims, parents)
    openings = {n: text.lstrip() for n, _, text in claims}
    renamed = {n for n, words in gaps if openings[n].startswith(words[1:].split("'")[0])}
    found = [(n, "antecedent basis", words) for n, words in gaps]
    found += [
        (
            n,
            "undefined term",
            f"{words.split(_DROPPED_ORDINAL)[0]} (the first one or the second: say which)",
        )
        for n, words in gaps
        if _DROPPED_ORDINAL in words and not _tied_to_one(words, openings[n])
    ]
    defined: list[frozenset[str]] = []
    classes: dict[int, str] = {}
    kinds: dict[int, str] = {}
    lowered: list[str] = []
    lineage: dict[int, frozenset[int]] = {}
    recited: dict[int, str] = {}
    chains: dict[int, list[frozenset[int]]] = {}
    for i, (n, _, text) in enumerate(claims[:unread]):
        # The text of a claim's chains grows as the antecedent scan's work does.
        lowered.append(" ".join(text.split()).lower())
        alternatives = parents[n] or [_NO_PARENT]
        through = {p: chains.get(p, [frozenset()]) for p in alternatives}
        chains[n] = _chains(i, alternatives, chains)
        lineage[n] = _lineage(i, parents[n], lineage)
        recited[n] = " ".join(lowered[j] for j in sorted(lineage[n]))
        # Each parent is an alternative, as in antecedent_findings.  A rule that a word
        # above a claim sets off reads every claim of the parent's chains; a rule that a
        # word above it settles reads each chain apart.
        earlier = {p: recited.get(p, "") for p in alternatives}
        found += [
            (n, "contradicting limitations", words)
            for words in _alternatives(
                {p: excluded_but_recited(text, above) for p, above in earlier.items()}
            )
        ]
        if parents[n]:
            found += [
                (n, "antecedent basis", words)
                for words in _alternatives(
                    unrecited_steps(
                        text,
                        parents,
                        [(claims[j][0], lowered[j]) for j in sorted(lineage[n]) if j != i],
                        parents[n],
                    )
                )
            ]
        found += [(n, "antecedent basis", words) for words in pronoun_problems(text)]
        own = frozenset(_SYMBOL_DEFINITION.findall(text)).union(
            spelled_out(text), (word.lower() for word in _TIME_ANCHOR.findall(text))
        )
        undefined = {
            p: _undefined_on_chains(
                text,
                [own.union(*(defined[j] for j in chain)) for chain in each],
                [" ".join(lowered[j] for j in sorted(chain)) for chain in each],
                earlier[p],
            )
            for p, each in through.items()
        }
        found += [(n, "undefined term", words) for words in _alternatives(undefined)]
        # An acronym is reported in the claim that first uses it, not in each dependent claim.
        defined.append(own.union(match.group(1) for match in _ACRONYM.finditer(text)))
        classes[n] = claim_class(text, bool(parents[n]))
        # A processor or a program on one chain of the claim does not perform for another.
        above = [" ".join(lowered[j] for j in sorted(chain)) for chain in chains[n]]
        programmed = [
            bool(_PROGRAMMED.search(on_chain)) and not _IN_HARDWARE.search(on_chain)
            for on_chain in above
        ]
        performed = all(
            is_programmed or _ACTING_PROCESSOR.search(on_chain)
            for on_chain, is_programmed in zip(above, programmed, strict=True)
        )
        unprogrammed = [
            on_chain
            for on_chain, is_programmed in zip(above, programmed, strict=True)
            if not is_programmed
        ]
        found += [
            (n, category, words)
            for category, words in term_findings(text)
            if not (
                category == "functional claiming"
                and (performed or (classes[n] == "method" and _LINKED.search(words)))
                and not words.lower().startswith(("means for", "step for"))
            )
            and not (category == "relative term" and _preamble_only(words, text))
        ]
        found += [
            (n, "functional claiming", words)
            for words in _union(
                [placeholder_acts(text, on_chain, classes[n]) for on_chain in unprogrammed]
            )
        ]
        if not parents[n]:
            found += [(n, CATEGORIES[-1], words) for words in detached_acts(text)]
        kinds[n] = classes[n] or next((kinds[p] for p in parents[n] if kinds.get(p)), "")
        found += [(n, "undefined term", words) for words in user_acts(text, kinds[n])]
        found += [
            (
                n,
                "contradicting limitations",
                f"{classes[n]} claim under claim {p}, "
                f"{'an' if classes[p] == 'apparatus' else 'a'} {classes[p]} claim",
            )
            for p in parents[n]
            if n in renamed and classes[n] and classes.get(p) and classes[n] != classes[p]
        ]
    return found, unread
