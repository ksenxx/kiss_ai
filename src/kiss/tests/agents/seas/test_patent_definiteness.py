# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests of the claim-definiteness heuristics of ``/write_patent``.

Module under test: :mod:`kiss.agents.seas.write_patent.definiteness`, reached only through
``conftest.claim_findings`` on Markdown drafts.  A case is a small claim set and the
findings it gets, one ``<claim number> <category>: <words>`` line each, in the order they
are returned.  The cases pin what the heuristics report today, false alarms included.
"""

import pytest

from kiss.agents.seas.write_patent import write_patent_sea
from kiss.tests.agents.seas.conftest import claim_findings


def _findings(*claims: str) -> list[str]:
    """Return the findings of a draft with the numbered *claims*, one line for each."""
    source = "# A Draft\n\n## CLAIMS\n\nWhat is claimed is:\n\n" + "\n\n".join(claims) + "\n"
    found = claim_findings(write_patent_sea.Draft(source))
    return [f"{number} {category}: {words}" for number, category, words in found]


@pytest.mark.parametrize(
    ("claims", "expected"),
    [
        pytest.param(
            [
                "1. A method comprising: receiving a plurality of nodes, one or more entries and "
                "a set of batches; merging the nodes with the entries; and sending the plurality "
                "of batches to said gadget.",
            ],
            ["1 antecedent basis: 'said gadget' has no antecedent"],
            id="a quantified or plural introduction is an antecedent, no introduction is a gap",
        ),
        pytest.param(
            [
                "1. A method comprising: storing account data and policies of a tenant; listing "
                "the policies; repeating the storing; marking the flagged entry; and deleting the "
                "two entries, wherein the account data is encrypted.",
            ],
            [
                "1 antecedent basis: 'the flagged entry' has no antecedent",
                "1 antecedent basis: 'the two entries' has no antecedent",
            ],
            id="words that stood bare are an antecedent, but not behind a participle or a numeral",
        ),
        pytest.param(
            [
                "1. A method comprising: detecting an edge in an image; searching an index; "
                "accepting a match; and to remove noise, smoothing the image.",
                "2. The method of claim 1, wherein the detecting detects the edge in a first "
                "region, the search is repeated, the acceptance is logged, the removal step is "
                "skipped and the detection is cached.",
                "3. The method of claim 1, wherein the rotating is repeated, the noise removal is "
                "logged and the rotation is stored.",
            ],
            [
                "3 antecedent basis: 'the rotating' has no antecedent",
                "3 antecedent basis: 'the noise removal' has no antecedent",
                "3 antecedent basis: 'the rotation' has no antecedent",
            ],
            id="a step is named by its gerund, its verb or its noun",
        ),
        pytest.param(
            [
                "1. A method comprising: filling a cache with entries; and sorting the entries.",
                "2. The method of claim 1, wherein filling the cache comprises reading a file, "
                "wherein using the cache follows the sorting step and the step of merging is "
                "skipped.",
            ],
            [
                "2 antecedent basis: 'the sorting step' has no antecedent",
                "2 antecedent basis: 'the step of merging' has no antecedent: no earlier claim "
                "recites merging",
            ],
            id="a dependent claim narrows a step that no earlier claim performs",
        ),
        pytest.param(
            [
                "1. A method comprising: filling a cache with entries.",
                "2. A method comprising: merging a file with a log.",
                "3. The method of claim 1 or 2, wherein the step of merging is skipped.",
                "4. The method of claim 1 or 2, wherein the step of filling is skipped.",
            ],
            [
                "3 antecedent basis: 'the step of merging' has no antecedent: no earlier claim "
                "recites merging via claim 1",
                "4 antecedent basis: 'the step of filling' has no antecedent: no earlier claim "
                "recites filling via claim 2",
            ],
            id="each parent of a multiple dependent claim is an alternative for its steps",
        ),
        *(
            pytest.param(
                [
                    f"1. A method comprising {first}.",
                    f"2. A method comprising {second}.",
                    "3. The method of claim 1 or 2, wherein a file is stored without displaying "
                    "a page.",
                    "4. The method of claim 1 or 2, further comprising receiving a reply.",
                    "5. The method of claim 4, wherein the step of displaying is repeated.",
                ],
                [
                    "3 contradicting limitations: 'without displaying' excludes what the claims "
                    f"recite elsewhere: say how both hold via claim {parent}",
                    "5 antecedent basis: 'the step of displaying' has no antecedent: a chain of "
                    "the claims above does not recite displaying",
                ],
                id=f"every chain of a multiple dependent claim is read, claim {parent} displaying",
            )
            for first, second, parent in (
                ("storing a file", "displaying a page", 2),
                ("displaying a page", "storing a file", 1),
            )
        ),
        pytest.param(
            [
                "1. A method comprising putting a sample in a bin, a pipe for a fluid and a fee.",
                "2. The method of claim 1, wherein the step of binding, the step of forming and "
                "the step of feeding are repeated.",
                "3. A method comprising a step in which a message is sent, a sample is bound, a "
                "tray is fed, a job runs, a file is copied and a record stored.",
                "4. The method of claim 3, wherein the step of sending, the step of binding, the "
                "step of feeding, the step of running, the step of copying and the step of "
                "storing are repeated.",
            ],
            [
                "2 antecedent basis: 'the step of binding' has no antecedent: no earlier claim "
                "recites binding",
                "2 antecedent basis: 'the step of forming' has no antecedent: no earlier claim "
                "recites forming",
                "2 antecedent basis: 'the step of feeding' has no antecedent: no earlier claim "
                "recites feeding",
            ],
            id="a step is performed by a form of its verb, not by a shorter word",
        ),
        pytest.param(
            [
                "1. A method comprising producing a plan for a board and a tap.",
                "2. The method of claim 1, wherein the step of planing and the step of taping "
                "are repeated.",
                "3. A method comprising a step in which a wire is bent and a message is resent.",
                "4. The method of claim 3, wherein the step of bending and the step of resending "
                "are repeated.",
            ],
            [
                "2 antecedent basis: 'the step of planing' has no antecedent: no earlier claim "
                "recites planing",
                "2 antecedent basis: 'the step of taping' has no antecedent: no earlier claim "
                "recites taping",
            ],
            id="a verb that dropped its e is not the shorter word; an irregular past is one",
        ),
        pytest.param(
            [
                "1. A method comprising: receiving data in a storage.",
                "2. The method of claim 1, wherein the step of storing is skipped.",
            ],
            [
                "2 antecedent basis: 'the step of storing' has no antecedent: no earlier claim "
                "recites storing",
            ],
            id="a noun of the verb's stem does not perform the step",
        ),
        pytest.param(
            [
                "1. A filter comprising a membrane of a polymer selected from the group "
                "consisting of nylon and cellulose, wherein the surface of the membrane is "
                "coated, the inner surface of the membrane is smooth, the inner liner of the "
                "membrane is porous, the largest pore is sealed and the mesh surrounding the "
                "membrane is welded in the following order.",
            ],
            ["1 antecedent basis: 'the inner liner' has no antecedent"],
            id="an inherent feature, a superlative and the Markush group need no antecedent",
        ),
        pytest.param(
            [
                "1. A medium storing instructions that cause a processor to perform operations "
                "comprising sending a request to a server.",
                "2. The medium of claim 1, the operations further comprising sending a reply to "
                "the same server and to the same client at the same time through the same port of "
                "the server.",
            ],
            [
                "2 antecedent basis: 'the same client' has no antecedent",
                "2 undefined term: 'the same' (the same as what)",
            ],
            id="the same thing needs an antecedent; sameness in kind and a part of a thing do not",
        ),
        pytest.param(
            [
                "1. A method comprising: receiving a message from a user of a device through a "
                "voice-input panel; reading the message expiry field; and sending the voice-input "
                "record to a server, wherein the message routing table is updated, the user "
                "device may hold a key and the user account may hold the key.",
                "2. A lamp comprising an LED, wherein the LED driver is dimmed.",
            ],
            [
                "1 antecedent basis: 'the message expiry field' has no antecedent",
                "1 antecedent basis: 'the voice-input record' has no antecedent",
                "2 antecedent basis: 'the LED driver' has no antecedent",
            ],
            id="a compound noun is not introduced by its first word",
        ),
        pytest.param(
            [
                "1. A method comprising: storing a first sorted run; and updating the first "
                "sorted run compaction schedule, wherein the first sorted run compaction is "
                "periodic.",
            ],
            ["1 antecedent basis: 'the first sorted run compaction schedule' has no antecedent"],
            id="a fifth word behind a four-word phrase may be its head",
        ),
        pytest.param(
            [
                "1. A system comprising a passive infrared motion sensor array, wherein the "
                "sensor array is mounted on a wall.",
            ],
            ["1 antecedent basis: 'the sensor array' has no antecedent"],
            id="a subject whose words stood only inside a longer name",
        ),
        pytest.param(
            [
                "1. A system comprising: a first node; a second node; and a link, wherein the "
                "node is a server and the link joins the node.",
                "2. A system comprising: a first node; a second node; and a link, wherein the "
                "node of the link stores a key.",
            ],
            [
                "1 antecedent basis: 'the node' drops the 'first' or 'second' it was introduced "
                "with",
                "2 antecedent basis: 'the node' drops the 'first' or 'second' it was introduced "
                "with",
                "1 undefined term: 'the node' (the first one or the second: say which)",
            ],
            id="a term that dropped its ordinal is also undefined unless tied to one",
        ),
        pytest.param(
            [
                "1. A system comprising: a first node; a second node; and a first node that "
                "mirrors the second node.",
                "2. A method comprising: receiving a plurality of first packets; and selecting a "
                "first packet among the first packets.",
                "3. A method comprising: sealing a first write-ahead log segment file; and "
                "replaying a first write-ahead log segment index.",
            ],
            ["1 antecedent basis: 'a first node' is introduced a second time"],
            id="an ordinal term introduced twice, unless one of a group or part of a longer name",
        ),
        pytest.param(
            [
                "1. A compaction method comprising: storing a sorted run on a drive at a write "
                "speed according to a size ratio; and assigning a merge weight associated with "
                "the drive.",
                "2. A compaction method as claimed in claim 1, further comprising setting a write "
                "speed and deleting a sorted run.",
                "3. The compaction method of claim 1, further comprising copying a sorted run, "
                "which is the oldest, to a tape, sealing a sorted run that is full and reading a "
                "key in a sorted run.",
                "4. The compaction method of claim 1, wherein storing a sorted run comprises "
                "merging a set of sorted runs according to a size ratio and assigning a merge "
                "weight associated with a tape, and wherein the storing a sorted run is periodic.",
            ],
            [
                "2 antecedent basis: 'a write speed' is introduced again after a claim this one "
                "depends from introduced it",
                "2 antecedent basis: 'a sorted run' is introduced again after a claim this one "
                "depends from introduced it",
            ],
            id="a dependent claim introduces a term again unless it qualifies or quotes it",
        ),
        pytest.param(
            [
                "1. A method comprising: receiving a scanned page; determining whether the "
                "scanned page shows a foreign script; and storing the scanned page upon a print "
                "command.",
                "2. The method of claim 1, further comprising translating a foreign script and "
                "printing a scanned page.",
                "3. The method of claim 1, further comprising, in response to a print command, "
                "deleting the scanned page.",
            ],
            [
                "2 antecedent basis: 'a scanned page' is introduced again after a claim this one "
                "depends from introduced it",
            ],
            id="a term named only in a test, or behind 'in response to', is no second element",
        ),
        pytest.param(
            [
                "1. A valve comprising an inlet that receives an upstream flow and an outlet that "
                "releases a downstream flow, wherein the flow is metered.",
                "2. The valve of claim 1, wherein the flow is filtered before the flow is cooled.",
            ],
            [
                "2 antecedent basis: 'the flow' could be the 'downstream flow' or the 'upstream "
                "flow'",
            ],
            id="the bare term of a dependent claim could be either of two qualified ones",
        ),
        pytest.param(
            [
                "1. A device comprising a red valve and a blue valve.",
                "2. A device comprising a green valve and a black valve.",
                "3. The device of claim 1 or 2.",
                "4. The device of claim 3, wherein the valve is closed.",
            ],
            ["4 antecedent basis: 'the valve' could be more than one 'valve' named before it"],
            id="alternative parents qualify the bare term differently: no two to name",
        ),
        pytest.param(
            [
                "1. A circuit comprising a driver that emits an analog clock signal, wherein the "
                "clock signal is gated before the clock signal is divided.",
                "2. A circuit comprising a latch that holds a buffered clock signal, wherein the "
                "clock signal is gated.",
                "3. A circuit comprising a latch that holds a to-be-sampled clock signal and a "
                "pulse-based reset signal, wherein the clock signal is gated and the reset signal "
                "is held.",
            ],
            [
                "1 antecedent basis: 'the clock signal' drops the 'analog' it was introduced with",
                "3 antecedent basis: 'the clock signal' drops the 'to-be-sampled' it was "
                "introduced with",
                "3 antecedent basis: 'the reset signal' drops the 'pulse-based' it was introduced "
                "with",
            ],
            id="a three-word term loses its first word unless that is a past participle",
        ),
        pytest.param(
            [
                "1. A system comprising a plurality of nodes, wherein the each node is a server.",
                "2. A system comprising a node and another node, wherein a packet is sent from "
                "the node to the another.",
            ],
            [
                "1 antecedent basis: 'the each node' joins 'the' and 'each': name what is meant",
                "1 antecedent basis: 'the each node' has no antecedent",
                "1 antecedent basis: 'the each node' is singular, but the claims introduced only "
                "'nodes': say which one it is",
                "2 undefined term: 'the another' (reads as 'the other' or as 'another')",
            ],
            id="'the each node' joins two determiners; a bare 'the another' is an undefined term",
        ),
        pytest.param(
            [
                "1. A method comprising: receiving a ticket; decoding a frame; classifying a "
                "sample; stopping a clock; and storing the received ticket, the decoded frame, "
                "the classified sample, the stopped clock and the hashed string.",
                "2. The method of claim 1, further comprising: producing one or more tiles from "
                "two or more layers; picking one of the layers; and sending the produced one or "
                "more tiles and the two or more layers to the picked one of the layers.",
            ],
            [
                "1 antecedent basis: 'the classified sample' has no antecedent",
                "1 antecedent basis: 'the hashed string' has no antecedent",
                "2 antecedent basis: 'the picked one' has no antecedent",
            ],
            id="an act on a recited thing leaves it in the state a participle names",
        ),
        pytest.param(
            [
                "1. A method comprising: splitting a page into text segments; running query "
                "expansion; weighing each of two samples; reading a title and attached reading "
                "level; running compressed image decoding; measuring a width of a column; and "
                "storing the text segment, the queries, the two samples, the attached reading "
                "level, the compressed image and the column width.",
                "2. A press comprising a punch die and a trim die, wherein the dies are aligned.",
            ],
            [
                "1 antecedent basis: 'the text segment' is singular, but the claims introduced "
                "only 'segments': say which one it is",
            ],
            id="an antecedent in the other number, inside a longer phrase or around 'of'",
        ),
        pytest.param(
            [
                "1. A system comprising a plurality of nodes holding contents, wherein the node "
                "is a server and the content is text.",
                "2. A system comprising a plurality of nodes, wherein each of the nodes holds a "
                "key and the node is a server.",
                "3. A system comprising a plurality of nodes and at least one disk, wherein the "
                "node is a server.",
            ],
            [
                "1 antecedent basis: 'the node' is singular, but the claims introduced only "
                "'nodes': say which one it is",
            ],
            id="a singular after a plural only does not say which one",
        ),
        pytest.param(
            [
                "1. A method comprising: reading a segment- specific key; and storing the "
                "segment- specific key and the segment- specific value.",
            ],
            ["1 antecedent basis: 'the segment-specific value' has no antecedent"],
            id="a hyphen parted from its word by a line break is joined",
        ),
        pytest.param(
            [
                "1. A server that restarts when it fails, comprising a queue that holds a request "
                "until it is served.",
                "2. A server comprising a queue, wherein it is determined whether the queue is "
                "full, the queue drains itself and an IT console is notified.",
            ],
            [
                "1 antecedent basis: 'it' could be more than one thing named before it: name the "
                "thing",
                "2 undefined term: 'IT' (an acronym the claims never spell out)",
            ],
            id="'it' after two things could be either",
        ),
        pytest.param(
            [
                "1. A method comprising: opening a second read-only database snapshot on a spare "
                "drive; and closing the second read-only database snapshot handle",
                "2. The method of claim 1, further comprising cooling a spare drive",
                "3. A circuit comprising a driver that emits an analog clock signal and a gate "
                "that passes the clock signal",
            ],
            [
                "1 antecedent basis: 'the second read-only database snapshot handle' has no "
                "antecedent",
                "2 antecedent basis: 'a spare drive' is introduced again after a claim this one "
                "depends from introduced it",
            ],
            id="the last phrase of a claim that lacks its final period",
        ),
    ],
)
def test_antecedent_basis(claims: list[str], expected: list[str]) -> None:
    """A definite phrase needs an introduction in its claim or in a claim it depends from."""
    assert _findings(*claims) == expected


@pytest.mark.parametrize(
    ("claims", "expected"),
    [
        pytest.param(
            [
                "1. A method comprising: a) dividing a file into N blocks; b) hashing each block "
                "with a key k; and storing x1 = k + 1 in a header.",
                "2. The method of claim 1, wherein N is a block count, k denotes a seed and M "
                "blocks are skipped.",
                "3. The method of claim 2, wherein N exceeds k.",
            ],
            [
                "1 undefined term: 'N' (a symbol the claims do not define)",
                "1 undefined term: 'k' (a symbol the claims do not define)",
                "1 undefined term: '=' (an equation: define each of its symbols in the claim)",
                "2 undefined term: 'M' (a symbol the claims do not define)",
            ],
            id="a symbol needs a meaning from the claim or its parents, an equation its symbols",
        ),
        pytest.param(
            [
                "1. A system comprising a server that runs a PageRank job on a Hadoop cluster, "
                "stores English text in a Markov model and opens the text in Microsoft Word.",
            ],
            [
                "1 undefined term: 'PageRank' (a trade name or a coined name)",
                "1 undefined term: 'Hadoop' (a trade name or a coined name)",
                "1 undefined term: 'Microsoft' (a trade name or a coined name)",
                "1 undefined term: 'Word' (a trade name or a coined name)",
            ],
            id="a coined or trade name is no term of the art, a language or an eponym is",
        ),
        pytest.param(
            [
                "1. A method comprising: ranking a plurality of records iteratively if a certain "
                "record(s) is stale, wherein they are signed by a smart contract over a "
                "client/server link that carries audio and/or video.",
            ],
            [
                "1 undefined term: 'client/server' ('/' reads as 'and', as 'or' or as both)",
                "1 undefined term: 'certain' (a word with no fixed meaning)",
                "1 undefined term: 'record(s)' (leaves open what the claim covers)",
                "1 undefined term: 'iteratively' (a repetition: say what is repeated and when it "
                "ends)",
                "1 undefined term: 'if' (a condition: what the claim requires when it is not met "
                "is open (MPEP 2111.04 II))",
                "1 undefined term: 'they' (a pronoun: name what it refers to)",
            ],
            id="words that leave the scope open",
        ),
        pytest.param(
            [
                "1. A method comprising: reading a node of a tree; copying a key of that node to "
                "the a buffer; and in response, sending the key from the outside to the "
                "respective one.",
            ],
            [
                "1 antecedent basis: 'the outside' has no antecedent",
                "1 undefined term: 'of that node' ('that' for 'the' or 'said': name the term)",
                "1 undefined term: 'the a' (a word is missing after the article)",
                "1 undefined term: 'from the outside' (outside of what: name the boundary)",
                "1 undefined term: 'in response' (in response to what: name the event)",
                "1 undefined term: 'the respective one' (which one: name the thing and what it "
                "corresponds to)",
            ],
            id="a reference that names nothing",
        ),
        pytest.param(
            [
                "1. A method comprising: computing a match score for a pair of documents; ranking "
                "the pair by the score; and storing a level and a value, wherein the degree of "
                "overlap is logged.",
                "2. The method of claim 1, wherein the degree of overlap between the documents is "
                "stored.",
            ],
            [
                "1 antecedent basis: 'the degree' has no antecedent",
                "1 undefined term: 'a level' (does not say of what)",
                "1 undefined term: 'degree of overlap' (a degree with no scale: say how it is "
                "measured and between what)",
            ],
            id="a score or a degree of nothing, unless its kind or its scale is named",
        ),
        pytest.param(
            [
                "1. A system comprising a CPU, a write-ahead log (WAL), a block of type IV and an "
                "RDMA link.",
                "2. The system of claim 1, wherein the RDMA link carries LSM (log-structured "
                "merge) data to an SSD.",
            ],
            [
                "1 undefined term: 'RDMA' (an acronym the claims never spell out)",
                "2 undefined term: 'SSD' (an acronym the claims never spell out)",
            ],
            id="an acronym is spelled out once, in the claim that first uses it",
        ),
        *(
            pytest.param(
                [
                    f"1. A method comprising {first}.",
                    f"2. A method comprising {second}.",
                    "3. The method of claim 1 or 2, further comprising accessing an SSD.",
                    "4. The method of claim 1 or 2, further comprising receiving a reply.",
                    "5. The method of claim 4, further comprising transmitting a similarity score.",
                ],
                [
                    "3 undefined term: 'SSD' (an acronym the claims never spell out) via claim "
                    f"{parent}",
                    "5 undefined term: 'similarity score' (the claim does not say how it is "
                    "obtained)",
                ],
                id=f"a parent's definition is no other parent's, claim {parent} without it",
            )
            for first, second, parent in (
                (
                    "storing a file in a solid state drive (SSD) and calculating a similarity "
                    "score",
                    "displaying a page",
                    2,
                ),
                (
                    "displaying a page",
                    "storing a file in a solid state drive (SSD) and calculating a similarity "
                    "score",
                    1,
                ),
            )
        ),
        pytest.param(
            [
                "1. A method comprising: assigning a trust degree and a match score to a first "
                "result and a second result.",
                "2. The method of claim 1, further comprising showing a rank score, a match "
                "score, which is rounded, a click score based on clicks and at least one of a "
                "title and a picture.",
                "3. The method of claim 1, further comprising computing a risk score for at least "
                "one of the first and second results and at least one of a daily report and a "
                "weekly report.",
            ],
            [
                "1 undefined term: 'trust degree' (the claim does not say how it is obtained)",
                "2 undefined term: 'rank score' (the claim does not say how it is obtained)",
                "2 undefined term: 'at least one of a title and a picture' (one of each or one of "
                "either: write 'A, B, or both')",
            ],
            id="a dependent claim says how a score is obtained and which of a pair it means",
        ),
        pytest.param(
            [
                "1. A method comprising: reading a current block; linking the current block to "
                "the previous block; and repeating the previous steps.",
                "2. The method of claim 1, wherein the current block is sealed.",
            ],
            [
                "1 antecedent basis: 'the previous block' has no antecedent",
                "1 undefined term: 'the previous' (previous relative to what: no claim introduces "
                "'a previous ...')",
            ],
            id="a time word needs the thing it is relative to",
        ),
        pytest.param(
            [
                "1. A method comprising: copying a file to a replica so that a standby copy is "
                "current, thereby reducing a load, in order to free a buffer corresponding to the "
                "file.",
                "2. The method of claim 1, wherein the file is compressed such that a replica is "
                "compact.",
            ],
            [
                "1 undefined term: 'a standby copy' (only a clause of result or purpose names it: "
                "say what it is)",
                "1 undefined term: 'a load' (only a clause of result or purpose names it: say "
                "what it is)",
            ],
            id="a thing that only a clause of result names",
        ),
        pytest.param(
            [
                "1. A method comprising: sending a request to a node; and routing a reply to the "
                "same node in the same manner, wherein the reply has the same weight as the "
                "request.",
                "2. A method comprising: labelling a plurality of rows, wherein each row has the "
                "same number of cells and all rows have the same or a different height.",
                "3. A method comprising: sending a request, wherein the same is encrypted.",
            ],
            ["1 undefined term: 'the same' (the same as what)"],
            id="'the same' asks as what unless it is an idiom or compares the members of a group",
        ),
    ],
)
def test_undefined_terms(claims: list[str], expected: list[str]) -> None:
    """A symbol, a name or a reference that the claims give no meaning is an undefined term."""
    assert _findings(*claims) == expected


@pytest.mark.parametrize(
    ("claims", "expected"),
    [
        pytest.param(
            [
                "1. A method comprising: heating a sample to approximately 80 degrees for about 5 "
                "minutes; and storing information about the sample in a substantially sealed vial "
                "near a sensor.",
            ],
            [
                "1 relative term: approximately",
                "1 relative term: about",
                "1 relative term: substantially",
                "1 relative term: near",
            ],
            id="a term of degree with no standard, 'about' before a quantity only",
        ),
        pytest.param(
            ["1. A method comprising heating a sample for about 12.5 minutes."],
            ["1 relative term: about"],
            id="'about' before a number of several digits",
        ),
        pytest.param(
            ["1. A method comprising heating a sample for about fifty minutes."],
            ["1 relative term: about"],
            id="'about' before a number word past ten",
        ),
        pytest.param(
            [
                "1. A method comprising: selecting a page relevant to a query and a node similar "
                "to the page; keeping the node while the node is closest to a root, no longer "
                "idle and lower than a bound; and using a more accurate clock to close a window "
                "quickly.",
            ],
            ["1 relative term: more accurate", "1 relative term: quickly"],
            id="a term whose reference the claim names is no term of degree",
        ),
        pytest.param(
            [
                "1. A method comprising: assigning higher scores to a first page and a lower rank "
                "to a second page; selecting the second page when the second page is closest in "
                "range to a hub, has the most likely rank and is most relevant; and moving the "
                "second page to a disk that is faster and located near the hub.",
            ],
            ["1 relative term: most relevant", "1 relative term: faster"],
            id="a comparative with its scale and a superlative with its set are definite",
        ),
        pytest.param(
            [
                "1. A method comprising: grouping visually similar icons, every relevant record "
                "and a cluster of similar tiles; marking similar or dissimilar pairs; and "
                "discarding similar icons and relevant pairs.",
                "2. The method of claim 1, wherein the similar icons have a cosine distance below "
                "a small bound.",
            ],
            ["1 relative term: similar", "1 relative term: relevant", "2 relative term: small"],
            id="'similar' and 'relevant' behind a respect, a set or a measure are definite",
        ),
        pytest.param(
            [
                "1. A system comprising a long short-term memory, a low-pass filter, a large "
                "language model, a higher-order filter and a k-nearest index with a high gain.",
            ],
            ["1 relative term: higher", "1 relative term: nearest", "1 relative term: high"],
            id="a name of the art is no term of degree, a compound stays one",
        ),
        pytest.param(
            [
                "1. A system having improved throughput for large files, comprising a disk.",
                "2. A system having a cache, comprising an improved disk for large files.",
                "3. A large disk having a spindle.",
            ],
            ["2 relative term: improved", "2 relative term: large", "3 relative term: large"],
            id="a term of degree in the preamble only sets no limit",
        ),
    ],
)
def test_terms_of_degree(claims: list[str], expected: list[str]) -> None:
    """A term of degree is a finding unless the claim names the standard it is measured by."""
    assert _findings(*claims) == expected


@pytest.mark.parametrize(
    ("claims", "expected"),
    [
        pytest.param(
            [
                "1. A device comprising a fastener, such as a screw, preferably of steel, and "
                "optionally a washer, a gasket or the like, e.g. a seal, for each example of a "
                "joint.",
            ],
            [
                "1 undefined term: 'like' (a word with no fixed meaning)",
                "1 exemplary phrasing: such as",
                "1 exemplary phrasing: preferably",
                "1 exemplary phrasing: optionally",
                "1 exemplary phrasing: or the like",
                "1 exemplary phrasing: e.g",
            ],
            id="an example or a preference inside a claim",
        ),
        pytest.param(
            [
                "1. A method comprising heating a fluid, for example water, for instance in a "
                "kettle, and stirring the fluid when desired.",
            ],
            [
                "1 undefined term: 'desired' (a word with no fixed meaning)",
                "1 exemplary phrasing: for example",
                "1 exemplary phrasing: for instance",
                "1 exemplary phrasing: when desired",
            ],
            id="'for example', 'for instance' and 'when desired'",
        ),
    ],
)
def test_exemplary_phrasing(claims: list[str], expected: list[str]) -> None:
    """An example or a preference inside a claim leaves open whether it limits the claim."""
    assert _findings(*claims) == expected


@pytest.mark.parametrize(
    ("claims", "expected"),
    [
        pytest.param(
            [
                "1. A device comprising: means for heating a fluid; an acquisition unit; a "
                "processing unit; a sensor unit; a module configured to store the fluid; a "
                "controller (12) configured to open a valve; an extractor adapted to draw the "
                "fluid; and recognition modules.",
            ],
            [
                "1 functional claiming: means for",
                "1 functional claiming: acquisition unit",
                "1 functional claiming: module configured to",
                "1 functional claiming: controller (12) configured to",
                "1 functional claiming: extractor adapted to",
            ],
            id="means for, a unit named after its function, a placeholder configured to",
        ),
        pytest.param(
            [
                "1. A method comprising: receiving, by an acquisition unit, a signal stored in a "
                "storage module; sending the signal to a control unit and to control logic; and a "
                "step for logging the signal, wherein a module is configured to log the signal "
                "and a determining unit rejects the signal.",
            ],
            ["1 functional claiming: step for", "1 functional claiming: determining unit"],
            id="a unit behind a preposition, or configured in a method claim, is no element",
        ),
        pytest.param(
            [
                "1. A device comprising a processor configured to run an acquisition unit and a "
                "module configured to store a signal.",
                "2. A device comprising a memory, a processor and modules stored in the memory "
                "and executable by the processor, the modules including a ranking module.",
                "3. The device of claim 2, wherein the ranking module is implemented at least "
                "partially in hardware.",
                "4. A device comprising a housing and means for heating executed by a processor "
                "configured to run.",
            ],
            ["3 functional claiming: ranking module", "4 functional claiming: means for"],
            id="a processor that acts, or program modules it runs, are the structure",
        ),
        pytest.param(
            [
                "1. A system comprising: an engine that ranks pages; and a module which is a "
                "filter.",
                "2. A system that renders maps, comprising a module that stores a tile.",
                "3. A system comprising: a memory; and a module that stores a page.",
                "4. A method comprising calling a module that returns a page.",
                "5. The system of claim 1, further comprising a unit that caches the pages.",
            ],
            [
                "1 functional claiming: engine that ranks",
                "2 functional claiming: module that stores",
                "5 functional claiming: unit that caches",
            ],
            id="a placeholder that a relative clause gives a function",
        ),
    ],
)
def test_functional_claiming(claims: list[str], expected: list[str]) -> None:
    """An element claimed by its function is a finding unless the claim names its structure."""
    assert _findings(*claims) == expected


@pytest.mark.parametrize(
    ("claims", "expected"),
    [
        pytest.param(
            [
                "1. A system comprising a pump that heats a fluid.",
                "2. The method of claim 1, wherein the fluid is water.",
                "3. A method of operating the system of claim 1, comprising cooling the fluid.",
                "4. The computer program product of claim 1, wherein the fluid is oil.",
                "5. The apparatus of claim 1, wherein the pump is sealed.",
            ],
            [
                "2 antecedent basis: 'The method' has no antecedent",
                "4 antecedent basis: 'The computer program product' has no antecedent",
                "5 antecedent basis: 'The apparatus' has no antecedent",
                "2 contradicting limitations: method claim under claim 1, an apparatus claim",
                "4 contradicting limitations: medium claim under claim 1, an apparatus claim",
            ],
            id="a dependent claim of another class whose subject has no antecedent",
        ),
        pytest.param(
            [
                "1. In a cloud environment, a computer-implemented method comprising: starting a "
                "system; and heating a fluid in the system.",
                "2. The system of claim 1, wherein the fluid is water.",
                "3. The apparatus of claim 1, wherein the fluid is oil.",
                "4. A kit comprising a lid.",
                "5. The method of claim 4, wherein the lid is shut.",
                "6. The method of claim 2, wherein the system is sealed.",
            ],
            [
                "3 antecedent basis: 'The apparatus' has no antecedent",
                "5 antecedent basis: 'The method' has no antecedent",
                "3 contradicting limitations: apparatus claim under claim 1, a method claim",
            ],
            id="a dependent claim whose subject the claims above name continues them",
        ),
        pytest.param(
            [
                "1. A method comprising: playing a clip; and saving the clip without playing the "
                "clip.",
                "2. A method comprising: checking a batch; and when the batch has no conflict, "
                "committing the batch without conflicts.",
                "3. A method comprising: reading a key; and storing the key without a hash.",
            ],
            [
                "1 contradicting limitations: 'without playing' excludes what the claims recite "
                "elsewhere: say how both hold",
            ],
            id="a negative limitation that excludes what the claims recite",
        ),
    ],
)
def test_contradicting_limitations(claims: list[str], expected: list[str]) -> None:
    """A dependent claim of another class and a negative limitation contradict what is recited."""
    assert _findings(*claims) == expected


@pytest.mark.parametrize(
    ("claims", "expected"),
    [
        pytest.param(
            [
                "1. A system for routing calls, the system comprising: assigning a route to each "
                "call; and a switch.",
                "2. A system for routing calls, the system storing instructions for operations "
                "comprising: assigning a route to each call.",
                "3. The system of claim 1, further comprising: logging the calls.",
            ],
            [
                "1 omission of essential element or step: 'A system for routing calls, the system "
                "comprising: assigning' (a system cannot comprise an act: name the element that "
                "performs it)",
            ],
            id="a system that comprises an act with no element that performs it",
        ),
        pytest.param(
            [
                "1. A system operated by a user, comprising a screen and a button, wherein the "
                "user presses the button and the screen shows a menu.",
                "2. The system of claim 1, wherein, when the user selects an item, the screen "
                "shows the item, and a name of the user indicates a role.",
                "3. A kit comprising the system of claim 1 and a manual, wherein the user also "
                "enters a code.",
                "4. A method comprising showing a menu to a user, wherein the user selects an "
                "item.",
                "5. A storage medium storing a program for an operator, wherein the operator "
                "manually enters a code.",
            ],
            [
                "1 undefined term: 'the user presses' (a user's act in an apparatus claim, which "
                "then covers a thing and its use: say what the apparatus does when the user acts)",
                "3 undefined term: 'the user also enters' (a user's act in an apparatus claim, "
                "which then covers a thing and its use: say what the apparatus does when the user "
                "acts)",
                "5 undefined term: 'the operator manually enters' (a user's act in a medium "
                "claim, which then covers a thing and its use: say what the medium does when the "
                "user acts)",
            ],
            id="a user's act stated as a fact in a system or medium claim",
        ),
    ],
)
def test_acts_recited_in_a_system_claim(claims: list[str], expected: list[str]) -> None:
    """A system claim that recites an act, of the system or of its user, is a finding."""
    assert _findings(*claims) == expected


@pytest.mark.parametrize(
    ("claims", "expected"),
    [
        pytest.param(
            [
                "1. A system comprising a pump.",
                "2. A system comprising a valve.",
                "3. The system of claim 1 or 2, wherein the pump drives the valve and the lid.",
            ],
            [
                "3 antecedent basis: 'the lid' has no antecedent",
                "3 antecedent basis: 'the valve' has no antecedent via claim 1",
                "3 antecedent basis: 'the pump drives' has no antecedent via claim 2",
            ],
            id="a gap that only some parents of a multiple dependent claim leave names them",
        ),
        pytest.param(
            [
                "1. A system comprising a pump.",
                "2. The system of the preceding claim, further comprising a valve.",
                "3. The system of any of the preceding claims, wherein the valve is shut.",
                "4. The system according to the preceding claims, wherein the valve is open.",
            ],
            [
                "3 antecedent basis: 'the valve' has no antecedent via claim 1",
                "4 antecedent basis: 'the valve' has no antecedent via claim 1",
            ],
            id="the preceding claims are every earlier claim, the preceding claim the one before",
        ),
        pytest.param(
            [
                "1. A method comprising receiving a request.",
                "2. The method of claim 1, further comprising parsing a header of the request.",
                "3. The method of claim 2, wherein the header and the request are logged with the "
                "trailer.",
                "4. The method of claims 1 to 3, wherein the trailer is signed.",
            ],
            [
                "3 antecedent basis: 'the trailer' has no antecedent",
                "4 antecedent basis: 'the trailer' has no antecedent via claim 1",
                "4 antecedent basis: 'the trailer' has no antecedent via claim 2",
            ],
            id="a claim inherits what the whole chain above it introduced",
        ),
        pytest.param(
            [
                "1. A method comprising: receiving, at a server, a request that names a file; "
                "reading the file from a disk; and sending the file to a client when a checksum "
                "of the file matches a stored checksum.",
                "2. The method of claim 1, wherein the checksum is computed over the file as a "
                "whole.",
                "3. The method of claim 1 or 2, further comprising logging the request.",
                "4. A server comprising: a disk that holds a file; and a processor configured to "
                "send the file to a client when a checksum of the file matches a stored checksum.",
            ],
            [],
            id="a clean claim set with a multiple dependent claim gets no finding",
        ),
        pytest.param(
            [
                "1. A method comprising receiving a request.",
                "2. The method of claim 3, wherein the request is signed.",
                "3. The method of claim 7, wherein the request is logged.",
            ],
            [
                "2 antecedent basis: 'The method' has no antecedent",
                "2 antecedent basis: 'the request' has no antecedent",
                "3 antecedent basis: 'The method' has no antecedent",
                "3 antecedent basis: 'the request' has no antecedent",
            ],
            id="a claim that names a later or a missing claim has no parent",
        ),
    ],
)
def test_dependency_resolution(claims: list[str], expected: list[str]) -> None:
    """The claims a claim names decide which introductions it inherits."""
    assert _findings(*claims) == expected


def test_a_line_break_inside_a_phrase_hides_it() -> None:
    """The term gates match a phrase on one line only: a wrapped claim loses its findings."""
    claim = "1. A device comprising a fastener, such{0}as a screw, and means{0}for turning a nut."
    assert _findings(claim.format(" ")) == [
        "1 exemplary phrasing: such as",
        "1 functional claiming: means for",
    ]
    assert _findings(claim.format("\n    ")) == []


def test_claim_sets_past_the_limits_of_the_gates() -> None:
    """The findings stop where the antecedent scan passes its work limit."""
    # A long claim is read once for each parent: with 200 parents it passes
    # ``MAX_ANTECEDENT_WORK`` characters, so the findings stop there: neither it nor the claim
    # after it is read.
    long_claim = "wherein " + "the system has a part and " * 500 + "a base"
    for parents, expected in (
        (2, ["4 antecedent basis: 'the lid' has no antecedent", "4 relative term: nearby"]),
        (200, []),
    ):
        claims = [f"{n}. A system." for n in range(1, parents + 1)] + [
            f"{parents + 1}. The system of any one of claims 1 to {parents}, {long_claim}.",
            f"{parents + 2}. The system of claim {parents + 1}, wherein the lid is nearby.",
        ]
        assert _findings(*claims) == expected
    # A claim numbered 0 is a numbering error, not where the scan stopped, nor the parent of
    # an independent claim: its phrases and its length are not charged to the others.
    assert _findings(
        "0. A method comprising transmitting code " + "1" * 700_000 + ".",
        "1. A system comprising the display.",
        "2. A method comprising heating a sample for about 5 minutes.",
    ) == ["1 antecedent basis: 'the display' has no antecedent", "2 relative term: about"]
