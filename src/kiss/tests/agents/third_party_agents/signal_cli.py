"""A stand-in ``signal-cli`` program shared by the Signal backend tests.

A Python program (not a shell script) so the same stand-in runs on
Windows, where ``install_cli_script`` adds the ``.cmd`` shim.  Like the
real signal-cli it takes the global options ``-u`` and ``-o`` only before
the subcommand (an option after it fails with "unrecognized arguments")
and prints JSON only under ``-o json``.  ``receive`` prints three
envelopes from two senders; ``send`` to ``+FAIL`` exits 1 with an error on
stderr and ``send`` to ``+WARN`` exits 0 with a warning mentioning "error"
on stderr (the stderr heuristic case).  ``updateContact NUMBER -n NAME``
saves the contact in ``contacts.json`` beside the program, which
``listContacts`` lists; ``updateContact +FAIL`` exits 1; ``listGroups``
lists one group.
"""

FAKE_SIGNAL_CLI = """#!/usr/bin/env python3
import json
import os
import sys
args = sys.argv[1:]
output = "plain-text"
while args[:1] in (["-u"], ["-o"]):
    if args[0] == "-o":
        output = args[1]
    args = args[2:]
cmd = args[0] if args else ""
if any(a.startswith(("-o", "--output")) for a in args[1:]):
    print(f"signal-cli: error: unrecognized arguments: '{args[-1]}'", file=sys.stderr)
    sys.exit(2)
contacts_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "contacts.json")
contacts = []
if os.path.exists(contacts_file):
    with open(contacts_file, encoding="utf-8") as fh:
        contacts = json.load(fh)
if cmd == "receive":
    for source, ts, text in (
        ("+1AAA", 111, "hello A1"),
        ("+1BBB", 112, "hello B"),
        ("+1AAA", 113, "hello A2"),
    ):
        envelope = {"source": source, "timestamp": ts, "dataMessage": {"message": text}}
        if output == "json":
            print(json.dumps({"envelope": envelope}))
        else:
            print(f"Envelope from: {source}\\nBody: {text}")
    sys.exit(0)
if cmd == "send":
    if args[-1] == "+FAIL":
        print("Failed to send message: ERROR unregistered recipient", file=sys.stderr)
        sys.exit(1)
    if args[-1] == "+WARN":
        print("WARNING: error while updating profile", file=sys.stderr)
if cmd == "updateContact":
    if args[1] == "+FAIL":
        print("Failed to update contact: invalid number", file=sys.stderr)
        sys.exit(1)
    contacts = [c for c in contacts if c["number"] != args[1]]
    contacts.append({
        "number": args[1], "uuid": "uuid-" + args[1], "username": None,
        "name": args[args.index("-n") + 1], "isBlocked": False,
        "profile": {"givenName": "Anoop", "familyName": "", "badges": []},
    })
    with open(contacts_file, "w", encoding="utf-8") as fh:
        json.dump(contacts, fh)
if cmd == "listContacts":
    if output == "json":
        print(json.dumps(contacts))
    else:
        for contact in contacts:
            print(f"Number: {contact['number']} Name: {contact['name']}")
if cmd == "listGroups":
    if output == "json":
        print(json.dumps([{"id": "G1", "name": "Family"}]))
    else:
        print("Id: G1 Name: Family")
sys.exit(0)
"""
