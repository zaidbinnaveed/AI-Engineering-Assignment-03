"""Command-line entry points for the four assignment parts."""

import argparse
import asyncio
import json
import sys

CASES = (
    ("Could I bring my pooch to sit outside?", "faq.txt", "ANIMALS"),
    ("How much is a flat white?", "menu_drinks.txt", None),
    ("When do you open on Sunday?", "hours_access.txt", None),
    ("Where can I plug in my laptop?", "faq.txt", "POWER OUTLETS"),
    ("Is there a step-free entrance for a wheelchair?", "hours_access.txt", None),
)
RAG_CASES = (
    "Are dogs permitted on the terrace?",
    "How much is a flat white?",
    "When do you open on Sunday?",
    "Where can I plug in my laptop?",
    "What is the café's street address?",
    "What is the café's delivery fee?",
)
CHALLENGE = ("I'm planning to visit the café with my cat. Can I sit outside, "
             "what food options are available, and are there any allergy "
             "considerations I should know about?")


def compare():
    from .retrieval import Corpus

    corpus = Corpus()
    for question, source, section in CASES:
        print("\nQuestion:", question)
        print("Expected source:", source, "| Expected section:", section or "any relevant section")
        for label, by_section in (("Whole file", False), ("Section", True)):
            hits = corpus.search(question, 2, by_section=by_section)
            print(label, "top 2")
            for hit in hits:
                print(json.dumps(hit, ensure_ascii=False))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for mode in ("retrieve", "raw", "sdk", "rag-demo"):
        sub.add_parser(mode)
    for mode in ("rag", "agent"):
        command = sub.add_parser(mode)
        command.add_argument("question", nargs="?" if mode == "agent" else None)
        if mode == "agent":
            command.add_argument("--max-steps", type=int, choices=range(1, 13), default=7,
                                 metavar="1..12")
    args = parser.parse_args()
    if args.command == "retrieve":
        compare()
    elif args.command == "raw":
        from .protocol import raw_demo

        raw_demo()
    elif args.command == "sdk":
        from .protocol import sdk_demo

        asyncio.run(sdk_demo())
    elif args.command in ("rag", "rag-demo"):
        from .assistant import run_questions

        questions = [args.question] if args.command == "rag" else RAG_CASES
        asyncio.run(run_questions(questions, one_shot=True, max_steps=2))
    else:
        from .assistant import run_questions
        from .visit import REFERENCES, grounded_visit

        asyncio.run(run_questions(
            [args.question or CHALLENGE], max_steps=args.max_steps,
            required_sources=REFERENCES if args.question is None else (),
            finalizer=grounded_visit if args.question is None else None,
        ))


if __name__ == "__main__":
    main()
