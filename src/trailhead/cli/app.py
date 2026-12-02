from __future__ import annotations

import argparse
from collections.abc import Sequence

from trailhead.cli.commands.churn import configure_parser as configure_churn_parser
from trailhead.cli.commands.coverage import configure_parser as configure_coverage_parser
from trailhead.cli.commands.embed import configure_parser as configure_embed_parser
from trailhead.cli.commands.impact import configure_parser as configure_impact_parser
from trailhead.cli.commands.index import configure_parser as configure_index_parser
from trailhead.cli.commands.query import configure_parser as configure_query_parser
from trailhead.cli.commands.review import configure_parser as configure_review_parser
from trailhead.cli.commands.serve import configure_parser as configure_serve_parser


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="th",
        description="Utilities for indexing and embeddings.",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)
    configure_churn_parser(subparsers)
    configure_coverage_parser(subparsers)
    configure_embed_parser(subparsers)
    configure_impact_parser(subparsers)
    configure_index_parser(subparsers)
    configure_query_parser(subparsers)
    configure_review_parser(subparsers)
    configure_serve_parser(subparsers)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)
