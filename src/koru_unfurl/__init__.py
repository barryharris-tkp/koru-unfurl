"""Koru Unfurl: local scan pipeline for notes, sticky walls and scanned documents."""


def main() -> None:
    from .cli import app

    app()
