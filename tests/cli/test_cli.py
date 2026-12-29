# tests/cli.py

import pytest

from traitly.cli import create_parser


def test_fruit_internal():
    parser = create_parser()
    args = parser.parse_args(['fruit_internal', '-i', 'tests/data/internal/'])
    assert args.command == 'fruit_internal'

def test_fruit_external():
    parser = create_parser()
    args = parser.parse_args(['fruit_external', '-i', 'tests/data/external/'])
    assert args.command == 'fruit_external'

def test_default_num_workers():
    parser = create_parser()
    args = parser.parse_args(['fruit_internal', '-i', 'tests/data/internal/'])
    assert args.num_workers == 1

def test_mutually_exclusive():
    parser = create_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(['fruit_internal', 'fruit_external', '-i', 'tests/'])

def test_requires_input():
    parser = create_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(['fruit_internal'])
