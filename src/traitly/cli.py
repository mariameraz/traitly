# traitly/cli.py

"""
Command-line interface for Traitly fruit phenotyping.

Provides the ``traitly`` entry point for running internal and external
fruit analysis pipelines directly from the terminal, on single images
or entire folders.

Usage
-----

    traitly fruit_internal -i PATH [-o PATH] [--json PATH] [--num_workers N]
    traitly fruit_external -i PATH [-o PATH] [--json PATH] [--num_workers N]
    traitly info

"""

# ============================================================================
# STANDARD LIBRARY
# ============================================================================
import argparse
import sys
from pathlib import Path
from rich_argparse import RawDescriptionRichHelpFormatter

# ============================================================================
# INTERNAL
# ============================================================================
from traitly.utils.environment import (
    get_session_metadata,
    get_package_versions,
    get_system_metadata
)

###########
# Parser ##
###########

def _fmt_examples(rows):
    return "\n".join(f"  {r[0]}" for r in rows)

def create_parser() -> argparse.ArgumentParser:
    """
    Build and return the CLI argument parser for Traitly.

    Defines a mutually exclusive mode group (``fruit_internal`` /
    ``fruit_external``), required and optional arguments, and a
    formatted epilog with usage examples.

    Returns
    -------
    argparse.ArgumentParser
        Configured parser ready to call ``.parse_args()`` on.
    """
    parser = argparse.ArgumentParser(
        prog='traitly',
        description=(
            "              . ݁₊ ⊹ . ݁ ⟡ ݁ Traitly ⟡ ݁. ⊹ ₊ .  ݁\n"
            " Computer vision toolkit for high-throughput fruit phenotyping"
        ),
        formatter_class=RawDescriptionRichHelpFormatter,
        epilog="\n".join([
            "",
            "Examples:",
            _fmt_examples([
                ("  # Get traitly fruit_internal and fruit_external parameters info",),
                ("  traitly fruit_internal --help",),
                ("  traitly fruit_external --help",),
                ("",),
                ("  # Internal structure analysis (single image or folder)",),
                ("  traitly fruit_internal -i tests/sample_data/",),
                ("  traitly fruit_internal -i tests/sample_data/ -o results/ --num_workers 4",),
                ("  traitly fruit_internal -i tests/sample_data/ --json config.json",),
                ("",),
                ("  # External analysis (single image or folder)",),
                ("  traitly fruit_external -i tests/sample_data/",),
                ("  traitly fruit_external -i tests/sample_data/ -o results/ --json config.json --num_workers 4",),
                ("",),
                ("  # Get traitly and system metadata",),
                ("  traitly info",),
                ("",),
            ]),
            "",
            "="*70,
            "For more details ->",
            "   - GitHub Repository: https://github.com/mariameraz/traitly \n"
            "   - Documentation: https://traitly.readthedocs.io/ ",
            "   - Contact: ma.torresmeraz@gmail.com",
            "="*70,
            "",
        ])
    )

    subparsers = parser.add_subparsers(dest='command', required=True)

    def _add_common_args(subparser):
        subparser.add_argument(
            '-i', '--input',
            type=str,
            required=True,
            metavar='PATH',
            help='Path to image file or folder'
        )
        subparser.add_argument(
            '-o', '--output',
            type=str,
            default=None,
            metavar='PATH',
            help='Output directory (default: <input>/Results/)'
        )
        subparser.add_argument(
            '--json',
            type=str,
            default=None,
            metavar='PATH',
            help='Path to JSON config file with analysis parameters'
        )
        subparser.add_argument(
            '--num_workers',
            type=int,
            default=1,
            metavar='N',
            help='Number of CPU cores for parallel processing (default: 1)'
        )
        subparser.add_argument(
            '--no_morphology',
            action='store_true',
            help='Skip morphology analysis'
        )
        subparser.add_argument(
            '--no_color',
            action='store_true',
            help='Skip color analysis'
        )

    fruit_internal = subparsers.add_parser(
        'fruit_internal',
        help='Analyze internal fruit structure (locules, pericarp, symmetry)',
        formatter_class=RawDescriptionRichHelpFormatter,
    )
    _add_common_args(fruit_internal)

    fruit_external = subparsers.add_parser(
        'fruit_external',
        help='Analyze external fruit structure (morphology, color)',
        formatter_class=RawDescriptionRichHelpFormatter,
    )
    _add_common_args(fruit_external)

    subparsers.add_parser(
        'info',
        help='Print traitly and system metadata',
        formatter_class=RawDescriptionRichHelpFormatter,
    )
    return parser


# ============================================================================
# Helpers
# ============================================================================

def _validate_input(path_str: str) -> Path:
    """
    Validate that the input path exists and return it as a :class:`Path`.

    Prints an error message and calls ``sys.exit(1)`` if the path does
    not exist.

    Parameters
    ----------
    path_str : str
        Raw input path string from the CLI argument.

    Returns
    -------
    Path
        Validated :class:`~pathlib.Path` object.
    """
    path = Path(path_str)
    if not path.exists():
        print(f">> Error: Path does not exist: {path_str}")
        sys.exit(1)
    return path


def _validate_json(json_str: str) -> str:
    """
    Validate that the JSON config file exists if provided.

    Prints an error message and calls ``sys.exit(1)`` if ``json_str``
    is not ``None`` and the file does not exist.

    Parameters
    ----------
    json_str : str or None
        Path to the JSON config file, or ``None`` if not provided.

    Returns
    -------
    str or None
        The original ``json_str`` if valid, or ``None``.
    """
    if json_str is not None and not Path(json_str).exists():
        print(f">> Error: JSON config file does not exist: {json_str}")
        sys.exit(1)
    return json_str


# ============================================================================
# Analysis runners
# ============================================================================

def _run_analyzer(args: argparse.Namespace, analyzer_cls: type, name: str) -> None:
    """
    Run an analyzer on a single image or on a folder.

    Instantiates ``analyzer_cls`` with ``args.input`` and dispatches to
    ``analyze_folder`` when the input is a directory, or to
    ``process_single_file`` when it is a single image file. Prints an
    error and calls ``sys.exit(1)`` on failure.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed CLI arguments containing ``input``, ``output``, ``json``,
        ``num_workers``, ``no_morphology``, and ``no_color``.
    analyzer_cls : type
        Analyzer class to instantiate (``FruitInternalAnalyzer`` or
        ``FruitExternalAnalyzer``).
    name : str
        Class name used in error messages.
    """
    path = _validate_input(args.input)
    json_path = _validate_json(args.json)

    try:
        analyzer = analyzer_cls(str(path))
    except Exception as e:
        print(f">> Error initializing {name}: {e}")
        sys.exit(1)

    analyze_morphology = not args.no_morphology
    analyze_color = not args.no_color

    try:
        if path.is_dir():
            analyzer.analyze_folder(
                analyze_morphology=analyze_morphology,
                analyze_color=analyze_color,
                json_path=json_path,
                output_path=args.output,
                num_workers=args.num_workers,
                verbose=True,
            )
            return

        import json as _json
        config: dict = {}
        if json_path:
            with open(json_path, "r", encoding="utf-8") as f:
                config = _json.load(f) or {}

        analyzer.load_image(plot=False)
        _, _, err, n_fruits, _ = analyzer.process_single_file(
            config=config,
            json_path=None,
            analyze_morphology=analyze_morphology,
            analyze_color=analyze_color,
            save_image=True,
            output_path=args.output,
        )
        if err:
            print(f">> Error processing image: {err.get('status', 'Unknown error')}")
            sys.exit(1)
        print(f"Done. Fruits detected: {n_fruits}")

    except SystemExit:
        raise
    except Exception as e:
        print(f">> Error during {name} analysis: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

def run_internal(args: argparse.Namespace) -> None:
    """Run the internal fruit analysis pipeline from the CLI."""
    from traitly.fruit_phenotyping.internal_analysis import FruitInternalAnalyzer

    _run_analyzer(args, FruitInternalAnalyzer, "FruitInternalAnalyzer")

def run_external(args: argparse.Namespace) -> None:
    """Run the external fruit analysis pipeline from the CLI."""
    from traitly.fruit_phenotyping.external_analysis import FruitExternalAnalyzer

    _run_analyzer(args, FruitExternalAnalyzer, "FruitExternalAnalyzer")


# ============================================================================
# Entry point
# ============================================================================

def main() -> None:
    """
    Entry point for the ``traitly`` CLI command.

    Parses arguments via :func:`create_parser` and dispatches to
    :func:`run_internal` or :func:`run_external` based on the selected
    mode flag. Prints help and exits cleanly if neither flag is set.
    """
    parser = create_parser()
    args   = parser.parse_args()

    if args.command == 'fruit_internal':
        run_internal(args)
    elif args.command == 'fruit_external':
        run_external(args)
    elif args.command == 'info':
        for line in get_session_metadata():
            print(line)
        print("\nsystem:")
        for line in get_system_metadata():
            print(f"    {line}")
        print("\ndependencies:")
        for pkg, version in get_package_versions().items():
            print(f"    {pkg}: {version}")
    else:
        parser.print_help()
        sys.exit(0)

if __name__ == '__main__':
    main()
