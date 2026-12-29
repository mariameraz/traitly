# traitly/cli.py

"""
Command-line interface for Traitly fruit phenotyping.

Usage
-----

    traitly batch -a FruitInternalAnalyzer -i images/
    traitly batch -a FruitExternalAnalyzer -i images/ --num-workers 4
    traitly batch -a ColorCorrection -i images/
    traitly info

"""

import argparse
import sys
from pathlib import Path
from rich_argparse import RawDescriptionRichHelpFormatter
from importlib import import_module

from traitly.utils.environment import get_session_metadata, get_package_versions, get_system_metadata


# Parser

def create_parser() -> argparse.ArgumentParser:
    """Build the Traitly command-line argument parser."""

    parser = argparse.ArgumentParser(
        prog="traitly",
        description=(
            "              . ݁₊ ⊹ . ݁ ⟡ ݁ Traitly ⟡ ݁. ⊹ ₊ . ݁\n"
            " Computer vision toolkit for high-throughput fruit phenotyping"),
        formatter_class=RawDescriptionRichHelpFormatter,
        epilog="\n".join([
            "Examples:",
            "",
            "  # Show available commands and options",
            "  traitly --help",
            "  traitly batch --help",
            "  traitly info --help",
            "",
            "  # Internal fruit analysis",
            "  traitly batch -a FruitInternalAnalyzer -i images/",
            "",
            "  # External fruit analysis with parallel processing",
            "  traitly batch -a FruitExternalAnalyzer -i images/ --num-workers 4",
            "",
            "  # Color correction",
            "  traitly batch -a ColorCorrection -i images/",
            "",
            "  # Run analysis with a JSON configuration file",
            "  traitly batch -a FruitExternalAnalyzer -i images/ --config params.json",
            "",
            "  # Display Traitly and system information",
            "  traitly info",
            "",
            "Documentation: https://traitly.readthedocs.io/",
            "GitHub: https://github.com/mariameraz/traitly",
        ])
    )

    subparsers = parser.add_subparsers(
        dest="command",
        required=True)

    # Batch processing
    batch = subparsers.add_parser(
        "batch",
        help="Run automated image processing",
        formatter_class=RawDescriptionRichHelpFormatter)

    batch.add_argument(
        "-a", "--analyzer",
        required=True,
        metavar="NAME",
        help="Analyzer class: FruitInternalAnalyzer, FruitExternalAnalyzer or ColorCorrection")

    _add_batch_args(batch)

    # System information
    subparsers.add_parser(
        "info",
        help="Print Traitly and system metadata",
        formatter_class=RawDescriptionRichHelpFormatter)

    # Legacy commands
    for command, analyzer in (
        ("fruit_internal", "FruitInternalAnalyzer"),
        ("fruit_external", "FruitExternalAnalyzer"),
    ):
        legacy = subparsers.add_parser(
            command,
            help="Deprecated (v0.4.0). Use traitly batch instead.",
            formatter_class=RawDescriptionRichHelpFormatter)

        legacy.set_defaults(analyzer=analyzer)
        _add_batch_args(legacy)

    return parser


def _get_analyzer(name: str) -> type:
    """Resolve an analyzer class by its name."""

    modules = ("traitly.fruit_phenotyping", "traitly.color_correction.color_correction")

    for module_name in modules:
        module = import_module(module_name)
        analyzer_cls = getattr(module, name, None)

        if (
            isinstance(analyzer_cls, type) and not name.startswith("_") and callable(
                getattr(analyzer_cls, "process_batch_image", None))):
            return analyzer_cls

    raise ValueError(f"Unknown or incompatible analyzer: {name}")

def _add_batch_args(parser):
    parser.add_argument(
        "-i", "--input",
        required=True,
        metavar="PATH",
        help="Path to image file or folder")

    parser.add_argument(
        "-o", "--output",
        default=None,
        metavar="PATH",
        help="Output directory")

    parser.add_argument(
        "--config", "--json",
        dest="config",
        default=None,
        metavar="PATH",
        help="Path to JSON configuration file")

    parser.add_argument(
        "--num-workers", "--num_cores",
        dest="num_workers",
        type=int,
        default=1,
        metavar="N",
        help="Maximum number of images processed simultaneously (default: 1)")

    parser.add_argument(
        "--no-save-images",
        action="store_true",
        help="Do not save processed images")

    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Disable progress messages")

    parser.add_argument(
        "--no-morphology", "--no_morphology",
        action="store_true",
        help="Skip fruit morphology analysis")

    parser.add_argument(
        "--no-color", "--no_color",
        action="store_true",
        help="Skip fruit color analysis")

def run_batch(args: argparse.Namespace) -> None:
    """Execute automated analysis through BatchAnalyzer."""

    from traitly.batch import BatchAnalyzer

    try:
        analyzer_cls = _get_analyzer(args.analyzer)

        analysis_options = {}

        if args.analyzer in ("FruitInternalAnalyzer", "FruitExternalAnalyzer"):
            if args.no_morphology and args.no_color:
                raise ValueError("At least one analysis must be enabled.")

            analysis_options = {"analyze_morphology": not args.no_morphology, "analyze_color": not args.no_color}

        elif args.no_morphology or args.no_color:
            raise ValueError(
                "Morphology and color analysis options are only available for fruit analyzers.")

        batch = BatchAnalyzer(
            path=args.input,
            analyzer_cls=analyzer_cls)

        batch.run(
            config=args.config,
            analysis_options=analysis_options,
            output_path=args.output,
            num_workers=args.num_workers,
            save_images=not args.no_save_images,
            verbose=not args.quiet)

        if Path(args.input).is_file() and batch.errors:
            raise RuntimeError(batch.errors[0]["status"])

    except Exception as e:
        print(f">> Error during analysis: {e}", file=sys.stderr)
        sys.exit(1)

# Entry point
def main() -> None:
    """Entry point for the Traitly CLI."""

    parser = create_parser()
    args = parser.parse_args()

    if args.command == "info":

        for line in get_session_metadata():
            print(line)

        print("\nsystem:")

        for line in get_system_metadata():
            print(f"    {line}")

        print("\ndependencies:")

        for pkg, version in get_package_versions().items():
            print(f"    {pkg}: {version}")
    else:
        if args.command != "batch":
            print(
                f">> Warning: '{args.command}' is deprecated (v0.4.0). "
                f"Use 'traitly batch -a {args.analyzer}' instead.",
                file=sys.stderr)

        run_batch(args)

if __name__ == '__main__':
    main()
