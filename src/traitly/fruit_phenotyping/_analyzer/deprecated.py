"""
Compatibility helpers for deprecated fruit analyzer methods.
"""

from .references import resolve_label, resolve_scale

def legacy_setup_measurements(
    analyzer,
    *,
    plot=False,
    font_size=3,
    confidence=0.6,
    detect_label=False,
    verbose=True,
    plot_size=(5, 5),
    language_label=None,
    width_cm=None,
    length_cm=None,
    diameter_cm=None,
    gpu=False,
    skip_qr=False,
    skip_yolo=False) -> None:
    """Execute the legacy measurement setup workflow."""

    if analyzer.workspace.img is None:
        raise ValueError("No image loaded. Run load_img() first.")

    # Label detection
    analyzer.label_text = resolve_label(
        workspace=analyzer.workspace,
        detect_text=detect_label,
        languages=language_label,
        gpu=gpu,
        skip_qr=skip_qr,
        known_text=analyzer.label_text,
        verbose=verbose,
        deprecated=True,
    )

    # Spatial calibration
    analyzer.px_per_cm, analyzer._img_copy = resolve_scale(
        workspace=analyzer.workspace,
        width_cm=width_cm,
        length_cm=length_cm,
        diameter_cm=diameter_cm,
        fixed_px_per_cm=None,
        skip_yolo=skip_yolo,
        confidence=confidence,
        font_size=font_size,
        verbose=verbose,
        plot=plot,
        plot_size=plot_size)
