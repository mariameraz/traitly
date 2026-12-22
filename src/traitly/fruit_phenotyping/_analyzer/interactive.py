"""Interactive tools for fruit image analysis."""

from traitly.fruit_phenotyping.segmentation.mask import interactive_mask_editor

def edit_workspace_mask(workspace, verbose: bool = True) -> None:
    """Interactively edit the active segmentation mask."""

    if workspace.mask_locules is not None:
        workspace.mask_locules = interactive_mask_editor(
            workspace.mask_locules, original_img=workspace.img, verbose=verbose)
    elif workspace.mask_fruit is not None:
        workspace.mask_fruit = interactive_mask_editor(
            workspace.mask_fruit, original_img=workspace.img, verbose=verbose)
    else:
        raise ValueError(
            "No mask found. Run generate_fruit_mask() and optionally, generate_locule_mask() first.")
