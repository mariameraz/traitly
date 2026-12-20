import cv2
import matplotlib.pyplot as plt

from traitly.fruit_phenotyping.segmentation.contours import get_internal_pericarp_contour

def _fill_box(mask, x, y, w, h, expansion=0):
    x0, y0 = max(0, x - expansion), max(0, y - expansion)
    x1, y1 = x + w + expansion, y + h + expansion
    cv2.rectangle(mask, (x0, y0), (x1, y1), 255, -1)

def draw_detections(
    img_rgb,
    contours,
    fruit_locule_map,
    img_shape,
    contour_color=(0, 255, 0),
    contour_thickness=2,
    locule_color=(255, 0, 255),
    locule_thickness=2,
    pericarp_int_color=(93, 238, 255),
    pericarp_int_thickness=2,
    dilation_factor=None,
):
    """Create an annotated image copy with the detected fruits and their internal regions"""
    out = img_rgb.copy()

    for fruit_id, locule_ids in fruit_locule_map.items():
        cv2.drawContours(out, [contours[fruit_id]], -1, contour_color, contour_thickness)

        if not locule_ids: ## For external analysis will only draw the external fruit contour
            continue

        for loc_id in locule_ids:
            cv2.drawContours(out, [contours[loc_id]], -1, locule_color, locule_thickness)

        internal = get_internal_pericarp_contour(
            locules=locule_ids,
            contours=contours,
            fruit_id=fruit_id,
            img_shape=img_shape,
            dilation_factor=dilation_factor,
        )
        if internal is not None and len(internal) > 0:
            cv2.drawContours(out, [internal], -1, pericarp_int_color, pericarp_int_thickness)

    return out

def plot_reference_rois(
    img,
    ref_roi,
    plot_size=(5, 5),
    margin=5,
):
    """Plot every detected reference box cropped from the image.

    Subplots are stacked vertically for portrait images and laid out
    horizontally for landscape images.

    Parameters
    ----------
    img : numpy.ndarray
        BGR image to crop the reference boxes from.
    ref_roi : list of numpy.ndarray
        Reference contours, as stored in ``AnalysisWorkspace.ref_roi``.
    plot_size : tuple of int, default (5, 5)
        Size (width, height) of a single subplot, in inches.
    margin : int, default 5
        Extra pixels added around each bounding box.

    Returns
    -------
    None
    """
    if not ref_roi:
        return None

    h_img, w_img = img.shape[:2]
    n = len(ref_roi)

    if h_img > w_img:  # portrait
        nrows, ncols = n, 1
        figsize = (plot_size[0], plot_size[1] * n)
    else:
        nrows, ncols = 1, n
        figsize = plot_size

    plt.figure(figsize=figsize)

    for i, ref_contour in enumerate(ref_roi, 1):
        x, y, w, h = cv2.boundingRect(ref_contour)
        x1 = max(0, x - margin)
        y1 = max(0, y - margin)
        x2 = min(w_img, x + w + margin)
        y2 = min(h_img, y + h + margin)

        plt.subplot(nrows, ncols, i)
        plt.imshow(cv2.cvtColor(img[y1:y2, x1:x2], cv2.COLOR_BGR2RGB))
        plt.axis("off")
        plt.title(f"Ref {i}")

    plt.tight_layout()
    plt.show()
    return None
