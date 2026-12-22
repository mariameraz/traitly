import cv2
import matplotlib.pyplot as plt

from ..morphology.config import FruitConfig
from ..visualization.annotations import annotate_all_fruits

def _fill_box(mask, x, y, w, h, expansion=0):
    x0, y0 = max(0, x - expansion), max(0, y - expansion)
    x1, y1 = x + w + expansion, y + h + expansion
    cv2.rectangle(mask, (x0, y0), (x1, y1), 255, -1)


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
