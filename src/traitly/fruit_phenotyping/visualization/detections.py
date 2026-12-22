import cv2
import matplotlib.pyplot as plt

from ..segmentation.contours import get_internal_pericarp_contour
from ..morphology.config import FruitConfig
from .annotations import annotate_all_fruits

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
    dilation_factor=None):
    """Create an annotated image copy with the detected fruits and their internal regions."""
    out = img_rgb.copy()

    config = FruitConfig(
        pericarp_ext_color=contour_color,
        pericarp_ext_thickness=contour_thickness,
        locule_color=locule_color,
        locule_thickness=locule_thickness,
        label_position='top')

    annotate_all_fruits(
        fruit_locule_map=fruit_locule_map,
        contours=contours,
        annotated_img=out,
        config=config,
        pericarp_int_color=pericarp_int_color,
        pericarp_int_thickness=pericarp_int_thickness,
        dilation_factor=dilation_factor,
        img_shape=img_shape)

    return out

def plot_detections(
    img_rgb,
    contours,
    fruit_locule_map,
    img_shape,
    plot_size=(5, 5),
    **drawing_options) -> None:
    """Display detected fruits and their internal regions."""

    img_drawn = draw_detections(img_rgb, contours, fruit_locule_map, img_shape, **drawing_options)

    fontsize = 6 + plot_size[0]

    plt.figure(figsize=plot_size)
    plt.imshow(img_drawn)
    plt.axis("off")
    plt.title(f"Fruits: {len(fruit_locule_map)}", fontsize=fontsize)
    plt.show()
