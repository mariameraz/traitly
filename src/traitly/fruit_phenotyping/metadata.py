from typing import Dict, Any
from dataclasses import dataclass

@dataclass(frozen=True)
class ImageMetadata:
    """Identification and dimensions of an analyzed image."""

    image_name: str
    label: str
    width_px: int
    height_px: int

    def to_dict(self) -> Dict[str, Any]:
        """Return image metadata as a flat dictionary."""
        return {
            'image_name': self.image_name,
            'label': self.label,
            'image_width_px': self.width_px,
            'image_height_px': self.height_px,
        }
