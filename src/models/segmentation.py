"""PSPNet anatomical masks are independent of finding-specific attribution."""

from src.models.cxr import anatomy


class MedicalSegmentationEngine:
    def segment(self, image):
        return anatomy(image)
