"""Accept only single-frame grayscale chest radiographs."""

import io
import numpy as np
import pydicom


class DicomLoader:
    @staticmethod
    def load_from_bytes(dicom_bytes):
        ds = pydicom.dcmread(io.BytesIO(dicom_bytes))
        if (
            getattr(ds, "Modality", "") not in ("CR", "DX")
            or getattr(ds, "ViewPosition", "") not in ("", "AP", "PA")
            or getattr(ds, "BodyPartExamined", "CHEST") not in ("CHEST", "THORAX")
            or int(getattr(ds, "NumberOfFrames", 1)) != 1
            or ds.PhotometricInterpretation not in ("MONOCHROME1", "MONOCHROME2")
        ):
            raise ValueError(
                "Only single-frame frontal chest CR/DX images are supported"
            )
        pixels = ds.pixel_array.astype(np.float32)
        if pixels.ndim != 2 or not np.ptp(pixels):
            raise ValueError("Invalid radiograph")
        gray = ((pixels - pixels.min()) * 255 / np.ptp(pixels)).astype(np.uint8)
        if ds.PhotometricInterpretation == "MONOCHROME1":
            gray = 255 - gray
        return np.repeat(gray[:, :, None], 3, axis=2), {"Modality": ds.Modality}
