"""Restricted axial CT series reader for local display only."""

from io import BytesIO

import numpy as np
from pydicom import dcmread
from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, ImplicitVRLittleEndian


def load_ct_series(files):
    """Accept one aligned axial stack with explicit geometry and linear HU scaling."""
    if not 2 <= len(files) <= 512 or sum(f.size for f in files) > 300 * 1024**2:
        raise ValueError("Choose 2–512 slices totaling at most 300 MiB.")
    geometry = None
    positions = []
    for i, file in enumerate(files):
        ds = dcmread(BytesIO(file.getvalue()))
        if (
            ds.Modality != "CT"
            or ds.SOPClassUID != CTImageStorage
            or ds.file_meta.TransferSyntaxUID
            not in (ExplicitVRLittleEndian, ImplicitVRLittleEndian)
            or ds.get("NumberOfFrames", 1) != 1
            or ds.PhotometricInterpretation != "MONOCHROME2"
            or ds.SamplesPerPixel != 1
            or ds.BitsAllocated != 16
            or ds.get("RescaleType", "HU") != "HU"
            or ds.get("BurnedInAnnotation") == "YES"
            or "LOCALIZER" in ds.get("ImageType", [])
        ):
            raise ValueError(
                "Expected de-identified, uncompressed single-frame axial CT slices."
            )
        rows, cols = ds.Rows, ds.Columns
        if not (
            1 <= rows <= 1024
            and 1 <= cols <= 1024
            and rows * cols * len(files) <= 100_000_000
        ):
            raise ValueError("CT volume exceeds the display limits.")
        x, y, z = map(float, ds.ImagePositionPatient)
        dy, dx = map(float, ds.PixelSpacing)
        slope, intercept = float(ds.RescaleSlope), float(ds.RescaleIntercept)
        if (
            not np.allclose(ds.ImageOrientationPatient, [1, 0, 0, 0, 1, 0], atol=1e-5)
            or not np.isfinite([x, y, z, dy, dx, slope, intercept]).all()
            or not np.isclose(dx, dy)
            or dx <= 0
            or dy <= 0
            or slope <= 0
        ):
            raise ValueError(
                "Expected standard axial orientation, square pixels and valid scaling."
            )
        current = (
            ds.StudyInstanceUID,
            ds.SeriesInstanceUID,
            ds.FrameOfReferenceUID,
            rows,
            cols,
            x,
            y,
            dx,
            dy,
        )
        if geometry is None:
            geometry = current
            volume = np.empty((len(files), rows, cols), dtype=np.float32)
        if current != geometry or not all(current[:3]):
            raise ValueError("Choose one aligned CT series with consistent geometry.")
        positions.append(z)
        volume[i] = ds.pixel_array.astype(np.float32) * slope + intercept
        if not np.isfinite(volume[i]).all():
            raise ValueError("Invalid rescaled CT values.")
    order = np.argsort(positions)
    gaps = np.diff(np.array(positions)[order])
    if gaps.min() <= 0 or not np.allclose(gaps, gaps[0], atol=0.01):
        raise ValueError("Duplicate or irregularly spaced CT slices.")
    return volume[order]
