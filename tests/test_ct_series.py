from io import BytesIO
from types import SimpleNamespace

import numpy as np
import pytest
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid

from src.ingestion.ct_series import load_ct_series


def make_slice(z, **changes):
    meta = FileMetaDataset()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset(None, {}, file_meta=meta, preamble=bytes(128))
    ds.SOPClassUID = CTImageStorage
    ds.SOPInstanceUID = generate_uid()
    ds.StudyInstanceUID = "1.2.3"
    ds.SeriesInstanceUID = "1.2.4"
    ds.FrameOfReferenceUID = "1.2.5"
    ds.Modality = "CT"
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.SamplesPerPixel = 1
    ds.BitsStored = ds.BitsAllocated = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 0
    ds.Rows = ds.Columns = 2
    ds.ImagePositionPatient = [0, 0, z]
    ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
    ds.PixelSpacing = [1, 1]
    ds.RescaleSlope = 2
    ds.RescaleIntercept = -1000
    ds.PixelData = np.full((2, 2), z, dtype="<u2").tobytes()
    for key, value in changes.items():
        setattr(ds, key, value)
    stream = BytesIO()
    ds.save_as(stream)
    return SimpleNamespace(size=stream.tell(), getvalue=stream.getvalue)


def test_ct_order_and_scaling():
    volume = load_ct_series([make_slice(3), make_slice(1), make_slice(2)])
    assert volume.shape == (3, 2, 2)
    assert volume[:, 0, 0].tolist() == [-998, -996, -994]


@pytest.mark.parametrize(
    "change",
    [
        {"SeriesInstanceUID": "1.2.9"},
        {"Modality": "DX"},
        {"BurnedInAnnotation": "YES"},
        {"ImageOrientationPatient": [0, 0, 1, 0, 1, 0]},
        {"PixelSpacing": [1, 2]},
        {"RescaleSlope": 0},
        {"NumberOfFrames": 2},
    ],
)
def test_reject_incompatible_ct(change):
    with pytest.raises(ValueError):
        load_ct_series([make_slice(1), make_slice(2, **change)])


@pytest.mark.parametrize("positions", [[1], [1, 1], [1, 2, 4]])
def test_reject_bad_stack(positions):
    with pytest.raises(ValueError):
        load_ct_series([make_slice(z) for z in positions])
