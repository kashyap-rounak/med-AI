"""Local MedSight research dashboard."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st
from pydicom.errors import InvalidDicomError

from app.ui.analysis import render_analysis_view
from app.ui.evaluation_view import render_evaluation_view
from app.ui.home import render_home
from app.ui.report import render_report_view
from app.ui.safety_dashboard import render_safety_dashboard
from src.ingestion.image_loader import ImageLoader
from src.ingestion.sample import sample
from src.models.grounding import benchmark_warnings
from src.reasoning.multimodal_reasoner import MultimodalReasoner

st.set_page_config(page_title="MedSight AI | Chest X-ray research", layout="wide")


@st.cache_resource
def get_reasoner():
    return MultimodalReasoner()


def clear():
    st.session_state.pop("case", None)
    st.session_state.pop("volume", None)


with st.sidebar:
    st.title("MedSight AI")
    st.caption("LOCAL INFERENCE  /  RESEARCH ONLY")
    source = st.selectbox(
        "Image source",
        [
            "ChestMNIST validation sample",
            "Upload frontal X-ray",
            "Synthetic CT viewer",
            "DICOM CT viewer",
        ],
        on_change=clear,
    )
    if source.endswith("CT viewer"):
        from src.preprocessing.ct_preprocess import (
            generate_synthetic_ct_volume,
            get_axial_slice,
        )

        if source == "DICOM CT viewer":
            slices = st.file_uploader(
                "De-identified axial CT series",
                type=["dcm", "dicom"],
                accept_multiple_files=True,
                on_change=clear,
            )
    elif source.startswith("Upload"):
        upload = st.file_uploader(
            "De-identified PNG, JPEG or DICOM",
            type=["png", "jpg", "jpeg", "dcm", "dicom"],
            on_change=clear,
        )
        case_id = st.text_input("Anonymous case ID", "LOCAL", on_change=clear)
    else:
        index = st.selectbox(
            "Example",
            range(8),
            format_func=lambda x: f"Validation image {x + 1}",
            on_change=clear,
        )
        case_id = f"ChestMNIST-val-{index}"
    if not source.endswith("CT viewer"):
        notes = st.text_area(
            "Optional notes for assertion matching",
            on_change=clear,
            placeholder="Example — No pleural effusion.",
        )
        run = st.button("Analyze Case", type="primary", use_container_width=True)
        st.button("Clear results", on_click=clear)
        st.caption("Notes stay local. Model scores depend only on the image.")
        if run:
            clear()
            try:
                if source.startswith("Upload"):
                    if upload is None:
                        raise ValueError("Choose a frontal radiograph.")
                    image, _ = ImageLoader.load_from_bytes(
                        upload.getvalue(), upload.name
                    )
                else:
                    image = sample(index)
                with st.spinner("Running DenseNet and PSPNet on CPU…"):
                    result = get_reasoner().analyze_case(
                        image, notes, {"patient_id": case_id}
                    )
                    st.session_state.case = (image, result)
            except (
                ValueError,
                OSError,
                RuntimeError,
                AttributeError,
                InvalidDicomError,
            ) as error:
                st.error(str(error))
if source.endswith("CT viewer"):
    st.title(source)
    st.info("Display only. X-ray models are disabled for CT.")
    if source == "DICOM CT viewer" and "volume" not in st.session_state:
        from src.ingestion.ct_series import load_ct_series

        st.caption(
            "Choose one uncompressed, evenly spaced axial series with square pixels. Remove identifiers from metadata and pixels before uploading."
        )
        if not slices:
            st.stop()
        try:
            st.session_state.volume = load_ct_series(slices)
        except (
            InvalidDicomError,
            ValueError,
            OSError,
            AttributeError,
            TypeError,
            RuntimeError,
            OverflowError,
        ):
            st.error(
                "Unable to display this series. Check slice count, spacing, orientation and encoding."
            )
            st.stop()
    if "volume" not in st.session_state:
        st.session_state.volume = generate_synthetic_ct_volume(
            num_slices=32, height=256, width=256
        )
    depth = len(st.session_state.volume)
    st.image(
        get_axial_slice(
            st.session_state.volume,
            st.slider("Slice", 1, depth, depth // 2 + 1) - 1,
            st.selectbox("Window", ["lung", "bone", "mediastinum", "soft_tissue"]),
        )
    )
    st.stop()

st.title("Chest X-ray review")
st.caption("Research prototype • Frontal radiographs only • No clinical validation")
try:
    warning = benchmark_warnings()
    if warning:
        st.warning(warning + " Do not use this system to rule out disease.")
except (OSError, ValueError, KeyError):
    st.error("Calibration unavailable. Run python -m scripts.evaluate.")
    st.stop()
image, result = st.session_state.get("case", (None, None))
review, report, audit, evaluation = st.tabs(
    ["Image review", "Report", "Evidence trace", "Evaluation"]
)
with review:
    if result:
        render_analysis_view(result, image)
    else:
        render_home()
with report:
    render_report_view(result)
with audit:
    render_safety_dashboard(result)
with evaluation:
    render_evaluation_view()
