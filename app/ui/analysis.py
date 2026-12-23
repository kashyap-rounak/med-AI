import streamlit as st
from src.utils.image_utils import blend_heatmap_on_image, overlay_mask


def render_analysis_view(result, image):
    st.subheader(str(result["case_id"]))
    st.write(result["overall_summary"])
    items = result["findings"] + result["rejected_findings"]
    left, right = st.columns([1.1, 1])
    with left:
        label = st.selectbox("Finding", [f["finding"] for f in items])
        item = next(f for f in items if f["finding"] == label)
        view = st.radio(
            "Layer", ["Class activation", "Anatomy", "Original"], horizontal=True
        )
        if view == "Class activation":
            heat = item["heatmap"]
            shown = blend_heatmap_on_image(image, heat) if heat.any() else image
            caption = "Positive contributions to the selected class, scaled within this image. Coarse 7 × 7 map, no lesion boundary."
            if not heat.any():
                caption = "No positive activation for this label."
        elif view == "Anatomy":
            organ = st.selectbox("PSPNet mask", list(result["anatomy"]))
            shown = overlay_mask(image, result["anatomy"][organ])
            caption = f"{organ} • Anatomical segmentation only"
        else:
            shown, caption = image, "Input image"
        st.image(shown, caption=caption, use_container_width=True)
    with right:
        st.subheader(label)
        st.write(item["doctor_recommendation"])
        if item["reference"]:
            st.link_button(item["reference"]["title"], item["reference"]["url"])
            with st.expander("Optional Gemini literature summary"):
                st.caption(
                    "Sends the selected reference title and passage to Google. No image, patient ID or notes are sent. Requires a Gemini key."
                )
                if st.button("Summarize reference"):
                    from src.reasoning.rag import literature_brief

                    try:
                        summary, ref = literature_brief(label)
                        st.text(summary)
                        st.caption(
                            "AI-generated background only. Check the original source before use."
                        )
                    except ValueError as error:
                        st.warning(str(error))
                    except Exception:
                        st.warning(
                            "Gemini unavailable. The local reference remains available."
                        )
        if item["assertion"] in ("negated", "conflicting") and item["visual_support"]:
            st.warning("Image flag conflicts with the notes. Review both sources.")
        st.dataframe(
            [
                {
                    "Label": f["finding"],
                    "Score": f"{f['confidence']:.2%}",
                    "Cutoff": f"{f['threshold']:.2%}",
                    "Flag": "Review" if f["visual_support"] else "—",
                }
                for f in items
            ],
            hide_index=True,
        )
        st.caption(
            "Scores use validation-set Platt scaling. A low cutoff can trigger a review flag even at a low score. Below-threshold results cannot exclude disease."
        )
