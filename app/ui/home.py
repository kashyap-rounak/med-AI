import streamlit as st


def render_home():
    st.subheader("Start with an example or upload a de-identified image")
    st.write(
        "Choose an image in the sidebar and select **Analyze Case**. The first run loads two local models."
    )
    st.info(
        "The seven review thresholds were fitted on a small ChestMNIST validation sample. Results may change on images from other sources."
    )
    st.markdown(
        "**Image review** shows positive class activation maps and separate lung and heart masks. "
        "**Evidence trace** compares explicit note mentions with model flags. "
        "**Evaluation** shows the held-out test results and sample sizes."
    )
