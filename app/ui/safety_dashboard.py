import streamlit as st
from src.reporting.evidence_report import EvidenceReport


def render_safety_dashboard(result):
    st.subheader("How review flags were assigned")
    st.write(
        "Only the calibrated image score can trigger a flag. Notes and references are separate context. Assertion rules can miss complex sentences."
    )
    if result:
        st.dataframe(
            EvidenceReport.generate_evidence_chain_table(
                result["findings"] + result["rejected_findings"]
            ),
            hide_index=True,
        )
