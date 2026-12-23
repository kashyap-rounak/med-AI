import json
from math import isfinite

import streamlit as st
from scipy.stats import binomtest

from src.models.cxr import FILES, PROFILE
from src.models.grounding import profile


def interval(rate, count):
    if not count:
        return "Unavailable"
    ci = binomtest(round(rate * count), count).proportion_ci(method="wilson")
    return f"{ci.low:.1%}–{ci.high:.1%}"


def lung_metrics(path):
    data = json.loads(path.read_text())
    if (
        data["weights"] != list(FILES.values())[1]
        or data["images"] != 138
        or data["resolution"] != 512
        or data["target"] != "Combined lungs"
    ):
        raise ValueError("Incompatible lung benchmark")
    for key in ("dice", "iou"):
        low, high = data[key]["ci95"]
        mean = data[key]["mean"]
        if (
            not all(isfinite(x) for x in (low, mean, high))
            or not 0 <= low <= mean <= high <= 1
        ):
            raise ValueError("Invalid overlap statistics")
    return data


def render_lung_metrics():
    st.subheader("Montgomery • Combined lung masks")
    try:
        data = lung_metrics(PROFILE.with_name("lung_metrics.json"))
    except (OSError, ValueError, KeyError, TypeError):
        st.warning(
            "Lung results unavailable. Run python -m scripts.montgomery and python -m scripts.evaluate_lungs."
        )
        return
    st.write(
        "PSPNet predictions compared with manual lung outlines on 138 external radiographs at 512 × 512. Higher overlap is better."
    )
    for column, key, title in zip(
        st.columns(2), ("dice", "iou"), ("Mean Dice", "Mean IoU")
    ):
        low, high = data[key]["ci95"]
        column.metric(title, f"{data[key]['mean']:.3f}")
        column.caption(f"95% bootstrap interval {low:.3f}–{high:.3f}")
    st.caption(
        "Intervals resample images. Combining both lungs leaves side errors undetected. Heart masks and lesion localization remain unevaluated."
    )
    st.markdown(
        "[Montgomery dataset paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC4256233/)"
    )


def render_evaluation_view():
    st.subheader("ChestMNIST 224 • Held-out test")
    try:
        data = profile()
    except (OSError, ValueError):
        st.warning("Calibration unavailable. Run python -m scripts.evaluate.")
        return
    st.write(
        f"First {data['validation']:,} validation images for Platt scaling and F1 cutoffs. First {data['test']:,} test images for evaluation. No identical decoded images across samples."
    )
    st.dataframe(
        [
            {
                "Label": name,
                "Val +": r["validation_positive"],
                "Test +": r["test_positive"],
                "AUROC": r["auc"],
                "AP": r["average_precision"],
                "Sensitivity": r["sensitivity"],
                "Sensitivity 95% CI": interval(r["sensitivity"], r["test_positive"]),
                "Specificity": r["specificity"],
                "Specificity 95% CI": interval(
                    r["specificity"], data["test"] - r["test_positive"]
                ),
                "Raw Brier": r["brier_raw"],
                "Scaled Brier": r["brier"],
            }
            for name, r in data["labels"].items()
        ],
        hide_index=True,
    )
    st.caption(
        "Higher AUROC and average precision (AP) are better. Lower Brier scores are better. Small positive counts limit precision. Patient IDs are unavailable for independent overlap checks."
    )
    st.info(
        "Wilson 95% intervals assume independent images. This classification benchmark does not evaluate attribution, assertion matching or clinical outcomes."
    )
    st.markdown(
        "[ChestMNIST mirror](https://huggingface.co/datasets/danjacobellis/chestmnist_224) · [Model documentation](https://mlmed.org/torchxrayvision/models.html)"
    )
    render_lung_metrics()
