"""AlgoMetric: programming problem difficulty estimates."""

from pathlib import Path

import joblib
import streamlit as st

from difficulty import predict, text_fields

st.set_page_config(page_title="AlgoMetric - Problem Difficulty Predictor", layout="centered")


@st.cache_resource
def load_model():
    return joblib.load(Path(__file__).parent / "models" / "difficulty.joblib")


# https://leetcode.com/problems/combination-sum/
EXAMPLE = (
    """Given an array of distinct integers candidates and a target integer target, return a list of all unique combinations of candidates where the chosen numbers sum to target. You may return the combinations in any order.

The same number may be chosen from candidates an unlimited number of times. Two combinations are unique if the frequency of at least one of the chosen numbers is different.

The test cases are generated such that the number of unique combinations that sum up to target is less than 150 combinations for the given input.

Constraints:

1 <= candidates.length <= 30
2 <= candidates[i] <= 40
All elements of candidates are distinct.
1 <= target <= 40""",
    """Example 1: Input: candidates = [2,3,6,7], target = 7
Example 2: Input: candidates = [2,3,5], target = 8
Example 3: Input: candidates = [2], target = 1""",
    """Example 1: Output: [[2,2,3],[7]]
Example 2: Output: [[2,2,2,2],[2,3,3],[3,5]]
Example 3: Output: []

Explanation: 2 and 3 are candidates, and 2 + 2 + 3 = 7. Note that 2 can be used multiple times. 7 is a candidate, and 7 = 7. These are the only two combinations.""",
)


def fill_fields(values):
    for key, value in zip(("statement", "inputs", "outputs"), values):
        st.session_state[key] = value


def main():
    st.html("""
        <style>
        .stMainBlockContainer {
            padding-top: 4.75rem; /* Leave room for the Streamlit Cloud toolbar. */
        }
        .stMain :is(h1, p, textarea, button) {
            font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
        }
        .stMain h1 {
            font-size: 1.5rem;
            letter-spacing: -0.035em;
            padding: 0;
        }
        .stMain textarea {
            background: white;
            font-size: 0.95rem;
            line-height: 1.5;
        }
        .stMain [data-baseweb="textarea"], .stMain button {
            border-radius: 4px;
        }
        .stMain :is(label, button, summary) p {
            font-size: 0.875rem;
            font-weight: 500;
        }
        .st-key-predict button {
            min-height: 2.125rem;
            padding: 0.375rem 0.875rem;
            border: 1px solid #bfccda;
            border-radius: 6px;
            background: #eff4f9;
            color: #1e344c;
        }
        .st-key-predict button:hover {
            background: #e2ebf4;
            border-color: #869db6;
        }
        .st-key-predict button:active { background: #d5e2ef; }
        .st-key-predict button:focus-visible {
            outline: 2px solid #365f88;
            outline-offset: 3px;
        }
        .stMain details { border: 0; }
        .stMain details summary { padding: 0; color: #515967; }
        .stMain details [data-testid="stExpanderDetails"] { padding: 0.5rem 0 0; }
        </style>
    """)
    with st.container(horizontal=True, vertical_alignment="center", gap="small"):
        st.title("AlgoMetric", anchor=False, width="stretch")
        st.button("Try example", type="tertiary", on_click=fill_fields, args=(EXAMPLE,))
        if any(st.session_state.get(k) for k in ("statement", "inputs", "outputs")):
            st.button("Clear", type="tertiary", on_click=fill_fields, args=(("", "", ""),))

    statement = st.text_area(
        "Problem statement", key="statement", height=230,
        placeholder="Paste the problem statement", label_visibility="collapsed",
    )
    has_examples = bool(st.session_state.get("inputs") or st.session_state.get("outputs"))
    with st.expander("Sample input and output", expanded=has_examples):
        left, right = st.columns(2)
        inputs = left.text_area("Input", key="inputs", height=155, placeholder="Optional")
        outputs = right.text_area("Output", key="outputs", height=155, placeholder="Optional")

    submitted = st.button("Predict difficulty", key="predict", type="primary")
    if not submitted:
        return
    if not statement.strip():
        st.warning("Enter a problem statement first.")
        return

    try:
        with st.spinner("Estimating difficulty…"):
            labels, scores = predict(load_model(), [text_fields(statement, inputs, outputs)])
    except Exception as error:
        st.error(f"Could not estimate difficulty. {error}")
        return

    st.markdown(f"**{labels[0].capitalize()}** · {scores[0]:.1f}/10")


if __name__ == "__main__":
    main()
