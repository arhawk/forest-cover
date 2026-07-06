from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from forest_cover_demo.pipeline import (
    DEFAULT_DATASET,
    DEFAULT_MODEL_PATH,
    dataset_overview,
    load_dataset_file,
    load_or_train_pipeline,
    make_presets,
)


CLASS_INFO = {
    "Spruce/Fir": "Cool, high-elevation conifer forests.",
    "Lodgepole Pine": "The dominant class in the dataset, often mid-to-high elevation.",
    "Ponderosa Pine": "Warmer, lower-elevation pine forests.",
    "Douglas-fir": "Mixed terrain and transitional forest zones.",
    "Krummholz": "Harsh alpine environments near treeline.",
    "Aspen": "Moist, disturbance-friendly broadleaf stands.",
    "Cottonwood/Willow": "Riparian zones near water and lower elevations.",
}

APP_STYLE = """
<style>
.block-container { padding-top: 1.2rem; padding-bottom: 2rem; }
body {
  background: radial-gradient(circle at top left, rgba(11, 73, 47, 0.18), transparent 28%),
              linear-gradient(180deg, #f6f3eb 0%, #f0e8d9 100%);
}
.hero {
  background: linear-gradient(135deg, rgba(8, 44, 28, 0.98), rgba(18, 72, 48, 0.94));
  color: #f6efe1;
  border-radius: 24px;
  padding: 1.2rem 1.5rem;
  border: 1px solid rgba(255,255,255,0.12);
  box-shadow: 0 24px 60px rgba(0,0,0,0.18);
}
.hero h1 { margin: 0; font-size: 2.2rem; letter-spacing: -0.03em; }
.hero p { margin: 0.35rem 0 0 0; opacity: 0.88; }
.panel {
  background: rgba(255,255,255,0.70);
  border: 1px solid rgba(32, 58, 42, 0.12);
  border-radius: 20px;
  padding: 1rem 1rem 0.2rem 1rem;
  box-shadow: 0 16px 40px rgba(33, 33, 33, 0.06);
}
.metric-card {
  background: rgba(15, 49, 33, 0.96);
  color: #f4eddc;
  border-radius: 16px;
  padding: 0.9rem 1rem;
  border: 1px solid rgba(255,255,255,0.08);
}
.muted { color: rgba(15, 31, 21, 0.72); }
</style>
"""


@st.cache_data(show_spinner=False)
def load_dataset(dataset_path: str):
    return load_dataset_file(dataset_path)


@st.cache_resource(show_spinner=False)
def load_pipeline(model_path: str, dataset_path: str, backend: str, retrain: bool):
    return load_or_train_pipeline(
        model_path=model_path,
        dataset_path=dataset_path,
        backend=backend,
        force_retrain=retrain,
    )


def _build_payload(schema, numeric_values, soil_type, wilderness_area):
    payload = {name: 0.0 for name in schema.feature_names}
    payload.update(numeric_values)
    for soil in [name for name in schema.feature_names if name.startswith("Soil_Type")]:
        payload[soil] = 1.0 if soil == soil_type else 0.0
    for area in [name for name in schema.feature_names if name in {"Neota", "Rawah", "Comanche Peak", "Cache la Poudre"}]:
        payload[area] = 1.0 if area == wilderness_area else 0.0
    return payload


def _render_probability_rows(probabilities):
    for class_name, probability in probabilities:
        st.markdown(
            f"""
            <div style="margin-bottom: 0.55rem;">
              <div style="display:flex; justify-content:space-between; font-size:0.95rem; margin-bottom:0.18rem;">
                <span><strong>{class_name}</strong></span>
                <span>{probability:.1%}</span>
              </div>
              <div style="height:10px; border-radius:999px; background:rgba(23,58,40,0.12); overflow:hidden;">
                <div style="width:{probability * 100:.1f}%; height:10px; border-radius:999px; background:linear-gradient(90deg, #c49b3f, #3b7a57);"></div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def main() -> None:
    st.set_page_config(page_title="Forest Cover Demo", page_icon="🌲", layout="wide")
    st.markdown(APP_STYLE, unsafe_allow_html=True)

    dataset_path = st.sidebar.text_input("Dataset", value=str(DEFAULT_DATASET))
    model_path = st.sidebar.text_input("Model artifact", value=str(DEFAULT_MODEL_PATH))
    backend = st.sidebar.selectbox("Backend", ["auto", "xgboost", "rf", "prototype"], index=0)
    retrain = st.sidebar.checkbox("Force retrain", value=False)

    dataset = load_dataset(dataset_path)
    pipeline = load_pipeline(model_path, dataset_path, backend, retrain)
    presets = make_presets(dataset_path)
    preset_map = {preset.key: preset for preset in presets}

    st.markdown(
        """
        <div class="hero">
          <h1>Forest Cover Predictor</h1>
          <p>Predict the forest cover type from terrain, soil, and wilderness features. Built for fast interview demos.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.write("")

    overview = dataset_overview(dataset)
    left, middle, right = st.columns(3)
    left.markdown(f"<div class='metric-card'><div>Rows</div><h2>{overview['rows']:,}</h2></div>", unsafe_allow_html=True)
    middle.markdown(f"<div class='metric-card'><div>Features</div><h2>{overview['feature_count']}</h2></div>", unsafe_allow_html=True)
    right.markdown(f"<div class='metric-card'><div>Backend</div><h2>{pipeline.backend_name}</h2></div>", unsafe_allow_html=True)

    st.write("")
    main_col, side_col = st.columns([1.15, 0.85], gap="large")

    preset_labels = ["custom"] + [preset.key for preset in presets]
    if "preset_key" not in st.session_state:
        st.session_state.preset_key = preset_labels[1] if len(preset_labels) > 1 else "custom"

    with st.sidebar:
        st.header("Preset cases")
        st.session_state.preset_key = st.selectbox("Scenario", preset_labels, index=preset_labels.index(st.session_state.preset_key) if st.session_state.preset_key in preset_labels else 0)
        st.caption("Use a preset to quickly demo a realistic forest profile.")

    selected_preset = preset_map.get(st.session_state.preset_key)

    numeric_names = list(dataset.schema.numeric_features)
    soil_names = [name for name in dataset.schema.feature_names if name.startswith("Soil_Type")]
    wilderness_names = [name for name in dataset.schema.feature_names if name in {"Neota", "Rawah", "Comanche Peak", "Cache la Poudre"}]

    with main_col:
        st.markdown("<div class='panel'>", unsafe_allow_html=True)
        st.subheader("Input terrain")
        st.caption("Enter the environment profile. The soil and wilderness fields are treated as one-hot selections in the model.")

        with st.form("forest-cover-form"):
            form_left, form_right = st.columns(2)
            numeric_values: dict[str, float] = {}
            for index, name in enumerate(numeric_names):
                default = selected_preset.features.get(name, dataset.records[0].features.get(name, 0.0)) if selected_preset else dataset.records[0].features.get(name, 0.0)
                min_value = pipeline.vectorizer.feature_min.get(name, 0.0)
                max_value = pipeline.vectorizer.feature_max.get(name, max(default, 1.0))
                column = form_left if index % 2 == 0 else form_right
                numeric_values[name] = column.number_input(
                    name.replace("_", " "),
                    min_value=float(min_value),
                    max_value=float(max_value if max_value > min_value else min_value + 1.0),
                    value=float(default),
                    step=1.0,
                )

            input_col1, input_col2 = st.columns(2)
            default_soil = next((name for name in soil_names if selected_preset and selected_preset.features.get(name, 0.0) > 0.5), soil_names[0] if soil_names else "")
            default_wilderness = next((name for name in wilderness_names if selected_preset and selected_preset.features.get(name, 0.0) > 0.5), wilderness_names[0] if wilderness_names else "")
            soil_type = input_col1.selectbox("Soil type", soil_names, index=soil_names.index(default_soil) if default_soil in soil_names else 0)
            wilderness_area = input_col2.selectbox("Wilderness area", wilderness_names, index=wilderness_names.index(default_wilderness) if default_wilderness in wilderness_names else 0)

            submitted = st.form_submit_button("Predict forest cover", use_container_width=True)

        st.markdown("</div>", unsafe_allow_html=True)

    with side_col:
        st.markdown("<div class='panel'>", unsafe_allow_html=True)
        st.subheader("Dataset story")
        st.write("Most common classes:")
        for label, count in overview["classes"]:
            st.write(f"- {label}: {count:,}")
        st.write("")
        if pipeline.feature_importance:
            st.write("Top signals from the current model:")
            for name, score in pipeline.top_features(limit=6):
                st.write(f"- {name}: {score:.3f}")
        st.markdown("</div>", unsafe_allow_html=True)

    if submitted:
        payload = _build_payload(dataset.schema, numeric_values, soil_type, wilderness_area)
        label, probabilities = pipeline.predict_features(payload)
        top_prob = probabilities[0][1]
        st.write("")
        result_col, insight_col = st.columns([0.95, 1.05], gap="large")
        with result_col:
            st.markdown(
                f"""
                <div class="panel">
                  <div class="metric-card" style="margin-bottom: 1rem;">
                    <div>Predicted cover</div>
                    <h2 style="margin:0.2rem 0 0 0;">{label}</h2>
                    <p style="margin:0.3rem 0 0 0;">{CLASS_INFO.get(label, "Forest cover prediction")}</p>
                  </div>
                  <div class="metric-card" style="background:rgba(59,122,87,0.98);">
                    <div>Confidence</div>
                    <h2 style="margin:0.2rem 0 0 0;">{top_prob:.1%}</h2>
                    <p style="margin:0.3rem 0 0 0;">Top-1 probability from the selected backend.</p>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with insight_col:
            st.markdown("<div class='panel'>", unsafe_allow_html=True)
            st.subheader("Top class probabilities")
            _render_probability_rows(probabilities[:5])
            st.markdown("</div>", unsafe_allow_html=True)

        st.write("")
        st.markdown("<div class='panel'>", unsafe_allow_html=True)
        st.subheader("Feature importance")
        top_features = pipeline.top_features(limit=12)
        for name, score in top_features:
            st.write(f"{name}: {score:.3f}")
        st.markdown("</div>", unsafe_allow_html=True)

    st.write("")
    with st.expander("How the demo works", expanded=False):
        st.markdown(
            """
            - The app reads the cleaned Forest Cover CSV.
            - It trains or reloads a saved model artifact.
            - The web form converts your selections into the same feature vector used by the CLI.
            - If the optional ML stack is installed, the pipeline can use XGBoost or Random Forest.
            - Otherwise it falls back to a pure-Python centroid classifier so the repo still works.
            """
        )


if __name__ == "__main__":
    main()
