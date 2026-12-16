from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st


BATADAL_REPORTS = (
    Path.home() / "github_docker" / "hai-ics-anomaly-check" / "reports"
)
HAI_REPORTS = (
    Path.home() / "github_docker" / "hai-ics-anomaly" / "reports"
)


st.set_page_config(
    page_title="Industrial Anomaly Detection",
    page_icon="💧",
    layout="wide",
)


st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(145deg, #f4f8fb, #eaf3f6);
    }
    .hero {
        padding: 1.7rem 2rem;
        margin-bottom: 1.2rem;
        border-radius: 22px;
        color: white;
        background: linear-gradient(120deg, #073b4c, #087e8b, #19a7a0);
        box-shadow: 0 12px 30px rgba(7, 59, 76, .17);
    }
    .hero h1 {
        color: white;
        margin: 0 0 .35rem 0;
    }
    .hero p {
        color: #e4fbff;
        margin: 0;
        font-size: 1.05rem;
    }
    div[data-testid="stMetric"] {
        background: white;
        border: 1px solid #e5edf2;
        border-radius: 16px;
        padding: 1rem;
        box-shadow: 0 5px 18px rgba(25, 50, 70, .05);
    }
    .note {
        padding: 1rem 1.2rem;
        border-left: 5px solid #159a9c;
        border-radius: 10px;
        background: #e6f7f6;
        margin: .8rem 0 1rem 0;
    }
    .warning {
        padding: 1rem 1.2rem;
        border-left: 5px solid #e0a03c;
        border-radius: 10px;
        background: #fff5e3;
        margin: .8rem 0 1rem 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_csv(folder: Path, filename: str) -> pd.DataFrame | None:
    """Load a report CSV if it exists and can be read."""
    path = folder / filename
    if not path.is_file():
        return None

    try:
        return pd.read_csv(path)
    except (OSError, pd.errors.ParserError, UnicodeDecodeError) as exc:
        st.warning(f"Could not read `{path}`: {exc}")
        return None


def model_row(
    frame: pd.DataFrame | None,
    method: str,
) -> pd.Series | None:
    """Return one model's row from a report."""
    if frame is None or "method" not in frame.columns:
        return None

    matches = frame[
        frame["method"].astype(str).str.lower() == method.lower()
    ]
    return None if matches.empty else matches.iloc[0]


def numeric_value(
    row: pd.Series | None,
    column: str,
    default: float = 0.0,
) -> float:
    """Read a numeric report value, using a fallback if unavailable."""
    if row is None or column not in row.index:
        return float(default)

    value = pd.to_numeric(row[column], errors="coerce")
    return float(default if pd.isna(value) else value)


def show_missing(folder: Path, filename: str) -> None:
    st.info(
        f"`{folder / filename}` was not found. "
        "Run the corresponding project script to generate this report."
    )


def prepare_chart_data(
    frame: pd.DataFrame,
    value_columns: list[str],
) -> pd.DataFrame:
    """Melt model results into chart-ready rows, retaining test-file labels."""
    id_columns = ["method"]

    if "test_file" in frame.columns:
        id_columns.insert(0, "test_file")
    else:
        frame = frame.copy()
        frame["test_file"] = "BATADAL"
        id_columns.insert(0, "test_file")

    chart_data = frame[id_columns + value_columns].melt(
        id_vars=id_columns,
        value_vars=value_columns,
        var_name="measure",
        value_name="value",
    )
    chart_data["value"] = pd.to_numeric(
        chart_data["value"],
        errors="coerce",
    )
    return chart_data.dropna(subset=["value"])


def show_record_count_chart(
    frame: pd.DataFrame,
    title: str,
) -> None:
    """Show confusion counts as grouped bars, with separate test-set panels."""
    required = {"method", "tp", "fp", "fn", "tn"}
    if not required.issubset(frame.columns):
        st.info("This report does not contain all four record-count fields.")
        return

    chart_data = prepare_chart_data(
        frame,
        ["tp", "fp", "fn", "tn"],
    )
    outcome_labels = {
        "tp": "Attack records alarmed (TP)",
        "fn": "Attack records missed (FN)",
        "fp": "Normal records alarmed (FP)",
        "tn": "Normal records not alarmed (TN)",
    }
    chart_data["measure"] = chart_data["measure"].map(outcome_labels)

    chart = (
        alt.Chart(chart_data)
        .mark_bar()
        .encode(
            x=alt.X("method:N", title="Detector"),
            xOffset=alt.XOffset("measure:N"),
            y=alt.Y(
                "value:Q",
                title="Number of records",
                stack=None,
            ),
            color=alt.Color("measure:N", title="Record outcome"),
            tooltip=[
                alt.Tooltip("test_file:N", title="Test set"),
                alt.Tooltip("method:N", title="Detector"),
                alt.Tooltip("measure:N", title="Outcome"),
                alt.Tooltip("value:Q", title="Records", format=","),
            ],
        )
        .properties(height=280)
        .facet(
            column=alt.Column(
                "test_file:N",
                title="Dataset / test file",
                header=alt.Header(labelOrient="bottom"),
            )
        )
        .resolve_scale(y="shared")
    )

    st.subheader(title)
    st.altair_chart(chart, use_container_width=True)
    st.caption(
        "Bars are grouped, not stacked. TP/FN are attack-labeled records; "
        "FP/TN are normal-labeled records."
    )


def show_detection_score_chart(
    frame: pd.DataFrame,
    title: str = "Detection scores",
) -> None:
    """Show precision, recall, and F1 in separate 0-to-1 panels."""
    required = {"method", "precision", "recall", "f1"}
    if not required.issubset(frame.columns):
        st.info("This report does not contain precision, recall, and F1.")
        return

    metrics = ["precision", "recall", "f1"]
    chart_data = prepare_chart_data(frame, metrics)
    chart_data["measure"] = pd.Categorical(
        chart_data["measure"],
        categories=metrics,
        ordered=True,
    )

    chart = (
        alt.Chart(chart_data)
        .mark_bar()
        .encode(
            x=alt.X("method:N", title="Detector"),
            xOffset=alt.XOffset("test_file:N"),
            y=alt.Y(
                "value:Q",
                title="Score",
                scale=alt.Scale(domain=[0, 1]),
                axis=alt.Axis(format=".0%"),
            ),
            color=alt.Color("test_file:N", title="Test set"),
            tooltip=[
                alt.Tooltip("measure:N", title="Metric"),
                alt.Tooltip("test_file:N", title="Test set"),
                alt.Tooltip("method:N", title="Detector"),
                alt.Tooltip("value:Q", title="Score", format=".1%"),
            ],
        )
        .properties(height=240)
        .facet(
            column=alt.Column(
                "measure:N",
                title=None,
                sort=metrics,
                header=alt.Header(labelOrient="bottom"),
            )
        )
        .resolve_scale(y="shared")
    )

    st.subheader(title)
    st.altair_chart(chart, use_container_width=True)
    st.caption(
        "Precision, recall, and F1 are separate measures, shown in separate "
        "panels. Their values are not added together."
    )


def show_alarm_hours_chart(frame: pd.DataFrame) -> None:
    required = {
        "method",
        "normal_alarmed_hours",
        "total_test_alarmed_hours",
    }
    if not required.issubset(frame.columns):
        return

    hours = frame[[
        "method",
        "normal_alarmed_hours",
        "total_test_alarmed_hours",
    ]].copy()

    hours = hours.melt(
        id_vars=["method"],
        value_vars=[
            "normal_alarmed_hours",
            "total_test_alarmed_hours",
        ],
        var_name="period",
        value_name="hours",
    )
    hours["hours"] = pd.to_numeric(hours["hours"], errors="coerce")
    hours["period"] = hours["period"].map({
        "normal_alarmed_hours": "On normal-labeled records",
        "total_test_alarmed_hours": "Across the full test stream",
    })

    chart = (
        alt.Chart(hours)
        .mark_bar()
        .encode(
            x=alt.X("method:N", title="Detector"),
            xOffset=alt.XOffset("period:N"),
            y=alt.Y("hours:Q", title="Hours", stack=None),
            color=alt.Color("period:N", title="Alarm duration"),
            tooltip=[
                alt.Tooltip("method:N", title="Detector"),
                alt.Tooltip("period:N", title="Period"),
                alt.Tooltip("hours:Q", title="Hours", format=".1f"),
            ],
        )
        .properties(height=260)
    )

    st.subheader("How long were alarms active?")
    st.altair_chart(chart, use_container_width=True)
    st.caption(
        "Full-stream alarm time includes hours during both attack and "
        "normal-labeled periods."
    )


def show_batadal_event_chart(
    events: pd.DataFrame | None,
) -> None:
    required = {
        "method",
        "attack_id",
        "event_fraction_time_alarmed",
    }
    if events is None or not required.issubset(events.columns):
        return

    chart_data = events.copy()
    chart_data["event_fraction_time_alarmed"] = pd.to_numeric(
        chart_data["event_fraction_time_alarmed"],
        errors="coerce",
    )
    chart_data = chart_data.dropna(
        subset=["event_fraction_time_alarmed"]
    )

    chart = (
        alt.Chart(chart_data)
        .mark_bar()
        .encode(
            x=alt.X(
                "attack_id:O",
                title="Attack period",
                sort="ascending",
            ),
            xOffset=alt.XOffset("method:N"),
            y=alt.Y(
                "event_fraction_time_alarmed:Q",
                title="Share of event time alarmed",
                scale=alt.Scale(domain=[0, 1]),
                axis=alt.Axis(format=".0%"),
            ),
            color=alt.Color("method:N", title="Detector"),
            tooltip=[
                alt.Tooltip("attack_id:O", title="Attack ID"),
                alt.Tooltip("method:N", title="Detector"),
                alt.Tooltip(
                    "event_fraction_time_alarmed:Q",
                    title="Event time alarmed",
                    format=".1%",
                ),
                alt.Tooltip(
                    "alarm_attribution:N",
                    title="Alarm attribution",
                ),
            ],
        )
        .properties(height=300)
    )

    st.subheader("Alarm coverage during each attack period")
    st.altair_chart(chart, use_container_width=True)
    st.caption(
        "An alarm can cover only part of an attack. Event details below "
        "show whether an alarm was already active or started during it."
    )


with st.sidebar:
    st.title("💧 Project dashboard")
    st.caption("Plain-language view of saved experiment results.")
    st.divider()

    st.markdown("**BATADAL reports**")
    st.code(str(BATADAL_REPORTS), language="text")

    st.markdown("**HAI reports**")
    st.code(str(HAI_REPORTS), language="text")

    if st.button("Refresh reports", use_container_width=True):
        st.cache_data.clear()
        st.rerun()


st.markdown(
    """
    <div class="hero">
      <h1>Industrial Anomaly Detection</h1>
      <p>
        Can computer-based alarms spot unusual behavior in simulated
        industrial systems?
      </p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.write(
    "The project compares two approaches, PCA and Isolation Forest. "
    "This dashboard displays the saved CSV reports; it does not train "
    "models or change experiment results."
)

batadal_tab, hai_tab, guide_tab = st.tabs(
    ["💧 BATADAL", "🏭 HAI", "📖 How to read this"]
)


with batadal_tab:
    st.header("BATADAL: simulated water-distribution system")

    points = load_csv(
        BATADAL_REPORTS,
        "batadal_test_metrics.csv",
    )
    events = load_csv(
        BATADAL_REPORTS,
        "batadal_test_event_metrics.csv",
    )
    normal = load_csv(
        BATADAL_REPORTS,
        "batadal_normal_validation.csv",
    )
    training2 = load_csv(
        BATADAL_REPORTS,
        "batadal_training2_dev_summary.csv",
    )

    if points is None:
        show_missing(BATADAL_REPORTS, "batadal_test_metrics.csv")
    else:
        pca = model_row(points, "pca")
        forest = model_row(points, "isolation_forest")

        if pca is not None and forest is not None:
            attack_records = int(
                numeric_value(pca, "tp") + numeric_value(pca, "fn")
            )
            normal_records = int(
                numeric_value(pca, "fp") + numeric_value(pca, "tn")
            )

            st.markdown(
                """
                <div class="note">
                <b>In brief:</b> PCA alarmed on some attack records but missed
                others. Isolation Forest did not activate on this test stream.
                These are results from a simulation, not a live water system.
                </div>
                """,
                unsafe_allow_html=True,
            )

            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Attack-labeled records", f"{attack_records:,}")
            col2.metric("Normal-labeled records", f"{normal_records:,}")
            col3.metric(
                "PCA attack records alarmed",
                f"{int(numeric_value(pca, 'tp')):,} / "
                f"{attack_records:,}",
            )
            col4.metric(
                "Isolation Forest attack records alarmed",
                f"{int(numeric_value(forest, 'tp')):,} / "
                f"{attack_records:,}",
            )

            col1, col2, col3, col4 = st.columns(4)
            col1.metric(
                "PCA recall",
                f"{numeric_value(pca, 'recall'):.1%}",
            )
            col2.metric(
                "PCA precision",
                f"{numeric_value(pca, 'precision'):.1%}",
            )
            col3.metric(
                "PCA alarmed hours, full test",
                f"{numeric_value(pca, 'total_test_alarmed_hours'):.0f}",
            )
            col4.metric(
                "PCA alarmed hours on normal-labeled data",
                f"{numeric_value(pca, 'normal_alarmed_hours'):.0f}",
            )

        show_record_count_chart(
            points,
            "What happened to the labeled records?",
        )
        show_detection_score_chart(points)
        show_alarm_hours_chart(points)

    show_batadal_event_chart(events)

    if events is not None:
        st.subheader("Attack-by-attack details")

        display = events.copy()
        if "event_fraction_time_alarmed" in display.columns:
            fraction = pd.to_numeric(
                display["event_fraction_time_alarmed"],
                errors="coerce",
            )
            display["event_fraction_time_alarmed"] = fraction.map(
                lambda item: f"{item:.1%}" if pd.notna(item) else "—"
            )

        if "new_activation_delay_seconds" in display.columns:
            delay = pd.to_numeric(
                display["new_activation_delay_seconds"],
                errors="coerce",
            )
            display["new_alarm_delay_hours"] = (delay / 3600).round(1)

        visible_columns = [
            column
            for column in [
                "method",
                "attack_id",
                "alarm_attribution",
                "new_alarm_delay_hours",
                "event_fraction_time_alarmed",
                "overlapping_alarm_episodes",
            ]
            if column in display.columns
        ]
        st.dataframe(
            display[visible_columns],
            use_container_width=True,
            hide_index=True,
        )

    if normal is not None:
        st.subheader("Check on normal training data")
        required = {
            "method",
            "raw_score_far",
            "persistent_alarm_sample_far",
        }
        if required.issubset(normal.columns):
            normal_chart = normal.set_index("method")[[
                "raw_score_far",
                "persistent_alarm_sample_far",
            ]].rename(columns={
                "raw_score_far": "Unusual individual readings",
                "persistent_alarm_sample_far": "Persistent alarm readings",
            })
            st.bar_chart(
                normal_chart,
                y_label="Share of readings",
                height=260,
            )
        st.dataframe(
            normal,
            use_container_width=True,
            hide_index=True,
        )
        st.caption(
            "A quiet validation period is encouraging, but it does not "
            "guarantee that future data will also be quiet."
        )
    else:
        show_missing(
            BATADAL_REPORTS,
            "batadal_normal_validation.csv",
        )

    if training2 is not None:
        with st.expander("Exploratory Training Dataset 2 results"):
            st.warning(
                "Dataset 2 has approximate attack labels and unlabeled rows. "
                "Unlabeled-period alarm activity is not a false-alarm rate."
            )
            st.dataframe(
                training2,
                use_container_width=True,
                hide_index=True,
            )

    st.markdown(
        """
        <div class="warning">
        BATADAL's attack schedule is public, so this is an external-dataset
        evaluation, not a blind test. These results do not establish
        performance on a real plant.
        </div>
        """,
        unsafe_allow_html=True,
    )


with hai_tab:
    st.header("HAI: separate simulated industrial-control system")
    st.caption(
        "HAI is a separate experiment. Its results should not be mixed "
        "with BATADAL results."
    )

    points = load_csv(HAI_REPORTS, "test_metrics.csv")
    normal = load_csv(HAI_REPORTS, "normal_validation.csv")
    loso = load_csv(HAI_REPORTS, "normal_loso_summary.csv")
    events = load_csv(HAI_REPORTS, "event_metrics.csv")

    if points is None:
        show_missing(HAI_REPORTS, "test_metrics.csv")
    else:
        # These charts preserve the separate test1/test2 results.
        show_record_count_chart(
            points,
            "HAI labeled test records, separated by test set",
        )
        show_detection_score_chart(
            points,
            "HAI detection scores, separated by test set",
        )

        st.subheader("HAI test report")
        st.dataframe(
            points,
            use_container_width=True,
            hide_index=True,
        )

    if normal is not None:
        st.subheader("HAI normal validation")
        st.dataframe(
            normal,
            use_container_width=True,
            hide_index=True,
        )
    else:
        show_missing(HAI_REPORTS, "normal_validation.csv")

    if loso is not None:
        st.subheader("HAI validation across held-out training runs")
        st.dataframe(
            loso,
            use_container_width=True,
            hide_index=True,
        )

        loso_metrics = [
            column
            for column in [
                "mean_raw_score_far",
                "mean_persistent_alarm_far",
                "mean_fraction_time_alarmed",
            ]
            if column in loso.columns
        ]
        if loso_metrics and "method" in loso.columns:
            st.bar_chart(
                loso.set_index("method")[loso_metrics],
                y_label="Average share",
                height=280,
            )

    if events is not None:
        with st.expander("HAI attack-event details"):
            st.dataframe(
                events,
                use_container_width=True,
                hide_index=True,
            )


with guide_tab:
    st.header("How to read the charts")
    st.markdown(
        """
        - **Attack records alarmed:** attack-labeled readings where the
          alarm was active.
        - **Missed attack records:** attack-labeled readings where the alarm
          was not active.
        - **Recall:** the share of attack-labeled readings that were alarmed.
        - **Precision:** the share of alarmed readings that were labeled
          as attacks.
        - **F1:** a combined summary of precision and recall. It is shown
          separately, not added to either measure.
        - **Alarmed hours:** how long an alarm remained active. It may
          continue after an attack period ends.
        - **Attack-period coverage:** the share of an attack period during
          which an alarm was active.
        - **Normal validation:** a check on data designated as normal.
          A quiet period is not a guarantee about future data.

        BATADAL's attack schedule is public, so that experiment is an
        external-dataset evaluation rather than a blind test. Training
        Dataset 2 has partial, approximate labels. Rows marked
        `ATT_FLAG=-999` are unlabeled, not confirmed normal.
        """
    )


st.divider()
st.caption(
    "Dashboard source: CSV reports only. No models are trained or run here."
)
