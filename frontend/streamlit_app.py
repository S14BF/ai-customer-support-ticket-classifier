"""Streamlit Support-Team Dashboard for AI Customer Support Ticket Classifier."""

from __future__ import annotations

import os
from datetime import date, timedelta
from typing import Any, Dict, List, Optional

import pandas as pd
import plotly.express as px
import requests
import streamlit as st

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
REQUEST_TIMEOUT = 15

st.set_page_config(
    page_title="AI Customer Support Ticket Classifier",
    page_icon="🎫",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    .stApp {
        background-color: #f8fafc;
        color: #0f172a;
    }

    section[data-testid="stSidebar"] {
        background-color: #0f172a;
        color: #f8fafc;
    }
    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3,
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] .stCaption {
        color: #e2e8f0;
    }
    section[data-testid="stSidebar"] div[data-testid="stAlert"] p {
        color: #0f172a !important;
    }

    .kpi-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 18px 20px;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
    }
    .kpi-label {
        font-size: 0.80rem;
        font-weight: 600;
        color: #64748b;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        margin-bottom: 6px;
    }
    .kpi-value {
        font-size: 1.75rem;
        font-weight: 700;
        color: #0f172a;
        line-height: 1.2;
    }
    .kpi-sub {
        font-size: 0.78rem;
        color: #64748b;
        margin-top: 4px;
    }

    .result-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 14px;
        padding: 22px 24px;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.05);
        margin-bottom: 16px;
    }

    .badge {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 6px;
        font-size: 0.82rem;
        font-weight: 700;
        letter-spacing: 0.03em;
    }
    .badge-high {
        background-color: #fee2e2;
        color: #b91c1c;
        border: 1px solid #fecaca;
    }
    .badge-medium {
        background-color: #fef3c7;
        color: #b45309;
        border: 1px solid #fde68a;
    }
    .badge-low {
        background-color: #dcfce7;
        color: #15803d;
        border: 1px solid #bbf7d0;
    }

    .term-chip {
        display: inline-block;
        background: #eff6ff;
        color: #1d4ed8;
        border: 1px solid #bfdbfe;
        border-radius: 6px;
        padding: 3px 10px;
        margin: 3px 6px 3px 0;
        font-size: 0.84rem;
        font-weight: 500;
    }

    .disclaimer-box {
        background: #f1f5f9;
        border-left: 4px solid #3b82f6;
        padding: 10px 14px;
        border-radius: 6px;
        font-size: 0.86rem;
        color: #334155;
        margin-top: 10px;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def api_request(
    method: str,
    endpoint: str,
    json_payload: Optional[Dict[str, Any]] = None,
    params: Optional[Dict[str, Any]] = None,
) -> tuple[bool, Any]:
    """Send a safe HTTP request to FastAPI and return (ok, data_or_error_message)."""
    url = f"{API_BASE_URL}{endpoint}"
    try:
        response = requests.request(
            method=method,
            url=url,
            json=json_payload,
            params=params,
            timeout=REQUEST_TIMEOUT,
        )
        if response.status_code >= 400:
            try:
                detail = response.json().get("detail", "Request failed.")
            except Exception:
                detail = f"API returned status {response.status_code}."
            return False, str(detail)
        return True, response.json()
    except requests.exceptions.ConnectionError:
        return False, "Cannot connect to the FastAPI backend. Make sure Uvicorn is running on port 8000."
    except requests.exceptions.Timeout:
        return False, "The API request timed out. Please try again."
    except Exception:
        return False, "An unexpected communication error occurred."


def priority_badge_html(priority: str) -> str:
    cls_map = {"HIGH": "badge-high", "MEDIUM": "badge-medium", "LOW": "badge-low"}
    css_cls = cls_map.get(priority.upper(), "badge-low")
    return f'<span class="badge {css_cls}">{priority.upper()} PRIORITY</span>'


def render_kpi_card(label: str, value: str, subtext: str = "") -> None:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{subtext}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_prediction_card(result: Dict[str, Any]) -> None:
    """Render structured prediction output, priority, top-3 list, and explanation."""
    conf_pct = result["confidence"] * 100
    priority = result["priority"]

    col_left, col_right = st.columns([2, 1])
    with col_left:
        with st.container(border=True):
            st.caption("PREDICTED INTENT")
            st.subheader(result["predicted_intent_label"])
            st.caption(f"Canonical BANKING77 label: `{result['predicted_intent']}`")

            m1, m2 = st.columns(2)
            with m1:
                st.metric("Model Confidence", f"{conf_pct:.1f}%")
            with m2:
                st.markdown(priority_badge_html(priority), unsafe_allow_html=True)
                st.caption(result["priority_source"])

            if result.get("low_confidence"):
                st.warning(f"⚠️ {result['review_notice']}")
            else:
                st.success(f"✓ {result['review_notice']}")

            st.markdown("**Why this prediction?**")
            terms = result.get("contributing_terms", [])
            if terms:
                chips_html = "".join(f'<span class="term-chip">{t}</span>' for t in terms)
                st.markdown(f"Top contributing terms detected:<div>{chips_html}</div>", unsafe_allow_html=True)
            for point in result.get("explanation", []):
                st.markdown(f"- {point}")

            st.markdown("**Recommended Next Action**")
            st.info(result.get("recommended_next_action", "Review ticket in queue."))
            st.markdown(
                f'<div class="disclaimer-box">ℹ️ {result.get("disclaimer", "")}</div>',
                unsafe_allow_html=True,
            )

    with col_right:
        with st.container(border=True):
            st.markdown("#### Top 3 Predicted Intents")
            top_preds = result.get("top_predictions", [])
            for idx, item in enumerate(top_preds, start=1):
                pct = item["confidence"] * 100
                st.markdown(f"**{idx}. {item['intent_label']}** — `{pct:.1f}%`")
                st.progress(min(max(float(item["confidence"]), 0.0), 1.0))

            if top_preds:
                df_top = pd.DataFrame(
                    [
                        {"Intent": p["intent_label"], "Confidence (%)": round(p["confidence"] * 100, 2)}
                        for p in top_preds
                    ]
                )
                fig = px.bar(
                    df_top,
                    x="Confidence (%)",
                    y="Intent",
                    orientation="h",
                    color="Confidence (%)",
                    color_continuous_scale="Blues",
                )
                fig.update_layout(
                    height=220,
                    margin=dict(l=0, r=10, t=10, b=0),
                    showlegend=False,
                    coloraxis_showscale=False,
                    yaxis=dict(autorange="reversed"),
                )
                st.plotly_chart(fig, use_container_width=True)


def render_dashboard_page() -> None:
    st.title("Customer Support AI Overview")
    st.caption("Live operational telemetry across classified tickets, rule-based priorities, and model confidence.")

    ok_stats, stats = api_request("GET", "/analytics")
    ok_tickets, tickets = api_request("GET", "/tickets", params={"limit": 100})

    if not ok_stats:
        st.error(stats)
        return

    prio_counts = stats.get("priority_counts", {})
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        render_kpi_card("Total Tickets", str(stats.get("total_tickets", 0)), "Stored in SQLite")
    with c2:
        render_kpi_card("High Priority", str(prio_counts.get("HIGH", 0)), "Rule-based urgent queue")
    with c3:
        render_kpi_card("Medium Priority", str(prio_counts.get("MEDIUM", 0)), "Payment / card issues")
    with c4:
        render_kpi_card("Low Priority", str(prio_counts.get("LOW", 0)), "General inquiries")
    with c5:
        avg_conf = stats.get("average_confidence", 0.0) * 100
        low_cnt = stats.get("low_confidence_count", 0)
        render_kpi_card("Avg Confidence", f"{avg_conf:.1f}%", f"{low_cnt} flagged for review")

    st.markdown("---")

    if stats.get("total_tickets", 0) == 0:
        st.info(
            "No tickets saved yet. Head over to **Ticket Classifier** to analyze and save your first support message!"
        )
        return

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Top Customer Intents")
        intent_df = pd.DataFrame(stats.get("intent_counts", []))
        if not intent_df.empty:
            intent_df["Intent"] = intent_df["intent"].str.replace("_", " ").str.title()
            fig_intent = px.bar(
                intent_df.head(10),
                x="count",
                y="Intent",
                orientation="h",
                color="count",
                color_continuous_scale="Teal",
            )
            fig_intent.update_layout(
                height=340,
                margin=dict(l=0, r=10, t=10, b=0),
                coloraxis_showscale=False,
                yaxis=dict(autorange="reversed"),
            )
            st.plotly_chart(fig_intent, use_container_width=True)

    with col_b:
        st.subheader("Priority Distribution (Rule-Based)")
        prio_df = pd.DataFrame(
            [{"Priority": k, "Tickets": v} for k, v in prio_counts.items() if v > 0]
        )
        if not prio_df.empty:
            fig_prio = px.pie(
                prio_df,
                names="Priority",
                values="Tickets",
                hole=0.48,
                color="Priority",
                color_discrete_map={"HIGH": "#ef4444", "MEDIUM": "#f59e0b", "LOW": "#10b981"},
            )
            fig_prio.update_layout(height=340, margin=dict(l=0, r=0, t=10, b=0))
            st.plotly_chart(fig_prio, use_container_width=True)

    col_c, col_d = st.columns(2)
    with col_c:
        st.subheader("Confidence Score Distribution")
        scores = stats.get("confidence_scores", [])
        if scores:
            conf_df = pd.DataFrame({"Confidence (%)": [round(s * 100, 1) for s in scores]})
            fig_conf = px.histogram(conf_df, x="Confidence (%)", nbins=12, color_discrete_sequence=["#2563eb"])
            fig_conf.update_layout(height=300, margin=dict(l=0, r=10, t=10, b=0))
            st.plotly_chart(fig_conf, use_container_width=True)

    with col_d:
        st.subheader("Tickets Over Time")
        time_df = pd.DataFrame(stats.get("tickets_over_time", []))
        if not time_df.empty:
            fig_time = px.line(time_df, x="date", y="count", markers=True)
            fig_time.update_layout(
                height=300,
                margin=dict(l=0, r=10, t=10, b=0),
                xaxis_title="Date",
                yaxis_title="Tickets",
            )
            st.plotly_chart(fig_time, use_container_width=True)

    if ok_tickets and tickets:
        st.subheader("Recent Tickets")
        recent_rows = [
            {
                "ID": t["id"],
                "Customer Message": t["customer_message"][:90] + ("..." if len(t["customer_message"]) > 90 else ""),
                "Predicted Intent": t["predicted_intent_label"],
                "Confidence": f"{t['confidence'] * 100:.1f}%",
                "Priority": t["priority"],
                "Status": t["status"].title(),
            }
            for t in tickets[:8]
        ]
        st.dataframe(pd.DataFrame(recent_rows), use_container_width=True, hide_index=True)


def render_classifier_page() -> None:
    st.title("Ticket Classifier")
    st.caption("Analyze an incoming banking support message to view predicted intent, confidence, rule-based priority, and explanation.")

    sample_messages = {
        "Select a sample ticket...": "",
        "Duplicate Card Charge": "I was charged twice for the same card transaction at the grocery store.",
        "Stolen Card (Urgent)": "My wallet was stolen this morning and someone may be using my card!",
        "ATM Cash Not Dispensed": "I tried withdrawing cash at an ATM, no money came out, but my balance decreased.",
        "Transfer Fee Inquiry": "How much do you charge for an international bank transfer?",
        "Ambiguous / Low-Confidence Query": "Hello can you please check my account thing from yesterday?",
    }

    selected_sample = st.selectbox("Quick Sample Messages", list(sample_messages.keys()))
    if selected_sample != "Select a sample ticket..." and st.session_state.get("last_sample") != selected_sample:
        st.session_state["ticket_input"] = sample_messages[selected_sample]
        st.session_state["last_sample"] = selected_sample

    customer_message = st.text_area(
        "Enter customer support message",
        key="ticket_input",
        height=120,
        max_chars=2000,
        placeholder="Example: My card payment was charged twice.",
    )

    btn_col1, btn_col2, _ = st.columns([1, 1, 3])
    with btn_col1:
        analyze_clicked = st.button("Analyze Ticket", type="primary", use_container_width=True)
    with btn_col2:
        save_directly_clicked = st.button("Analyze & Save Ticket", use_container_width=True)

    if analyze_clicked:
        if not customer_message.strip():
            st.error("Please enter a customer support message before analyzing.")
        else:
            ok, data = api_request("POST", "/predict", json_payload={"customer_message": customer_message})
            if ok:
                st.session_state["latest_prediction"] = data
                st.session_state["saved_ticket_id"] = None
            else:
                st.error(data)

    if save_directly_clicked:
        if not customer_message.strip():
            st.error("Please enter a customer support message before saving.")
        else:
            ok, data = api_request("POST", "/tickets", json_payload={"customer_message": customer_message})
            if ok:
                st.session_state["latest_prediction"] = data
                st.session_state["saved_ticket_id"] = data["id"]
                st.success(f"Ticket #{data['id']} classified and saved to database.")
            else:
                st.error(data)

    latest = st.session_state.get("latest_prediction")
    if latest:
        st.markdown("---")
        render_prediction_card(latest)
        if not st.session_state.get("saved_ticket_id"):
            if st.button("Save Ticket to History", type="secondary"):
                ok, saved = api_request(
                    "POST",
                    "/tickets",
                    json_payload={"customer_message": latest["customer_message"]},
                )
                if ok:
                    st.session_state["saved_ticket_id"] = saved["id"]
                    st.success(f"Saved as Ticket #{saved['id']}!")
                else:
                    st.error(saved)


def render_history_page() -> None:
    st.title("Ticket History & Human-in-the-Loop Feedback")
    st.caption("Search, filter, inspect predictions, and submit agent corrections for future retraining.")

    ok_model, model_info = api_request("GET", "/model-info")
    all_intents: List[str] = model_info.get("classes", []) if ok_model else []

    with st.expander("Filter Tickets", expanded=True):
        f1, f2, f3, f4 = st.columns(4)
        with f1:
            search_text = st.text_input("Search message text", placeholder="e.g., charged twice")
        with f2:
            intent_filter = st.selectbox("Filter by intent", ["All"] + all_intents)
        with f3:
            priority_filter = st.selectbox("Filter by priority", ["All", "HIGH", "MEDIUM", "LOW"])
        with f4:
            use_dates = st.checkbox("Filter by date range", value=False)

        start_d = None
        end_d = None
        if use_dates:
            d1, d2 = st.columns(2)
            with d1:
                start_d = st.date_input("Start date", value=date.today() - timedelta(days=30))
            with d2:
                end_d = st.date_input("End date", value=date.today())

    params: Dict[str, Any] = {"limit": 200}
    if search_text.strip():
        params["search"] = search_text.strip()
    if intent_filter != "All":
        params["intent"] = intent_filter
    if priority_filter != "All":
        params["priority"] = priority_filter
    if start_d:
        params["start_date"] = start_d.isoformat()
    if end_d:
        params["end_date"] = end_d.isoformat()

    ok, tickets = api_request("GET", "/tickets", params=params)
    if not ok:
        st.error(tickets)
        return

    if not tickets:
        st.info("No matching tickets found.")
        return

    st.write(f"Showing **{len(tickets)}** ticket(s)")
    for ticket in tickets:
        header = (
            f"#{ticket['id']} | {ticket['priority']} | {ticket['predicted_intent_label']} "
            f"({ticket['confidence'] * 100:.1f}%) | {ticket['status'].upper()}"
        )
        with st.expander(header):
            st.markdown(f"**Customer Message:** {ticket['customer_message']}")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Predicted Intent", ticket["predicted_intent_label"])
            c2.metric("Confidence", f"{ticket['confidence'] * 100:.1f}%")
            c3.metric("Priority (Rule-Based)", ticket["priority"])
            c4.metric("Status", ticket["status"].title())

            st.caption(f"Priority source: {ticket['priority_source']}")
            if ticket.get("explanation"):
                st.markdown("**Explanation:** " + " ".join(ticket["explanation"]))
            st.markdown(f"**Recommended Next Action:** {ticket['recommended_next_action']}")

            if ticket.get("feedback_entries"):
                latest_fb = ticket["feedback_entries"][0]
                st.success(
                    f"Agent Feedback Recorded — Actual Intent: `{latest_fb['actual_intent']}`"
                    + (f" | Notes: {latest_fb['agent_feedback']}" if latest_fb["agent_feedback"] else "")
                )

            with st.form(key=f"feedback_form_{ticket['id']}"):
                st.markdown("##### Human-in-the-Loop Intent Verification")
                intent_options = all_intents if all_intents else [ticket["predicted_intent"]]
                default_idx = (
                    intent_options.index(ticket["predicted_intent"])
                    if ticket["predicted_intent"] in intent_options
                    else 0
                )
                actual_intent = st.selectbox(
                    "Confirm or correct intent",
                    options=intent_options,
                    index=default_idx,
                    key=f"intent_sel_{ticket['id']}",
                )
                agent_note = st.text_input(
                    "Agent feedback note (optional)",
                    placeholder="e.g., Confirmed duplicate chargeback case",
                    key=f"note_in_{ticket['id']}",
                )
                submitted = st.form_submit_button("Submit Feedback")
                if submitted:
                    fb_ok, fb_resp = api_request(
                        "POST",
                        "/feedback",
                        json_payload={
                            "ticket_id": ticket["id"],
                            "actual_intent": actual_intent,
                            "agent_feedback": agent_note,
                        },
                    )
                    if fb_ok:
                        st.success("Feedback saved! It will be included in the next offline retraining batch.")
                        st.rerun()
                    else:
                        st.error(fb_resp)


def render_analytics_page() -> None:
    st.title("Support Analytics")
    st.caption("Interactive Plotly breakdown of customer issue volume, model confidence, and priority tiers.")

    ok_stats, stats = api_request("GET", "/analytics")
    if not ok_stats:
        st.error(stats)
        return

    if stats.get("total_tickets", 0) == 0:
        st.info("Analyze and save at least one ticket to unlock analytics charts.")
        return

    c1, c2, c3 = st.columns(3)
    c1.metric("Total Analyzed Tickets", stats["total_tickets"])
    c2.metric("Low-Confidence Flagged", stats["low_confidence_count"])
    c3.metric("Agent Feedback Entries", stats["feedback_count"])

    intent_df = pd.DataFrame(stats.get("intent_counts", []))
    if not intent_df.empty:
        intent_df["Intent"] = intent_df["intent"].str.replace("_", " ").str.title()
        fig = px.bar(
            intent_df,
            x="Intent",
            y="count",
            color="count",
            title="Most Common Customer Issues",
            color_continuous_scale="Blues",
        )
        fig.update_layout(xaxis_tickangle=-30, coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)

    col_left, col_right = st.columns(2)
    with col_left:
        prio_df = pd.DataFrame(
            [{"Priority": k, "Count": v} for k, v in stats["priority_counts"].items()]
        )
        fig_p = px.bar(
            prio_df,
            x="Priority",
            y="Count",
            color="Priority",
            title="Tickets by Rule-Based Priority",
            color_discrete_map={"HIGH": "#ef4444", "MEDIUM": "#f59e0b", "LOW": "#10b981"},
        )
        st.plotly_chart(fig_p, use_container_width=True)

    with col_right:
        scores = stats.get("confidence_scores", [])
        if scores:
            fig_c = px.box(
                y=[round(s * 100, 1) for s in scores],
                title="Confidence Score Spread (%)",
                labels={"y": "Confidence (%)"},
            )
            st.plotly_chart(fig_c, use_container_width=True)


def render_model_info_page() -> None:
    st.title("Model Information & Evaluation")
    st.caption("Dataset transparency, BANKING77 benchmark comparison, and system limitations.")

    ok, info = api_request("GET", "/model-info")
    if not ok:
        st.error(info)
        return

    benchmark = info.get("benchmark", {})
    if benchmark:
        splits = benchmark.get("splits", {})
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            render_kpi_card("Dataset", "BANKING77", benchmark.get("dataset", "PolyAI/banking77"))
        with c2:
            render_kpi_card("Intent Classes", str(benchmark.get("num_classes", 77)), "Fine-grained banking intents")
        with c3:
            render_kpi_card(
                "Dataset Splits",
                f"{splits.get('train', 0):,} / {splits.get('test', 0):,}",
                f"Train / Test (Val: {splits.get('validation', 0):,})",
            )
        with c4:
            best_name = benchmark.get("best_model", "N/A")
            short_best = best_name.replace(" (Calibrated)", "")
            render_kpi_card("Selected Best Model", short_best, best_name)

        st.markdown("<br>", unsafe_allow_html=True)

        st.subheader("Model Comparison (Held-Out Test Set)")
        models_df = pd.DataFrame(benchmark.get("models", []))
        if not models_df.empty:
            display_cols = [
                "model_name",
                "accuracy",
                "precision_macro",
                "recall_macro",
                "f1_macro",
                "f1_weighted",
            ]
            available_cols = [c for c in display_cols if c in models_df.columns]
            st.dataframe(models_df[available_cols], use_container_width=True, hide_index=True)

            melted = models_df.melt(
                id_vars=["model_name"],
                value_vars=["accuracy", "f1_macro", "f1_weighted"],
                var_name="Metric",
                value_name="Score",
            )
            fig = px.bar(
                melted,
                x="Metric",
                y="Score",
                color="model_name",
                barmode="group",
                title="Candidate Model Performance Comparison",
            )
            fig.update_yaxes(range=[0, 1.0])
            st.plotly_chart(fig, use_container_width=True)

    st.subheader("Important System Limitations & Safeguards")
    st.info(
        f"**Priority Attribution:** {info.get('priority_disclaimer', 'Rule-based priority recommendation')}. "
        "Because BANKING77 only provides intent labels, urgency levels are calculated via transparent domain rules."
    )
    st.markdown(
        """
        - **Probabilistic Output:** Intent predictions are decision-support aids and are never guaranteed.
        - **Low-Confidence Gate:** Predictions below the confidence threshold trigger a human-review warning.
        - **Safe Feedback Loop:** Human agent corrections are logged to SQLite for scheduled offline retraining rather than instant online mutation.
        """
    )


def main() -> None:
    with st.sidebar:
        st.markdown("## 🎫 Support AI")
        st.caption("BANKING77 Ticket Classifier")
        page = st.radio(
            "Navigation",
            ["Dashboard", "Ticket Classifier", "Ticket History", "Analytics", "Model Information"],
            label_visibility="collapsed",
        )
        st.markdown("---")
        ok_health, health = api_request("GET", "/health")
        if ok_health and health.get("status") == "healthy":
            st.success(f"API Connected • {health.get('num_classes', 0)} Intents")
        else:
            st.warning("API Offline / Degraded")

    if page == "Dashboard":
        render_dashboard_page()
    elif page == "Ticket Classifier":
        render_classifier_page()
    elif page == "Ticket History":
        render_history_page()
    elif page == "Analytics":
        render_analytics_page()
    elif page == "Model Information":
        render_model_info_page()


if __name__ == "__main__":
    main()
