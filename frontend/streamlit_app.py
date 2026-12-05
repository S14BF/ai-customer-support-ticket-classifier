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
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Material+Symbols+Rounded:opsz,wght,FILL,GRAD@20..48,500,0,0&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    .stApp {
        background-color: #F8FAFC;
        color: #0f172a;
    }

    .block-container {
        max-width: 1440px;
        padding: 2rem 2rem 3rem;
    }

    h1 {
        color: #0f172a;
        font-size: 30px !important;
        font-weight: 700 !important;
        letter-spacing: -0.035em;
        margin-bottom: 0.3rem !important;
    }
    h2, h3, h4 {
        color: #0f172a;
        font-weight: 600 !important;
        letter-spacing: -0.02em;
    }

    section[data-testid="stSidebar"] {
        background-color: #0F172A;
        color: #f8fafc;
        border-right: 1px solid #1e293b;
    }
    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3,
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] .stCaption {
        color: #e2e8f0;
    }
    section[data-testid="stSidebar"] [role="radiogroup"] label {
        border: 1px solid transparent;
        border-radius: 9px;
        margin: 3px 0;
        padding: 7px 10px;
        transition: background-color 120ms ease, border-color 120ms ease;
    }
    section[data-testid="stSidebar"] [role="radiogroup"] label > div:first-child {
        display: none !important;
    }
    section[data-testid="stSidebar"] [role="radiogroup"] label:hover {
        background: #1E293B;
    }
    section[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
        background: #1D4ED8;
        border-color: #3B82F6;
        color: #FFFFFF;
    }
    section[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p {
        color: #FFFFFF !important;
        font-weight: 600;
    }

    .sidebar-brand {
        align-items: center;
        display: flex;
        gap: 11px;
        margin: 5px 0 25px;
    }
    .brand-mark, .kpi-icon {
        align-items: center;
        border-radius: 10px;
        display: inline-flex;
        flex: 0 0 auto;
        height: 36px;
        justify-content: center;
        width: 36px;
    }
    .brand-mark {
        background: #2563EB;
        color: #FFFFFF;
    }
    .material-symbols-rounded {
        font-family: "Material Symbols Rounded";
        font-size: 20px;
        font-weight: normal;
        font-style: normal;
        line-height: 1;
        font-feature-settings: "liga";
        -webkit-font-feature-settings: "liga";
    }
    .brand-name {
        color: #F8FAFC;
        font-size: 17px;
        font-weight: 700;
        letter-spacing: -0.02em;
    }
    .brand-caption {
        color: #94A3B8;
        font-size: 11px;
        margin-top: 2px;
    }

    .api-status {
        align-items: center;
        display: flex;
        gap: 8px;
        border-radius: 9px;
        font-size: 12px;
        font-weight: 600;
        margin-top: 16px;
        padding: 10px 11px;
    }
    .api-status-online {
        background: #ECFDF5;
        border: 1px solid #A7F3D0;
        color: #166534;
    }
    .api-status-offline {
        background: #FEF2F2;
        border: 1px solid #FECACA;
        color: #991B1B;
    }
    .status-dot {
        background: currentColor;
        border-radius: 50%;
        height: 7px;
        width: 7px;
    }
    .page-status {
        background: #EFF6FF;
        border: 1px solid #DBEAFE;
        border-radius: 999px;
        color: #1D4ED8;
        display: inline-flex;
        font-size: 12px;
        font-weight: 600;
        margin: 6px 0 18px;
        padding: 6px 11px;
    }

    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 13px;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.035);
        min-height: 132px;
        padding: 16px 17px;
    }
    .kpi-top {
        align-items: center;
        display: flex;
        gap: 9px;
        margin-bottom: 10px;
    }
    .kpi-icon {
        background: #EFF6FF;
        color: #2563EB;
        height: 30px;
        width: 30px;
    }
    .kpi-label {
        color: #64748B;
        font-size: 11px;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.055em;
    }
    .kpi-value {
        color: #0F172A;
        font-size: 26px;
        font-weight: 700;
        line-height: 1.2;
    }
    .kpi-sub {
        color: #64748B;
        font-size: 12px;
        margin-top: 6px;
    }

    .result-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 13px;
        padding: 17px;
    }

    .badge {
        display: inline-block;
        padding: 5px 10px;
        border-radius: 999px;
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 0.035em;
    }
    .badge::before {
        background: currentColor;
        border-radius: 50%;
        content: "";
        display: inline-block;
        height: 6px;
        margin: 0 6px 1px 0;
        width: 6px;
    }
    .badge-high {
        background-color: #FEF2F2;
        color: #B91C1C;
        border: 1px solid #FECACA;
    }
    .badge-medium {
        background-color: #FFFBEB;
        color: #B45309;
        border: 1px solid #FDE68A;
    }
    .badge-low {
        background-color: #F0FDF4;
        color: #15803D;
        border: 1px solid #BBF7D0;
    }
    .review-pill {
        border-radius: 999px;
        display: inline-block;
        font-size: 12px;
        font-weight: 600;
        padding: 6px 10px;
    }
    .review-pill-needed {
        background: #FFFBEB;
        border: 1px solid #FDE68A;
        color: #B45309;
    }
    .review-pill-clear {
        background: #F0FDF4;
        border: 1px solid #BBF7D0;
        color: #15803D;
    }

    .term-chip {
        display: inline-block;
        background: #EFF6FF;
        color: #1D4ED8;
        border: 1px solid #DBEAFE;
        border-radius: 999px;
        padding: 4px 10px;
        margin: 3px 5px 3px 0;
        font-size: 12px;
        font-weight: 500;
    }

    .disclaimer-box {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-left: 3px solid #2563EB;
        border-radius: 10px;
        color: #475569;
        font-size: 13px;
        margin-top: 14px;
        padding: 12px 14px;
    }
    .section-card-title {
        color: #0F172A;
        font-size: 15px;
        font-weight: 600;
        margin-bottom: 10px;
    }
    .support-copy {
        color: #64748B;
        font-size: 13px;
    }

    .stTextArea textarea {
        background: #FFFFFF;
        border: 1px solid #CBD5E1;
        border-radius: 10px;
        min-height: 170px;
    }
    .stTextArea textarea:focus {
        border-color: #2563EB;
        box-shadow: 0 0 0 2px rgba(37, 99, 235, 0.14);
    }
    .stButton > button {
        border-radius: 9px;
        font-weight: 600;
        min-height: 2.7rem;
        white-space: nowrap;
        transition: border-color 120ms ease, background-color 120ms ease;
    }
    .stButton > button:hover {
        border-color: #2563EB;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

CHART_COLORS = ["#2563EB", "#60A5FA", "#93C5FD"]


def style_chart(fig: Any) -> Any:
    """Apply the shared visual theme without changing chart data."""
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", size=12, color="#64748B"),
        margin=dict(l=12, r=16, t=24, b=14),
    )
    fig.update_xaxes(showgrid=True, gridcolor="#F1F5F9", zeroline=False, linecolor="#E2E8F0")
    fig.update_yaxes(showgrid=True, gridcolor="#F1F5F9", zeroline=False, linecolor="#E2E8F0")
    return fig


def render_page_header(title: str, subtitle: str) -> None:
    st.title(title)
    st.caption(subtitle)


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


def render_kpi_card(label: str, value: str, subtext: str = "", icon: str = "monitoring") -> None:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-top">
                <span class="kpi-icon"><span class="material-symbols-rounded">{icon}</span></span>
                <div class="kpi-label">{label}</div>
            </div>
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

    with st.container(border=True):
        intent_col, confidence_col = st.columns([1.7, 1])
        with intent_col:
            st.caption("PREDICTED INTENT")
            st.subheader(result["predicted_intent_label"])
            st.caption(f"Canonical BANKING77 label: `{result['predicted_intent']}`")
        with confidence_col:
            st.metric("Confidence", f"{conf_pct:.1f}%")
            st.caption(f"Review threshold: {result.get('confidence_threshold', 0.55):.0%}")

        priority_col, source_col, review_col = st.columns([1, 1.5, 2])
        with priority_col:
            st.markdown(priority_badge_html(priority), unsafe_allow_html=True)
        with source_col:
            st.caption(f"Priority source: {result['priority_source']}")
        with review_col:
            if result.get("low_confidence"):
                st.markdown(
                    '<span class="review-pill review-pill-needed">Needs human review</span>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    '<span class="review-pill review-pill-clear">High-confidence prediction</span>',
                    unsafe_allow_html=True,
                )

        if result.get("low_confidence"):
            st.warning(result["review_notice"])
        else:
            st.success(result["review_notice"])

        alternatives_col, explanation_col = st.columns([1, 1])
        top_preds = result.get("top_predictions", [])
        with alternatives_col:
            with st.container(border=True):
                st.markdown('<div class="section-card-title">Top 3 predicted intents</div>', unsafe_allow_html=True)
                for idx, item in enumerate(top_preds, start=1):
                    pct = item["confidence"] * 100
                    label_col, confidence_item_col = st.columns([4, 1])
                    with label_col:
                        st.markdown(f"**{idx}. {item['intent_label']}**")
                    with confidence_item_col:
                        st.caption(f"{pct:.1f}%")
                    st.progress(min(max(float(item["confidence"]), 0.0), 1.0))

        with explanation_col:
            with st.container(border=True):
                st.markdown('<div class="section-card-title">Why this prediction?</div>', unsafe_allow_html=True)
                terms = result.get("contributing_terms", [])
                if terms:
                    chips_html = "".join(f'<span class="term-chip">{term}</span>' for term in terms)
                    st.markdown(f"Top contributing terms detected:<div>{chips_html}</div>", unsafe_allow_html=True)
                for point in result.get("explanation", []):
                    st.markdown(f"- {point}")

        with st.container(border=True):
            st.markdown('<div class="section-card-title">Recommended next step</div>', unsafe_allow_html=True)
            st.info(result.get("recommended_next_action", "Review ticket in queue."))

        st.markdown(
            f'<div class="disclaimer-box"><strong>Human review matters</strong><br>{result.get("disclaimer", "")}</div>',
            unsafe_allow_html=True,
        )


def render_dashboard_page() -> None:
    render_page_header(
        "Support Operations",
        "Monitor ticket volume, classification confidence, priorities, and review workload.",
    )
    st.markdown(
        '<div class="page-status">AI decision support&nbsp;&nbsp;·&nbsp;&nbsp;Human review enabled</div>',
        unsafe_allow_html=True,
    )

    ok_stats, stats = api_request("GET", "/analytics")
    ok_tickets, tickets = api_request("GET", "/tickets", params={"limit": 100})

    if not ok_stats:
        st.error(stats)
        return

    prio_counts = stats.get("priority_counts", {})
    c1, c2, c3 = st.columns(3)
    with c1:
        render_kpi_card("Total Tickets", str(stats.get("total_tickets", 0)), "All analyzed tickets", "inbox")
    with c2:
        avg_conf = stats.get("average_confidence", 0.0) * 100
        render_kpi_card("Average Confidence", f"{avg_conf:.2f}%", "Across classified tickets", "analytics")
    with c3:
        low_cnt = stats.get("low_confidence_count", 0)
        render_kpi_card("Needs Review", str(low_cnt), "Below review threshold", "rate_review")

    p1, p2, p3 = st.columns(3)
    with p1:
        render_kpi_card("High Priority", str(prio_counts.get("HIGH", 0)), "Rule-based urgent queue", "priority_high")
    with p2:
        render_kpi_card("Medium Priority", str(prio_counts.get("MEDIUM", 0)), "Payment / card issues", "schedule")
    with p3:
        render_kpi_card("Low Priority", str(prio_counts.get("LOW", 0)), "General inquiries", "check_circle")

    st.markdown("---")

    if stats.get("total_tickets", 0) == 0:
        st.info(
            "No tickets saved yet. Head over to **Ticket Classifier** to analyze and save your first support message!"
        )
        return

    col_a, col_b = st.columns(2)
    with col_a:
        with st.container(border=True):
            st.subheader("Most common issues")
            intent_df = pd.DataFrame(stats.get("intent_counts", []))
            if not intent_df.empty:
                intent_df["Intent"] = intent_df["intent"].str.replace("_", " ").str.title()
                fig_intent = px.bar(
                    intent_df.head(10),
                    x="count",
                    y="Intent",
                    orientation="h",
                    color="count",
                    color_continuous_scale=["#DBEAFE", "#2563EB"],
                )
                fig_intent.update_layout(
                    height=340,
                    coloraxis_showscale=False,
                    yaxis=dict(autorange="reversed"),
                )
                st.plotly_chart(style_chart(fig_intent), use_container_width=True)

    with col_b:
        with st.container(border=True):
            st.subheader("Priority distribution")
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
                    color_discrete_map={"HIGH": "#DC2626", "MEDIUM": "#D97706", "LOW": "#16A34A"},
                )
                fig_prio.update_layout(height=340)
                st.plotly_chart(style_chart(fig_prio), use_container_width=True)

    col_c, col_d = st.columns(2)
    with col_c:
        with st.container(border=True):
            st.subheader("Confidence score distribution")
            scores = stats.get("confidence_scores", [])
            if scores:
                conf_df = pd.DataFrame({"Confidence (%)": [round(s * 100, 1) for s in scores]})
                fig_conf = px.histogram(conf_df, x="Confidence (%)", nbins=12, color_discrete_sequence=["#2563EB"])
                fig_conf.update_layout(height=300)
                st.plotly_chart(style_chart(fig_conf), use_container_width=True)

    with col_d:
        with st.container(border=True):
            st.subheader("Tickets over time")
            time_df = pd.DataFrame(stats.get("tickets_over_time", []))
            if not time_df.empty:
                time_df["date"] = pd.to_datetime(time_df["date"]).dt.strftime("%b %d, %Y")
                fig_time = px.line(time_df, x="date", y="count", markers=True)
                fig_time.update_layout(
                    height=300,
                    xaxis_title="Date",
                    yaxis_title="Tickets",
                )
                fig_time.update_xaxes(type="category")
                fig_time.update_yaxes(rangemode="tozero")
                st.plotly_chart(style_chart(fig_time), use_container_width=True)

    if ok_tickets and tickets:
        st.subheader("Recent tickets")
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
        recent_df = pd.DataFrame(recent_rows)
        priority_styles = {
            "HIGH": "background-color: #FEF2F2; color: #B91C1C; font-weight: 600; border-radius: 999px;",
            "MEDIUM": "background-color: #FFFBEB; color: #B45309; font-weight: 600; border-radius: 999px;",
            "LOW": "background-color: #F0FDF4; color: #15803D; font-weight: 600; border-radius: 999px;",
        }
        styled_recent = recent_df.style.map(
            lambda priority: priority_styles.get(priority, ""),
            subset=["Priority"],
        )
        with st.container(border=True):
            st.dataframe(styled_recent, use_container_width=True, hide_index=True)


def render_classifier_page() -> None:
    render_page_header(
        "Classify a support ticket",
        "Use AI to identify the likely customer intent and prioritize the ticket for review.",
    )

    sample_messages = {
        "Select a sample ticket...": "",
        "Duplicate Card Charge": "I was charged twice for the same card transaction at the grocery store.",
        "Stolen Card (Urgent)": "My wallet was stolen this morning and someone may be using my card!",
        "ATM Cash Not Dispensed": "I tried withdrawing cash at an ATM, no money came out, but my balance decreased.",
        "Transfer Fee Inquiry": "How much do you charge for an international bank transfer?",
        "Ambiguous / Low-Confidence Query": "Hello can you please check my account thing from yesterday?",
    }

    with st.container(border=True):
        selected_sample = st.selectbox("Example tickets", list(sample_messages.keys()))
        if selected_sample != "Select a sample ticket..." and st.session_state.get("last_sample") != selected_sample:
            st.session_state["ticket_input"] = sample_messages[selected_sample]
            st.session_state["last_sample"] = selected_sample

        customer_message = st.text_area(
            "Customer message",
            key="ticket_input",
            height=170,
            max_chars=2000,
            placeholder="Example: My card payment was charged twice.",
        )
        st.caption("Predictions are probabilistic. Low-confidence matches are flagged for agent review.")

        btn_col1, btn_col2, _ = st.columns([1.25, 1.5, 4])
        with btn_col1:
            analyze_clicked = st.button("Analyze", type="primary", use_container_width=True)
        with btn_col2:
            save_directly_clicked = st.button("Analyze + Save", use_container_width=True)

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
            if st.button("Save to History", type="secondary"):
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
    render_page_header(
        "Ticket history",
        "Review previously analyzed tickets and provide human feedback.",
    )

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

    st.caption(f"Showing {len(tickets)} ticket(s)")
    for ticket in tickets:
        with st.container(border=True):
            title_col, priority_col = st.columns([3, 1])
            with title_col:
                st.markdown(f"#### Ticket #{ticket['id']} · {ticket['predicted_intent_label']}")
                created_at = pd.to_datetime(ticket["created_at"]).strftime("%b %d, %Y · %I:%M %p")
                st.caption(f"Created {created_at}")
            with priority_col:
                st.markdown(priority_badge_html(ticket["priority"]), unsafe_allow_html=True)

            c1, c2, c3 = st.columns([1, 1, 1.4])
            c1.metric("Confidence", f"{ticket['confidence'] * 100:.1f}%")
            c2.metric("Ticket status", ticket["status"].title())
            if ticket.get("low_confidence"):
                c3.markdown(
                    '<span class="review-pill review-pill-needed">Needs review</span>',
                    unsafe_allow_html=True,
                )
            else:
                c3.markdown(
                    '<span class="review-pill review-pill-clear">Review threshold met</span>',
                    unsafe_allow_html=True,
                )

            with st.expander("Ticket details and feedback"):
                st.markdown(f"**Customer Message:** {ticket['customer_message']}")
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
    render_page_header(
        "Analytics",
        "Understand classification quality, ticket patterns, and review workload.",
    )

    ok_stats, stats = api_request("GET", "/analytics")
    if not ok_stats:
        st.error(stats)
        return

    if stats.get("total_tickets", 0) == 0:
        st.info("Analyze and save at least one ticket to unlock analytics charts.")
        return

    c1, c2, c3 = st.columns(3)
    with c1:
        with st.container(border=True):
            st.metric("Total analyzed tickets", stats["total_tickets"])
    with c2:
        with st.container(border=True):
            st.metric("Low-confidence flagged", stats["low_confidence_count"])
    with c3:
        with st.container(border=True):
            st.metric("Agent feedback entries", stats["feedback_count"])

    intent_df = pd.DataFrame(stats.get("intent_counts", []))
    if not intent_df.empty:
        intent_df["Intent"] = intent_df["intent"].str.replace("_", " ").str.title()
        with st.container(border=True):
            st.subheader("Most common issues")
            fig = px.bar(
                intent_df,
                x="Intent",
                y="count",
                color="count",
                color_continuous_scale=["#DBEAFE", "#2563EB"],
            )
            fig.update_layout(xaxis_tickangle=-30, coloraxis_showscale=False)
            st.plotly_chart(style_chart(fig), use_container_width=True)

    col_left, col_right = st.columns(2)
    with col_left:
        with st.container(border=True):
            st.subheader("Tickets by rule-based priority")
            prio_df = pd.DataFrame(
                [{"Priority": k, "Count": v} for k, v in stats["priority_counts"].items()]
            )
            fig_p = px.bar(
                prio_df,
                x="Priority",
                y="Count",
                color="Priority",
                color_discrete_map={"HIGH": "#DC2626", "MEDIUM": "#D97706", "LOW": "#16A34A"},
            )
            st.plotly_chart(style_chart(fig_p), use_container_width=True)

    with col_right:
        with st.container(border=True):
            st.subheader("Confidence score spread")
            scores = stats.get("confidence_scores", [])
            if scores:
                fig_c = px.box(
                    y=[round(s * 100, 1) for s in scores],
                    labels={"y": "Confidence (%)"},
                    color_discrete_sequence=CHART_COLORS,
                )
                st.plotly_chart(style_chart(fig_c), use_container_width=True)


def render_model_info_page() -> None:
    render_page_header(
        "Model information",
        "Transparency into the training data, model selection, and evaluation performance.",
    )

    ok, info = api_request("GET", "/model-info")
    if not ok:
        st.error(info)
        return

    benchmark = info.get("benchmark", {})
    if benchmark:
        splits = benchmark.get("splits", {})
        c1, c2 = st.columns(2)
        with c1:
            render_kpi_card("Dataset", "BANKING77", benchmark.get("dataset", "PolyAI/banking77"), "database")
        with c2:
            render_kpi_card(
                "Intent Classes",
                str(benchmark.get("num_classes", 77)),
                "Fine-grained banking intents",
                "category",
            )

        c3, c4 = st.columns(2)
        with c3:
            render_kpi_card(
                "Dataset Splits",
                f"{splits.get('train', 0):,} / {splits.get('test', 0):,}",
                f"Train / Test (Val: {splits.get('validation', 0):,})",
                "dataset",
            )
        with c4:
            best_name = benchmark.get("best_model", "N/A")
            short_best = best_name.replace(" (Calibrated)", "")
            render_kpi_card("Selected Best Model", short_best, best_name, "verified")

        models_df = pd.DataFrame(benchmark.get("models", []))
        if not models_df.empty:
            with st.container(border=True):
                st.subheader("Model comparison · held-out test set")
                st.caption("The selected validation winner is highlighted; metrics are shown unchanged.")
                best_name = benchmark.get("best_model", "N/A")
                display_cols = [
                    "model_name",
                    "accuracy",
                    "precision_macro",
                    "recall_macro",
                    "f1_macro",
                    "f1_weighted",
                ]
                available_cols = [c for c in display_cols if c in models_df.columns]
                models_display = models_df[available_cols].rename(
                    columns={
                        "model_name": "Model",
                        "accuracy": "Accuracy",
                        "precision_macro": "Precision (macro)",
                        "recall_macro": "Recall (macro)",
                        "f1_macro": "F1 (macro)",
                        "f1_weighted": "F1 (weighted)",
                    }
                )

                def highlight_best_model(row: pd.Series) -> List[str]:
                    if row.get("Model") == best_name:
                        return [
                            "background-color: #EFF6FF; color: #0F172A; font-weight: 600;"
                        ] * len(row)
                    return [""] * len(row)

                st.dataframe(
                    models_display.style.apply(highlight_best_model, axis=1),
                    use_container_width=True,
                    hide_index=True,
                )

        if not models_df.empty:
            melted = models_df.melt(
                id_vars=["model_name"],
                value_vars=["accuracy", "f1_macro", "f1_weighted"],
                var_name="Metric",
                value_name="Score",
            )
            with st.container(border=True):
                st.subheader("Model performance")
                fig = px.bar(
                    melted,
                    x="Metric",
                    y="Score",
                    color="model_name",
                    barmode="group",
                    color_discrete_sequence=CHART_COLORS,
                )
                fig.update_yaxes(range=[0, 1.0])
                st.plotly_chart(style_chart(fig), use_container_width=True)

    st.subheader("Limitations and safeguards")
    with st.container(border=True):
        st.info(
            f"**Priority Attribution:** {info.get('priority_disclaimer', 'Rule-based priority recommendation')}. "
            "Because BANKING77 only provides intent labels, urgency levels are calculated via transparent domain rules."
        )
        safeguards = [
            (
                "Probabilistic output",
                "Intent predictions are decision-support aids and are never guaranteed.",
            ),
            (
                "Low-confidence gate",
                "Predictions below the confidence threshold trigger a human-review warning.",
            ),
            (
                "Safe feedback loop",
                "Human agent corrections are logged to SQLite for scheduled offline retraining rather than instant online mutation.",
            ),
        ]
        safeguard_cols = st.columns(3)
        for column, (title, description) in zip(safeguard_cols, safeguards):
            with column:
                st.markdown(f"**{title}**")
                st.caption(description)


def main() -> None:
    with st.sidebar:
        st.markdown(
            """
            <div class="sidebar-brand">
                <div class="brand-mark"><span class="material-symbols-rounded">support_agent</span></div>
                <div>
                    <div class="brand-name">SupportIQ</div>
                    <div class="brand-caption">AI Customer Support Intelligence</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        navigation_icons = {
            "Dashboard": "▦",
            "Ticket Classifier": "◉",
            "Ticket History": "▤",
            "Analytics": "⌁",
            "Model Information": "ⓘ",
        }
        page = st.radio(
            "Navigation",
            ["Dashboard", "Ticket Classifier", "Ticket History", "Analytics", "Model Information"],
            label_visibility="collapsed",
            format_func=lambda item: f"{navigation_icons[item]}  {item}",
        )
        st.markdown("---")
        ok_health, health = api_request("GET", "/health")
        if ok_health and health.get("status") == "healthy":
            st.markdown(
                f'<div class="api-status api-status-online"><span class="status-dot"></span>API Connected · {health.get("num_classes", 0)} intents</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div class="api-status api-status-offline"><span class="status-dot"></span>API offline or degraded</div>',
                unsafe_allow_html=True,
            )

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
