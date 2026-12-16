"""Executive Supply Chain Command Center Dashboard for APL Logistics."""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="APL Logistics | Supply Chain Command Center",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_PATH = PROJECT_ROOT / "data" / "APL_Logistics.csv"
MODELS_DIR = PROJECT_ROOT / "models"

PALETTE = ["#38BDF8", "#10B981", "#F59E0B", "#F43F5E", "#8B5CF6"]


def inject_custom_css() -> None:
    """Inject Linear/Vercel/Foundry-inspired dark command center CSS."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@500;600;700&display=swap');

        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        }

        /* Hide default Streamlit chrome clutter */
        #MainMenu {visibility: hidden;}
        footer {visibility: hidden;}
        header {background: transparent !important;}
        [data-testid="stDecoration"] {display: none;}

        /* Main canvas spacing */
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            max-width: 1480px;
        }

        /* Sleek sidebar & slate-blue multiselect pills */
        [data-testid="stSidebar"] {
            background-color: #0B1120;
            border-right: 1px solid rgba(148, 163, 184, 0.12);
        }
        span[data-baseweb="tag"] {
            background-color: #1E293B !important;
            border: 1px solid rgba(56, 189, 248, 0.45) !important;
            color: #38BDF8 !important;
            border-radius: 6px !important;
            font-size: 0.78rem !important;
        }
        span[data-baseweb="tag"] svg {
            fill: #38BDF8 !important;
        }

        /* Hero Executive Banner */
        .hero-banner {
            background: linear-gradient(135deg, #0F172A 0%, #1E293B 100%);
            border: 1px solid rgba(56, 189, 248, 0.28);
            border-radius: 14px;
            padding: 1.35rem 1.75rem;
            margin-bottom: 1.25rem;
            box-shadow: 0 10px 30px rgba(0, 0, 0, 0.35), inset 0 1px 0 rgba(255, 255, 255, 0.05);
        }
        .status-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            background: rgba(16, 185, 129, 0.12);
            border: 1px solid rgba(16, 185, 129, 0.35);
            color: #10B981;
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.72rem;
            font-weight: 600;
            letter-spacing: 0.08em;
            padding: 0.25rem 0.7rem;
            border-radius: 999px;
            margin-bottom: 0.65rem;
        }
        .hero-title {
            font-size: 1.75rem;
            font-weight: 700;
            color: #F8FAFC;
            margin: 0;
            letter-spacing: -0.02em;
        }
        .hero-subtitle {
            font-size: 0.92rem;
            color: #94A3B8;
            margin-top: 0.35rem;
            margin-bottom: 0;
        }

        /* Glassmorphic KPI Cards */
        .kpi-grid {
            display: grid;
            grid-template-columns: repeat(5, minmax(0, 1fr));
            gap: 0.9rem;
            margin-bottom: 1.1rem;
        }
        @media (max-width: 1100px) {
            .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
        }
        .kpi-card {
            position: relative;
            background: rgba(15, 23, 42, 0.75);
            backdrop-filter: blur(12px);
            border: 1px solid rgba(56, 189, 248, 0.18);
            border-radius: 12px;
            padding: 1rem 1.15rem 0.95rem 1.15rem;
            overflow: hidden;
            box-shadow: 0 4px 20px rgba(0, 0, 0, 0.25);
        }
        .kpi-accent {
            position: absolute;
            top: 0;
            left: 0;
            right: 0;
            height: 3px;
        }
        .kpi-label {
            font-size: 0.74rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #94A3B8;
            margin-bottom: 0.45rem;
        }
        .kpi-value {
            font-family: 'JetBrains Mono', monospace;
            font-size: 1.55rem;
            font-weight: 700;
            color: #F8FAFC;
            line-height: 1.15;
            margin-bottom: 0.45rem;
        }
        .kpi-badge {
            display: inline-block;
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.72rem;
            font-weight: 500;
            padding: 0.15rem 0.5rem;
            border-radius: 6px;
        }

        /* Automated Commercial Intelligence Brief */
        .intel-brief {
            background: linear-gradient(90deg, rgba(56, 189, 248, 0.08) 0%, rgba(15, 23, 42, 0.8) 100%);
            border: 1px solid rgba(56, 189, 248, 0.25);
            border-left: 4px solid #38BDF8;
            border-radius: 10px;
            padding: 0.9rem 1.2rem;
            margin-bottom: 1.1rem;
            color: #E2E8F0;
            font-size: 0.88rem;
            line-height: 1.55;
        }
        .intel-brief strong {
            color: #F8FAFC;
        }
        .intel-highlight {
            font-family: 'JetBrains Mono', monospace;
            color: #38BDF8;
            font-weight: 600;
        }
        .intel-warn {
            font-family: 'JetBrains Mono', monospace;
            color: #F43F5E;
            font-weight: 600;
        }
        .intel-good {
            font-family: 'JetBrains Mono', monospace;
            color: #10B981;
            font-weight: 600;
        }

        /* Pill-style Navigation Tabs */
        .stTabs [data-baseweb="tab-list"] {
            gap: 0.5rem;
            background: rgba(15, 23, 42, 0.65);
            padding: 0.4rem;
            border-radius: 12px;
            border: 1px solid rgba(148, 163, 184, 0.14);
        }
        .stTabs [data-baseweb="tab"] {
            border-radius: 8px;
            padding: 0.5rem 1rem;
            color: #94A3B8;
            font-weight: 500;
            font-size: 0.88rem;
            border: none !important;
            background: transparent;
        }
        .stTabs [aria-selected="true"] {
            background: rgba(56, 189, 248, 0.14) !important;
            color: #38BDF8 !important;
            font-weight: 600 !important;
            border: 1px solid rgba(56, 189, 248, 0.35) !important;
        }
        .stTabs [data-baseweb="tab-highlight"] {
            display: none;
        }
        /* Active Slice Telemetry Card in Sidebar */
        .telemetry-card {
            background: rgba(15, 23, 42, 0.85);
            border: 1px solid rgba(56, 189, 248, 0.25);
            border-radius: 10px;
            padding: 0.85rem 1rem;
            margin-top: 0.75rem;
        }
        .telemetry-title {
            font-size: 0.7rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #94A3B8;
            margin-bottom: 0.35rem;
        }
        .telemetry-value {
            font-family: 'JetBrains Mono', monospace;
            font-size: 1.15rem;
            font-weight: 700;
            color: #F8FAFC;
        }
        .telemetry-sub {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.72rem;
            color: #38BDF8;
            margin-top: 0.2rem;
        }
        .telemetry-badge {
            display: inline-block;
            margin-top: 0.5rem;
            background: rgba(16, 185, 129, 0.14);
            border: 1px solid rgba(16, 185, 129, 0.35);
            color: #10B981;
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.7rem;
            font-weight: 600;
            padding: 0.2rem 0.55rem;
            border-radius: 6px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def style_fig(fig: go.Figure, height: int = 400, title: str | None = None) -> go.Figure:
    """Apply unified dark command-center Plotly styling."""
    layout_kwargs = dict(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.45)",
        font=dict(family="Inter, sans-serif", color="#E2E8F0", size=12),
        margin=dict(l=16, r=16, t=48 if title or fig.layout.title.text else 24, b=16),
        hoverlabel=dict(
            bgcolor="#0F172A",
            bordercolor="rgba(56, 189, 248, 0.45)",
            font=dict(family="Inter, sans-serif", color="#F8FAFC", size=12),
        ),
        legend=dict(
            bgcolor="rgba(15,23,42,0.5)",
            bordercolor="rgba(148,163,184,0.15)",
            borderwidth=1,
            font=dict(size=11, color="#CBD5E1"),
        ),
    )
    if title:
        layout_kwargs["title"] = dict(text=title, font=dict(size=15, color="#F8FAFC", family="Inter, sans-serif"))
    fig.update_layout(**layout_kwargs)
    fig.update_xaxes(
        gridcolor="rgba(148,163,184,0.08)",
        zerolinecolor="rgba(148,163,184,0.12)",
        tickfont=dict(color="#94A3B8", size=11),
    )
    fig.update_yaxes(
        gridcolor="rgba(148,163,184,0.08)",
        zerolinecolor="rgba(148,163,184,0.12)",
        tickfont=dict(color="#94A3B8", size=11),
    )
    return fig


@st.cache_data(show_spinner="Loading supply chain telemetry...")
def load_orders() -> pd.DataFrame:
    """Load and preprocess order-level dataset."""
    try:
        df = pd.read_csv(DATA_PATH, encoding="utf-8")
    except UnicodeDecodeError:
        df = pd.read_csv(DATA_PATH, encoding="latin1")

    df = df[df["Sales"] > 0].copy()
    df["Profit Margin (%)"] = (df["Order Profit Per Order"] / df["Sales"]) * 100.0
    df["Is_Profitable"] = (df["Order Profit Per Order"] > 0).astype(int)
    df["Is_Loss"] = (df["Order Profit Per Order"] < 0).astype(int)
    return df


@st.cache_data(show_spinner="Loading customer segmentation outputs...")
def load_customer_segments() -> pd.DataFrame:
    """Load K-Means customer segmentation table."""
    return pd.read_csv(MODELS_DIR / "customer_segments.csv")


@st.cache_resource(show_spinner="Loading trained ML profitability model...")
def load_rf_model():
    """Load trained Random Forest profitability pipeline."""
    return joblib.load(MODELS_DIR / "rf_profit_model.pkl")


def format_currency(val: float) -> str:
    if abs(val) >= 1_000_000:
        return f"${val / 1_000_000:,.2f}M"
    if abs(val) >= 1_000:
        return f"${val / 1_000:,.2f}K"
    return f"${val:,.2f}"


def render_kpi_cards(
    total_revenue: float,
    total_profit: float,
    profit_margin: float,
    discount_erosion: float,
    loss_making_pct: float,
    order_count: int,
) -> None:
    """Render 5 glassmorphic HTML KPI cards."""
    cards = [
        (
            "Total Gross Revenue",
            format_currency(total_revenue),
            f"{order_count:,} Orders",
            "#38BDF8",
            "rgba(56, 189, 248, 0.14)",
            "#38BDF8",
        ),
        (
            "Total Net Profit",
            format_currency(total_profit),
            "Net Contribution",
            "#10B981",
            "rgba(16, 185, 129, 0.14)",
            "#10B981",
        ),
        (
            "Profit Margin (%)",
            f"{profit_margin:.2f}%",
            "Gross Realized",
            "#8B5CF6",
            "rgba(139, 92, 246, 0.14)",
            "#A78BFA",
        ),
        (
            "Discount Erosion ($)",
            format_currency(discount_erosion),
            "Promotional Leakage",
            "#F59E0B",
            "rgba(245, 158, 11, 0.14)",
            "#FBBF24",
        ),
        (
            "Loss-Making Orders",
            f"{loss_making_pct:.2f}%",
            "Negative Profit Share",
            "#F43F5E",
            "rgba(244, 63, 94, 0.14)",
            "#FB7185",
        ),
    ]
    card_html = ['<div class="kpi-grid">']
    for label, value, badge, accent, badge_bg, badge_fg in cards:
        card_html.append(
            f'<div class="kpi-card">'
            f'<div class="kpi-accent" style="background:{accent};"></div>'
            f'<div class="kpi-label">{label}</div>'
            f'<div class="kpi-value">{value}</div>'
            f'<span class="kpi-badge" style="background:{badge_bg};color:{badge_fg};">{badge}</span>'
            f'</div>'
        )
    card_html.append("</div>")
    st.markdown("".join(card_html), unsafe_allow_html=True)


def render_intel_brief(filtered: pd.DataFrame) -> None:
    """Render dynamic Automated Commercial Intelligence Brief."""
    mkt_grp = filtered.groupby("Market", as_index=False).agg(
        Sales=("Sales", "sum"), Profit=("Order Profit Per Order", "sum")
    )
    mkt_grp["Margin"] = np.where(mkt_grp["Sales"] > 0, (mkt_grp["Profit"] / mkt_grp["Sales"]) * 100.0, 0.0)
    top_mkt = mkt_grp.sort_values("Profit", ascending=False).iloc[0]

    cat_grp = filtered.groupby("Category Name", as_index=False).agg(
        Sales=("Sales", "sum"), Profit=("Order Profit Per Order", "sum"), Orders=("Sales", "count")
    )
    cat_grp["Margin"] = np.where(cat_grp["Sales"] > 0, (cat_grp["Profit"] / cat_grp["Sales"]) * 100.0, 0.0)
    trap_cat = cat_grp.sort_values("Margin", ascending=True).iloc[0]

    low_disc = filtered[filtered["Order Item Discount Rate"] <= 0.10]
    high_disc = filtered[filtered["Order Item Discount Rate"] > 0.10]
    low_avg = low_disc["Order Profit Per Order"].mean() if not low_disc.empty else 0.0
    high_avg = high_disc["Order Profit Per Order"].mean() if not high_disc.empty else 0.0
    spread = low_avg - high_avg

    with st.expander("⚡ Automated Commercial Intelligence Brief", expanded=True):
        brief_html = (
            f'<div class="intel-brief">'
            f'<strong>#1 Profit-Driving Market:</strong> <span class="intel-good">{top_mkt["Market"]}</span> '
            f'leads the selected slice with <span class="intel-good">{format_currency(top_mkt["Profit"])}</span> net profit '
            f'at a <span class="intel-good">{top_mkt["Margin"]:.2f}%</span> margin.<br/>'
            f'<strong>#1 Margin-Trap Category:</strong> <span class="intel-warn">{trap_cat["Category Name"]}</span> '
            f'yields only <span class="intel-warn">{trap_cat["Margin"]:.2f}%</span> margin across '
            f'<span class="intel-highlight">{int(trap_cat["Orders"]):,}</span> orders — candidate for SKU repricing or freight audit.<br/>'
            f'<strong>Optimal Discount Guardrail (&le;10%):</strong> Orders capped at &le;10% discount average '
            f'<span class="intel-good">${low_avg:,.2f}</span> profit/order vs. '
            f'<span class="intel-warn">${high_avg:,.2f}</span> above 10% '
            f'(<span class="intel-highlight">+${spread:,.2f}/order</span> margin preservation).'
            f'</div>'
        )
        st.markdown(brief_html, unsafe_allow_html=True)


def main() -> None:
    inject_custom_css()

    st.markdown(
        '<div class="hero-banner">'
        '<div class="status-pill">● LIVE TELEMETRY | KWE / APL LOGISTICS</div>'
        '<h1 class="hero-title">Global Supply Chain &amp; Margin Command Center</h1>'
        '<p class="hero-subtitle">'
        'Executive profitability telemetry, K-Means customer value stratification, and Random Forest order-risk simulation across 180,519 global shipments.'
        '</p>'
        '</div>',
        unsafe_allow_html=True,
    )

    df = load_orders()
    cust_df = load_customer_segments()
    rf_model = load_rf_model()

    # --- Executive Control Deck Sidebar ---
    markets = sorted(df["Market"].dropna().unique().tolist())
    segments = sorted(df["Customer Segment"].dropna().unique().tolist())
    categories = sorted(df["Category Name"].dropna().unique().tolist())
    shipping_modes = sorted(df["Shipping Mode"].dropna().unique().tolist())
    scenario_options = [
        "All Global Orders",
        "High-Margin Clean Orders",
        "Discount Erosion Audit (>15%)",
        "Late Delivery Risk Only",
    ]

    def reset_filters() -> None:
        st.session_state["ctrl_scenario"] = "All Global Orders"
        st.session_state["ctrl_excl_fraud"] = False
        st.session_state["ctrl_markets"] = markets
        st.session_state["ctrl_regions"] = []
        st.session_state["ctrl_segments"] = segments
        st.session_state["ctrl_categories"] = []
        st.session_state["ctrl_products"] = []
        st.session_state["ctrl_discount_range"] = (0, 25)
        st.session_state["ctrl_shipping"] = shipping_modes

    st.sidebar.markdown("### 🎛️ Control Deck")
    st.sidebar.button("↺ Reset All Filters", on_click=reset_filters, width="stretch")

    with st.sidebar.expander("1. Scope & Scenario Presets", expanded=True):
        scenario = st.pills(
            "Quick Scenario Preset",
            options=scenario_options,
            default="All Global Orders",
            selection_mode="single",
            key="ctrl_scenario",
        )
        exclude_canceled_fraud = st.toggle(
            "Exclude Canceled & Suspected Fraud",
            value=False,
            key="ctrl_excl_fraud",
            help="Remove CANCELED and SUSPECTED_FRAUD orders from active telemetry.",
        )

    with st.sidebar.expander("2. Market & Regional Drilldown", expanded=True):
        selected_markets = st.pills(
            "Markets",
            options=markets,
            default=markets,
            selection_mode="multi",
            key="ctrl_markets",
        )
        available_regions = sorted(
            df[df["Market"].isin(selected_markets)]["Order Region"].dropna().unique().tolist()
        )
        selected_regions = st.multiselect(
            "Order Region (optional)",
            options=available_regions,
            default=[],
            placeholder="All Regions",
            key="ctrl_regions",
        )

    with st.sidebar.expander("3. Segment & Product Hierarchy", expanded=False):
        selected_segments = st.pills(
            "Customer Segments",
            options=segments,
            default=segments,
            selection_mode="multi",
            key="ctrl_segments",
        )
        selected_categories = st.multiselect(
            "Category Name (optional)",
            options=categories,
            default=[],
            placeholder="All 50 Categories",
            key="ctrl_categories",
        )
        active_categories = selected_categories if selected_categories else categories
        available_products = sorted(
            df[df["Category Name"].isin(active_categories)]["Product Name"].dropna().unique().tolist()
        )
        selected_products = st.multiselect(
            "Product Name (optional)",
            options=available_products,
            default=[],
            placeholder="All Products",
            key="ctrl_products",
        )

    with st.sidebar.expander("4. Commercial & Logistics Controls", expanded=False):
        discount_range = st.slider(
            "Discount Rate Range (%)",
            min_value=0,
            max_value=25,
            value=(0, 25),
            key="ctrl_discount_range",
        )
        selected_shipping = st.pills(
            "Shipping Mode",
            options=shipping_modes,
            default=shipping_modes,
            selection_mode="multi",
            key="ctrl_shipping",
        )

    # Apply hierarchical & scenario filters
    filtered = df[
        df["Market"].isin(selected_markets)
        & df["Customer Segment"].isin(selected_segments)
        & df["Category Name"].isin(active_categories)
        & df["Shipping Mode"].isin(selected_shipping)
        & (df["Order Item Discount Rate"] >= discount_range[0] / 100.0)
        & (df["Order Item Discount Rate"] <= discount_range[1] / 100.0)
    ]
    if selected_regions:
        filtered = filtered[filtered["Order Region"].isin(selected_regions)]
    if selected_products:
        filtered = filtered[filtered["Product Name"].isin(selected_products)]
    if exclude_canceled_fraud:
        filtered = filtered[~filtered["Order Status"].isin(["CANCELED", "SUSPECTED_FRAUD"])]

    if scenario == "High-Margin Clean Orders":
        filtered = filtered[
            (~filtered["Order Status"].isin(["CANCELED", "SUSPECTED_FRAUD"]))
            & (filtered["Order Profit Per Order"] > 0)
        ]
    elif scenario == "Discount Erosion Audit (>15%)":
        filtered = filtered[filtered["Order Item Discount Rate"] > 0.15]
    elif scenario == "Late Delivery Risk Only":
        filtered = filtered[filtered["Delivery Status"] == "Late delivery"]

    slice_pct = (len(filtered) / len(df)) * 100.0 if len(df) > 0 else 0.0
    st.sidebar.markdown(
        f'<div class="telemetry-card">'
        f'<div class="telemetry-title">Active Slice Telemetry</div>'
        f'<div class="telemetry-value">{len(filtered):,} / {len(df):,}</div>'
        f'<div class="telemetry-sub">{slice_pct:.1f}% of global dataset</div>'
        f'<span class="telemetry-badge">RF Accuracy: 80.63%</span>'
        f'</div>',
        unsafe_allow_html=True,
    )

    if filtered.empty:
        st.warning("No orders match the current sidebar filter selection. Adjust filters to view analytics.")
        return

    # --- Top Glassmorphic KPI Cards ---
    total_revenue = filtered["Sales"].sum()
    total_profit = filtered["Order Profit Per Order"].sum()
    profit_margin = (total_profit / total_revenue) * 100.0 if total_revenue > 0 else 0.0
    discount_erosion = filtered["Order Item Discount"].sum()
    loss_making_pct = filtered["Is_Loss"].mean() * 100.0

    render_kpi_cards(
        total_revenue=total_revenue,
        total_profit=total_profit,
        profit_margin=profit_margin,
        discount_erosion=discount_erosion,
        loss_making_pct=loss_making_pct,
        order_count=len(filtered),
    )

    # --- Dynamic Executive Insights Brief ---
    render_intel_brief(filtered)

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "📊 Revenue & Profit Overview",
            "👥 Customer Value & ML Segmentation",
            "🏷️ Product & Category Performance",
            "💸 Discount Impact & What-If Simulator",
        ]
    )

    # --- Tab 1: Revenue & Profit Overview ---
    with tab1:
        with st.container(border=True):
            st.subheader("Global Market Comparison")
            market_agg = (
                filtered.groupby("Market", as_index=False)
                .agg(
                    Orders=("Sales", "count"),
                    Gross_Sales=("Sales", "sum"),
                    Net_Profit=("Order Profit Per Order", "sum"),
                )
            )
            market_agg["Profit_Margin_Pct"] = (market_agg["Net_Profit"] / market_agg["Gross_Sales"]) * 100.0

            c1, c2 = st.columns(2)
            with c1:
                fig_mkt = px.bar(
                    market_agg.sort_values("Gross_Sales", ascending=False),
                    x="Market",
                    y=["Gross_Sales", "Net_Profit"],
                    barmode="group",
                    color_discrete_sequence=[PALETTE[0], PALETTE[1]],
                    labels={"value": "USD ($)", "variable": "Metric"},
                )
                st.plotly_chart(style_fig(fig_mkt, 380, "Gross Sales vs. Net Profit by Market ($)"), width="stretch")
            with c2:
                fig_mkt_margin = px.bar(
                    market_agg.sort_values("Profit_Margin_Pct", ascending=False),
                    x="Market",
                    y="Profit_Margin_Pct",
                    color="Profit_Margin_Pct",
                    color_continuous_scale=["#F43F5E", "#F59E0B", "#10B981"],
                    labels={"Profit_Margin_Pct": "Margin (%)"},
                )
                st.plotly_chart(style_fig(fig_mkt_margin, 380, "Realized Profit Margin (%) by Market"), width="stretch")

        with st.container(border=True):
            st.subheader("Regional Quadrant & Country Profit Leaders")
            q1, q2 = st.columns([3, 2])
            with q1:
                region_agg = (
                    filtered.groupby(["Market", "Order Region"], as_index=False)
                    .agg(
                        Orders=("Sales", "count"),
                        Sales=("Sales", "sum"),
                        Profit=("Order Profit Per Order", "sum"),
                    )
                )
                region_agg["Margin_Pct"] = (region_agg["Profit"] / region_agg["Sales"]) * 100.0
                avg_sales = region_agg["Sales"].mean()
                avg_profit = region_agg["Profit"].mean()

                fig_quad = px.scatter(
                    region_agg,
                    x="Sales",
                    y="Profit",
                    size="Orders",
                    color="Margin_Pct",
                    hover_name="Order Region",
                    hover_data=["Market", "Orders"],
                    color_continuous_scale=["#F43F5E", "#F59E0B", "#10B981"],
                    size_max=42,
                    labels={"Sales": "Gross Sales ($)", "Profit": "Net Profit ($)", "Margin_Pct": "Margin %"},
                )
                fig_quad.add_vline(
                    x=avg_sales,
                    line_dash="dash",
                    line_color="rgba(148,163,184,0.45)",
                    annotation_text="Avg Sales",
                    annotation_font_color="#94A3B8",
                )
                fig_quad.add_hline(
                    y=avg_profit,
                    line_dash="dash",
                    line_color="rgba(148,163,184,0.45)",
                    annotation_text="Avg Profit",
                    annotation_font_color="#94A3B8",
                )
                st.plotly_chart(
                    style_fig(fig_quad, 430, "Regional Bubble Quadrant (Sales vs. Net Profit, Size = Orders)"),
                    width="stretch",
                )

            with q2:
                country_agg = (
                    filtered.groupby("Order Country", as_index=False)
                    .agg(Net_Profit=("Order Profit Per Order", "sum"), Sales=("Sales", "sum"))
                    .sort_values("Net_Profit", ascending=False)
                    .head(10)
                )
                country_agg["Margin_Pct"] = (country_agg["Net_Profit"] / country_agg["Sales"]) * 100.0
                fig_ctry = px.bar(
                    country_agg,
                    x="Net_Profit",
                    y="Order Country",
                    orientation="h",
                    color="Margin_Pct",
                    color_continuous_scale=["#38BDF8", "#10B981"],
                    labels={"Net_Profit": "Net Profit ($)", "Order Country": ""},
                )
                fig_ctry.update_layout(yaxis={"categoryorder": "total ascending"})
                st.plotly_chart(style_fig(fig_ctry, 430, "Top 10 Countries by Net Profit ($)"), width="stretch")

        with st.container(border=True):
            st.subheader("Fulfillment & Logistics Profit Impact")
            s1, s2 = st.columns(2)
            with s1:
                ship_agg = (
                    filtered.groupby("Shipping Mode", as_index=False)
                    .agg(
                        Total_Profit=("Order Profit Per Order", "sum"),
                        Avg_Profit=("Order Profit Per Order", "mean"),
                    )
                )
                fig_ship = px.bar(
                    ship_agg.sort_values("Total_Profit", ascending=False),
                    x="Shipping Mode",
                    y="Total_Profit",
                    color="Avg_Profit",
                    color_continuous_scale=["#38BDF8", "#10B981"],
                    labels={"Total_Profit": "Total Profit ($)", "Avg_Profit": "Avg Profit ($)"},
                )
                st.plotly_chart(style_fig(fig_ship, 360, "Total & Avg Profit by Shipping Mode"), width="stretch")
            with s2:
                deliv_agg = (
                    filtered.groupby("Delivery Status", as_index=False)
                    .agg(
                        Total_Profit=("Order Profit Per Order", "sum"),
                        Avg_Profit=("Order Profit Per Order", "mean"),
                    )
                )
                fig_deliv = px.bar(
                    deliv_agg.sort_values("Total_Profit", ascending=False),
                    x="Delivery Status",
                    y="Total_Profit",
                    color="Avg_Profit",
                    color_continuous_scale=["#F43F5E", "#F59E0B", "#10B981"],
                    labels={"Total_Profit": "Total Profit ($)", "Avg_Profit": "Avg Profit ($)"},
                )
                st.plotly_chart(style_fig(fig_deliv, 360, "Total & Avg Profit by Delivery Status"), width="stretch")

    # --- Tab 2: Customer Value & ML Segmentation ---
    with tab2:
        cust_filtered = cust_df[cust_df["Customer_Segment"].isin(selected_segments)].copy()
        if cust_filtered.empty:
            st.info("No customers match the selected Customer Segment filter.")
        else:
            with st.container(border=True):
                st.subheader("K-Means Customer Value Tiers (k=4)")
                tier_table = (
                    cust_filtered.groupby("Value_Tier", as_index=False)
                    .agg(
                        Customers=("Customer Id", "count"),
                        Avg_Orders=("Total_Orders", "mean"),
                        Avg_Sales=("Total_Sales", "mean"),
                        Avg_Profit=("Total_Profit", "mean"),
                        Avg_Discount_Pct=("Avg_Discount", lambda s: s.mean() * 100.0),
                        Total_Profit_Contribution=("Total_Profit", "sum"),
                    )
                    .sort_values("Avg_Profit", ascending=False)
                )
                st.dataframe(
                    tier_table.style.format(
                        {
                            "Customers": "{:,}",
                            "Avg_Orders": "{:.2f}",
                            "Avg_Sales": "${:,.2f}",
                            "Avg_Profit": "${:,.2f}",
                            "Avg_Discount_Pct": "{:.2f}%",
                            "Total_Profit_Contribution": "${:,.2f}",
                        }
                    ),
                    width="stretch",
                    hide_index=True,
                )

            with st.container(border=True):
                col_sc, col_pareto = st.columns(2)
                with col_sc:
                    sample_cust = cust_filtered.sample(min(4000, len(cust_filtered)), random_state=42)
                    fig_cluster = px.scatter(
                        sample_cust,
                        x="Total_Sales",
                        y="Total_Profit",
                        color="Value_Tier",
                        color_discrete_sequence=PALETTE,
                        hover_data=["Customer_Name", "Total_Orders", "Avg_Discount"],
                        labels={"Total_Sales": "Total Sales ($)", "Total_Profit": "Total Profit ($)"},
                    )
                    st.plotly_chart(
                        style_fig(fig_cluster, 400, "K-Means Clusters: Total Sales vs. Total Profit"),
                        width="stretch",
                    )

                with col_pareto:
                    pareto_df = cust_filtered.sort_values("Total_Profit", ascending=False).reset_index(drop=True)
                    pareto_df["Cust_Pct"] = ((pareto_df.index + 1) / len(pareto_df)) * 100.0
                    total_cust_profit = pareto_df["Total_Profit"].sum()
                    pareto_df["Cum_Profit_Pct"] = (
                        (pareto_df["Total_Profit"].cumsum() / total_cust_profit) * 100.0
                        if total_cust_profit != 0
                        else 0.0
                    )
                    pareto_sampled = pareto_df.iloc[:: max(1, len(pareto_df) // 300)].copy()

                    fig_pareto = go.Figure()
                    fig_pareto.add_trace(
                        go.Scatter(
                            x=pareto_sampled["Cust_Pct"],
                            y=pareto_sampled["Cum_Profit_Pct"],
                            mode="lines",
                            fill="tozeroy",
                            line=dict(color="#38BDF8", width=2.5),
                            fillcolor="rgba(56, 189, 248, 0.14)",
                            name="Cumulative Profit %",
                        )
                    )
                    fig_pareto.add_hline(
                        y=80,
                        line_dash="dash",
                        line_color="#10B981",
                        annotation_text="80% Profit Threshold",
                        annotation_font_color="#10B981",
                    )
                    fig_pareto.update_xaxes(title_text="Cumulative % of Customers (Ranked by Profit)")
                    fig_pareto.update_yaxes(title_text="Cumulative % of Net Profit")
                    st.plotly_chart(
                        style_fig(fig_pareto, 400, "Pareto Profit Concentration Curve"),
                        width="stretch",
                    )

            with st.container(border=True):
                col_pie, col_tbl = st.columns([1, 2])
                with col_pie:
                    seg_counts = (
                        cust_filtered.groupby("Customer_Segment", as_index=False)["Customer Id"]
                        .count()
                        .rename(columns={"Customer Id": "Customers"})
                    )
                    fig_pie = px.pie(
                        seg_counts,
                        names="Customer_Segment",
                        values="Customers",
                        hole=0.5,
                        color_discrete_sequence=PALETTE,
                    )
                    st.plotly_chart(style_fig(fig_pie, 340, "Customer Segment Mix"), width="stretch")

                with col_tbl:
                    t10_col, b10_col = st.columns(2)
                    display_cols = ["Customer_Name", "Customer_Segment", "Total_Orders", "Total_Sales", "Total_Profit"]
                    with t10_col:
                        st.markdown("**Top 10 Most Profitable Customers**")
                        top10 = cust_filtered.sort_values("Total_Profit", ascending=False).head(10)[display_cols]
                        st.dataframe(top10, width="stretch", hide_index=True)
                    with b10_col:
                        st.markdown("**Bottom 10 Lowest-Profit Customers**")
                        bot10 = cust_filtered.sort_values("Total_Profit", ascending=True).head(10)[display_cols]
                        st.dataframe(bot10, width="stretch", hide_index=True)

    # --- Tab 3: Product & Category Performance ---
    with tab3:
        cat_agg = (
            filtered.groupby("Category Name", as_index=False)
            .agg(
                Orders=("Sales", "count"),
                Total_Sales=("Sales", "sum"),
                Total_Profit=("Order Profit Per Order", "sum"),
            )
        )
        cat_agg["Profit_Margin_Pct"] = (cat_agg["Total_Profit"] / cat_agg["Total_Sales"]) * 100.0

        with st.container(border=True):
            p1, p2 = st.columns(2)
            with p1:
                top15_cat = cat_agg.sort_values("Total_Profit", ascending=False).head(15)
                fig_top_cat = px.bar(
                    top15_cat,
                    x="Total_Profit",
                    y="Category Name",
                    orientation="h",
                    color="Profit_Margin_Pct",
                    color_continuous_scale=["#38BDF8", "#10B981"],
                    labels={"Total_Profit": "Net Profit ($)", "Category Name": ""},
                )
                fig_top_cat.update_layout(yaxis={"categoryorder": "total ascending"})
                st.plotly_chart(style_fig(fig_top_cat, 440, "Top 15 Most Profitable Categories ($)"), width="stretch")

            with p2:
                low15_cat = cat_agg.sort_values("Profit_Margin_Pct", ascending=True).head(15)
                fig_low_cat = px.bar(
                    low15_cat,
                    x="Profit_Margin_Pct",
                    y="Category Name",
                    orientation="h",
                    color="Profit_Margin_Pct",
                    color_continuous_scale=["#F43F5E", "#F59E0B"],
                    labels={"Profit_Margin_Pct": "Profit Margin (%)", "Category Name": ""},
                )
                fig_low_cat.update_layout(yaxis={"categoryorder": "total descending"})
                st.plotly_chart(style_fig(fig_low_cat, 440, "Lowest Margin Categories (Margin Traps)"), width="stretch")

        with st.container(border=True):
            st.subheader("Searchable Product Margin Audit Table")
            search_query = st.text_input("Search Product or Category Name", placeholder="e.g., Nike, Fishing, Cleats...")
            prod_agg = (
                filtered.groupby(["Product Name", "Category Name"], as_index=False)
                .agg(
                    Orders=("Sales", "count"),
                    Total_Sales=("Sales", "sum"),
                    Total_Profit=("Order Profit Per Order", "sum"),
                    Avg_Discount_Pct=("Order Item Discount Rate", lambda s: s.mean() * 100.0),
                )
            )
            prod_agg["Profit_Margin_Pct"] = (prod_agg["Total_Profit"] / prod_agg["Total_Sales"]) * 100.0
            if search_query.strip():
                mask = (
                    prod_agg["Product Name"].str.contains(search_query, case=False, na=False)
                    | prod_agg["Category Name"].str.contains(search_query, case=False, na=False)
                )
                prod_agg = prod_agg[mask]

            st.dataframe(
                prod_agg.sort_values("Total_Profit", ascending=False).style.format(
                    {
                        "Orders": "{:,}",
                        "Total_Sales": "${:,.2f}",
                        "Total_Profit": "${:,.2f}",
                        "Avg_Discount_Pct": "{:.2f}%",
                        "Profit_Margin_Pct": "{:.2f}%",
                    }
                ),
                width="stretch",
                hide_index=True,
            )

    # --- Tab 4: Discount Impact & What-If Simulator ---
    with tab4:
        with st.container(border=True):
            d1, d2 = st.columns(2)
            with d1:
                disc_curve = (
                    filtered.groupby("Order Item Discount Rate", as_index=False)
                    .agg(Avg_Profit=("Order Profit Per Order", "mean"))
                )
                disc_curve["Discount_Pct"] = disc_curve["Order Item Discount Rate"] * 100.0
                fig_disc_line = px.line(
                    disc_curve,
                    x="Discount_Pct",
                    y="Avg_Profit",
                    markers=True,
                    color_discrete_sequence=[PALETTE[0]],
                    labels={"Discount_Pct": "Discount Rate (%)", "Avg_Profit": "Avg Order Profit ($)"},
                )
                fig_disc_line.add_vline(
                    x=10,
                    line_dash="dash",
                    line_color="#10B981",
                    annotation_text="Optimal Cap (10%)",
                    annotation_font_color="#10B981",
                )
                st.plotly_chart(style_fig(fig_disc_line, 380, "Discount Rate (%) vs. Avg Order Profit ($)"), width="stretch")

            with d2:
                disc_box_df = filtered[["Order Item Discount Rate", "Profit Margin (%)"]].copy()
                disc_box_df["Discount Bucket"] = pd.cut(
                    disc_box_df["Order Item Discount Rate"] * 100.0,
                    bins=[-0.1, 0.0, 5.0, 10.0, 15.0, 20.0, 25.1],
                    labels=["0%", "1-5%", "6-10%", "11-15%", "16-20%", "21-25%"],
                )
                box_sample = disc_box_df.sample(min(25000, len(disc_box_df)), random_state=42)
                fig_box = px.box(
                    box_sample,
                    x="Discount Bucket",
                    y="Profit Margin (%)",
                    color="Discount Bucket",
                    color_discrete_sequence=["#10B981", "#38BDF8", "#8B5CF6", "#F59E0B", "#FB7185", "#F43F5E"],
                )
                fig_box.update_layout(showlegend=False)
                fig_box.update_yaxes(range=[-100, 60])
                st.plotly_chart(
                    style_fig(fig_box, 380, "Profit Margin (%) Distribution Across Discount Buckets"),
                    width="stretch",
                )

        with st.container(border=True):
            st.subheader("🎛️ Interactive What-If Discount & Margin Simulator (ML + Financial Waterfall)")
            sim_c1, sim_c2, sim_c3 = st.columns(3)
            with sim_c1:
                sim_price = st.number_input("Product Price ($)", min_value=1.0, max_value=5000.0, value=199.99, step=10.0)
                sim_qty = st.slider("Order Item Quantity", min_value=1, max_value=10, value=2)
            with sim_c2:
                sim_discount_pct = st.slider("Proposed Discount Rate (%)", min_value=0, max_value=25, value=10, step=1)
                sim_cost_ratio_pct = st.slider(
                    "Operating Cost Ratio (% of Gross Revenue)",
                    min_value=50,
                    max_value=95,
                    value=87,
                    help="Baseline dataset operating cost ratio is ~86.9%.",
                )
            with sim_c3:
                sim_market = st.selectbox("Market", markets)
                sim_segment = st.selectbox("Customer Segment", segments)
                sim_shipping = st.selectbox(
                    "Shipping Mode",
                    sorted(df["Shipping Mode"].dropna().unique().tolist()),
                )

            disc_rate = sim_discount_pct / 100.0
            gross_sales = sim_price * sim_qty
            discount_dollars = gross_sales * disc_rate
            realized_sales = gross_sales - discount_dollars
            operating_cost = gross_sales * (sim_cost_ratio_pct / 100.0)
            net_profit = realized_sales - operating_cost
            simulated_margin = (net_profit / realized_sales) * 100.0 if realized_sales > 0 else 0.0

            input_df = pd.DataFrame(
                [
                    {
                        "Order Item Discount Rate": disc_rate,
                        "Order Item Quantity": sim_qty,
                        "Product Price": sim_price,
                        "Market": sim_market,
                        "Customer Segment": sim_segment,
                        "Shipping Mode": sim_shipping,
                    }
                ]
            )
            prob_profitable = float(rf_model.predict_proba(input_df)[0][1]) * 100.0

            r1, r2, r3, r4 = st.columns(4)
            r1.metric("Gross Revenue", f"${gross_sales:,.2f}")
            r2.metric("Realized Net Sales", f"${realized_sales:,.2f}", f"-${discount_dollars:,.2f} discount")
            r3.metric("Simulated Net Profit", f"${net_profit:,.2f}")
            r4.metric("Simulated Margin (%)", f"{simulated_margin:.2f}%")

            g_col, w_col = st.columns([2, 3])
            with g_col:
                fig_gauge = go.Figure(
                    go.Indicator(
                        mode="gauge+number",
                        value=prob_profitable,
                        number={"suffix": "%", "font": {"family": "JetBrains Mono", "size": 34, "color": "#F8FAFC"}},
                        title={"text": "RF Model: Profitability Probability", "font": {"size": 14, "color": "#CBD5E1"}},
                        gauge={
                            "axis": {"range": [0, 100], "tickcolor": "#94A3B8"},
                            "bar": {"color": "#38BDF8"},
                            "bgcolor": "rgba(15,23,42,0.6)",
                            "steps": [
                                {"range": [0, 50], "color": "rgba(244,63,94,0.28)"},
                                {"range": [50, 75], "color": "rgba(245,158,11,0.25)"},
                                {"range": [75, 100], "color": "rgba(16,185,129,0.28)"},
                            ],
                        },
                    )
                )
                st.plotly_chart(style_fig(fig_gauge, 330), width="stretch")

            with w_col:
                fig_waterfall = go.Figure(
                    go.Waterfall(
                        orientation="v",
                        measure=["absolute", "relative", "relative", "total"],
                        x=["Gross Revenue", "Discount Deduction", "Operating Cost", "Net Profit"],
                        y=[gross_sales, -discount_dollars, -operating_cost, net_profit],
                        text=[
                            f"${gross_sales:,.2f}",
                            f"-${discount_dollars:,.2f}",
                            f"-${operating_cost:,.2f}",
                            f"${net_profit:,.2f}",
                        ],
                        textposition="outside",
                        increasing={"marker": {"color": "#10B981"}},
                        decreasing={"marker": {"color": "#F43F5E"}},
                        totals={"marker": {"color": "#38BDF8" if net_profit >= 0 else "#F43F5E"}},
                        connector={"line": {"color": "rgba(148,163,184,0.35)"}},
                    )
                )
                st.plotly_chart(style_fig(fig_waterfall, 330, "Unit Economics Margin Waterfall ($)"), width="stretch")


if __name__ == "__main__":
    main()
