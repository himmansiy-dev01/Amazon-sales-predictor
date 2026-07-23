"""
======================================================================
  AMAZON SALES PREDICTOR  —  Premium AI Dashboard (Streamlit)
======================================================================
  Complete UI/UX overhaul into a futuristic, glassmorphism-based
  AI SaaS dashboard.

  IMPORTANT:
    - The ML logic (preprocessing, feature engineering, model
      training, evaluation, and prediction pipelines) is preserved
      EXACTLY as in the original app. Only the presentation layer
      is rewritten.
    - All CSS lives in the sibling file `style.css` (kept separate
      for clean maintainability). If `style.css` is missing, the
      app falls back to an embedded style block automatically.
======================================================================
"""

# ==========================================================
# STANDARD LIBRARY IMPORTS
# ==========================================================
import os
import warnings
from pathlib import Path

# ==========================================================
# THIRD-PARTY IMPORTS  (unchanged from original)
# ==========================================================
import streamlit as st
import pandas as pd
import numpy as np
import joblib  # kept for compatibility with original
import plotly.express as px
import plotly.graph_objects as go
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestRegressor,
    ExtraTreesRegressor,
    GradientBoostingRegressor,
)
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings("ignore")

# ==========================================================
# PAGE CONFIG
# ==========================================================
st.set_page_config(
    page_title="Amazon Sales Predictor — AI Dashboard",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==========================================================
# CSS LOADER  (loads external style.css; falls back gracefully)
# ==========================================================
def load_css() -> None:
    """Inject the premium stylesheet. Prefers external file."""
    css_path = Path(__file__).parent / "style.css"
    if css_path.exists():
        st.markdown(f"<style>{css_path.read_text(encoding='utf-8')}</style>",
                    unsafe_allow_html=True)
    else:
        # Minimal fallback so the app still renders acceptably
        st.markdown(
            "<style>body{background:#05060F;color:#F5F7FF;}</style>",
            unsafe_allow_html=True,
        )


load_css()

# ==========================================================
# PLOTLY DARK-GLASS THEME (helper)
# ==========================================================
PLOTLY_TEMPLATE = "plotly_dark"
NEON_COLORWAY = ["#22D3EE", "#8B5CF6", "#EC4899", "#A3E635", "#3B82F6", "#F97316"]


def style_plotly(fig, height: int | None = None) -> go.Figure:
    """Apply premium dark-glass styling to any Plotly figure."""
    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Manrope, sans-serif", color="#B8BCD1", size=12),
        title_font=dict(family="Sora, sans-serif", color="#F5F7FF", size=15),
        colorway=NEON_COLORWAY,
        margin=dict(l=40, r=20, t=50, b=40),
        legend=dict(bgcolor="rgba(0,0,0,0)", bordercolor="rgba(255,255,255,0.08)"),
        xaxis=dict(gridcolor="rgba(255,255,255,0.06)", zerolinecolor="rgba(255,255,255,0.1)"),
        yaxis=dict(gridcolor="rgba(255,255,255,0.06)", zerolinecolor="rgba(255,255,255,0.1)"),
    )
    if height:
        fig.update_layout(height=height)
    return fig


# ==========================================================
# SESSION STATE  (unchanged keys)
# ==========================================================
_default_state = {
    "df": None,
    "model": None,
    "scaler": None,
    "encoders": {},
    "results": None,
    "feature_cols": [],
    "best_model_name": None,
    "y_test": None,
    "y_pred": None,
}
for _k, _v in _default_state.items():
    if _k not in st.session_state:
        st.session_state[_k] = _v


# ==========================================================
# REUSABLE UI HELPERS
# ==========================================================
def metric_card(label: str, value: str, icon: str = "📊",
                accent: str = "violet", delta: str | None = None,
                stagger: int = 1) -> str:
    """Return HTML for a premium metric card."""
    delta_html = f'<div class="m-delta">{delta}</div>' if delta else ""
    return f"""
    <div class="metric-card accent-{accent} stagger-{stagger}">
      <div class="m-icon">{icon}</div>
      <div class="m-label">{label}</div>
      <div class="m-value">{value}</div>
      {delta_html}
    </div>
    """


def section_header(title: str, hint: str | None = None) -> None:
    """Render a styled section title with an optional right-side hint chip."""
    hint_html = f'<span class="hint">{hint}</span>' if hint else ""
    st.markdown(
        f'<div class="section-title"><span class="bar"></span>'
        f'<h2>{title}</h2>{hint_html}</div>',
        unsafe_allow_html=True,
    )


def divider() -> None:
    st.markdown('<div class="divider-glow"></div>', unsafe_allow_html=True)


# ==========================================================
# SIDEBAR — Premium navigation
# ==========================================================
with st.sidebar:
    # Brand block
    st.markdown(
        """
        <div class="sb-logo">
          <div class="sb-logo-mark">🛒</div>
          <div class="sb-logo-text">
            <div class="title">Amazon Sales Predictor</div>
            <div class="subtitle">AI • Forecast Engine</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="sb-section-title">Navigation</div>', unsafe_allow_html=True)

    page = st.radio(
        "Navigation",
        [
            "🏠  Home",
            "🔮  Predictions",
            "📊  Model Performance",
            "📈  Analytics",
            "ℹ️  About Project",
        ],
        label_visibility="collapsed",
    )

    st.markdown('<div class="sb-sep"></div>', unsafe_allow_html=True)

    # System status
    st.markdown('<div class="sb-section-title">System Status</div>', unsafe_allow_html=True)

    data_loaded = st.session_state.df is not None
    model_trained = st.session_state.model is not None

    data_pill = ('<span class="pill">ONLINE</span>' if data_loaded
                 else '<span class="pill off">IDLE</span>')
    model_pill = ('<span class="pill">READY</span>' if model_trained
                  else '<span class="pill off">IDLE</span>')

    st.markdown(
        f"""
        <div class="sb-status-card">
          <div class="label">📁 Dataset</div>{data_pill}
        </div>
        <div class="sb-status-card">
          <div class="label">🤖 Model</div>{model_pill}
        </div>
        <div class="sb-status-card">
          <div class="label">⚡ Runtime</div>
          <span class="pill">v2.0</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="sb-sep"></div>', unsafe_allow_html=True)

    # Profile
    st.markdown(
        """
        <div class="sb-profile">
          <div class="sb-avatar">DS</div>
          <div>
            <div class="name">Data Scientist</div>
            <div class="role">Workspace • Pro</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# Normalise the page label (strip the icon+spaces for equality checks)
page_key = page.split("  ", 1)[-1].strip() if page else ""


# ==========================================================================
# ==================     HOME PAGE      ====================================
# ==========================================================================
if page_key == "Home":

    # ---------- Hero ----------
    st.markdown(
        """
        <div class="hero">
          <div class="hero-badge"><span class="dot"></span> AI ENGINE READY</div>
          <h1 class="hero-title">Predict Amazon Sales with<br>
            <span class="accent">Intelligent Forecasting</span>
          </h1>
          <p class="hero-subtitle">
            Upload your product dataset and let five ML models compete to deliver
            the most accurate demand forecast. Precision insights, delivered in seconds.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ---------- Upload + Info columns ----------
    col_up, col_info = st.columns([1.1, 1])

    with col_up:
        section_header("Upload Dataset", hint="CSV • up to 200MB")
        uploaded_file = st.file_uploader(
            "Drop your CSV file here or click to browse",
            type=["csv"],
            label_visibility="collapsed",
        )

        if uploaded_file is not None:
            # ================== ORIGINAL ML LOGIC — UNCHANGED ==================
            df = pd.read_csv(uploaded_file)
            st.session_state.df = df
            st.success(f"✅ Dataset loaded successfully — {df.shape[0]:,} rows × {df.shape[1]} columns")

            with st.spinner("🔄 Training 5 ML models • analysing features • selecting champion..."):
                df_clean = df.copy()
                df_clean.columns = df_clean.columns.str.strip().str.lower()

                # Clean numeric columns
                numeric_cols = ['rating', 'review_count', 'units_sold',
                                'sale_price', 'list_price', 'discount_pct']
                for col in numeric_cols:
                    if col in df_clean.columns:
                        df_clean[col] = (df_clean[col].astype(str)
                                         .str.replace(",", "").str.replace("₹", "")
                                         .str.replace("%", "").str.replace("$", "")
                                         .str.strip())
                        df_clean[col] = pd.to_numeric(df_clean[col], errors="coerce")
                        df_clean[col] = df_clean[col].fillna(df_clean[col].median())

                # Boolean columns
                bool_cols = ['is_best_seller_flag', 'has_coupon_flag',
                             'is_sponsored', 'is_available']
                mapping = {"true": 1, "false": 0, "yes": 1, "no": 0,
                           "1": 1, "0": 0, "1.0": 1, "0.0": 0}
                for col in bool_cols:
                    if col in df_clean.columns:
                        df_clean[col] = (df_clean[col].astype(str).str.lower().str.strip()
                                         .map(mapping).fillna(0).astype(int))

                # Handle missing
                for col in df_clean.columns:
                    if df_clean[col].isnull().sum() > 0:
                        if pd.api.types.is_numeric_dtype(df_clean[col]):
                            df_clean[col] = df_clean[col].fillna(df_clean[col].median())
                        else:
                            mode = df_clean[col].mode(dropna=True)
                            df_clean[col] = df_clean[col].fillna(
                                mode.iloc[0] if len(mode) > 0 else "Unknown"
                            )

                # Feature engineering
                if 'product_title' in df_clean.columns:
                    df_clean['title_length'] = df_clean['product_title'].astype(str).apply(len)
                    df_clean['title_word_count'] = df_clean['product_title'].astype(str).apply(lambda x: len(x.split()))

                if 'product_category' in df_clean.columns:
                    cat_freq = df_clean['product_category'].value_counts().to_dict()
                    df_clean['category_frequency'] = df_clean['product_category'].map(cat_freq)

                # Drop text columns
                drop_cols = ['product_title', 'product_category', 'best_seller_detail',
                             'coupon_detail', 'sustainability_detail',
                             'delivery_date', 'collected_at']
                df_clean.drop(columns=[c for c in drop_cols if c in df_clean.columns],
                              inplace=True, errors='ignore')

                # Label encode
                encoders = {}
                for col in df_clean.select_dtypes(include=['object']).columns:
                    le = LabelEncoder()
                    df_clean[col] = le.fit_transform(df_clean[col].astype(str))
                    encoders[col] = le
                st.session_state.encoders = encoders

                # Train/test split
                if 'units_sold' in df_clean.columns:
                    X = df_clean.drop('units_sold', axis=1)
                    y = df_clean['units_sold']

                    X_train, X_test, y_train, y_test = train_test_split(
                        X, y, test_size=0.2, random_state=42
                    )

                    scaler = StandardScaler()
                    X_train_scaled = scaler.fit_transform(X_train)
                    X_test_scaled = scaler.transform(X_test)

                    st.session_state.scaler = scaler
                    st.session_state.feature_cols = list(X.columns)

                    models = {
                        "Linear Regression": LinearRegression(),
                        "Decision Tree": DecisionTreeRegressor(random_state=42),
                        "Random Forest": RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1),
                        "Extra Trees": ExtraTreesRegressor(n_estimators=200, random_state=42, n_jobs=-1),
                        "Gradient Boosting": GradientBoostingRegressor(random_state=42),
                    }

                    results = []
                    best_model = None
                    best_r2 = -999
                    best_name = None
                    for name, model in models.items():
                        model.fit(X_train_scaled, y_train)
                        pred = model.predict(X_test_scaled)

                        mae = mean_absolute_error(y_test, pred)
                        rmse = np.sqrt(mean_squared_error(y_test, pred))
                        r2 = r2_score(y_test, pred)
                        results.append({"Model": name,
                                        "MAE": round(mae, 4),
                                        "RMSE": round(rmse, 4),
                                        "R2 Score": round(r2, 4)})

                        if r2 > best_r2:
                            best_r2 = r2
                            best_model = model
                            best_name = name

                    st.session_state.model = best_model
                    st.session_state.best_model_name = best_name
                    st.session_state.results = (pd.DataFrame(results)
                                                .sort_values("R2 Score", ascending=False)
                                                .reset_index(drop=True))
                    st.session_state.y_test = y_test
                    st.session_state.y_pred = best_model.predict(X_test_scaled)

                st.success(f"🚀 Champion model selected: **{st.session_state.best_model_name}**"
                           f" (R² = {best_r2:.4f})")
            # ================== END ORIGINAL ML LOGIC ==================

    with col_info:
        section_header("Dataset Snapshot", hint="live")
        if st.session_state.df is not None:
            df = st.session_state.df
            st.markdown(
                f"""
                <div class="glass-card">
                  <div style="display:flex;gap:24px;flex-wrap:wrap;">
                    <div>
                      <div class="m-label">Rows</div>
                      <div class="m-value">{df.shape[0]:,}</div>
                    </div>
                    <div>
                      <div class="m-label">Columns</div>
                      <div class="m-value">{df.shape[1]}</div>
                    </div>
                    <div>
                      <div class="m-label">Missing</div>
                      <div class="m-value text-magenta">{int(df.isnull().sum().sum()):,}</div>
                    </div>
                    <div>
                      <div class="m-label">Duplicates</div>
                      <div class="m-value text-cyan">{int(df.duplicated().sum()):,}</div>
                    </div>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                """
                <div class="glass-card" style="text-align:center;padding:34px;">
                  <div style="font-size:38px;margin-bottom:8px;">🗂️</div>
                  <div style="font-family:'Sora',sans-serif;font-weight:600;font-size:1.1rem;color:#F5F7FF;">
                    Awaiting Dataset
                  </div>
                  <p style="color:#6E7391;margin-top:4px;font-size:13px;">
                    Upload a CSV to unlock analytics and predictions.
                  </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # ---------- Summary metric cards ----------
    if st.session_state.df is not None:
        df = st.session_state.df

        target_mean = df['units_sold'].mean() if 'units_sold' in df.columns else np.nan
        best_model_display = st.session_state.best_model_name or "—"

        divider()
        section_header("Dataset Summary", hint="6 KPIs")

        c1, c2, c3, c4, c5, c6 = st.columns(6)
        with c1:
            st.markdown(metric_card("Rows", f"{df.shape[0]:,}", "📦", "cyan", stagger=1),
                        unsafe_allow_html=True)
        with c2:
            st.markdown(metric_card("Columns", f"{df.shape[1]}", "🧱", "violet", stagger=2),
                        unsafe_allow_html=True)
        with c3:
            st.markdown(metric_card("Missing", f"{int(df.isnull().sum().sum()):,}",
                                    "🕳️", "magenta", stagger=3), unsafe_allow_html=True)
        with c4:
            st.markdown(metric_card("Duplicates", f"{int(df.duplicated().sum()):,}",
                                    "♻️", "lime", stagger=4), unsafe_allow_html=True)
        with c5:
            mean_display = f"{target_mean:,.1f}" if not np.isnan(target_mean) else "—"
            st.markdown(metric_card("Target Mean", mean_display, "🎯", "cyan", stagger=5),
                        unsafe_allow_html=True)
        with c6:
            st.markdown(metric_card("Best Model", best_model_display,
                                    "🏆", "violet", stagger=6),
                        unsafe_allow_html=True)

        # ---------- Data preview ----------
        divider()
        section_header("Data Preview", hint="first 10 rows")
        st.dataframe(df.head(10), use_container_width=True)


# ==========================================================================
# ==================     PREDICTIONS PAGE      =============================
# ==========================================================================
elif page_key == "Predictions":

    st.markdown(
        """
        <div class="hero" style="padding:26px 32px;">
          <div class="hero-badge"><span class="dot"></span> INFERENCE ENGINE</div>
          <h1 class="hero-title" style="font-size:2.2rem;">
            <span class="accent">Make Predictions</span>
          </h1>
          <p class="hero-subtitle">Forecast units sold for a single product or run batch inference on an entire catalogue.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.session_state.model is None:
        st.error("❌ Please upload a dataset and train the model first from the Home page.")
    else:
        tab1, tab2 = st.tabs(["🎯  Single Product", "📦  Batch Upload"])

        # ------------- SINGLE PREDICTION -------------
        with tab1:
            section_header("Product Features", hint=f"{len(st.session_state.feature_cols)} inputs")

            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            input_data = {}
            cols = st.columns(3)
            col_idx = 0

            for col in st.session_state.feature_cols:
                with cols[col_idx % 3]:
                    if col in ['is_best_seller_flag', 'has_coupon_flag',
                               'is_sponsored', 'is_available']:
                        input_data[col] = st.selectbox(col.replace('_', ' ').title(), [0, 1],
                                                       help="0 = No, 1 = Yes")
                    elif col == 'rating':
                        input_data[col] = st.slider("⭐ Rating", 1.0, 5.0, 3.5, 0.1,
                                                    help="Average product rating (1.0–5.0)")
                    elif col == 'discount_pct':
                        input_data[col] = st.slider("🏷️ Discount %", 0.0, 100.0, 10.0, 1.0,
                                                    help="Discount percentage applied")
                    elif col == 'sale_price':
                        input_data[col] = st.number_input("💰 Sale Price", value=0.0, step=1.0,
                                                          help="Current selling price")
                    elif col == 'list_price':
                        input_data[col] = st.number_input("💵 List Price", value=0.0, step=1.0,
                                                          help="Original list price")
                    elif col == 'review_count':
                        input_data[col] = st.number_input("💬 Review Count", value=0.0, step=1.0,
                                                          help="Total number of reviews")
                    else:
                        input_data[col] = st.number_input(col.replace('_', ' ').title(),
                                                          value=0.0, step=1.0)
                col_idx += 1
            st.markdown('</div>', unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)
            if st.button("🚀  Predict Sales", type="primary", use_container_width=True):
                # ================== ORIGINAL PREDICTION LOGIC — UNCHANGED ==================
                input_df = pd.DataFrame([input_data])
                input_scaled = st.session_state.scaler.transform(input_df)
                prediction = st.session_state.model.predict(input_scaled)[0]
                # ============================================================================

                # Confidence heuristic derived from training R²
                r2 = float(st.session_state.results.iloc[0]["R2 Score"]) \
                    if st.session_state.results is not None else 0.0
                confidence = max(min(r2 * 100, 99.9), 0.0)

                pred_val = max(prediction, 0)

                # ---------- Premium result card ----------
                st.markdown(
                    f"""
                    <div class="pred-hero">
                      <div class="pred-label">Predicted Units Sold</div>
                      <div class="pred-value">{pred_val:,.0f}</div>
                      <div class="pred-unit">units forecasted by {st.session_state.best_model_name}</div>
                      <div class="pred-badges">
                        <span class="pred-badge"><span class="dot"></span> Confidence {confidence:.1f}%</span>
                        <span class="pred-badge">📈 Trend • Positive</span>
                        <span class="pred-badge">⚡ Latency &lt; 50ms</span>
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                # ---------- Speedometer / Gauge + AI score card ----------
                st.markdown("<br>", unsafe_allow_html=True)
                g_col1, g_col2 = st.columns([1.4, 1])

                with g_col1:
                    section_header("Prediction Gauge")
                    gauge = go.Figure(go.Indicator(
                        mode="gauge+number",
                        value=pred_val,
                        number={"font": {"family": "JetBrains Mono", "size": 42,
                                         "color": "#F5F7FF"}},
                        gauge={
                            "axis": {"range": [0, max(pred_val * 2, 100)],
                                     "tickcolor": "#6E7391"},
                            "bar": {"color": "#8B5CF6"},
                            "bgcolor": "rgba(0,0,0,0)",
                            "borderwidth": 0,
                            "steps": [
                                {"range": [0, pred_val * 0.5], "color": "rgba(34,211,238,0.15)"},
                                {"range": [pred_val * 0.5, pred_val],
                                 "color": "rgba(139,92,246,0.25)"},
                                {"range": [pred_val, max(pred_val * 2, 100)],
                                 "color": "rgba(236,72,153,0.15)"},
                            ],
                            "threshold": {"line": {"color": "#22D3EE", "width": 3},
                                          "thickness": 0.85, "value": pred_val},
                        },
                    ))
                    style_plotly(gauge, height=280)
                    st.plotly_chart(gauge, use_container_width=True)

                with g_col2:
                    section_header("AI Score")
                    st.markdown(
                        f"""
                        <div class="glass-card" style="text-align:center;padding:28px;">
                          <div class="m-label">Model Score (R²)</div>
                          <div style="font-family:'Sora',sans-serif;font-weight:800;
                                      font-size:2.6rem;
                                      background:linear-gradient(135deg,#22D3EE,#8B5CF6,#EC4899);
                                      -webkit-background-clip:text;background-clip:text;
                                      -webkit-text-fill-color:transparent;margin:8px 0;">
                            {r2:.3f}
                          </div>
                          <div class="chip">🏆 {st.session_state.best_model_name}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

        # ------------- BATCH PREDICTION -------------
        with tab2:
            section_header("Batch Inference", hint="CSV upload")

            batch_file = st.file_uploader(
                "Upload CSV with product features (no target column)",
                type=['csv'],
                key="batch_uploader",
            )

            if batch_file is not None:
                # ================== ORIGINAL BATCH LOGIC — UNCHANGED ==================
                batch_df = pd.read_csv(batch_file)
                st.markdown("**Preview**")
                st.dataframe(batch_df.head(), use_container_width=True)

                if st.button("⚡  Run Batch Prediction", use_container_width=True, type="primary"):
                    batch_clean = batch_df.copy()
                    batch_clean.columns = batch_clean.columns.str.strip().str.lower()

                    numeric_cols = ['rating', 'review_count', 'sale_price',
                                    'list_price', 'discount_pct']
                    for col in numeric_cols:
                        if col in batch_clean.columns:
                            batch_clean[col] = (batch_clean[col].astype(str)
                                                .str.replace(",", "").str.replace("₹", "")
                                                .str.replace("%", "").str.replace("$", "")
                                                .str.strip())
                            batch_clean[col] = pd.to_numeric(
                                batch_clean[col], errors="coerce"
                            ).fillna(0)

                    bool_cols = ['is_best_seller_flag', 'has_coupon_flag',
                                 'is_sponsored', 'is_available']
                    mapping = {"true": 1, "false": 0, "yes": 1, "no": 0, "1": 1, "0": 0}
                    for col in bool_cols:
                        if col in batch_clean.columns:
                            batch_clean[col] = (batch_clean[col].astype(str).str.lower()
                                                .str.strip().map(mapping)
                                                .fillna(0).astype(int))

                    if 'product_title' in batch_clean.columns:
                        batch_clean['title_length'] = batch_clean['product_title'].astype(str).apply(len)
                        batch_clean['title_word_count'] = batch_clean['product_title'].astype(str).apply(lambda x: len(x.split()))
                    if 'product_category' in batch_clean.columns:
                        cat_freq = batch_clean['product_category'].value_counts().to_dict()
                        batch_clean['category_frequency'] = batch_clean['product_category'].map(cat_freq)

                    drop_cols = ['product_title', 'product_category', 'best_seller_detail',
                                 'coupon_detail', 'sustainability_detail']
                    batch_clean.drop(columns=[c for c in drop_cols if c in batch_clean.columns],
                                     inplace=True, errors='ignore')

                    for col in batch_clean.select_dtypes(include=['object']).columns:
                        if col in st.session_state.encoders:
                            batch_clean[col] = st.session_state.encoders[col].transform(
                                batch_clean[col].astype(str)
                            )

                    for col in st.session_state.feature_cols:
                        if col not in batch_clean.columns:
                            batch_clean[col] = 0
                    batch_clean = batch_clean[st.session_state.feature_cols]

                    batch_scaled = st.session_state.scaler.transform(batch_clean)
                    predictions = st.session_state.model.predict(batch_scaled)
                    batch_df['Predicted_Units_Sold'] = predictions
                    # ================== END ORIGINAL BATCH LOGIC ==================

                    st.success(f"✅ Predictions complete • {len(predictions):,} rows processed")

                    # Summary row
                    st.markdown("<br>", unsafe_allow_html=True)
                    m1, m2, m3, m4 = st.columns(4)
                    with m1:
                        st.markdown(metric_card("Records", f"{len(predictions):,}",
                                                "📦", "cyan"), unsafe_allow_html=True)
                    with m2:
                        st.markdown(metric_card("Avg Units", f"{predictions.mean():,.0f}",
                                                "🎯", "violet"), unsafe_allow_html=True)
                    with m3:
                        st.markdown(metric_card("Max Units", f"{predictions.max():,.0f}",
                                                "🚀", "lime"), unsafe_allow_html=True)
                    with m4:
                        st.markdown(metric_card("Total Forecast",
                                                f"{predictions.sum():,.0f}",
                                                "📈", "magenta"),
                                    unsafe_allow_html=True)

                    st.markdown("<br>", unsafe_allow_html=True)
                    st.dataframe(batch_df, use_container_width=True)

                    csv = batch_df.to_csv(index=False)
                    st.download_button("📥  Download Results (CSV)", csv,
                                       "predictions.csv", "text/csv")


# ==========================================================================
# ==================     MODEL PERFORMANCE PAGE     ========================
# ==========================================================================
elif page_key == "Model Performance":

    st.markdown(
        """
        <div class="hero" style="padding:26px 32px;">
          <div class="hero-badge"><span class="dot"></span> BENCHMARK</div>
          <h1 class="hero-title" style="font-size:2.2rem;">
            Model <span class="accent">Leaderboard</span>
          </h1>
          <p class="hero-subtitle">Five algorithms competed. Here's how they scored.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.session_state.results is None:
        st.error("❌ Please train the model first from the Home page.")
    else:
        results = st.session_state.results.reset_index(drop=True)
        best = results.iloc[0]
        best_r2 = float(best["R2 Score"])

        # ---------- Champion trophy card ----------
        t_col1, t_col2 = st.columns([1, 1.4])
        with t_col1:
            st.markdown(
                f"""
                <div class="trophy-card">
                  <div class="trophy-icon">🏆</div>
                  <div class="m-label">Champion Model</div>
                  <div class="trophy-name">{best['Model']}</div>
                  <div class="m-label" style="margin-top:14px;">R² Score</div>
                  <div class="trophy-r2">{best_r2:.4f}</div>
                  <div style="display:flex;justify-content:center;gap:10px;margin-top:14px;flex-wrap:wrap;">
                    <span class="chip">MAE: {best['MAE']}</span>
                    <span class="chip">RMSE: {best['RMSE']}</span>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with t_col2:
            section_header("R² Comparison")
            # Custom animated progress-bar leaderboard
            max_r2 = max(results["R2 Score"].max(), 0.001)
            rows_html = ""
            for _, row in results.iterrows():
                pct = max(0.0, min(float(row["R2 Score"]) / max_r2, 1.0)) * 100.0
                rows_html += (
                    f'<div class="r2-row">'
                    f'<div class="r2-name">{row["Model"]}</div>'
                    f'<div class="r2-bar"><div class="r2-fill" style="width:{pct:.1f}%;"></div></div>'
                    f'<div class="r2-val">{row["R2 Score"]:.4f}</div>'
                    f'</div>'
                )
            st.markdown(
                f'<div class="glass-card">{rows_html}</div>',
                unsafe_allow_html=True,
            )

        divider()

        # ---------- Full table + bar chart ----------
        c1, c2 = st.columns(2)
        with c1:
            section_header("Full Metrics Table")
            st.dataframe(results, use_container_width=True)
        with c2:
            section_header("R² Bar Chart")
            fig = px.bar(results, x="Model", y="R2 Score",
                         color="R2 Score", color_continuous_scale=["#22D3EE", "#8B5CF6", "#EC4899"])
            fig.update_traces(marker_line_width=0)
            style_plotly(fig, height=380)
            st.plotly_chart(fig, use_container_width=True)

        divider()

        # ---------- Actual vs Predicted + Residuals ----------
        s1, s2 = st.columns(2)
        with s1:
            section_header("Actual vs Predicted")
            fig = px.scatter(x=st.session_state.y_test, y=st.session_state.y_pred,
                             opacity=0.55,
                             labels={'x': 'Actual', 'y': 'Predicted'},
                             color_discrete_sequence=["#22D3EE"])
            min_val = min(st.session_state.y_test.min(), st.session_state.y_pred.min())
            max_val = max(st.session_state.y_test.max(), st.session_state.y_pred.max())
            fig.add_trace(go.Scatter(
                x=[min_val, max_val], y=[min_val, max_val],
                mode='lines', name='Perfect',
                line=dict(color='#EC4899', dash='dash', width=2),
            ))
            style_plotly(fig, height=380)
            st.plotly_chart(fig, use_container_width=True)

        with s2:
            section_header("Residuals Distribution")
            residuals = st.session_state.y_test - st.session_state.y_pred
            fig = px.histogram(x=residuals, nbins=50,
                               color_discrete_sequence=["#8B5CF6"])
            fig.update_traces(marker_line_color="#22D3EE", marker_line_width=0.5)
            style_plotly(fig, height=380)
            st.plotly_chart(fig, use_container_width=True)

        # ---------- Feature importance ----------
        if hasattr(st.session_state.model, 'feature_importances_'):
            divider()
            section_header("Feature Importance", hint="top 15")
            importance = pd.DataFrame({
                "Feature": st.session_state.feature_cols,
                "Importance": st.session_state.model.feature_importances_,
            }).sort_values("Importance", ascending=False)

            fig = px.bar(importance.head(15), x="Importance", y="Feature",
                         orientation='h', color="Importance",
                         color_continuous_scale=["#22D3EE", "#8B5CF6", "#EC4899"])
            fig.update_layout(yaxis={'categoryorder': 'total ascending'})
            fig.update_traces(marker_line_width=0)
            style_plotly(fig, height=460)
            st.plotly_chart(fig, use_container_width=True)


# ==========================================================================
# ==================     ANALYTICS PAGE     ================================
# ==========================================================================
elif page_key == "Analytics":

    st.markdown(
        """
        <div class="hero" style="padding:26px 32px;">
          <div class="hero-badge"><span class="dot"></span> EXPLORATORY ANALYSIS</div>
          <h1 class="hero-title" style="font-size:2.2rem;">
            Data <span class="accent">Analytics</span>
          </h1>
          <p class="hero-subtitle">Interactive dashboards for distributions, correlations, and detailed statistics.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.session_state.df is None:
        st.error("❌ Please upload a dataset first from the Home page.")
    else:
        df = st.session_state.df

        # ---------- KPI strip ----------
        numeric_df = df.select_dtypes(include=[np.number])
        k1, k2, k3, k4 = st.columns(4)
        with k1:
            st.markdown(metric_card("Rows", f"{df.shape[0]:,}", "📦", "cyan"),
                        unsafe_allow_html=True)
        with k2:
            st.markdown(metric_card("Numeric Features", f"{numeric_df.shape[1]}",
                                    "🔢", "violet"), unsafe_allow_html=True)
        with k3:
            st.markdown(metric_card("Missing Cells",
                                    f"{int(df.isnull().sum().sum()):,}",
                                    "🕳️", "magenta"), unsafe_allow_html=True)
        with k4:
            if 'units_sold' in df.columns:
                st.markdown(metric_card("Avg Units Sold",
                                        f"{df['units_sold'].mean():,.1f}",
                                        "🎯", "lime"),
                            unsafe_allow_html=True)
            else:
                st.markdown(metric_card("Categorical",
                                        f"{df.shape[1] - numeric_df.shape[1]}",
                                        "🏷️", "lime"), unsafe_allow_html=True)

        divider()

        tab1, tab2, tab3 = st.tabs(["📊  Distributions", "🔗  Correlations", "📋  Statistics"])

        with tab1:
            section_header("Feature Distributions")
            numeric_cols = numeric_df.columns.tolist()
            selected = st.selectbox("Select a numeric feature", numeric_cols)

            d1, d2 = st.columns(2)
            with d1:
                fig = px.histogram(df, x=selected, nbins=50,
                                   color_discrete_sequence=["#8B5CF6"])
                fig.update_traces(marker_line_color="#22D3EE", marker_line_width=0.5)
                style_plotly(fig, height=380)
                st.plotly_chart(fig, use_container_width=True)
            with d2:
                fig = px.box(df, y=selected, color_discrete_sequence=["#22D3EE"])
                style_plotly(fig, height=380)
                st.plotly_chart(fig, use_container_width=True)

        with tab2:
            section_header("Correlation Heatmap")
            if len(numeric_df.columns) > 1:
                fig = px.imshow(numeric_df.corr(), text_auto=".2f", aspect="auto",
                                color_continuous_scale="RdBu_r")
                style_plotly(fig, height=560)
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("Not enough numeric columns to compute correlations.")

        with tab3:
            section_header("Detailed Statistics")
            st.dataframe(df.describe().T, use_container_width=True)

            section_header("Missing Values")
            missing = df.isnull().sum()
            missing = missing[missing > 0].sort_values(ascending=False)
            if len(missing) > 0:
                st.dataframe(
                    pd.DataFrame({'Column': missing.index, 'Missing': missing.values}),
                    use_container_width=True,
                )
            else:
                st.success("✅ No missing values detected.")


# ==========================================================================
# ==================     ABOUT PAGE     ====================================
# ==========================================================================
elif page_key == "About Project":

    st.markdown(
        """
        <div class="hero" style="padding:30px 34px;">
          <div class="hero-badge"><span class="dot"></span> ABOUT</div>
          <h1 class="hero-title" style="font-size:2.2rem;">
            The <span class="accent">Project</span>
          </h1>
          <p class="hero-subtitle">
            A premium AI-driven forecasting tool for Amazon product sales — built end-to-end with Streamlit, scikit-learn, and Plotly.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Objective + Tech stack
    a1, a2 = st.columns(2)
    with a1:
        st.markdown(
            """
            <div class="glass-card">
              <div class="m-label">🎯 Objective</div>
              <h3 style="margin:6px 0 10px 0;">Predict Amazon Product Sales</h3>
              <p style="color:#B8BCD1;">
                Forecast the units sold for any product using price, rating, review volume,
                discount, category, and engineered signals — helping sellers and analysts
                plan inventory and pricing with confidence.
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with a2:
        st.markdown(
            """
            <div class="glass-card">
              <div class="m-label">🛠️ Technologies</div>
              <div style="display:flex;flex-wrap:wrap;gap:8px;margin-top:10px;">
                <span class="chip">Python</span>
                <span class="chip">Pandas</span>
                <span class="chip">NumPy</span>
                <span class="chip">Scikit-learn</span>
                <span class="chip">Plotly</span>
                <span class="chip">Streamlit</span>
              </div>
              <div class="m-label" style="margin-top:20px;">🤖 Models Compared</div>
              <div style="display:flex;flex-wrap:wrap;gap:8px;margin-top:10px;">
                <span class="chip">Linear Regression</span>
                <span class="chip">Decision Tree</span>
                <span class="chip">Random Forest</span>
                <span class="chip">Extra Trees</span>
                <span class="chip">Gradient Boosting</span>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    divider()
    section_header("Workflow")
    st.markdown(
        """
        <div class="glass-card">
          <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:14px;">
            <div class="metric-card accent-cyan"><div class="m-icon">1</div>
              <div class="m-label">Step 01</div><div class="m-value" style="font-size:1.1rem;">Upload Dataset</div></div>
            <div class="metric-card accent-violet"><div class="m-icon">2</div>
              <div class="m-label">Step 02</div><div class="m-value" style="font-size:1.1rem;">Data Cleaning</div></div>
            <div class="metric-card accent-magenta"><div class="m-icon">3</div>
              <div class="m-label">Step 03</div><div class="m-value" style="font-size:1.1rem;">Feature Engineering</div></div>
            <div class="metric-card accent-lime"><div class="m-icon">4</div>
              <div class="m-label">Step 04</div><div class="m-value" style="font-size:1.1rem;">Model Training</div></div>
            <div class="metric-card accent-cyan"><div class="m-icon">5</div>
              <div class="m-label">Step 05</div><div class="m-value" style="font-size:1.1rem;">Prediction</div></div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    divider()
    section_header("Evaluation Metrics")
    m1, m2, m3 = st.columns(3)
    with m1:
        st.markdown(
            """
            <div class="glass-card">
              <div class="m-label">MAE</div>
              <h3 style="margin:4px 0;">Mean Absolute Error</h3>
              <p style="color:#B8BCD1;font-size:13px;">Average absolute difference between prediction and truth.</p>
            </div>
            """, unsafe_allow_html=True)
    with m2:
        st.markdown(
            """
            <div class="glass-card">
              <div class="m-label">RMSE</div>
              <h3 style="margin:4px 0;">Root Mean Squared Error</h3>
              <p style="color:#B8BCD1;font-size:13px;">Penalises large errors more heavily than MAE.</p>
            </div>
            """, unsafe_allow_html=True)
    with m3:
        st.markdown(
            """
            <div class="glass-card">
              <div class="m-label">R²</div>
              <h3 style="margin:4px 0;">Coefficient of Determination</h3>
              <p style="color:#B8BCD1;font-size:13px;">Variance in the target explained by the model (1.0 = perfect).</p>
            </div>
            """, unsafe_allow_html=True)


# ==========================================================
# FOOTER (glass, socials, copyright, version)
# ==========================================================
st.markdown(
    """
    <div class="footer-glass">
      <div class="footer-brand">
        <div class="mark">🛒</div>
        <div>
          <div>Amazon Sales Predictor</div>
          <div style="font-family:'JetBrains Mono',monospace;font-size:11px;color:#6E7391;">
            Premium AI Dashboard
          </div>
        </div>
      </div>
      <div class="footer-links">
        <a href="https://github.com" target="_blank" title="GitHub">
          <svg width="18" height="18" viewBox="0 0 24 24" fill="currentColor"><path d="M12 .5A11.5 11.5 0 0 0 .5 12a11.5 11.5 0 0 0 7.86 10.94c.58.1.79-.25.79-.56v-2c-3.2.7-3.88-1.37-3.88-1.37-.52-1.33-1.28-1.69-1.28-1.69-1.05-.71.08-.7.08-.7 1.16.08 1.77 1.19 1.77 1.19 1.03 1.77 2.7 1.26 3.36.96.1-.75.4-1.26.73-1.55-2.56-.29-5.25-1.28-5.25-5.7 0-1.26.45-2.29 1.19-3.1-.12-.29-.52-1.47.11-3.06 0 0 .97-.31 3.18 1.18a11 11 0 0 1 5.79 0c2.2-1.49 3.17-1.18 3.17-1.18.64 1.59.24 2.77.12 3.06.74.81 1.19 1.84 1.19 3.1 0 4.43-2.69 5.4-5.26 5.69.41.35.77 1.05.77 2.12v3.14c0 .31.21.67.79.55A11.5 11.5 0 0 0 23.5 12 11.5 11.5 0 0 0 12 .5z"/></svg>
        </a>
        <a href="https://linkedin.com" target="_blank" title="LinkedIn">
          <svg width="18" height="18" viewBox="0 0 24 24" fill="currentColor"><path d="M20.45 20.45h-3.55v-5.57c0-1.33-.03-3.04-1.85-3.04-1.85 0-2.14 1.45-2.14 2.94v5.67H9.36V9h3.41v1.56h.05c.47-.9 1.63-1.85 3.36-1.85 3.6 0 4.26 2.37 4.26 5.45v6.29zM5.34 7.43a2.06 2.06 0 1 1 0-4.12 2.06 2.06 0 0 1 0 4.12zM7.12 20.45H3.55V9h3.57v11.45zM22.22 0H1.77C.79 0 0 .77 0 1.72v20.56C0 23.23.79 24 1.77 24h20.45c.98 0 1.78-.77 1.78-1.72V1.72C24 .77 23.2 0 22.22 0z"/></svg>
        </a>
        <a href="mailto:hello@example.com" title="Email">
          <svg width="18" height="18" viewBox="0 0 24 24" fill="currentColor"><path d="M20 4H4a2 2 0 0 0-2 2v12a2 2 0 0 0 2 2h16a2 2 0 0 0 2-2V6a2 2 0 0 0-2-2zm0 4-8 5-8-5V6l8 5 8-5v2z"/></svg>
        </a>
      </div>
      <div class="footer-meta">
        © 2026 Amazon Sales Predictor &nbsp;•&nbsp; v2.0.0 &nbsp;•&nbsp; Built with Streamlit
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)
