import streamlit as st
import pandas as pd
import joblib

# -------------------------------------------------------------
# 1. Page Configuration
# -------------------------------------------------------------
st.set_page_config(
    page_title="Shopper Spectrum",
    layout="wide",
    page_icon="🛒",
    initial_sidebar_state="expanded"
)

# -------------------------------------------------------------
# 2. Custom CSS — Professional Theme
# -------------------------------------------------------------
st.markdown("""
<style>
    html, body, [class*="css"] {
        font-family: 'Segoe UI', 'Inter', sans-serif;
    }

    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}

    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    [data-testid="stSidebar"] {
        background-color: #111827;
    }
    [data-testid="stSidebar"] * {
        color: #F9FAFB !important;
    }
    [data-testid="stSidebar"] .stRadio label {
        font-size: 15px;
        padding: 6px 0;
    }

    .hero {
        background: linear-gradient(135deg, #4F46E5 0%, #7C3AED 100%);
        padding: 2.5rem 2rem;
        border-radius: 16px;
        color: white;
        margin-bottom: 2rem;
        box-shadow: 0 10px 30px rgba(79, 70, 229, 0.25);
    }
    .hero h1 {
        font-size: 2.2rem;
        margin-bottom: 0.3rem;
        font-weight: 700;
    }
    .hero p {
        font-size: 1.05rem;
        opacity: 0.9;
        margin: 0;
    }

    .feature-card {
        background: #FFFFFF;
        border: 1px solid #E5E7EB;
        border-radius: 14px;
        padding: 1.5rem;
        box-shadow: 0 2px 8px rgba(0,0,0,0.04);
        transition: transform 0.2s ease, box-shadow 0.2s ease;
        height: 100%;
    }
    .feature-card:hover {
        transform: translateY(-4px);
        box-shadow: 0 8px 20px rgba(0,0,0,0.08);
    }
    .feature-card h3 {
        margin-top: 0;
        font-size: 1.15rem;
        color: #111827;
    }
    .feature-card p {
        color: #6B7280;
        font-size: 0.92rem;
        margin-bottom: 0;
    }

    .section-title {
        font-size: 1.7rem;
        font-weight: 700;
        color: #F9FAFB;
        margin-bottom: 0.2rem;
    }
    .section-subtitle {
        color: #9CA3AF;
        font-size: 0.95rem;
        margin-bottom: 1.5rem;
    }

    .stButton > button {
        background: linear-gradient(135deg, #4F46E5 0%, #7C3AED 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.6rem 1.8rem;
        font-weight: 600;
        font-size: 0.95rem;
        box-shadow: 0 4px 12px rgba(79, 70, 229, 0.25);
        transition: all 0.2s ease;
    }
    .stButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 6px 16px rgba(79, 70, 229, 0.35);
    }

    .result-badge {
        background: linear-gradient(135deg, #10B981 0%, #059669 100%);
        color: white;
        padding: 1.2rem 1.5rem;
        border-radius: 12px;
        font-size: 1.1rem;
        font-weight: 600;
        text-align: center;
        box-shadow: 0 6px 18px rgba(16, 185, 129, 0.25);
        margin-top: 1rem;
    }

    .rec-item {
        background: #FFFFFF;
        border: 1px solid #E5E7EB;
        border-left: 4px solid #4F46E5;
        border-radius: 8px;
        padding: 0.9rem 1.2rem;
        margin-bottom: 0.6rem;
        font-size: 0.98rem;
        color: #111827;
        box-shadow: 0 2px 6px rgba(0,0,0,0.03);
    }
    .rec-item b {
        color: #4F46E5;
        margin-right: 8px;
    }
</style>
""", unsafe_allow_html=True)

# -------------------------------------------------------------
# 3. Load the Saved Machine Learning Models
# -------------------------------------------------------------
@st.cache_resource
def load_models():
    kmeans = joblib.load('models/kmeans_model.pkl')
    scaler = joblib.load('models/scaler.pkl')
    similarity_matrix = joblib.load('models/item_similarity_matrix.pkl')
    return kmeans, scaler, similarity_matrix

try:
    kmeans_model, scaler, item_sim_matrix = load_models()
except FileNotFoundError:
    st.error("Error: Model files not found. Ensure 'models' folder exists with .pkl files.")
    st.stop()

# -------------------------------------------------------------
# 4. Sidebar Navigation
# -------------------------------------------------------------
st.sidebar.markdown("## Shopper Spectrum")
st.sidebar.markdown("---")
menu = st.sidebar.radio("Navigate", ["Home", "Clustering", "Recommendation"], label_visibility="collapsed")
st.sidebar.markdown("---")
st.sidebar.caption("E-Commerce Analytics Suite")

# -------------------------------------------------------------
# 5. Home Page Module
# -------------------------------------------------------------
if menu == "Home":
    st.markdown("""
    <div class="hero">
        <h1>Shopper Spectrum Dashboard</h1>
        <p>An E-Commerce Analytics Suite powered by Machine Learning - customer segmentation and product recommendations, all in one place.</p>
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2, gap="large")
    with col1:
        st.markdown("""
        <div class="feature-card">
            <h3>Customer Segmentation</h3>
            <p>Predict customer segments - High-Value, Regular, Occasional, or At-Risk - based on RFM (Recency, Frequency, Monetary) behavior using K-Means clustering.</p>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown("""
        <div class="feature-card">
            <h3>Product Recommendation</h3>
            <p>Discover similar products instantly using Item-Based Collaborative Filtering, trained on real transaction data.</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.info("Use the sidebar to navigate between modules.")

# -------------------------------------------------------------
# 6. Customer Segmentation Module
# -------------------------------------------------------------
elif menu == "Clustering":
    st.markdown('<div class="section-title">Customer Segmentation</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-subtitle">Enter customer RFM metrics to predict their shopper segment.</div>', unsafe_allow_html=True)

    with st.container(border=True):
        c1, c2, c3 = st.columns(3)
        with c1:
            recency = st.number_input("Recency (days since last purchase)", min_value=0, value=30, step=1)
        with c2:
            frequency = st.number_input("Frequency (number of purchases)", min_value=1, value=5, step=1)
        with c3:
            monetary = st.number_input("Monetary (total spend)", min_value=0.0, value=500.0, step=10.0)

        predict_clicked = st.button("Predict Segment")

    if predict_clicked:
        input_data = pd.DataFrame([[recency, frequency, monetary]], columns=['Recency', 'Frequency', 'Monetary'])
        scaled_data = scaler.transform(input_data)

        cluster_id = kmeans_model.predict(scaled_data)[0]

        segment_mapping = {
            2: "High-Value",
            1: "At-Risk",
            0: "Occasional",
            3: "Regular"
        }
        segment_label = segment_mapping.get(cluster_id, "Unknown")

        st.markdown(f"""
        <div class="result-badge">
            This customer belongs to: {segment_label} Shopper
        </div>
        """, unsafe_allow_html=True)

# -------------------------------------------------------------
# 7. Product Recommendation Module
# -------------------------------------------------------------
elif menu == "Recommendation":
    st.markdown('<div class="section-title">Product Recommender</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-subtitle">Find products similar to your search using collaborative filtering.</div>', unsafe_allow_html=True)

    with st.container(border=True):
        product_name = st.text_input("Enter Product Name", value="GREEN VINTAGE SPOT BEAKER").upper()
        recommend_clicked = st.button("Recommend")

    if recommend_clicked:
        if product_name in item_sim_matrix.columns:
            recs = item_sim_matrix[product_name].sort_values(ascending=False)[1:6].index.tolist()

            st.markdown("#### Recommended Products")
            for i, prod in enumerate(recs, 1):
                st.markdown(f'<div class="rec-item"><b>{i}.</b>{prod}</div>', unsafe_allow_html=True)
        else:
            st.error("Product not found in the database. Please try another valid product name.")