import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

BASE_DIR = Path(__file__).parent

# ------------------------------------------------------------------
# Page configuration and colour theme
# ------------------------------------------------------------------
FOREST = "#1B4332"   # deep forest green
GREEN  = "#40916C"   # fresh green
CREAM  = "#F8F5EC"   # warm cream
BEIGE  = "#EDE6D6"   # soft beige
CHARCOAL = "#263238" # dark charcoal

st.set_page_config(
    page_title="Wholesale Dealer Segment Finder",
    page_icon="🥬",
    layout="centered",
)

# Apply the project colour theme
# (Streamlit's light theme + brand colours are also set in .streamlit/config.toml,
#  so all built-in components stay readable regardless of OS dark mode)
st.markdown(f"""
<style>
    .stApp {{ background-color: {CREAM}; }}
    .stApp h1, .stApp h2, .stApp h3 {{ color: {FOREST} !important; }}
    p, label, .stCaption {{ color: {CHARCOAL}; }}

    /* Button styling — scoped to the "Find Segment" button via its key,
       so no other button or widget is affected */
    .st-key-find_segment button {{
        background-color: #559070;
        color: #FFFFFF;
        border: none;
        border-radius: 8px;
        transition: background-color 0.2s ease;
    }}
    .st-key-find_segment button p {{ color: #FFFFFF; }}
    .st-key-find_segment button:hover {{
        background-color: #2F4F3A;
        color: #F5E6A8;
    }}
    .st-key-find_segment button:hover p {{ color: #F5E6A8; }}
    .st-key-find_segment button:active {{
        background-color: #24402E;
        color: #FFFFFF;
    }}
    .st-key-find_segment button:active p {{ color: #FFFFFF; }}
    footer {{ visibility: hidden; }}
</style>
""", unsafe_allow_html=True)

# ------------------------------------------------------------------
# Header
# ------------------------------------------------------------------
st.title("Wholesale Dealer Segment Finder")
st.subheader("Group wholesale dealers by annual product spend")
st.write(
    "A food distributor can group its wholesale dealers into segments based on how much "
    "they spend every year on **Grains, Dairy, Frozen items, Packaged goods and Spices**. "
    "This app uses a trained **K-Means clustering model** to assign any new dealer to the "
    "right segment, shows what that segment looks like, and suggests a suitable offer."
)

# ------------------------------------------------------------------
# Load saved model, scaler, names, profile and offers
# (loaded once and cached — Streamlit does not reload them on every rerun)
# ------------------------------------------------------------------
@st.cache_resource
def load_model_artifacts():
    scaler = joblib.load(BASE_DIR / "scaler.pkl")
    kmeans = joblib.load(BASE_DIR / "kmeans_model.pkl")
    cluster_names = joblib.load(BASE_DIR / "cluster_names.pkl")
    return scaler, kmeans, cluster_names

@st.cache_data
def load_profile():
    # index_col=0 -> "Cluster" becomes the index, so it is not duplicated as a column
    # Values are shown exactly as saved in profile.csv, with their full decimals
    profile = pd.read_csv(BASE_DIR / "profile.csv", index_col=0)

    # Put the human-readable segment name first
    cols = ["Segment_Name"] + [c for c in profile.columns if c != "Segment_Name"]
    return profile[cols]

@st.cache_data
def load_offers():
    offers_df = pd.read_csv(BASE_DIR / "offers.csv")
    return dict(zip(offers_df["Segment_Name"], offers_df["Suggested_Offer"]))

scaler, kmeans, cluster_names = load_model_artifacts()
profile = load_profile()
offers = load_offers()

# ------------------------------------------------------------------
# Input section
# ------------------------------------------------------------------
st.header("Enter the Dealer's Annual Spend (INR)")
st.caption("Fill in the dealer's yearly spending in each of the five product categories.")

col1, col2 = st.columns(2)
with col1:
    grains = st.number_input("Grains Spend (INR)", min_value=0, value=100000, step=5000)
    dairy = st.number_input("Dairy Spend (INR)", min_value=0, value=100000, step=5000)
    frozen = st.number_input("Frozen Items Spend (INR)", min_value=0, value=80000, step=5000)
with col2:
    packaged = st.number_input("Packaged Goods Spend (INR)", min_value=0, value=100000, step=5000)
    spices = st.number_input("Spices Spend (INR)", min_value=0, value=60000, step=5000)

predict_clicked = st.button("Find Segment", type="primary", key="find_segment")

# ------------------------------------------------------------------
# Prediction
# ------------------------------------------------------------------
matched_segment = None

if predict_clicked:
    st.subheader("Result")

    # Create a DataFrame with the same column order used during training
    new_dealer = pd.DataFrame(
        [[grains, dairy, frozen, packaged, spices]],
        columns=["Grains", "Dairy", "Frozen", "Packaged", "Spices"],
    )

    # Scale with the SAVED scaler (it is not refit on this single row)
    new_dealer_scaled = scaler.transform(new_dealer)

    # Predict the cluster, then map it to the business segment name
    cluster_id = int(kmeans.predict(new_dealer_scaled)[0])
    matched_segment = cluster_names[cluster_id]
    suggested_offer = offers[matched_segment]

    # Show the predicted segment
    st.success(f"This dealer belongs to: {matched_segment}")

    # Show this segment's average-spend row from the profile table, with full decimals
    st.markdown(
        f"**What this segment looks like** — average annual spend across all dealers in **{matched_segment}**:"
    )
    st.dataframe(profile[profile["Segment_Name"] == matched_segment], use_container_width=True)

    # Show the suggested offer for this segment
    st.info(f"Suggested Offer: {suggested_offer}")

# ------------------------------------------------------------------
# Full profile table
# ------------------------------------------------------------------
st.header("All Dealer Segments")
st.write("Average annual spend (INR) and dealer count for every segment found by K-Means.")
if matched_segment is not None:
    styled = profile.style.apply(
        lambda row: [
            "background-color: #B7E4C7; font-weight: bold"
            if row["Segment_Name"] == matched_segment
            else ""
            for _ in row
        ],
        axis=1,
    )
    st.dataframe(styled, use_container_width=True)
else:
    st.dataframe(profile, use_container_width=True)



# ------------------------------------------------------------------
# Footer
# ------------------------------------------------------------------
st.divider()
st.caption(
    "Wholesale Dealer Segments by Annual Spend "
    
)
