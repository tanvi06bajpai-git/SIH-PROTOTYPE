import streamlit as st
import pandas as pd
import joblib
import pytesseract
from PIL import Image
import cv2
import re
import geopandas as gpd
from shapely.geometry import Polygon
import numpy as np

# ------------------------
# PAGE CONFIG
# ------------------------
st.set_page_config(page_title="DSS + OCR Platform", layout="centered")

# ------------------------
# USER CREDENTIALS (Hardcoded Example)
# ------------------------
USER_CREDENTIALS = {
    "admin": "admin123",
    "user": "fra2025"
}

# ------------------------
# LOGIN FUNCTION
# ------------------------
def login():
    st.title("🔐 Login ")

    username = st.text_input("Username")
    password = st.text_input("Password", type="password")

    if st.button("Login"):
        if username in USER_CREDENTIALS and USER_CREDENTIALS[username] == password:
            st.session_state["authenticated"] = True
            st.success("✅ Login successful!")
            st.rerun()
        else:
            st.error("❌ Invalid username or password")

# ------------------------
# LOAD DATA & MODEL
# ------------------------
@st.cache_data
def load_data():
    return pd.read_csv(r"D:\cleaned_AngulFRABenefLists_final.csv")

@st.cache_resource
def load_model():
    return joblib.load("dss_model.pkl")

# ------------------------
# DSS FUNCTIONS
# ------------------------
def get_user_details(name, data):
    return data[data['Name of the FRA beneficiaries'].str.contains(name, case=False, na=False)]

def predict_scheme(user, kmeans, le_block, le_gp, le_village):
    block = le_block.transform([user['Name of the Block'].values[0]])[0]
    gp = le_gp.transform([user['Name of the Gram Panchayat'].values[0]])[0]
    village = le_village.transform([user['Name of the Village'].values[0]])[0]

    features = [[block, gp, village]]
    cluster = kmeans.predict(features)[0]

    scheme_map = {
        0: "PM-Kisan Samman Nidhi Yojana",
        1: "MGNREGA (Rural Employment Guarantee Scheme)",
        2: "National Rural Livelihood Mission",
        3: "Forest Rights Act Land Development Scheme",
        4: "SC/ST Development and Welfare Scheme"
    }

    return scheme_map.get(cluster, "No specific scheme found."), cluster

# ------------------------
# OCR FUNCTIONS
# ------------------------
def preprocess_image(uploaded_file):
    file_bytes = uploaded_file.read()
    npimg = np.frombuffer(file_bytes, np.uint8)
    img = cv2.imdecode(npimg, cv2.IMREAD_GRAYSCALE)

    if img is None:
        return None

    img = cv2.threshold(img, 150, 255, cv2.THRESH_BINARY)[1]
    img = Image.fromarray(img)
    return img

def extract_text(image):
    return pytesseract.image_to_string(image, lang="eng")

def extract_entities(text):
    entities = {"name": None, "village": None, "claim_type": None, "status": None, "land_size": None}

    name_match = re.search(r"Name\s*:\s*([A-Za-z\s]+)", text)
    if name_match:
        entities["name"] = name_match.group(1).strip()

    village_match = re.search(r"Village\s*:\s*([A-Za-z\s]+)", text)
    if village_match:
        entities["village"] = village_match.group(1).strip()

    claim_match = re.search(r"(IFR|CR|CFR)", text)
    if claim_match:
        entities["claim_type"] = claim_match.group(1)

    status_match = re.search(r"(Approved|Rejected|Pending)", text, re.IGNORECASE)
    if status_match:
        entities["status"] = status_match.group(1).capitalize()

    land_match = re.search(r"Land\s*:\s*([\d\.]+)\s*(acre|hectare)", text, re.IGNORECASE)
    if land_match:
        entities["land_size"] = f"{land_match.group(1)} {land_match.group(2)}"

    return entities

def run_ocr(uploaded_file):
    processed_image = preprocess_image(uploaded_file)
    if processed_image is None:
        return None, None

    raw_text = extract_text(processed_image)
    entities = extract_entities(raw_text)

    # Export to GeoJSON (mock polygon)
    df = pd.DataFrame([entities])
    geometry = [Polygon([(77.58, 13.01), (77.60, 13.01), (77.60, 13.03), (77.58, 13.03)])]
    gdf = gpd.GeoDataFrame(df, geometry=geometry, crs="EPSG:4326")
    gdf.to_file("fra_claims.geojson", driver="GeoJSON")

    return raw_text, entities

# ------------------------
# MAIN APP
# ------------------------
if "authenticated" not in st.session_state:
    st.session_state["authenticated"] = False

if not st.session_state["authenticated"]:
    login()
else:
    # Load data & model only after login
    data = load_data()
    model_data = load_model()
    kmeans = model_data["model"]
    le_block = model_data["le_block"]
    le_gp = model_data["le_gp"]
    le_village = model_data["le_village"]

    st.sidebar.success(f"Logged in as {list(USER_CREDENTIALS.keys())[0]}")
    if st.sidebar.button("Logout"):
        st.session_state["authenticated"] = False
        st.rerun()

    st.title("🌐 AI Powered FRA Atlas ")

    tab1, tab2 = st.tabs(["🔍 application status", "📄 Upload docs/pattas"])

    # TAB 1: DSS
    with tab1:
        st.subheader("Search Your Record in FRA Dataset")
        name_input = st.text_input("Enter your name:")

        if st.button("Search"):
            user_details = get_user_details(name_input, data)

            if not user_details.empty:
                st.success(f"✅ Found {len(user_details)} record(s)")

                if len(user_details) > 1:
                    selected_index = st.selectbox(
                        "Multiple matches found. Select one:",
                        user_details.index,
                        format_func=lambda i: f"{user_details.loc[i, 'Name of the FRA beneficiaries']} "
                                            f"({user_details.loc[i, 'Name of the Village']})"
                    )
                    user_details = user_details.loc[[selected_index]]

                st.subheader("📋 User Details")
                st.dataframe(user_details)

                st.subheader("🎯 ML Recommended Scheme")
                scheme, cluster = predict_scheme(user_details, kmeans, le_block, le_gp, le_village)
                st.info(f"Scheme: {scheme}\nCluster: {cluster}")
            else:
                st.warning("⚠️ No records found.")

    # TAB 2: OCR
    with tab2:
        st.subheader("Upload a Document for OCR Extraction")
        uploaded_file = st.file_uploader("Upload image (JPG/PNG)", type=["jpg", "jpeg", "png"])

        if uploaded_file is not None:
            raw_text, entities = run_ocr(uploaded_file)

            if raw_text:
                st.text_area("📄 OCR Extracted Text", raw_text, height=200)
                st.subheader("🔑 Extracted Information")
                st.json(entities)
                st.success("✅ GeoJSON saved as fra_claims.geojson")
            else:
                st.error("Failed to process the document.")
