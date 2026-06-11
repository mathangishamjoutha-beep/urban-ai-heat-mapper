import streamlit as st
import cv2
import numpy as np
from PIL import Image

st.set_page_config(page_title="Urban AI Heat Mapper", layout="wide")

st.title("🏙️ Urban AI: Canopy & Heat Index Mapping")
st.write("Upload a satellite or aerial image of a neighborhood to calculate green space distribution and evaluate heat risk.")

uploaded_file = st.file_uploader("Choose a neighborhood image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Read the uploaded image
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, 1)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Run K-Means Clustering
    pixel_values = img_rgb.reshape((-1, 3))
    pixel_values = np.float32(pixel_values)
    
    num_clusters = 3
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
    _, labels, centers = cv2.kmeans(pixel_values, num_clusters, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)
    
    centers = np.uint8(centers)
    labels_2d = labels.reshape(img_rgb.shape[:2])
    
    # Isolate green cluster
    green_cluster_idx = np.argmax(centers[:, 1].astype(int) - centers[:, 0].astype(int))
    
    # Crop out top 15% (sky element) for calculations
    height, width = labels_2d.shape
    sky_cutoff = int(height * 0.15)
    ground_labels = labels_2d[sky_cutoff:, :]
    
    # Math metrics
    total_ground_pixels = ground_labels.size
    green_pixels = np.sum(ground_labels == green_cluster_idx)
    green_percentage = (green_pixels / total_ground_pixels) * 100
    concrete_percentage = 100 - green_percentage
    
    predicted_surface_temp = 25.0 + (concrete_percentage * 0.12)
    
    if predicted_surface_temp > 33:
        risk_level = "🚨 HIGH RISK (Severe Heat Island)"
        color_theme = "inverse"
    elif predicted_surface_temp > 29:
        risk_level = "⚠️ MEDIUM RISK (Moderate Heat Island)"
        color_theme = "off"
    else:
        risk_level = "✅ LOW RISK (Cool Canopy)"
        color_theme = "normal"
        
    # Create AI Mask image
    mask = labels_2d == green_cluster_idx
    mask[:sky_cutoff, :] = False
    green_only = np.zeros_like(img_rgb)
    green_only[mask] = [0, 255, 0]

    # Streamlit UI layout split into columns
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Original View")
        st.image(img_rgb, use_container_width=True)
        
    with col2:
        st.subheader("AI Canopy Mapping")
        st.image(green_only, use_container_width=True)
        
    st.divider()
    
    # Display Key Metrics
    st.subheader("📊 Analytics Dashboard")
    m1, m2, m3 = st.columns(3)
    m1.metric("Green Space Canopy", f"{green_percentage:.1f}%")
    m2.metric("Concrete & Infrastructure", f"{concrete_percentage:.1f}%")
    m3.metric("Est. Peak Surface Temp", f"{predicted_surface_temp:.1f}°C")
    
    st.info(f"**Urban Heat Threat Level:** {risk_level}")