import streamlit as st
from ultralytics import YOLO
import cv2
import PIL.Image
import numpy as np
import pandas as pd

# Page config
st.set_page_config(page_title="Helmet Detection System", page_icon="🪖", layout="wide")

# Custom CSS for modern UI
st.markdown("""
<style>
    /* Center title */
    .main-title {
        text-align: center;
        font-family: 'Helvetica Neue', Helvetica, Arial, sans-serif;
        font-weight: 700;
        margin-bottom: 5px;
    }
    .sub-title {
        text-align: center;
        color: #666;
        margin-bottom: 30px;
    }
    
    /* Metrics */
    div[data-testid="stMetric"] {
        background-color: #f8f9fa;
        border-radius: 12px;
        padding: 15px;
        box-shadow: 0px 4px 10px rgba(0,0,0,0.05);
        transition: transform 0.3s ease;
        border: 1px solid #e0e0e0;
        text-align: center;
    }
    div[data-testid="stMetric"]:hover {
        transform: translateY(-5px);
        box-shadow: 0px 6px 15px rgba(0,0,0,0.1);
    }
    @media (prefers-color-scheme: dark) {
        div[data-testid="stMetric"] {
            background-color: #1e1e1e;
            border-color: #333333;
            box-shadow: 0px 4px 10px rgba(255,255,255,0.02);
        }
        .sub-title {
            color: #aaa;
        }
    }
    
    /* Headers */
    h3 {
        font-weight: 600 !important;
    }
    
    /* Footer */
    .footer {
        position: fixed;
        bottom: 10px;
        right: 15px;
        color: #888888;
        font-size: 13px;
        font-weight: 500;
    }
</style>
""", unsafe_allow_html=True)

# Title
st.markdown('<h1 class="main-title">🪖 Helmet Detection System</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-title">Automated AI Compliance Monitoring</p>', unsafe_allow_html=True)

@st.cache_resource
def load_model():
    return YOLO('model/best.pt')

model = load_model()

# Sidebar for advanced controls
with st.sidebar:
    st.header("⚙️ Settings")
    st.markdown("Use this to filter out noise vs capturing more objects.")
    conf_threshold = st.slider("Confidence Threshold", 0.0, 1.0, 0.25, 0.05)
    st.info("Lower confidence finds more potential objects, but higher chance of false positives.")

# Upload section with custom container
upload_container = st.container()
with upload_container:
    uploaded_file = st.file_uploader("Drop an image to analyze", type=["jpg", "jpeg", "png"], help="Supported formats: JPG, JPEG, PNG")

if uploaded_file is not None:
    # Read the image file
    image = PIL.Image.open(uploaded_file).convert('RGB')
    
    # 2-column layout
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 📷 Uploaded Image")
        st.image(image, use_container_width=True, channels="RGB")
        
        # Centered button using columns
        _, btn_col, _ = st.columns([1,2,1])
        with btn_col:
            st.write("") # spacing
            run_btn = st.button("🚀 Run Detection", use_container_width=True, type="primary")

    with col2:
        if run_btn:
            st.markdown("### 🎯 Detection Results")
            image_np = np.array(image)
            
            # Run Inference with loader
            with st.spinner("Analyzing image via YOLOv8 engine..."):
                results = model(image_np, conf=conf_threshold)
            
            res_plotted = results[0].plot()
            res_rgb = cv2.cvtColor(res_plotted, cv2.COLOR_BGR2RGB)
            
            # Show Plotted Image
            st.image(res_rgb, use_container_width=True, channels="RGB")
            
            # Metrics Calculations
            helmet_count = 0
            no_helmet_count = 0
            details = []
            
            for box in results[0].boxes:
                class_id = int(box.cls[0].item())
                class_name = model.names[class_id]
                conf = box.conf[0].item()
                
                if class_name == 'With Helmet':
                    helmet_count += 1
                elif class_name == 'Without Helmet':
                    no_helmet_count += 1
                elif "helmet" in class_name.lower() and "no" not in class_name.lower() and "out" not in class_name.lower():
                    # Fallback matching
                    helmet_count += 1
                else:
                    no_helmet_count += 1
                
                # To make it nice inside the Dataframe, use emojis
                icon = "✅" if class_name == 'With Helmet' or ("helmet" in class_name.lower() and "no" not in class_name.lower() and "out" not in class_name.lower()) else "❌"
                
                details.append({
                    "Status": icon,
                    "Class": class_name,
                    "Confidence Score": f"{conf*100:.2f}%"
                })
            
            total = helmet_count + no_helmet_count
            
            # Display Detection Summary Section
            st.markdown("---")
            st.markdown("### 📊 Detection Summary")
            m1, m2, m3 = st.columns(3)
            m1.metric("👥 Total People", total)
            m2.metric("✅ Helmet", helmet_count, delta=helmet_count if helmet_count>0 else None, delta_color="normal")
            m3.metric("❌ No Helmet", no_helmet_count, delta=-no_helmet_count if no_helmet_count>0 else None, delta_color="inverse")
            
            # Alert System
            st.markdown("<br>", unsafe_allow_html=True)
            if no_helmet_count > 0:
                st.error("⚠️ **Safety Violation Detected**: One or more individuals are missing their helmets.")
            elif total > 0 and no_helmet_count == 0:
                st.success("✅ **Compliance met**: All detected individuals are wearing helmets.")
            else:
                st.info("ℹ️ **No people detected** in the image.")
                
            # Detailed Detection Panel
            if details:
                st.markdown("<br>", unsafe_allow_html=True)
                with st.expander("🔍 View Detailed Reports"):
                    df = pd.DataFrame(details)
                    # using native dataframe display
                    st.dataframe(df, use_container_width=True, hide_index=True)


st.markdown('<div class="footer">Powered by YOLOv8 🚀</div>', unsafe_allow_html=True)
