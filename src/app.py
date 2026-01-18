import streamlit as st
import tempfile
import os
import torch
from src.inference import InferencePipeline

# Set Page Config
st.set_page_config(page_title="Deepfake Detective", page_icon="🕵️‍♂️", layout="wide")

# Custom CSS
def load_css():
    st.markdown("""
        <style>
            @import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;700&family=Inter:wght@300;400;600&display=swap');

            /* Global Styles */
            .stApp {
                background-color: #050505;
                font-family: 'Inter', sans-serif;
            }
            
            h1, h2, h3 {
                font-family: 'Orbitron', sans-serif;
                color: #00f2ea;
                text-shadow: 0 0 10px rgba(0, 242, 234, 0.5);
            }

            /* Buttons */
            .stButton > button {
                background: transparent;
                border: 2px solid #ff0050;
                color: #ff0050;
                font-family: 'Orbitron', sans-serif;
                font-weight: bold;
                transition: all 0.3s ease;
                border-radius: 0px;
                box-shadow: 0 0 10px rgba(255, 0, 80, 0.2);
                width: 100%;
            }
            .stButton > button:hover {
                background: #ff0050;
                color: white;
                box-shadow: 0 0 20px rgba(255, 0, 80, 0.8);
            }

            /* Metrics */
            .metric-card {
                background: rgba(255, 255, 255, 0.05);
                border: 1px solid rgba(255, 255, 255, 0.1);
                padding: 20px;
                border-radius: 10px;
                text-align: center;
                backdrop-filter: blur(10px);
                margin-bottom: 20px;
            }
            .metric-value {
                font-family: 'Orbitron', sans-serif;
                font-size: 2em;
                font-weight: bold;
            }
            
            /* Hide Sidebar */
            [data-testid="stSidebar"] {
                display: none;
            }
        </style>
    """, unsafe_allow_html=True)

load_css()

# Header
st.markdown("<h1 style='text-align: center; font-size: 3em; margin-bottom: 30px;'>🕵️‍♂️ <span style='color: #ff0050;'>DEEPFAKE</span> DETECTIVE</h1>", unsafe_allow_html=True)

# Helper to find latest model
def get_best_model_path():
    models_dir = "models"
    if not os.path.exists(models_dir):
        return None
    
    files = [f for f in os.listdir(models_dir) if f.endswith(".pth")]
    if not files:
        return None
        
    # Sort by epoch number: "epoch_10.pth" -> 10
    try:
        files.sort(key=lambda x: int(x.replace("epoch_", "").replace(".pth", "")))
        best = files[-1]
        return os.path.join(models_dir, best)
    except:
        return os.path.join(models_dir, files[-1]) # Fallback

best_model = get_best_model_path()
device = "cuda" if torch.cuda.is_available() else "cpu"

# NEW: Sensitivity Slider
st.sidebar.markdown("### 🎛️ Calibration")
sensitivity = st.sidebar.slider("AI Sensitivity", min_value=1, max_value=10, value=5, help="Higher = More Aggressive at detecting fakes")
# Map 1-10 to Threshold (1=0.9, 10=0.1)
# Default 5 means 0.5
threshold = 1.0 - (sensitivity / 10.0)
st.sidebar.caption(f"Detection Threshold: {threshold:.1f}")

# Load Pipeline
@st.cache_resource
def load_pipeline(model_path):
    return InferencePipeline(model_path=model_path, device=device)

if best_model:
    try:
        pipeline = load_pipeline(best_model)
        st.toast(f"System Online. Loaded Engine: {os.path.basename(best_model)}", icon="🟢")
    except Exception as e:
        st.error(f"Failed to load neural engine: {e}")
        pipeline = None
else:
    st.error("⚠️ No AI Model Found! System running in fallback mode.")
    pipeline = load_pipeline(None)

# Tabs
tab1, tab2 = st.tabs(["🎥 VIDEO FORENSICS", "🖼️ IMAGE SCANNER"])

with tab1:
    col_input, col_res = st.columns([1, 1])
    
    with col_input:
        st.markdown("### 📡 Input Feed")
        uploaded_file = st.file_uploader("Upload Video Stream", type=["mp4", "mov", "avi"], key="video_uploader", label_visibility="collapsed")

        if uploaded_file is not None:
            # Save temp file
            tfile = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
            tfile.write(uploaded_file.read())
            tfile.close() # Important for Windows
            video_path = tfile.name
            
            st.video(video_path)
            
            with col_res:
                st.markdown("### 📊 Forensics Dashboard")
                
                if st.button("🚀 INITIATE SCAN", key="vid_btn"):
                    if pipeline is None:
                        st.error("System Offline.")
                    else:
                        with st.spinner("Analyzing Temporal Inconsistencies..."):
                            try:
                                result = pipeline.process_video(video_path, threshold=threshold)
                                
                                # Check status
                                if result.get("status") == "no_face":
                                    st.warning("⚠️ No Face Detected. Scan Aborted.")
                                else:
                                    confidence = result.get("overall_confidence", 0.0)
                                    is_fake = result.get("video_is_fake", False)
                                    
                                    # Verdict
                                    conf_color = "#ff0050" if is_fake else "#00f2ea"
                                    verdict = "MANIPULATED" if is_fake else "AUTHENTIC"
                                    
                                    st.markdown(f"""
                                        <div class="metric-card" style="border-color: {conf_color}; box-shadow: 0 0 20px {conf_color}40;">
                                            <h2 style="color: {conf_color}; margin: 0;">{verdict}</h2>
                                            <div class="metric-value" style="color: white; font-size: 3em;">{confidence*100:.1f}%</div>
                                            <p style="color: #aaa; margin: 0;">Confidence Score</p>
                                        </div>
                                    """, unsafe_allow_html=True)
                                    
                                    # Progress Bar
                                    st.caption("AI Confidence Level")
                                    st.progress(confidence if is_fake else (1-confidence))
                                
                                    # Segments
                                    segments = result.get("manipulated_segments", [])
                                    if segments:
                                        st.markdown(f"### 🚩 {len(segments)} Anomalies Detected")
                                        st.dataframe(segments, use_container_width=True)
                                    elif is_fake:
                                         st.warning("⚠️ High visual anomalies detected throughout the video.")
                                    else:
                                        st.success("✅ No biometric inconsistencies found.")
                                    
                                    with st.expander("📂 View Neural Logs"):
                                        st.json(result)
                                        
                            except Exception as e:
                                st.error(f"Processing Error: {e}")

with tab2:
    col_input_img, col_res_img = st.columns([1, 1])
    
    with col_input_img:
        st.markdown("### 📸 Image Feed")
        uploaded_img = st.file_uploader("Upload Image", type=["jpg", "png", "jpeg"], key="img_uploader", label_visibility="collapsed")
        
        if uploaded_img is not None:
            tfile = tempfile.NamedTemporaryFile(delete=False, suffix='.jpg')
            tfile.write(uploaded_img.read())
            tfile.close() # Close for Windows
            img_path = tfile.name
            
            st.image(img_path, use_container_width=True)
            
            with col_res_img:
                st.markdown("### 🔍 Pixel Analysis")
                if st.button("🚀 SCAN PIXELS", key="img_btn"):
                     with st.spinner("Scanning for Artifacts..."):
                        try:
                            result = pipeline.process_input_image(img_path, threshold=threshold)
                            
                            if result.get("status") == "no_face":
                                 st.warning("⚠️ No Face Detected.")
                            else:
                                conf = result.get("confidence", 0.0)
                                is_fake = result.get("is_fake", False)
                                
                                conf_color = "#ff0050" if is_fake else "#00f2ea"
                                verdict = "FAKE" if is_fake else "REAL"
                                
                                st.markdown(f"""
                                    <div class="metric-card" style="border-color: {conf_color};">
                                        <h2 style="color: {conf_color}; margin: 0;">{verdict}</h2>
                                        <div class="metric-value" style="color: white;">{conf*100:.1f}%</div>
                                    </div>
                                """, unsafe_allow_html=True)
                                
                                if is_fake:
                                     st.error(f"🚨 FAKE IMAGE DETECTED")
                                else:
                                     st.success(f"✅ IMAGE VERIFIED AUTHENTIC")
                                 
                                with st.expander("📂 JSON Data"):
                                    st.json(result)
                        
                        except Exception as e:
                             st.error(f"Error: {e}")
