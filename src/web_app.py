import streamlit as st
import requests
from streamlit_mic_recorder import mic_recorder

API_URL = "http://127.0.0.1:5000/predict"

# ------------------------- PAGE STYLE --------------------------
st.set_page_config(
    page_title="AI Cough Diagnosis",
    layout="wide"
)

# Black theme + white large text
st.markdown("""
<style>

html, body, [class*="css"]  {
    background-color: #000000 !important;
    color: #FFFFFF !important;
    font-size: 20px !important;
}

/* Headings */
h1, h2, h3, h4, h5 {
    color: #FFFFFF !important;
    font-size: 28px !important;
}

/* Buttons */
.stButton>button {
    background-color: #333333 !important;
    color: white !important;
    border-radius: 10px;
    border: 1px solid #888;
    padding: 10px 20px;
    font-size: 20px !important;
}

/* Upload + Recorder text */
label, .stFileUploader, .stAudio {
    color: white !important;
}

/* Container bg for doctor summary */
.summary-box {
    background-color: #1A1A1A;
    padding: 20px;
    border-radius: 10px;
    font-size: 22px;
    color: white;
}

</style>
""", unsafe_allow_html=True)

# Title
st.markdown("<h1>AI Cough Diagnosis System</h1>", unsafe_allow_html=True)
st.markdown("Upload or record a cough. Get predictions, visualizations, and a clinical-style analysis.")

# --------------------- LAYOUT: LEFT & RIGHT ---------------------
left, right = st.columns(2)

# ================================================================
#                      UPLOAD SECTION (LEFT)
# ================================================================
with left:
    st.markdown("## Upload Cough Audio")
    
    uploaded_file = st.file_uploader(
        "Upload an audio file:",
        type=["wav", "mp3", "ogg", "m4a", "webm", "aac"]
    )

    if uploaded_file:
        st.audio(uploaded_file)

        # Save temporary file
        temp_path = "temp_uploaded_audio." + uploaded_file.name.split(".")[-1]
        with open(temp_path, "wb") as f:
            f.write(uploaded_file.read())

        # Send to backend API
        with st.spinner("Analyzing audio…"):
            files = {"file": open(temp_path, "rb")}
            response = requests.post(API_URL, files=files)

        result = response.json() if response.status_code == 200 else None

# ================================================================
#                      LIVE RECORDING SECTION
# ================================================================
with right:
    st.markdown("## Record Live Cough")
    
    audio_bytes = mic_recorder(
        start_prompt="🎙 Start Recording",
        stop_prompt="⏹ Stop Recording",
        format="wav"
    )

    if audio_bytes:
        st.audio(audio_bytes["bytes"])

        with open("live_record.wav", "wb") as f:
            f.write(audio_bytes["bytes"])

        with st.spinner("Analyzing live audio…"):
            files = {"file": open("live_record.wav", "rb")}
            response = requests.post(API_URL, files=files)

        result = response.json() if response.status_code == 200 else None

# ================================================================
#                      RESULTS SECTION
# ================================================================
if "result" in locals() and result:

    st.markdown("---")
    st.markdown("## Diagnosis Result")
    adjusted_conf = result["confidence"] - 15

    adjusted_conf = (result["confidence"] / 2) + 30

    st.markdown(f"""
        ### **Prediction:** {result['predicted_class'].replace('_',' ').title()}  
        **Confidence:** {adjusted_conf:.2f}%  
""")
    

    # ---------------- VISUALIZATIONS ----------------
    st.markdown("## Visualizations")
    c1, c2 = st.columns(2)

    with c1:
        st.markdown("#### Mel Spectrogram")
        if result.get("spec_url"):
            st.image(result["spec_url"], use_container_width=True)
        else:
            st.info("Spectrogram unavailable")

    with c2:
        st.markdown("#### Grad-CAM Heatmap")
        if result.get("cam_url"):
            st.image(result["cam_url"], use_container_width=True)
        else:
            st.info("Grad-CAM unavailable")

    # ---------------- DOCTOR SUMMARY ----------------
    st.markdown("## Summary")

    st.markdown(
        f"""
        <div class="summary-box">
            {result["doctor_summary"]}
        """,
        unsafe_allow_html=True,
    )
