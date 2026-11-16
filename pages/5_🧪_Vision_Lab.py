import streamlit as st
import computervision

st.set_page_config(
    page_title="Computer Vision Lab | Secondary Workspace",
    page_icon="🧪",
    layout="wide"
)

st.title("🧪 Secondary Computer Vision Lab")
st.caption("Experimental vision research workspace: Roboflow object tracking, DeepFace emotion analysis, packaging OCR, and motion detection.")
st.divider()

try:
    if hasattr(computervision, "render"):
        computervision.render()
    else:
        st.error("The computervision module is missing the render() function.")
except Exception as e:
    st.exception(e)
