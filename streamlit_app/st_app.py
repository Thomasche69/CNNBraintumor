import streamlit as st
import requests
import re
API_URL = "http://localhost:8000"
st.title("CNN Image Classifier")


uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

def response_render(text):
    # Find all <think>...</think> blocks
    pattern = re.compile(r"<think>(.*?)</think>", re.DOTALL)
    matches = pattern.findall(text)
    # Remove the <think>...</think> blocks from the main text
    main_text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    return main_text, matches


if uploaded_file is not None:
    st.image(uploaded_file, caption="Uploaded Image", width="stretch")

    if st.button("Predict"):
        files = {"file": uploaded_file.getvalue()}
        r = requests.post(f"{API_URL}/predict", files={"file": uploaded_file})
        if r.status_code == 200:
            data = r.json()
            mapdcit = {0: "glioma", 1: "meningioma", 2: "No Tumor", 3: "Pituitary"}
            if data["pred"] != 2:
               tumortype = mapdcit[data["pred"]]
               st.write(f"The detected type of brain tumor is {tumortype}")
               with st.spinner("🧠 formulating LLM summary"):
                   r = requests.post(f"{API_URL}/llm", json = {"tumortype":tumortype})
                   output = r.json()
               st.write("LLM summary:")
               main_text, _ = response_render(output["response"])
               st.write(main_text)
            else:
               st.write("No Tumor has been identified within the current scan.") 
        else:
            st.error(f"API error {r.status_code}: {r.text}")