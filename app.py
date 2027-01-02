import streamlit as st
import cv2 # videoprocessing and frame extraction
import numpy as np
import tempfile #help to store video temporary in computer 
from PIL import Image # Pillow is a python imaging library. this library allows python to read,open,edit etc. an image.
from transformers import AutoImageProcessor,AutoModelForImageClassification # transformer is a lib. of hugging face,pipeline it helps us to load model, Autoimage= input image ko model ke expected format me preprocess karta h. 
import torch #model load karne ke liya
import os
st.write(list(st.secrets.keys()))
st.stop()
HF_TOKEN = st.secrets["HF_TOKEN"]
st.title("DeepFake Photo & Video Detector")
st.write("WELCOME!! SUNSHINE ")

# Loading our fine-tuned Model V3

MODEL_PATH = "Ss010120/deepfake-detector-v3" # where is our model stored

DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu") # use mps if mac otherwise cpu


@st.cache_resource  # yeh model ko baar baar load hone se bachata h
def load_model_v3():

    processor = AutoImageProcessor.from_pretrained(MODEL_PATH,token=HF_TOKEN)

    model = AutoModelForImageClassification.from_pretrained(MODEL_PATH,token=HF_TOKEN)

    model.to(DEVICE) #model ko selectexd device per transfer karta h .
    model.eval()

    return processor, model 
processor_v3, model_v3 = load_model_v3()

# Prediction function for Model V3

def predict_v3(image):

    inputs = processor_v3(images=image,return_tensors="pt") #pt pytorch tensors ke form me return hoga 
    inputs = {
        key: value.to(DEVICE)
        for key, value in inputs.items()
    }
    with torch.no_grad():  # gradient is not calculated by pytorch during predictions
        outputs = model_v3(**inputs)
        probabilities = torch.softmax(
            outputs.logits,
            dim=1
        )[0]

    results = {
        model_v3.config.id2label[i]: probabilities[i].item()
        for i in range(len(probabilities))
    }

    return results

st.header("Upload Image")

uploaded_file = st.file_uploader( "Choose an image",type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    st.success("Image Uploaded Successfully!")
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image")
  
    # Fine-Tuned Model V3 Prediction

    v3_results = predict_v3(image)
    st.subheader("Deepfake Detection Result")
    for label, score in v3_results.items():
        st.write(f"{label}: {score * 100:.2f}%")
    final_prediction = max(v3_results,key=v3_results.get)
    
    if final_prediction == "Fake":
        st.error(f"Prediction: {final_prediction}")
    else:
        st.success(f"Prediction: {final_prediction}")


## VIDEO DETECTION 

st.header("Upload Video")

uploaded_video = st.file_uploader("Choose a video",type=["mp4", "mov", "avi"])
if uploaded_video is not None:

    st.success("Video Uploaded Successfully!!!!")
    tfile = tempfile.NamedTemporaryFile(delete=False)
    tfile.write(uploaded_video.read())
    tfile.close()

    cap = cv2.VideoCapture(tfile.name)

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    st.write("Total frames:", total_frames)

    v3_video_predictions = []

    if total_frames > 0:

        frame_indices = np.linspace(0,total_frames - 1,min(10, total_frames),dtype=int)
        st.subheader("Extracted Frames From The Uploaded Video")
        for index in frame_indices:

            cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))

            ret, frame = cap.read()

            if ret:
                frame = cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
                st.image(frame, caption=f"Frame {index}")
                v3_scores = predict_v3(Image.fromarray(frame))
                v3_video_predictions.append(v3_scores)
        cap.release()

        if v3_video_predictions:

            v3_labels = v3_video_predictions[0].keys()
            v3_average_scores = {
                label: np.mean([
                    prediction[label]
                    for prediction in v3_video_predictions
                ])
                for label in v3_labels
            }

            st.subheader("Fine-Tuned Model V3 Results")
            for label, score in v3_average_scores.items():
                st.write(f"{label}: {score * 100:.2f}%")
            v3_final_prediction = max(v3_average_scores,key=v3_average_scores.get)
            if v3_final_prediction == "Fake":
                st.error(
                    f"Overall Prediction: {v3_final_prediction}"
                )
            else:
                st.success(
                    f"Overall Prediction: {v3_final_prediction}"
                )

            st.write(
                "Frames analysed:",
                len(v3_video_predictions)
            )
        else:
            st.error("No frames could be analysed.")
    else:
        st.error("Unable to read the Uploaded Video.")

