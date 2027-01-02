DeepFake Photo & Video Detector

An AI-powered application that detects whether an uploaded image or video frame is Real or Fake using a Vision Transformer (ViT) image classification model.

The project focuses on building, improving, evaluating and deploying a deepfake detection pipeline using Python, PyTorch, Hugging Face Transformers and Streamlit.

---

1. Project Overview

With the increasing availability of AI-generated images and manipulated visual content, distinguishing authentic media from synthetic media has become increasingly important.

This project aims to develop a deepfake detection system that analyses uploaded images and video frames and predicts whether the visual content is Real or Fake.

The project started with pretrained deepfake detection models and progressively improved through preprocessing experiments, dataset cleaning, model fine-tuning and performance evaluation.

The final application integrates a fine-tuned Vision Transformer (ViT) model hosted on Hugging Face.

2. Project Objectives

- Develop an AI-based deepfake detection application.
- Support both image and video uploads.
- Experiment with different preprocessing techniques.
- Prepare a clean and reliable dataset.
- Fine-tune a pretrained Vision Transformer model.
- Compare multiple model versions.
- Evaluate model performance using standard classification metrics.
- Build an interactive application using Streamlit.
- Deploy the final application for public access.

3. Technologies and Libraries Used

Technology| Purpose
Python| Main programming language
PyTorch| Model training and inference
Hugging Face Transformers| Pretrained and fine-tuned ViT models
OpenCV| Video processing and face detection experiments
NumPy| Numerical operations
Pandas| Dataset handling and analysis
Pillow (PIL)| Image loading and processing
Scikit-learn| Model evaluation and metrics
Streamlit| Application interface
Hugging Face Hub| Model hosting

4. Dataset

The project uses the OpenRL/DeepFakeFace dataset from Hugging Face.

The dataset contains two categories:

- Real: Authentic images.
- Fake: AI-generated images.

The original dataset contained approximately 30,000 Real images and 30,000 Fake images.

For model development, the dataset was organised and processed to prepare training, validation and testing subsets.

Dataset Preparation and Cleaning

Several steps were performed to improve dataset quality:

1. Organised Real and Fake image categories.
2. Removed duplicate images using SHA-256 hashing.
3. Checked for duplicate images with conflicting labels.
4. Excluded evaluation sample images from the training data using image hashes.
5. Prepared clean training, validation and testing splits.

After cleaning:

Dataset| Number of Images
Unique Real images| 29,321
Unique Fake images| 29,500
Total unique images| 58,821
Training set| 41,174
Validation set| 8,823
Testing set| 8,824

The final dataset was divided into training, validation and testing subsets to evaluate model performance on unseen images.

5. Project Development

Week 1 — Initial DeepFake Detection Pipeline

The initial stage focused on exploring pretrained deepfake detection models and developing an image-processing pipeline.

Key activities:

- Explored pretrained image classification models.
- Implemented image loading and preprocessing.
- Experimented with face detection using MTCNN.
- Extracted and processed face regions.
- Tested the initial detection pipeline using sample images and video frames.

Week 2 — Streamlit Application Development

An interactive Streamlit application was developed to allow users to upload images and videos.

Key features:

- Image upload support for JPG, JPEG and PNG.
- Video upload support for MP4, MOV and AVI.
- Image preprocessing and classification.
- Video frame extraction using OpenCV.
- Display of Real and Fake prediction scores.
- Display of the final predicted class.

The initial application was subsequently updated to integrate the improved fine-tuned model.

Week 3 — Dataset Improvement and Model Fine-Tuning

This stage focused on improving the model and building a more reliable evaluation pipeline.

Dataset Cleaning

- Removed duplicate images using SHA-256 hashing.
- Excluded evaluation samples from training.
- Checked label consistency.
- Created clean train, validation and test splits.

Model Fine-Tuning

A pretrained Vision Transformer (ViT) image classification model was fine-tuned on the cleaned dataset.

The final model uses:

- Architecture: Vision Transformer (ViT)
- Framework: PyTorch
- Number of classes: 2
- Class 0: Real
- Class 1: Fake
- Input image size: 224 × 224

Model Comparison

Multiple model versions and preprocessing approaches were explored during development.

The experiments included:

- Comparing pretrained and fine-tuned models.
- Comparing original images with cropped face images.
- Evaluating different model versions.
- Comparing classification accuracy and other performance metrics.

The final V3 model was selected based on its held-out test performance.

Final Model Performance — V3

The final model was evaluated on 8,824 test images.

Metric| Result
Accuracy| 85.75%
Fake Precision| 90.00%
Fake Recall| 80.54%
Fake F1-Score| 85.01%

Confusion Matrix

Actual / Predicted| Real| Fake
Real| 4003| 396
Fake| 861| 3564

The evaluation results show that the model can distinguish Real and Fake images with an overall test accuracy of 85.75%.

Additional evaluation visualisations and model comparison results are included in the repository.

Week 4 — Application Integration and Deployment

The final stage focuses on integrating the improved model into the application and preparing it for deployment.

Key activities:

- Integrated the fine-tuned V3 model into the Streamlit application.
- Hosted the trained model on Hugging Face Hub.
- Updated the application to load the hosted model.
- Added image and video prediction functionality.
- Improved the application workflow and prediction display.
- Prepared the application for cloud deployment.

6. Final Application Features

Image Detection

Users can upload an image and receive:

- Uploaded image preview.
- Real prediction score.
- Fake prediction score.
- Final predicted classification.

Video Detection

Users can upload a video and receive:

- Video frame extraction using OpenCV.
- Classification of sampled video frames.
- Average Real and Fake scores across sampled frames.
- Final video-level prediction based on the average frame scores.

The current implementation samples up to 10 frames from an uploaded video.

Note: The video prediction is based on sampled frame-level predictions and their average. It is not a separately trained or calibrated video-level deepfake detector.

7. Model Hosting

The fine-tuned V3 model is hosted on Hugging Face Hub.

Model Repository:

https://huggingface.co/Ss010120/deepfake-detector-v3

The application loads the model and its image processor from the hosted repository using Hugging Face Transformers.

8. Project Structure

deepfake_app/
│
├── app.py
├── train_model.py
│
├── compare_preprocessing.py
├── compare_trial.py
│
├── evaluate_model.py
├── evaluate_model_2.py
├── evaluate_video_dataset.py
├── evaluation_final.py
│
├── confusion_matrix_comparison.py
├── model_metrics_comparison.py
├── score_distribution.py
│
├── confusion_matrix_comparison.png
├── three_model_confusion_matrix.png
├── model_metrics_comparison.png
├── score_distribution.png
│
├── final_test_predictions.csv
├── model1_test_predictions.csv
├── model2_test_predictions.csv
│
├── face_detection_yunet_2023mar.onnx
├── screenshots/
│
├── README.md
├── requirements.txt
└── .gitignore

Local datasets, virtual environments, intermediate model-weight folders and private credentials are excluded from the repository.

9. Installation and Local Setup

Prerequisites

- Python 3.10 or later (a compatible Python environment).
- Git.
- Internet connection for downloading the hosted model.

Step 1: Clone the Repository

git clone <YOUR_GITHUB_REPOSITORY_URL>

Step 2: Navigate to the Project

cd deepfake_app

Step 3: Create a Virtual Environment

python -m venv .venv

Activate it:

macOS / Linux

source .venv/bin/activate

Windows

.venv\Scripts\activate

Step 4: Install Dependencies

pip install -r requirements.txt

Step 5: Run the Application

streamlit run app.py

The application will open in your local browser.

Note: If the Hugging Face model repository is private, the user running the application must have authorised access. Configure authentication securely; never commit access tokens to GitHub.

10. Evaluation and Visualisation

The repository includes scripts and outputs for:

- Model performance evaluation.
- Model comparison.
- Confusion matrix analysis.
- Accuracy, precision, recall and F1-score.
- Prediction analysis.
- Score distribution visualisation.
- Video evaluation experiments.

These files document the experiments and improvements carried out during the development of the project.

11. Limitations

- The final model was trained and evaluated on a dataset containing authentic images and AI-generated images.
- Its performance on other types of deepfakes, such as face swaps and manipulated videos, has not been established by the current evaluation.
- Video predictions are based on sampled frames rather than dedicated temporal video analysis.
- Model predictions are not guaranteed to be correct for every uploaded image or video.
- The reported 85.75% accuracy represents performance on the held-out test dataset, not a guarantee of real-world accuracy.

12. Screenshots

Screenshots of the application interface and prediction examples are available in the "screenshots/" directory.

They demonstrate the image and video upload workflow and the resulting classification scores.

13. Deployment

Live Application: "Open DeepFake Photo & Video Detector" (https://raspberrypie2701-deepfake-detector-tl-app-ysccho.streamlit.app/)

The application is deployed using Streamlit Community Cloud.

The fine-tuned V3 model is hosted on Hugging Face Hub and loaded by the application using secure authentication configured through Streamlit Secrets.
The application is intended to be deployed using Streamlit Community Cloud.

The deployment requires access to the Hugging Face-hosted V3 model. If the model repository remains private, its access token must be configured securely through the deployment platform's Secrets settings.

14. Demo Video

Project Demonstration: [## 🎥 Project Demo

[Watch / Download Demo Video](Demo/Deepfake_Detector_Demo.mp4)]

The demonstration will cover:

1. Introduction to the project.
2. Image upload and prediction.
3. Video upload and prediction.
4. Model scores and application output.
5. Brief explanation of the final model.

15. Conclusion

This project demonstrates the development of a deepfake detection application through dataset preparation, preprocessing experiments, Vision Transformer fine-tuning, model evaluation and application integration.

The final V3 model achieved 85.75% accuracy on the held-out test dataset, and the Streamlit application provides an accessible interface for testing image and video inputs.

The project also demonstrates practical experience with deep learning, computer vision, model evaluation, Python development and application deployment.

---

Developed using Python, PyTorch, Hugging Face Transformers and Streamlit.
