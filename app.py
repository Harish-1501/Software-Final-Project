import streamlit as st
import pandas as pd

import os
os.environ["JAVA_HOME"] = "/usr/lib/jvm/java-17-openjdk-amd64"

import h2o
h2o.init()


from h2o.automl import H2OAutoML
import os

# Initialize H2O
h2o.init()

# Load saved H2O model
MODEL_PATH = "saved_model/StackedEnsemble_AllModels_1_AutoML_1_20250807_154043"  # Replace with actual model file name
model = h2o.load_model(MODEL_PATH)

st.set_page_config(page_title="Bank Deposit Predictor", layout="wide")
st.title("🧠 Bank Deposit Prediction with H2O AutoML")
st.markdown("Upload a CSV file with customer data to get deposit predictions.")

uploaded_file = st.file_uploader("Upload CSV", type=["csv"])

if uploaded_file is not None:
    data = pd.read_csv(uploaded_file)
    st.write("📄 Uploaded Data", data.head())

    # Convert to H2OFrame
    hf = h2o.H2OFrame(data)

    # Predict
    preds = model.predict(hf).as_data_frame()
    results = pd.concat([data, preds], axis=1)

    st.write("✅ Prediction Results")
    st.dataframe(results)

    # Download predictions
    csv = results.to_csv(index=False).encode('utf-8')
    st.download_button("📥 Download Predictions", csv, file_name='predictions.csv', mime='text/csv')

st.markdown("---")
st.markdown("Developed by Team Beyblade for AML3304 Final Project")
