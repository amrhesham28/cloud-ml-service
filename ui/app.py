import streamlit as st
from spark_jobs.stats import compute_stats
from spark_jobs.kmeans import run_kmeans

st.title("Cloud-Based Distributed ML Service")

uploaded_file = st.file_uploader("Upload CSV")

if uploaded_file:
    path = f"/dbfs/data/{uploaded_file.name}"
    with open(path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    st.success("File uploaded")

    if st.button("Run Statistics"):
        stats = compute_stats(path)
        st.json(stats)

    if st.button("Run KMeans"):
        result = run_kmeans(path)
        st.write(result)
