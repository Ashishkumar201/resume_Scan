app_code = """
import streamlit as st
import pandas as pd
import fitz  # PyMuPDf 
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="Resume Matcher Pro", layout="wide")

def extract_text_from_pdf(file_bytes):
    text = ""
    with fitz.open(stream=file_bytes, filetype="pdf") as doc:
        for page in doc:
            text += page.get_text()
    return text

st.title("📄 Team Resume Scanner")
st.write("Upload a Job Description and multiple resumes to find the best match.")

# 1. JD Upload
st.sidebar.header("1. Job Description")
jd_file = st.sidebar.file_uploader("Upload JD (PDF or TXT)", type=["pdf", "txt"])

# 2. Resumes Upload
st.sidebar.header("2. Resumes")
resume_files = st.sidebar.file_uploader("Upload Resumes (PDF)", type=["pdf"], accept_multiple_files=True)

if jd_file and resume_files:
    if st.button("Run Scan"):
        # Parse JD
        if jd_file.name.endswith('.pdf'):
            jd_text = extract_text_from_pdf(jd_file.read())
        else:
            jd_text = jd_file.read().decode('utf-8')

        results = []
        
        # Progress bar
        progress_bar = st.progress(0)
        
        for i, resume_file in enumerate(resume_files):
            try:
                resume_text = extract_text_from_pdf(resume_file.read())
                
                # Similarity Logic
                documents = [jd_text, resume_text]
                vectorizer = TfidfVectorizer(stop_words='english')
                matrix = vectorizer.fit_transform(documents)
                score = cosine_similarity(matrix)[0][1]
                match_pct = round(score * 100, 2)
                
                results.append({
                    "Candidate": resume_file.name,
                    "Match Score": match_pct,
                    "Status": "Shortlist" if match_pct > 40 else "Reject"
                })
            except Exception as e:
                st.error(f"Error reading {resume_file.name}: {e}")
            
            progress_bar.progress((i + 1) / len(resume_files))

        # Display Results
        df = pd.DataFrame(results).sort_values(by="Match Score", ascending=False)
        st.dataframe(df, use_container_width=True)
        
        st.success("Scan Complete!")
else:
    st.info("Please upload both a JD and at least one resume in the sidebar to begin.")
"""

with open('app.py', 'w', encoding='utf-8') as f:
    f.write(app_code)

with open('requirements.txt', 'w', encoding='utf-8') as f:
    f.write("streamlit\npandas\npymupdf\nscikit-learn")

print("Files 'app.py' and 'requirements.txt' created. Download them from the file explorer on the left to deploy!")