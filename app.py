
import streamlit as st
import pandas as pd
import fitz  # PyMuPDF
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import gdown
import io
import os

st.set_page_config(page_title="Resume Matcher Pro", layout="wide")

def extract_text_from_pdf(file_bytes):
    text = ""
    try:
        with fitz.open(stream=file_bytes, filetype="pdf") as doc:
            for page in doc:
                text += page.get_text()
    except Exception as e:
        st.error(f"Error extracting PDF text: {e}")
        return None
    return text

def download_from_google_drive(gdrive_link):
    """Download file from Google Drive link"""
    try:
        # Extract file ID from Google Drive link
        if 'drive.google.com' in gdrive_link:
            if '/file/d/' in gdrive_link:
                file_id = gdrive_link.split('/file/d/')[1].split('/')[0]
            elif 'id=' in gdrive_link:
                file_id = gdrive_link.split('id=')[1].split('&')[0]
            else:
                return None
            
            # Download file
            output = f"resume_{file_id}.pdf"
            gdown.download(f'https://drive.google.com/uc?id={file_id}', output, quiet=True)
            
            # Read into bytes
            with open(output, 'rb') as f:
                file_bytes = f.read()
            os.remove(output)
            return file_bytes
    except Exception as e:
        pass
    return None

def get_folder_pdf_links(folder_link):
    """Extract all PDF file IDs from a Google Drive folder (using gdown)"""
    try:
        if '/folders/' in folder_link:
            folder_id = folder_link.split('/folders/')[1].split('?')[0]
        elif 'id=' in folder_link:
            folder_id = folder_link.split('id=')[1].split('&')[0]
        else:
            return []
        
        # Use gdown to list folder contents
        output_dir = "temp_resumes"
        os.makedirs(output_dir, exist_ok=True)
        
        gdown.download_folder(f'https://drive.google.com/drive/folders/{folder_id}', 
                            quiet=True, output=output_dir)
        
        # Get all PDF files
        pdf_files = []
        for file in os.listdir(output_dir):
            if file.endswith('.pdf'):
                pdf_path = os.path.join(output_dir, file)
                with open(pdf_path, 'rb') as f:
                    pdf_files.append((file, f.read()))
                os.remove(pdf_path)
        
        # Clean up folder
        import shutil
        if os.path.exists(output_dir):
            shutil.rmtree(output_dir)
        
        return pdf_files
    except Exception as e:
        pass
    
    return []

st.title("📄 Team Resume Scanner")
st.write("Upload a Job Description and multiple resumes to find the best match.")

# Tabs for upload methods
tab1, tab2, tab3 = st.tabs(["📁 Local Upload", "☁️ Individual Links", "📂 Folder from Drive"])

resume_files = []

with tab1:
    # 1. JD Upload
    st.sidebar.header("1. Job Description")
    jd_file = st.sidebar.file_uploader("Upload JD (PDF or TXT)", type=["pdf", "txt"])
    
    # 2. Resumes Upload
    st.sidebar.header("2. Resumes")
    resume_files = st.sidebar.file_uploader("Upload Resumes (PDF)", type=["pdf"], accept_multiple_files=True)

with tab2:
    st.subheader("Upload from Google Drive (Individual Links)")
    st.write("📌 **Steps:**")
    st.write("1. Share your Google Drive folder/file with **View** access (or make it public)")
    st.write("2. Get the shareable link")
    st.write("3. Paste links below")
    
    # JD from Google Drive
    st.sidebar.header("1. Job Description (Drive)")
    jd_drive_link = st.sidebar.text_input("Paste JD Google Drive link", key="jd_drive")
    
    # Resumes from Google Drive
    st.sidebar.header("2. Resumes (Drive)")
    st.sidebar.write("Paste one link per line:")
    resume_drive_links_text = st.sidebar.text_area("Paste Resume Google Drive links (one per line)", key="resume_drives")
    
    jd_file = None
    resume_drive_links = [link.strip() for link in resume_drive_links_text.split('\n') if link.strip()]
    
    if jd_drive_link and resume_drive_links:
        if st.button("Download & Scan from Drive"):
            st.info("⏳ Downloading files from Google Drive...")
            
            # Download JD
            jd_bytes = download_from_google_drive(jd_drive_link)
            if jd_bytes:
                jd_text = extract_text_from_pdf(jd_bytes)
            else:
                st.error("Failed to download JD")
                jd_text = None
            
            results = []
            
            # Download resumes
            if jd_text:
                progress_bar = st.progress(0)
                
                for i, drive_link in enumerate(resume_drive_links):
                    try:
                        resume_bytes = download_from_google_drive(drive_link)
                        if resume_bytes:
                            resume_text = extract_text_from_pdf(resume_bytes)
                            
                            # Similarity Logic
                            documents = [jd_text, resume_text]
                            vectorizer = TfidfVectorizer(stop_words='english')
                            matrix = vectorizer.fit_transform(documents)
                            score = cosine_similarity(matrix)[0][1]
                            match_pct = round(score * 100, 2)
                            
                            results.append({
                                "Candidate": f"Resume {i+1}",
                                "Match Score": match_pct,
                                "Status": "Shortlist" if match_pct > 40 else "Reject"
                            })
                    except Exception as e:
                        st.error(f"Error processing resume {i+1}: {e}")
                    
                    progress_bar.progress((i + 1) / len(resume_drive_links))
                
                if results:
                    # Display Results
                    df = pd.DataFrame(results).sort_values(by="Match Score", ascending=False)
                    st.dataframe(df, use_container_width=True)
                    st.success("Scan Complete!")
    elif jd_drive_link or resume_drive_links:
        st.warning("⚠️ Please provide both JD link and resume links")

with tab3:
    st.subheader("📂 Scan Entire Folder from Google Drive")
    st.write("📌 **Steps:**")
    st.write("1. Create a folder in Google Drive with all resume PDFs")
    st.write("2. Share the folder with **Viewer** access (or make it public)")
    st.write("3. Paste the folder link and JD link below")
    
    # JD from Google Drive
    st.sidebar.header("1. Job Description (Folder Mode)")
    jd_drive_link_folder = st.sidebar.text_input("Paste JD Google Drive link", key="jd_drive_folder")
    
    # Folder from Google Drive
    st.sidebar.header("2. Resume Folder (Drive)")
    folder_drive_link = st.sidebar.text_input("Paste Resume Folder Google Drive link", key="resume_folder")
    
    if jd_drive_link_folder and folder_drive_link:
        if st.button("Scan All Resumes from Folder", key="scan_folder_btn"):
            st.info("⏳ Downloading JD and scanning folder...")
            
            # Download JD
            jd_bytes = download_from_google_drive(jd_drive_link_folder)
            if jd_bytes:
                jd_text = extract_text_from_pdf(jd_bytes)
            else:
                st.error("Failed to download JD")
                jd_text = None
            
            results = []
            
            # Get all PDFs from folder
            if jd_text:
                st.info("📥 Downloading resumes from folder...")
                pdf_files = get_folder_pdf_links(folder_drive_link)
                
                if pdf_files:
                    progress_bar = st.progress(0)
                    
                    for i, (filename, file_bytes) in enumerate(pdf_files):
                        try:
                            resume_text = extract_text_from_pdf(file_bytes)
                            
                            if resume_text:
                                # Similarity Logic
                                documents = [jd_text, resume_text]
                                vectorizer = TfidfVectorizer(stop_words='english')
                                matrix = vectorizer.fit_transform(documents)
                                score = cosine_similarity(matrix)[0][1]
                                match_pct = round(score * 100, 2)
                                
                                results.append({
                                    "Candidate": filename.replace('.pdf', ''),
                                    "Match Score": match_pct,
                                    "Status": "Shortlist" if match_pct > 40 else "Reject"
                                })
                        except Exception as e:
                            pass
                        
                        progress_bar.progress((i + 1) / len(pdf_files))
                    
                    if results:
                        df = pd.DataFrame(results).sort_values(by="Match Score", ascending=False)
                        
                        # Show Summary Statistics
                        st.success("✅ Scan Complete!")
                        
                        col1, col2, col3, col4 = st.columns(4)
                        with col1:
                            st.metric("Total Resumes Scanned", len(df))
                        with col2:
                            st.metric("Average Match Score", f"{df['Match Score'].mean():.2f}%")
                        with col3:
                            shortlisted = len(df[df['Status'] == 'Shortlist'])
                            st.metric("Shortlisted", shortlisted)
                        with col4:
                            st.metric("Rejected", len(df) - shortlisted)
                        
                        st.divider()
                        
                        # Display detailed results
                        st.subheader("📊 Detailed Results")
                        st.dataframe(df, use_container_width=True)
                        
                        # Show top matches
                        st.subheader("🏆 Top 5 Matches")
                        top_5 = df.head(5)
                        for idx, row in top_5.iterrows():
                            st.write(f"**{row['Candidate']}** - {row['Match Score']}% ({row['Status']})")
                    else:
                        st.error("❌ No valid resumes found in folder")
                else:
                    st.error("❌ Could not download resumes from folder. Make sure the folder is shared and contains PDFs.")
    elif jd_drive_link_folder or folder_drive_link:
        st.warning("⚠️ Please provide both JD link and folder link")

# Local upload logic
if jd_file and resume_files:
    if st.button("Run Scan", key="scan_local_btn"):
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
                
                if resume_text:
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
                pass
            
            progress_bar.progress((i + 1) / len(resume_files))

        if results:
            df = pd.DataFrame(results).sort_values(by="Match Score", ascending=False)
            
            # Show Summary Statistics
            st.success("✅ Scan Complete!")
            
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Total Resumes Scanned", len(df))
            with col2:
                st.metric("Average Match Score", f"{df['Match Score'].mean():.2f}%")
            with col3:
                shortlisted = len(df[df['Status'] == 'Shortlist'])
                st.metric("Shortlisted", shortlisted)
            with col4:
                st.metric("Rejected", len(df) - shortlisted)
            
            st.divider()
            
            # Display detailed results
            st.subheader("📊 Detailed Results")
            st.dataframe(df, use_container_width=True)
            
            # Show top matches
            st.subheader("🏆 Top 5 Matches")
            top_5 = df.head(5)
            for idx, row in top_5.iterrows():
                st.write(f"**{row['Candidate']}** - {row['Match Score']}% ({row['Status']})")
elif jd_file or resume_files:
    st.warning("⚠️ Please upload both a JD and at least one resume")
