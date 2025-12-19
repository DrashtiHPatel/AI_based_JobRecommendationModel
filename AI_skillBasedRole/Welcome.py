import streamlit as st
from hydralit_components import nav_bar
import pandas as pd
import bcrypt
import json
import os
import time
from streamlit_option_menu import option_menu
import datetime
from streamlit_cookies_manager import CookieManager
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
import torch
from torch.nn.functional import cosine_similarity
import plotly.express as px
import requests
import plotly.graph_objects as go

st.set_page_config(page_title="AI Skill-Based Role Recommendation", layout="wide")

# st.markdown("<div style='margin-top: 30px;'></div>", unsafe_allow_html=True)


# ---- Paths ----
DATA_DIR = "C:\\Users\\HARISH PATEL\\PycharmProjects\\sampleProject\\AI_skillBasedRole\\data"
RESUME_DIR = "C:\\Users\\HARISH PATEL\\PycharmProjects\\sampleProject\\AI_skillBasedRole\\resumes"
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(RESUME_DIR, exist_ok=True)

USER_DB = os.path.join(DATA_DIR, "users.json")
JOB_CSV = os.path.join(DATA_DIR, "jobs.csv")
RESUME_CSV = os.path.join(DATA_DIR, "resumes_data.csv")


# ---- Init Cookie Manager ----
cookies = CookieManager()
if not cookies.ready():
    st.stop()

# ---- Helpers ----
def hash_password(password):
    return bcrypt.hashpw(password.encode(), bcrypt.gensalt()).decode()

def check_password(password, hashed):
    return bcrypt.checkpw(password.encode(), hashed.encode())

def load_users():
    if os.path.exists(USER_DB):
        with open(USER_DB, "r") as file:
            return json.load(file)
    return {}

def save_users(users):
    with open(USER_DB, "w") as file:
        json.dump(users, file, indent=4)

def authenticate(username, password):
    users = load_users()
    if username in users and check_password(password, users[username]["password"]):
        return users[username]["role"]
    return None

def register_user(username, password, role):
    user_df = pd.DataFrame({"username":[username],"password":[password],"role":[role]})
    user_df.to_csv("users.csv")
    users = load_users()
    users[username] = {"password": hash_password(password), "role": role}
    save_users(users)

def employ_job_dashboard():
    st.markdown("""
            <style>
                .job-card {
                    background-color: #3F4F44;
                    padding: 1.5rem;
                    border-radius: 15px;
                    margin-top: 1.5rem;
                    margin-bottom: 1.5rem;
                    color: #DCD7C9;
                    box-shadow: 0 4px 10px rgba(0,0,0,0.2);
                }
                .job-card p {
                    font-size: 1.2rem !important;  /* Increase font size */
                    margin: 0.3rem 0;
                }   
                .job-card h3 {
                    color: #A27B5C;
                    font-size: 1.7rem !important;
                    margin-bottom: 0.3rem;
                }
                .job-card strong {
                    color: #DCD7C9;
                }
                .stButton button {
                    background-color: #A27B5C !important;
                    color: white !important;
                    border-radius: 8px !important;
                    font-weight: bold;
                    padding: 0.5rem 1rem;
                    margin-top: 1rem;
                }
                .search-box label {
                    color: #ffffff !important;
                    background-color: #A27B5C !important;
                    color: white !important;
                    border-radius: 8px !important;
                    font-weight: bold;
                    padding: 0.5rem 1rem;
                    margin-top: 1rem;
                }
            </style>
        """, unsafe_allow_html=True)

    st.markdown("""
            <style>
                .main-title {
                    background-color: #A27B5C;
                    color: #DCD7C9;
                    padding: 1.5rem 2rem;
                    border-radius: 15px;
                    text-align: center;
                    font-size: 2.5rem;
                    font-weight: 700;
                    box-shadow: 0 4px 10px rgba(0,0,0,0.4);
                    margin-bottom: 0rem;
                }
            </style>
            <div class="main-title">Employer Dashboard</div>
        """, unsafe_allow_html=True)

    username = cookies.get("username", None)
    role = cookies.get("role", None)

    if not username or role != "Employer":
        st.warning("Access Denied: Employers only.")
        return

    # Load job applications
    if not os.path.exists("job_applications.csv"):
        st.warning("No applications found.")
        return

    applications_df = pd.read_csv("job_applications.csv")

    # Load job postings
    if not os.path.exists(JOB_CSV):
        st.warning("No jobs posted yet.")
        return

    jobs_df = pd.read_csv(JOB_CSV)

    # Get jobs posted by this employer
    employer_jobs = jobs_df[jobs_df["Employer"] == username]["Title"].tolist()

    if not employer_jobs:
        st.warning("You haven't posted any jobs yet.")
        return

    # Filter applications for the employer's jobs
    employer_applications = applications_df[applications_df["Job Title"].isin(employer_jobs)]

    if employer_applications.empty:
        st.warning("No applicants for your jobs yet.")
        return

    # Display applicants
    for _, app in employer_applications.iterrows():
        with st.container():
            st.markdown(f"""
            <div class="job-card">
            <h3>{app['Job Title']} - Applicant: {app['Username']}</h3>
            <p><strong>Applied On:</strong> {app['Applied Date']}</p>
            <p><strong>Current Status:</strong> {app['Status']}</p>
            </div>
            """,unsafe_allow_html=True)
        # Accept & Reject Buttons
            if app["Status"] == "Pending":
                col1, col2 = st.columns(2)
                with col1:
                    if st.button(f"Accept {app['Username']}", key=f"accept_{app['Username']}_{app['Job Title']}"):
                        applications_df.loc[(applications_df["Username"] == app["Username"]) &
                                            (applications_df["Job Title"] == app["Job Title"]), "Status"] = "Accepted"
                        applications_df.to_csv("job_applications.csv", index=False)
                        st.success(f"Accepted {app['Username']} for {app['Job Title']}")

                with col2:
                    if st.button(f"Reject {app['Username']}", key=f"reject_{app['Username']}_{app['Job Title']}"):
                        applications_df.loc[(applications_df["Username"] == app["Username"]) &
                                            (applications_df["Job Title"] == app["Job Title"]), "Status"] = "Rejected"
                        applications_df.to_csv("job_applications.csv", index=False)
                        st.error(f"Rejected {app['Username']} for {app['Job Title']}")
                # Get resume file path from resumes_data.csv
                if os.path.exists(RESUME_CSV):
                    resumes_df = pd.read_csv(RESUME_CSV)
                    resume_row = resumes_df[resumes_df["Username"] == app["Username"]]

                    if not resume_row.empty:
                        resume_path = resume_row.iloc[0]["Resume_File"]
                        if isinstance(resume_path, str) and os.path.exists(resume_path):
                            with open(resume_path, "rb") as file:
                                st.download_button(
                                    label=f"📥 Download {app['Username']}'s Resume",
                                    data=file,
                                    file_name=os.path.basename(resume_path),
                                    mime="application/octet-stream",
                                    key=f"download_resume_{app['Username']}_{app['Job Title']}"
                                )
                        else:
                            st.warning(f"Resume file not found for {app['Username']}.")
                    else:
                        st.warning(f"No resume data found for {app['Username']}.")

        st.markdown("---")

def auth_page():
    st.markdown("""
        <style>
            .hydralit-navbar {
                display: flex;
                justify-content: flex-end;
                padding-right: 20px;
            }

        </style>
    """, unsafe_allow_html=True)
    # Define the menu items (with emojis as in your image)
    over_theme = {
        'txc_inactive': '#DCD7C9',  # Inactive text color (white)
        'menu_background': '#3F4F44',  # Dodger Blue background
        'txc_active': '#DCD7C9',  # Active text color
    }
    menu_data = [
        {'icon': "🏠", 'label': "Home"},
        {'icon': "🔐", 'label': "Log In"},
        {'icon': "📝", 'label': "Sign up"},
        # {'icon': "⏱️", 'label': "Loader Playground"},
        # {'icon': "🏆", 'label': "Intro"},
        # {'icon': "🔥", 'label': "Hotstepper"},
        # {'icon': "🚖", 'label': "Uber Pickups"},
        # {'icon': "💻", 'label': "Spacy NLP"},
        # {'icon': "🍪", 'label': "Cookie Cutter"},

    ]

    # Render the navbar
    selected = nav_bar(
        menu_definition=menu_data,
        home_name=None,
        override_theme=over_theme,
    )

    if selected == "Home":
        st.markdown(r"""
        <style>
            @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;600&display=swap');
            body {
            font-family: 'Poppins', sans-serif;
            background-color: #f5f7fa;
            }
            .hero {
                background-image: url('https://images.unsplash.com/photo-1607746882042-944635dfe10e');
                background-size: cover;
                background-position: center;
                padding: 120px 30px;
                border-radius: 15px;
                color: white;
                text-align: center;
                margin: 20px 0;
                font-family: 'Poppins', sans-serif;
            }
    
            .hero h2 {
                font-size: 42px;
                font-weight: 600;
                margin-bottom: 10px;
            }
    
            .hero p {
                font-size: 18px;
                font-weight: 300;
                max-width: 700px;
                margin: 0 auto;
            }
    
            body {
                background-color: #0F0F0F;
            }
            
            .title {
                font-size: 2.5rem;
                font-weight: bold;
                color: #FFFFFF;
            }
            .subtitle {
                font-size: 1.2rem;
                color: #dcdcdc;
            }
            .content-box {
                background-color: #f5f7fa;
                padding: 1.5rem;
                margin-top: 2rem;
                border-radius: 12px;
                box-shadow: 0px 0px 12px rgba(0, 0, 0, 0.05);
            }
            .content-box p {
            font-size: 25px;
            color: #3F4F44;
            line-height: 1.6;
            }
            .content-box li,h4 {
                font-size: 20px;
                color: #3F4F44;
                line-height: 1.6;
            }
            .section-title {
                font-size: 1.6rem;
                font-weight: bold;
                color: #264653;
                margin-bottom: 1rem;
            }
            .text-block {
                font-size: 16px;
                color: #1C1C1C;
                line-height: 1.7;
            }
            .highlight {
                color: #3f8efc;
                font-weight: 600;
            }
        </style>
        <div class="hero">
            <h2> 🤖 AI-Driven Intelligent Skill-Based Role Recommendation</h2>
            <p>Revolutionizing recruitment using Machine Learning and Smart Analytics to match candidates with optimal roles.</p>
        </div>
        <div class="content-box">
            <div class="section-title">📌 About the Project</div>
            <h2 style="color: #2c3e50;"> AI-Driven Intelligent Skill-Based Role Recommendation Model</h2>
            <p>
            It analyzes resumes, extracts key skills, and matches candidates to the most relevant job roles based on their qualifications and interests. 
            This model significantly reduces manual screening efforts and increases hiring precision for recruiters.
            </p>
            <h4 style="margin-top: 30px;">🚀 Key Highlights</h4>
            <ul style="line-height: 2.0; font-size: 35px;">
                <li fo><strong>🔍 Resume Parsing & Skill Extraction:</strong> Automatically extracts key qualifications and capabilities using NLP.</li>
                <li><strong>🤖 Role Matching Algorithm:</strong> Uses trained ML models to recommend the best-fit job roles for candidates.</li>
                <li><strong>📊 Visual Dashboards:</strong> Provides detailed analytics for recruiters and applicants to track progress and insights.</li>
                <li><strong>🔐 Secure Access:</strong> Features a login and sign-up system to ensure data privacy and secure interactions.</li>
            </ul>
            <p>
                This platform is your step toward a smarter, faster, and more accurate hiring ecosystem where skills and roles connect effortlessly.
                <br><br>
                <em>Welcome to the future of recruitment.</em>
            </p>
            <p style="color: #3F4F44; font-weight: bold;">🧠 Powered by K-Nearest Neighbors (KNN) algorithm</p>
        </div>    
        """, unsafe_allow_html=True)


    elif selected == "Sign up":
        st.markdown("<h3 id='signup'>📝 Sign Up</h3>", unsafe_allow_html=True)
        with st.form("signup_form"):
            username = st.text_input("New Username")
            password = st.text_input("Password", type="password")
            role = st.selectbox("Select Role", ["Job Seeker", "Employer"])

            if st.form_submit_button("Register"):
                if username in load_users():
                    st.error("Username already exists!")
                else:
                    register_user(username, password, role)
                    st.success("Account created! Please login.")
                    time.sleep(1)
                    st.rerun()

    elif selected == "Log In":
        st.markdown("<h3 id='signin'>🔐 Log In</h3>", unsafe_allow_html=True)
        with st.form("login_form"):
            username = st.text_input("Username")
            password = st.text_input("Password", type="password")

            if st.form_submit_button("Login"):
                role = authenticate(username, password)
                if role:
                    cookies['username'] = username
                    cookies['role'] = role
                    cookies.save()
                    st.success("Login successful!")
                    time.sleep(1)
                    st.rerun()
                else:
                    st.error("Invalid credentials!")

    else:
        st.write("Please select a page from the navbar.")

def employer_dashboard():

    # Simulated username (replace with actual cookie/session management)
    username = cookies.get("username")
    # Load or initialize job data
    st.markdown("""
        <style>
        .form-container {
            background-color: #2C3930;
            padding: 1.5em;
            border-radius: 12px;
            border: 1px solid #A27B5C;
            margin-bottom: 2em;
        }
        .form-container h3, .form-container h2, .form-container label {
            color: #DCD7C9;
        }
        div[data-testid="stTextInput"] input,
        div[data-testid="stTextArea"] textarea,
        div[data-testid="stNumberInput"] input,
        div[data-testid="stSelectbox"] div[role="combobox"] {
            background-color: #3F4F44 !important;
            color: #DCD7C9 !important;
            border: 1px solid #A27B5C !important;
            border-radius: 8px !important;
            padding: 6px !important;
        }
        button[kind="primary"] {
            background-color: #A27B5C !important;
            color: #2C3930 !important;
            border-radius: 8px !important;
            padding: 8px 16px !important;
            margin-top: 12px;
        }
        div:empty {
            display: none !important;
        }
        
        /* Optional: tighten margin between title and next element */
        h1 + div {
            margin-top: -0.5rem !important;
        }
        </style>
    """, unsafe_allow_html=True)

    # Page title
    st.title("💼 Manage Your Jobs")
    # Load job data
    if os.path.exists(JOB_CSV):
        df = pd.read_csv(JOB_CSV)
    else:
        df = pd.DataFrame(
            columns=["Employer", "Title", "Company", "Email", "City", "State", "Country", "Experience", "Skills", "Salary", "Type"])
    # ----- Post Job Section -----
    st.markdown('<div class="form-container">', unsafe_allow_html=True)
    st.subheader("📌 Post a New Job")
    with st.form("post_job"):
        title = st.text_input("Job Title")
        company = st.text_input("Company Name")
        email = st.text_input("Email")
        location = st.text_input("Location")
        experience = st.number_input("Experience Required (Years)", min_value=0)
        skills = st.text_area("Skills (comma-separated)")
        salary = st.text_input("Salary")
        job_type = st.selectbox("Job Type", ["Full-Time", "Part-Time", "Internship", "Contract"])
        submitted = st.form_submit_button("Post Job")
    if submitted:
        loc_parts = [part.strip() for part in location.split(',')]
        city = loc_parts[0] if len(loc_parts) > 0 else ""
        state = loc_parts[1] if len(loc_parts) > 1 else ""
        country = loc_parts[2] if len(loc_parts) > 2 else ""

        new_job = pd.DataFrame([{
            "Employer": username,
            "Title": title,
            "Company": company,
            "Email": email,
            "City": city,
            "State": state,
            "Country": country,
            "Experience": experience,
            "Skills": skills,
            "Salary": salary,
            "Type": job_type
        }])
        df = pd.concat([df, new_job], ignore_index=True)
        df.to_csv(JOB_CSV, index=False)
        st.success("✅ Job posted successfully!")
    st.markdown('</div>', unsafe_allow_html=True)
    # ----- Your Posted Jobs Section -----
    st.markdown('<div class="form-container">', unsafe_allow_html=True)
    st.subheader("📝 Your Posted Jobs")
    employer_jobs = df[df['Employer'] == username]

    if employer_jobs.empty:
        st.info("You haven't posted any jobs.")
    else:
        for idx, job in employer_jobs.iterrows():
            unique_key =  f"{username}_{idx}"
            with st.expander(f"{job['Title']} at {job['Company']}"):
                edited_job = st.text_input("Job Title", job['Title'], key=f"title_{unique_key}")
                edited_email = st.text_input("Email", job['Email'], key=f"email_{unique_key}")
                edited_city = st.text_input("City", job['City'], key=f"city_{unique_key}")
                edited_state = st.text_input("State", job['State'], key=f"state_{unique_key}")
                edited_country = st.text_input("Country", job['Country'], key=f"country_{unique_key}")
                edited_experience = st.number_input("Experience Required", min_value=0, value=job['Experience'],
                                                    key=f"exp_{unique_key}")
                edited_skills = st.text_area("Skills", job['Skills'], key=f"skills_{unique_key}")
                edited_salary = st.text_input("Salary", job['Salary'], key=f"salary_{unique_key}")
                edited_type = st.selectbox(
                    "Job Type",
                    ["Full-Time", "Part-Time", "Internship", "Contract"],
                    index=["Full-Time", "Part-Time", "Internship", "Contract"].index(job['Type']),
                    key=f"type_{unique_key}"
                )
                col1, col2 = st.columns([1, 1])
                with col1:
                    if st.button(f"Update {job['Title']}", key=f"update_{unique_key}"):
                        df.at[idx, 'Title'] = edited_job
                        df.at[idx, 'Email'] = edited_email
                        df.at[idx, 'City'] = edited_city
                        df.at[idx, 'State'] = edited_state
                        df.at[idx, 'Country'] = edited_country
                        df.at[idx, 'Experience'] = edited_experience
                        df.at[idx, 'Skills'] = edited_skills
                        df.at[idx, 'Salary'] = edited_salary
                        df.at[idx, 'Type'] = edited_type
                        df.to_csv(JOB_CSV, index=False)
                        st.success("✅ Job updated successfully!")
                        st.rerun()
                with col2:
                    if st.button(f"Delete {job['Title']}", key=f"delete_{idx}"):
                        df = df.drop(idx)
                        df.to_csv(JOB_CSV, index=False)
                        st.warning("🗑️ Job deleted!")
                        st.rerun()
    st.markdown('</div>', unsafe_allow_html=True)

jobs_df = pd.read_csv(JOB_CSV)
resumes_df = pd.read_csv(RESUME_CSV)

def analytics_dashboard(resumes_df, jobs_df):
    # Job Distribution by Location
    # Job Openings by Location
    with open(r"C:\Users\HARISH PATEL\PycharmProjects\sampleProject\AI_skillBasedRole\india_state.geojson", "r") as f:
        india_geo = json.load(f)

    # Clean state names in GeoJSON
    for feature in india_geo['features']:
        feature['properties']['NAME_1'] = feature['properties']['NAME_1'].strip().title()

    # Get all states from GeoJSON
    all_states = [feature['properties']['NAME_1'] for feature in india_geo['features']]
    all_states_df = pd.DataFrame({'State': all_states})

    # Group your jobs data by State
    job_data_by_state = jobs_df.groupby('State').size().reset_index(name='job_count')
    job_data_by_state['State'] = job_data_by_state['State'].str.strip().str.title()

    # Merge to include all states, fill missing with 0
    merged_df = all_states_df.merge(job_data_by_state, on='State', how='left')
    merged_df['job_count'] = merged_df['job_count'].fillna(0)

    # Create the choropleth map
    location_fig = px.choropleth(
        merged_df,
        geojson=india_geo,
        featureidkey="properties.NAME_1",
        locations="State",
        color="job_count",
        color_continuous_scale="Viridis",
        title="Available Jobs by Indian State",
        range_color=(0, merged_df['job_count'].max())
    )

    # Update visuals: black borders, clean layout
    location_fig.update_geos(
        fitbounds="locations",
        visible=False
    )
    location_fig.update_traces(marker_line_width=1, marker_line_color='black')
    location_fig.update_layout(margin={"r": 0, "t": 40, "l": 0, "b": 0})
    # Top 10 In-Demand Job Titles
    title_count = jobs_df['Title'].value_counts().nlargest(10).rename_axis('Job Title').reset_index(name='Openings')
    title_fig = px.bar(
        title_count,
        x='Job Title', y='Openings',
        labels={'Job Title': 'Job Title', 'Openings': 'Number of Openings'},
        title='Top 10 In-Demand Job Titles',
        color='Job Title',
        color_discrete_sequence=px.colors.qualitative.Pastel
    )

    # Job Type Split (Full-Time vs Part-Time)
    type_fig = px.pie(
        jobs_df,
        names='Type',
        title='Job Type Distribution',
        color_discrete_sequence=px.colors.qualitative.Set3
    )

    # Experience Distribution
    exp_df = resumes_df.copy()
    exp_df['Experience'] = exp_df['Experience'].fillna(0)
    experience_fig = px.histogram(
        resumes_df,
        x='Experience',
        nbins=10,
        title='Candidate Experience Distribution',
        color_discrete_sequence=['#00CC96'],  # Custom color (greenish)
    )
    # Add labels
    experience_fig.update_traces(texttemplate='%{y}', textposition='outside')
    # Improve layout aesthetics
    experience_fig.update_layout(
        xaxis_title='Years of Experience',
        yaxis_title='Count',
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(color='white'),  # For dark theme
    )
    return {
        "location_chart": location_fig,
        "title_chart": title_fig,
        "type_chart": type_fig,
        "experience_chart": experience_fig
    }


def upload_resume():
    with st.form("resume_form"):
        name = st.text_input("Full Name",placeholder="ABC XYZ",value=cookies.get("username"))
        email = st.text_input("Email",placeholder="abc@gmail.com")
        phone = st.text_input("Phone Number",placeholder="+91 0123456789")
        linkedin = st.text_input("LinkedIn Profile URL", placeholder="https://www.linkedin.com/in/username")
        github = st.text_input("GitHub Profile URL", placeholder="https://github.com/username")

        # Key Resume Sections
        education = st.text_area("Education", placeholder="Add degrees, institutions, and year of passing")
        experience = st.text_area("Experience", placeholder="Mention roles, companies, duration, and responsibilities")
        certifications = st.text_area("Certifications", placeholder="List your certifications with year")
        skills = st.text_area("Skills (comma separated)", placeholder="e.g., Python, Machine Learning, SQL, Excel")
        projects = st.text_area("Projects", placeholder="Briefly mention your key projects")
        achievements = st.text_area("Achievements", placeholder="Mention awards, recognitions, publications, etc.")

        # File Upload (Resume File)
        resume_file = st.file_uploader("Upload Resume (PDF or DOCX)", type=["pdf", "docx"])

        submit = st.form_submit_button("Submit Resume")

    if submit:
        if all([name, email, phone, skills, education, experience, resume_file]):
            # Save resume file to a folder
            if resume_file:
                file_path = os.path.join(RESUME_DIR, resume_file.name)
                with open(file_path, "wb") as f:
                    f.write(resume_file.getbuffer())

            # Prepare Data for CSV
            new_data = pd.DataFrame([[
                name, name, email, phone, linkedin, github,
                education, experience, certifications,
                skills, projects, achievements,
                file_path
            ]], columns=[
                "Username","Name", "Email", "Phone", "LinkedIn", "GitHub",
                "Education", "Experience", "Certifications",
                "Skills", "Projects", "Achievements",
                "Resume_File"
            ])

            # Append to CSV
            df = pd.read_csv(RESUME_CSV)
            df = pd.concat([df, new_data], ignore_index=True)
            df.to_csv(RESUME_CSV, index=False)

            st.success("Resume and all details saved successfully!")

        else:
            st.error("Please fill in all mandatory fields (Name, Email, Phone, Skills, Education, Experience, Resume File).")

def resume_dashboard():
    # Inject custom CSS styling
    st.markdown("""
        <style>
        .form-container {
            background-color: #2C3930;
            font-family: 'Segoe UI', sans-serif;
            padding: 1.5em;
            border-radius: 12px;
            border: 1px solid #A27B5C;
            margin-bottom: 2em;
        }
        .form-container h3, .form-container h2, .form-container label {
            color: #DCD7C9;
        }
        div[data-testid="stTextInput"] input,
        div[data-testid="stTextArea"] textarea,
        div[data-testid="stNumberInput"] input,
        div[data-testid="stSelectbox"] div[role="combobox"] {
            background-color: #3F4F44 !important;
            color: #DCD7C9 !important;
            border: 1px solid #A27B5C !important;
            border-radius: 8px !important;
            padding: 6px !important;
        }
        button[kind="primary"] {
            background-color: #A27B5C !important;
            color: #2C3930 !important;
            border-radius: 8px !important;
            padding: 8px 16px !important;
            margin-top: 12px;
        }
        div:empty {
            display: none !important;
        }
        
        /* Optional: tighten margin between title and next element */
        h1 + div {
            margin-top: -0.5rem !important;
        }
        </style>
    """, unsafe_allow_html=True)

    def section_header(title, bg="#A27B5C", color="#fff"):
        st.markdown(f"""
            <div style='
                background-color: {bg};
                padding: 1rem 2rem;
                border-radius: 16px;
                text-align: center;
                color: {color};
                font-weight: 600;
                font-size: 1.8rem;
                margin-bottom: 1.5rem;
            '>
                {title}
            </div>
        """, unsafe_allow_html=True)
    section_header("📝 Manage Your Resume")
    # Simulate user login session (replace with actual cookie/session logic)
    username = cookies.get("username")

    # Load existing resume data
    if os.path.exists(RESUME_CSV):
        df = pd.read_csv(RESUME_CSV)
    else:
        df = pd.DataFrame(columns=[
            "Username", "Name", "Email", "Phone", "LinkedIn", "GitHub",
            "Education", "Experience", "Certifications", "Skills",
            "Projects", "Achievements", "Resume_File"
        ])

    user_resume = df[df['Username'] == username]
    if user_resume.empty:
        st.warning("No resume found! Please upload one.")
        upload_resume()
    else:
        idx = user_resume.index[0]
        user_resume = df[df['Username'] == username]
        if user_resume.empty:
            st.warning("No resume found! Please upload.")
            upload_resume()
        else:
            idx = user_resume.index[0]
            resume_file_path = user_resume['Resume_File'].values[0]
            # ✅ DOWNLOAD BUTTON SECTION (outside form)
            if isinstance(resume_file_path, str) and os.path.exists(resume_file_path):
                with open(resume_file_path, "rb") as f:
                    st.download_button("📥 Download Current Resume", f, file_name=os.path.basename(resume_file_path))
            else:
                st.warning("⚠️ Resume file not found or path is invalid! Upload a new one below.")
            # ✅ FORM SECTION
            with st.form("resume_form"):
                # st.markdown('<div class="custom-form">', unsafe_allow_html=True)
                name = st.text_input("Name", user_resume['Name'].values[0])
                email = st.text_input("Email", user_resume['Email'].values[0])
                phone = st.text_input("Phone", user_resume['Phone'].values[0])
                skills = st.text_area("Skills", user_resume['Skills'].values[0])
                education = st.text_area("Education", user_resume['Education'].values[0])
                experience = st.text_area("Experience", user_resume['Experience'].values[0])
                new_resume_file = st.file_uploader("Upload New Resume (PDF or DOCX)", type=["pdf", "docx"])
                submitted = st.form_submit_button("Update Resume")
                # st.markdown('</div>', unsafe_allow_html=True)
            # ✅ HANDLE FORM SUBMISSION
            if submitted:
                df.at[idx, 'Name'] = name
                df.at[idx, 'Email'] = email
                df.at[idx, 'Phone'] = phone
                df.at[idx, 'Skills'] = skills
                df.at[idx, 'Education'] = education
                df.at[idx, 'Experience'] = experience

                if new_resume_file:
                    safe_filename = f"{username}_resume.{new_resume_file.name.split('.')[-1]}"
                    resume_path = os.path.join(RESUME_DIR, safe_filename)

                    with open(resume_path, "wb") as f:
                        f.write(new_resume_file.read())

                    df.at[idx, 'Resume_File'] = resume_path
                    st.success("📄 New resume uploaded and saved!")

                df.to_csv(RESUME_CSV, index=False)
                st.success("✅ Resume updated successfully!")

model = SentenceTransformer('all-MiniLM-L6-v2')
def job_seeker_dashboard():
    # Add custom CSS
    st.markdown("""
        <style>
            .job-card {
                background-color: #3F4F44;
                padding: 1.5rem;
                border-radius: 15px;
                margin-bottom: 1.5rem;
                color: #DCD7C9;
                box-shadow: 0 4px 10px rgba(0,0,0,0.2);
            }
            .job-card p {
                font-size: 1.0rem !important;  /* Increase font size */
                margin: 0.3rem 0;
            }   
            .job-card h3 {
                color: #A27B5C;
                margin-bottom: 0.3rem;
            }
            .job-card strong {
                color: #DCD7C9;
            }
            .stButton button {
                background-color: #A27B5C !important;
                color: white !important;
                border-radius: 8px !important;
                font-weight: bold;
                padding: 0.5rem 1rem;
                margin-top: 1rem;
            }
            .search-box label {
                color: #ffffff !important;
                background-color: #A27B5C !important;
                color: white !important;
                border-radius: 8px !important;
                font-weight: bold;
                padding: 0.5rem 1rem;
                margin-top: 1rem;
            }
        </style>
    """, unsafe_allow_html=True)

    st.markdown("""
        <style>
            .main-title {
                background-color: #2C3930;
                color: #DCD7C9;
                padding: 1.5rem 2rem;
                border-radius: 15px;
                text-align: center;
                font-size: 2.0rem;
                font-weight: 700;
                box-shadow: 0 4px 10px rgba(0,0,0,0.4);
                margin-bottom: 0rem;
            }
        </style>
        <div class="main-title">Job Dashboard</div>
    """, unsafe_allow_html=True)
    # Load user session
    username = cookies.get("username", None)
    role = cookies.get("role", None)  # Get the user role
    if not username:
        st.warning("Please login to access this page.")
        return
    # Load job postings
    if not os.path.exists(JOB_CSV):
        st.warning("No jobs posted yet.")
        return
    jobs_df = pd.read_csv(JOB_CSV)
    if jobs_df.empty:
        st.warning("No jobs found in the database.")
        return
    # If the user is an employer, show all jobs
    if role != "Job Seeker":
        st.subheader("All Job Listings")
        search_input = st.text_input("Search jobs by skills (comma-separated)", key="skill_search")
        if search_input:
            search_skills = [s.strip().lower() for s in search_input.split(",") if s.strip()]

            def count_matching_skills(job_skills):
                job_skills_list = [skill.strip().lower() for skill in str(job_skills).split(",")]
                return sum(skill in job_skills_list for skill in search_skills)

            # Add a new column for match count
            jobs_df["match_score"] = jobs_df["Skills"].apply(count_matching_skills)

            # Sort by match_score descending
            jobs_df = jobs_df.sort_values(by="match_score", ascending=False)

            # Optional: Remove unmatched jobs (match_score = 0)
            jobs_df = jobs_df[jobs_df["match_score"] > 0]

        else:
            jobs_df["match_score"] = 0
        for _, job in jobs_df.iterrows():
            with st.container():
                st.markdown(f"""
                <div class="job-card">
                    <h3>{job['Title']} at {job['Company']}</h3>
                    <p><strong>Email:</strong> {job['Email']}</p>
                    <p><strong>Ciy:</strong> {job['City']}</p>
                    <p><strong>State:</strong> {job['State']}</p>
                    <p><strong>Country:</strong> {job['Country']}</p>
                    <p><strong>Required Skills:</strong> {job['Skills']}</p>
                    <p><strong>Experience Required:</strong> {job['Experience']} years</p>
                    <p><strong>Salary:</strong> ₹{job['Salary']} per month</p>
                    <p><strong>Job Type:</strong> {job['Type']}</p>
                </div>
                """, unsafe_allow_html=True)
        return

    # Load user resume data
    if not os.path.exists(RESUME_CSV):
        st.warning("No resumes found. Please upload your resume.")
        return

    resume_df = pd.read_csv(RESUME_CSV)
    user_data = resume_df[resume_df["Username"] == username]

    if user_data.empty:
        st.warning("Please upload your resume first.")
        return

    # Extract user skills
    user_skills_text = user_data.iloc[0]["Skills"]

    # Compute similarity using embeddings
    user_embedding = model.encode([user_skills_text], convert_to_tensor=True)
    jobs_df["job_text"] = jobs_df["Title"] + " " + jobs_df["Skills"] + " " + jobs_df["Experience"].astype(str)
    job_embeddings = model.encode(jobs_df["job_text"].tolist(), convert_to_tensor=True)
    similarities = cosine_similarity(user_embedding, job_embeddings)

    # Get relevant jobs
    threshold = 0.54
    k = min(5, len(jobs_df))
    best_matches = torch.topk(similarities, k=k)
    filtered_jobs = [idx for idx in best_matches.indices if similarities[idx] > threshold]
    matched_jobs = jobs_df.iloc[filtered_jobs] if filtered_jobs else pd.DataFrame()

    st.markdown("""
        <style>
            .custom-subheader {
                background-color: #A27B5C;
                color: white;
                padding: 1.5rem 2rem;
                border-radius: 15px;
                text-align: center;
                font-size: 1.2rem;
                font-weight: 600;
                margin-top: 1rem;
                margin-bottom: 1rem;
                box-shadow: 0 2px 6px rgba(0,0,0,0.2);
            }
        </style>
        <div class="custom-subheader">Recommended Jobs for You</div>
    """, unsafe_allow_html=True)

    if matched_jobs.empty:
        st.info("No suitable jobs found based on your profile.")
    else:
        for idx, job in matched_jobs.iterrows():
            with st.container():
                st.markdown(f"""
                <div class="job-card">
                    <h3>{job['Title']} at {job['Company']}</h3>
                    <p><strong>Email:</strong> {job['Email']}</p>
                    <p><strong>City:</strong> {job['City']}</p>
                    <p><strong>State:</strong> {job['State']}</p>
                    <p><strong>Country:</strong> {job['Country']}</p>
                    <p><strong>Required Skills:</strong> {job['Skills']}</p>
                    <p><strong>Experience Required:</strong> {job['Experience']} years</p>
                    <p><strong>Salary:</strong> ₹{job['Salary']} per month</p>
                    <p><strong>Job Type:</strong> {job['Type']}</p>
                </div>
                """, unsafe_allow_html=True)

            # Load previous applications
            if os.path.exists("job_applications.csv"):
                applications_df = pd.read_csv("job_applications.csv")
                user_applied = (applications_df[(applications_df["Username"] == username) &
                                                (applications_df["Job Title"] == job["Title"]) &
                                                (applications_df["Company"] == job["Company"])]).empty
            else:
                user_applied = True

            # Apply Now Button
            if user_applied:
                unique_key = f"{job['Title']}_{job['Company']}_{idx}"  # Using the index to create unique keys
                if st.button(f"Apply Now for {job['Title']}", key=f"apply_{unique_key}"):
                    application_data = {
                        "Username": username,
                        "Job Title": job["Title"],
                        "Company": job["Company"],
                        "Applied Date": datetime.datetime.today().strftime('%Y-%m-%d'),
                        "Status": "Pending"
                    }
                    pd.DataFrame([application_data]).to_csv("job_applications.csv", mode='a',
                                                            header=not os.path.exists("job_applications.csv"),
                                                            index=False)
                    st.success(f"You applied for {job['Title']}!")

            st.markdown("---")


def my_applications():
    st.markdown("""
        <style>
        .app-card {
            background-color: #3F4F44;
            border: 1px solid #A27B5C;
            border-radius: 16px;
            padding: 1.2rem;
            margin-bottom: 1.5rem;
            color: #DCD7C9;
        }
        .app-card h3 {
            color: #DCD7C9;
            font-size: 1.3rem;
            margin-bottom: 0.5rem;
        }
        .app-card .status {
            background-color: #A27B5C;
            color: white;
            padding: 0.2rem 0.6rem;
            border-radius: 8px;
            display: inline-block;
            font-weight: 600;
            margin-top: 0.4rem;
        }
        </style>
    """, unsafe_allow_html=True)

    st.markdown("""
        <div style='
            background-color: #A27B5C;
            padding: 1.2rem 2rem;
            border-radius: 18px;
            text-align: center;
            color: #ffffff;
            font-weight: 700;
            font-size: 1.8rem;
            letter-spacing: 0.5px;
            margin-bottom: 2rem;
        '>
            📄 My Applications
        </div>
    """, unsafe_allow_html=True)

    username = cookies.get("username", None)

    if not username:
        st.warning("Please login to access this page.")
        return

    if not os.path.exists("job_applications.csv"):
        st.warning("You have not applied for any jobs yet.")
        return

    applications_df = pd.read_csv("job_applications.csv")
    user_applications = applications_df[applications_df["Username"] == username]

    if user_applications.empty:
        st.warning("You have not applied for any jobs yet.")
        return

    # Display each job application in a card
    for _, app in user_applications.iterrows():
        st.markdown(f"""
            <div class="app-card">
                <h3>{app['Job Title']} at {app['Company']}</h3>
                <p><strong>Applied On:</strong> {app['Applied Date']}</p>
                <p><strong>Status:</strong> <span class="status">{app['Status']}</span></p>
            </div>
        """, unsafe_allow_html=True)



def trending_skills_dashboard():
    """ Display personalized trending skills based on job market demand using K-Means clustering. """
    st.markdown("""
        <style>
            body {
                background-color: #0b0f12;
            }
            .main-title {
                background-color: #A27B5C;
                color: #ffffff;
                text-align: center;
                padding: 10px;
                margin-top: 20px;
                margin-bottom: 20px;
                border-radius: 8px;
                font-weight: bold;
                font-size: 1.8rem;
            }
            .section-title {
                background-color: #2C3930;
                color: #ffffff;
                text-align: center;
                padding: 10px;
                margin-top: 20px;
                margin-bottom: 20px;
                border-radius: 8px;
                font-weight: bold;
                font-size: 20px;
            }
            .skill-container {
                display: flex;
                flex-wrap: wrap;
                gap: 0px;
                margin-top: 10px;
            }
            .skill-tag {
                background-color: #DCD7C9;
                color: #2C3930;
                padding: 8px 14px;
                border-radius: 5px;
                font-weight: 600;
                font-size: 15px;
            }
        </style>
    """, unsafe_allow_html=True)

    # ---------- Main Title ----------
    st.markdown('<div class="main-title">🚀 Trending Skills in the Market</div>', unsafe_allow_html=True)

    # ---------- Load User ----------
    username = cookies.get("username", None)

    if not username:
        st.warning("Please login to access this page.")
    else:
        if not os.path.exists(RESUME_CSV):
            st.warning("No resumes found. Please upload your resume.")
        else:
            resume_df = pd.read_csv(RESUME_CSV)
            user_data = resume_df[resume_df["Username"] == username]

            if user_data.empty:
                st.warning("User resume not found. Please upload your resume.")
            elif not os.path.exists(JOB_CSV):
                st.warning("No jobs posted yet.")
            else:
                jobs_df = pd.read_csv(JOB_CSV)

                if jobs_df.empty:
                    st.warning("No jobs found in the database.")
                else:
                    user_skills_text = user_data.iloc[0]["Skills"]
                    user_skills = {skill.strip().lower() for skill in user_skills_text.split(",")}

                    job_skills = jobs_df["Skills"].dropna().tolist()

                    vectorizer = TfidfVectorizer(stop_words='english')
                    tfidf_matrix = vectorizer.fit_transform(job_skills)

                    num_clusters = min(5, len(job_skills))
                    kmeans = KMeans(n_clusters=num_clusters, random_state=42, n_init=10)
                    jobs_df["Cluster"] = kmeans.fit_predict(tfidf_matrix)

                    user_vector = vectorizer.transform([user_skills_text])
                    user_cluster = kmeans.predict(user_vector)[0]

                    cluster_jobs = jobs_df[jobs_df["Cluster"] == user_cluster]

                    trending_skills = set()
                    for skills in cluster_jobs["Skills"]:
                        trending_skills.update(skill.strip().lower() for skill in skills.split(","))

                    trending_skills.discard("")
                    missing_skills = trending_skills - user_skills

                    # ---------- Trending Skills ----------
                    st.markdown('<div class="section-title">📈 Trending Skills in Your Career Path</div>',
                                unsafe_allow_html=True)

                    if trending_skills:
                        trending_html = '<div class="skill-container">' + ''.join(
                            f'<div class="skill-tag">{skill}</div>' for skill in sorted(trending_skills)
                        ) + '</div>'
                        st.markdown(trending_html, unsafe_allow_html=True)
                    else:
                        st.write("No trending skills identified.")

                    # ---------- Missing Skills ----------
                    st.markdown('<div class="section-title">🛠️ Recommended Skills to Learn (Just for You)</div>',
                                unsafe_allow_html=True)

                    if missing_skills:
                        st.markdown(
                            '<div class="info-box">To improve your chances of getting hired, consider learning these skills:</div>',
                            unsafe_allow_html=True)
                        missing_html = '<div class="skill-container">' + ''.join(
                            f'<div class="skill-tag">{skill}</div>' for skill in sorted(missing_skills)
                        ) + '</div>'
                        st.markdown(missing_html, unsafe_allow_html=True)
                    else:
                        st.success("🎉 Great job! You already have trending skills in your profile.")
def project_explanation():
    st.markdown("""
    <style>
    .section {
        background-color: #2C3930;
        color: #DCD7C9;
        padding: 2rem;
        border-radius: 12px;
        font-family: 'Segoe UI', sans-serif;
        line-height: 2.2;
    }

    .section h2 {
        color: #A27B5C;
        font-size: 2rem;
        margin-bottom: 1rem;
        border-left: 5px solid #f5f5f5;
        padding-left: 1rem;
    }

    .section h3 {
        color: #DCD7C9;
        font-size: 1.3rem;
        margin-top: 2rem;
    }

    .section ul {
        list-style-type: "✔ ";
        padding-left: 2rem;
    }

    .section li {
        margin-bottom: 0.6rem;
    }

    .section b {
        color: #A27B5C;
    }

    hr {
        border: 0;
        height: 1px;
        background: #444;
        margin: 2rem 0;
    }
    </style>

    <div class="section">
        <h2>Project Explanation</h2>
        <p style="font-size:1.1rem">This project is designed to help both <b>Job Seekers</b> and <b>Employers</b> through a <b>smart matching system</b> powered by <b>Machine Learning algorithms</b>.</p>
        <h3>🎯 Project Goals</h3>
        <ul>
            <li>Collect candidate resumes via form.</li>
            <li>Store resumes in structured format (CSV).</li>
            <li>Employers can post jobs with required skills.</li>
            <li>The system will match resumes to jobs based on <b>skill matching</b> and <b>cosine similarity</b>.</li>
            <li>A recommendation system will suggest jobs to candidates based on their submitted profile.</li>
        </ul>
        <hr>
        <h3>🧠 Algorithms Used</h3>
        <ul>
            <li><b>CountVectorizer</b> for text processing.</li>
            <li><b>Cosine Similarity</b> for resume-job matching.</li>
            <li><b>KNN (K-Nearest Neighbors)</b> for personalized job recommendations.</li>
            <li><b>K-Means Clustering</b> for grouping jobs into categories.</li>
            <li><b>Rule-based Filtering</b> for basic keyword matching.</li>
        </ul>
        <hr>
        <h3>🧩 System Modules</h3>
        <ul>
            <li>Resume Collection</li>
            <li>Job Posting by Employers</li>
            <li>Resume-Job Matching</li>
            <li>Recommendation Generation</li>
            <li>Result Display & Analytics</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)


# ---- Dashboard ----
def dashboard():
    username = cookies.get("username")
    role = cookies.get("role")

    st.sidebar.title(f"Welcome, {username}")
    st.sidebar.write(f"Role: {role}")

    if role == "Employer":
        with st.sidebar:
            page = option_menu("Navigation", ["Project Explanation", "Manage Jobs","Job Openings","Manage Application","Analytics","Log Out"],default_index=0,
                icons=["info-circle",  # Project Explanation
                               "tools",  # Manage Jobs
                               "briefcase",  # Job Openings
                               "clipboard-check",  # Manage Application
                                "bar-chart-line",
                               "box-arrow-right"],
            styles = {
                "container": {
                    "padding": "5px",
                    "background-color": "#2C3930",  # sidebar background
                },
                "icon": {
                    "color": "2C3930",
                    "font-size": "18px"
                },
                "nav-link": {
                    "font-size": "16px",
                    "text-align": "left",
                    "margin": "0px",
                    "--hover-color": "#DCD7C9"  # hover color
                },
                "nav-link-selected": {
                    "background-color": "#DCD7C9",  # <- Change this to any color you want
                    "font-weight": "bold",
                    "color": "#2C3930"
                }
            })
        if page == "Project Explanation":
            project_explanation()
        if page == "Manage Jobs":
            employer_dashboard()
        if page == "Job Openings":
            job_seeker_dashboard()
        if page == "Manage Application":
            employ_job_dashboard()
        if page == "Analytics":
            st.markdown("""
                    <style>
                        .main-title {
                            background-color: #2C3930;
                            color: #DCD7C9;
                            padding: 1.5rem 2rem;
                            border-radius: 15px;
                            text-align: center;
                            font-size: 2.5rem;
                            font-weight: 700;
                            box-shadow: 0 4px 10px rgba(0,0,0,0.4);
                            margin-bottom: 0rem;
                        }
                    </style>
                    <div class="main-title">📊 Analytics Dashboard</div>
                """, unsafe_allow_html=True)
            # st.header("")
            charts = analytics_dashboard(resumes_df, jobs_df)
            st.subheader("Job Openings by Location")
            st.plotly_chart(charts['location_chart'], use_container_width=True)

            st.subheader("Top 10 In-Demand Job Titles")
            st.plotly_chart(charts['title_chart'], use_container_width=True)

            st.subheader("Job Type Distribution")
            st.plotly_chart(charts['type_chart'], use_container_width=True)

            st.subheader("Candidate Experience Distribution")
            st.plotly_chart(charts['experience_chart'], use_container_width=True)

        if page == "Log Out":
            cookies['username'] = ""
            cookies['role'] = ""
            cookies.save()
            st.rerun()
    else:
        with st.sidebar:
            page = option_menu("Navigation", ["Project Explanation", "Manage Resume","Job Openings","Trending Skills","My Application","Analytics","Log Out"],default_index=0,
                               icons=[
                                   "info-circle",  # Project Explanation
                                   "file-earmark-text",  # Manage Resume
                                   "briefcase",  # Job Openings
                                   "graph-up",  # Trending Skills
                                   "person-badge",  # My Application
                                   "bar-chart-line",
                                   "box-arrow-right"  # Log Out
                               ],
                               menu_icon="card-list",
                               styles={
                                   "container": {
                                       "padding": "5px",
                                       "background-color": "#2C3930",  # sidebar background
                                   },
                                   "icon": {
                                       "color": "2C3930",
                                       "font-size": "18px"
                                   },
                                   "nav-link": {
                                       "font-size": "16px",
                                       "text-align": "left",
                                       "margin": "0px",
                                       "--hover-color": "#DCD7C9"  # hover color
                                   },
                                   "nav-link-selected": {
                                       "background-color": "#DCD7C9",  # <- Change this to any color you want
                                       "font-weight": "bold",
                                       "color": "#2C3930"
                                   }
                               }
                               )
        if page == "Manage Resume":
            resume_dashboard()
        if page == "Job Openings":
            job_seeker_dashboard()
        if page == "Trending Skills":
            trending_skills_dashboard()
        if page == "My Application":
            my_applications()
        if page == "Project Explanation":
            project_explanation()
        if page == "Analytics":
            st.markdown("""
                    <style>
                        .main-title {
                            background-color: #2C3930;
                            color: #DCD7C9;
                            padding: 1.5rem 2rem;
                            border-radius: 15px;
                            text-align: center;
                            font-size: 2.5rem;
                            font-weight: 700;
                            box-shadow: 0 4px 10px rgba(0,0,0,0.4);
                            margin-bottom: 0rem;
                        }
                    </style>
                    <div class="main-title">📊 Analytics Dashboard</div>
                """, unsafe_allow_html=True)
            # st.header("")
            charts = analytics_dashboard(resumes_df, jobs_df)
            st.subheader("Job Openings by Location")
            st.plotly_chart(charts['location_chart'], use_container_width=True)

            st.subheader("Top 10 In-Demand Job Titles")
            st.plotly_chart(charts['title_chart'], use_container_width=True)

            st.subheader("Job Type Distribution")
            st.plotly_chart(charts['type_chart'], use_container_width=True)

            st.subheader("Candidate Experience Distribution")
            st.plotly_chart(charts['experience_chart'], use_container_width=True)



        if page == "Log Out":
            cookies['username'] = ""
            cookies['role'] = ""
            cookies.save()
            st.rerun()

# ---- Main Entry ----
def main():
    username = cookies.get("username")
    if username is not None and username.strip() != "":
        dashboard()
    else:
        auth_page()

if __name__ == "__main__":
    main()
