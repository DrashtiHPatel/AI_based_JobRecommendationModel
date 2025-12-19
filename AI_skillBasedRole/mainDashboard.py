import streamlit as st

st.set_page_config(page_title="AI Skill-Based Role Recommendation", layout="wide")

st.markdown(r"""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;600&display=swap');
    body {
    font-family: 'Poppins', sans-serif;
    background-color: #f5f7fa;
    }

    .navbar {
        background-color: #0e1a35;
        padding: 15px 30px;
        color: white;
        display: flex;
        justify-content: space-between;
        align-items: center;
        border-radius: 0 0 10px 10px;
    }

    .navbar h1 {
        font-size: 24px;
        margin: 0;
        font-family: 'Poppins', sans-serif;
    }

    .navbar a {
        color: white;
        margin-left: 20px;
        text-decoration: none;
        font-weight: 500;
        transition: 0.3s;
    }

    .navbar a:hover {
        color: #00bcd4;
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

    .content {
        background-color: white;
        padding: 40px;
        border-radius: 12px;
        box-shadow: 0 4px 12px rgba(0,0,0,0.1);
        max-width: 900px;
        margin-bottom: 50px;
        margin: 0 auto 50px auto;
        width: 100%;
        max-width: none;
        font-family: 'Poppins', sans-serif;
    }

    .content h3 {
        font-size: 28px;
        color: #0e1a35;
        margin-bottom: 20px;
    }

    .content p {
        font-size: 16px;
        color: #444;
        line-height: 1.6;
    }
    .content li,h4 {
        font-size: 16px;
        color: #444;
        line-height: 1.6;
    }
    .footer {
        text-align: center;
        font-size: 14px;
        color: gray;
        margin-top: 50px;
        font-family: 'Poppins', sans-serif;
    }
</style>

<div class="navbar">
    <h1>AI Recruitment System</h1>
</div>

<div class="hero">
    <h2>AI-Driven Intelligent Skill-Based Role Recommendation</h2>
    <p>Revolutionizing recruitment using Machine Learning, NLP, and Smart Analytics to match candidates with optimal roles.</p>
</div>

<div class="content">
    <h3>About the Project</h3>
    <p>
        The <strong>AI-Driven Intelligent Skill-Based Role Recommendation System</strong> is a next-generation recruitment solution that leverages 
        <strong>Machine Learning (ML)</strong>, <strong>Natural Language Processing (NLP)</strong>, and <strong>predictive analytics</strong> to 
        automate and enhance the hiring process.
    </p>
    <p>
        It analyzes resumes, extracts key skills, and matches candidates to the most relevant job roles based on their qualifications and interests. 
        This model significantly reduces manual screening efforts and increases hiring precision for recruiters.
    </p>
    <h4 style="margin-top: 30px;">🚀 Key Highlights</h4>
    <ul style="line-height: 1.8; font-size: 16px;">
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
</div>

<div class="footer">
    © 2025 AI-Driven Recruitment | Designed with ❤️ using Streamlit
</div>
""", unsafe_allow_html=True)

# Dummy inputs at the bottom
st.markdown("<h3 id='signin'>🔐 Sign In</h3>", unsafe_allow_html=True)
with st.form("login_form"):
    login_user = st.text_input("Username")
    login_pass = st.text_input("Password", type="password")
    st.form_submit_button("Login")

st.markdown("<h3 id='signup'>📝 Sign Up</h3>", unsafe_allow_html=True)
with st.form("signup_form"):
    signup_user = st.text_input("New Username")
    signup_email = st.text_input("Email")
    signup_pass = st.text_input("Password", type="password")
    st.form_submit_button("Register")
