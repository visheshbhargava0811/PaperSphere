import streamlit as st

from papersphere.ui import page_setup

page_setup()

st.title("User Profile")
st.divider()
# Create two columns for layout
col1, col3, col2 = st.columns([1, 0.3, 2])

with col1:
    # Profile picture placeholder
    st.image("images/dp-placeholder.jpg", caption="Vishesh Bhargava")

with col2:
    # Mock user information
    st.subheader("Vishesh Bhargava")
    st.write("📧 vishesh@buffalo.edu")
    st.write("🏢 Innovation Labs")
    st.write("💼 AI Engineer")
    
    # Display interests as tags
    st.markdown("**Interests**: Machine Learning, Databases, Natural Language Processing, Python")