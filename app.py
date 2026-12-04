import streamlit as st

st.set_page_config(page_title="PDF to DXF", page_icon="📐")
st.title("Scanned Electrical Diagram to DXF")

st.write("Upload a PDF diagram to prepare it for conversion.")
pdf_file = st.file_uploader("Choose a PDF", type=["pdf"])

if pdf_file:
    st.success(f"Selected: {pdf_file.name}")
    st.info("Upload is working. The PDF-to-DXF processing code still needs to be connected.")
