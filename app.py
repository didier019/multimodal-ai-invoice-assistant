from pathlib import Path
from tempfile import TemporaryDirectory
import streamlit as st
from src.ocr import ocr_factura

BASE = Path(__file__).resolve().parent
st.set_page_config(page_title="Multimodal Invoice Assistant", page_icon="📄")
st.title("Multimodal Invoice Assistant")
st.caption("Research prototype · Spanish-language QA · No automatic billing")
st.warning("Use synthetic or authorized files only. Always verify extracted amounts and answers.")
image = st.file_uploader("Invoice image", type=["png", "jpg", "jpeg"])
if st.button("Extract invoice", disabled=image is None):
    try:
        with TemporaryDirectory() as folder:
            p = Path(folder) / "invoice.png"
            p.write_bytes(image.getvalue())
            st.json(ocr_factura(p))
    except Exception as e:
        st.error(str(e))

@st.cache_resource
def qa():
    from src.qa import build_qa
    return build_qa(BASE / "data" / "demo_knowledge.csv")

audio = st.file_uploader("Optional Spanish audio", type=["wav", "mp3", "ogg", "m4a"])
if st.button("Transcribe audio", disabled=audio is None):
    try:
        from src.asr import transcribir
        with TemporaryDirectory() as folder:
            p = Path(folder) / ("audio" + Path(audio.name).suffix)
            p.write_bytes(audio.getvalue())
            st.session_state["question"] = transcribir(p)
    except Exception as e:
        st.error(str(e))
question = st.text_input("Ask a question about the demo knowledge base", key="question")
if st.button("Answer", disabled=not question.strip()):
    try:
        result = qa()(question)
        if result["abstencion"]:
            st.info("No reliable answer found.")
        else:
            st.write(result["respuesta"])
            st.caption("Source: " + result["fuente"])
    except Exception as e:
        st.error(str(e))
with st.expander("Demo knowledge base"):
    st.dataframe(__import__("pandas").read_csv(BASE / "data" / "demo_knowledge.csv"))
