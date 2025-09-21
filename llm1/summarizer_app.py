import streamlit as st
import json
from summarizer_bot import create_pipeline, summarize_local, summarize_api
import os

# Page config
st.set_page_config(
    page_title="Text Summarizer Bot",
    page_icon="📝",
    layout="wide"
)

# Title
st.title("📝 Text Summarizer Bot")
st.markdown("Summarize long texts and articles using state-of-the-art AI models!")

# Sidebar for settings
with st.sidebar:
    st.header("⚙️ Settings")
    
    # Model selection
    model_name = st.selectbox(
        "Model",
        [
            "facebook/bart-large-cnn",
            "facebook/bart-large-xsum", 
            "google/pegasus-xsum",
            "t5-small",
            "t5-base"
        ],
        help="Choose the model for text summarization"
    )
    
    # Device selection
    device = st.selectbox(
        "Device",
        ["auto", "cpu", "cuda"],
        help="Choose the device to run the model on"
    )
    
    # API options
    use_api = st.checkbox("Use Hugging Face API", help="Use online API instead of local model")
    
    if use_api:
        api_token = st.text_input(
            "API Token",
            type="password",
            help="Your Hugging Face API token (or set HF_TOKEN env variable)"
        )
        if not api_token:
            api_token = os.getenv("HF_TOKEN")
    
    # Advanced settings
    with st.expander("Advanced Settings"):
        max_length = st.slider("Max summary length", 50, 300, 150)
        min_length = st.slider("Min summary length", 10, 100, 30)

# Main content area
col1, col2 = st.columns([1, 1])

with col1:
    st.header("📄 Input Text")
    
    # Text input method
    text_method = st.radio(
        "Input method",
        ["Type text", "Upload file"],
        horizontal=True
    )
    
    text = ""
    
    if text_method == "Type text":
        text = st.text_area(
            "Enter your text here:",
            height=400,
            placeholder="Paste your long text or article here...",
            help="The text that will be summarized"
        )
    else:
        uploaded_file = st.file_uploader(
            "Upload a text file",
            type=['txt', 'md', 'docx'],
            help="Upload a .txt, .md, or .docx file containing your text"
        )
        if uploaded_file:
            if uploaded_file.type == "text/plain":
                text = str(uploaded_file.read(), "utf-8")
            elif uploaded_file.type == "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
                st.warning("Word documents (.docx) are not fully supported yet. Please use .txt or .md files.")
            else:
                text = str(uploaded_file.read(), "utf-8")
            
            if text:
                st.text_area("File content:", value=text[:1000] + "..." if len(text) > 1000 else text, 
                           height=200, disabled=True)
                st.caption(f"Text length: {len(text)} characters")

with col2:
    st.header("📋 Summary")
    
    # Summarize button
    if st.button("🔄 Generate Summary", type="primary", use_container_width=True):
        if not text.strip():
            st.error("Please provide some text to summarize!")
        else:
            with st.spinner("Generating summary..."):
                try:
                    if use_api:
                        if not api_token:
                            st.error("Please provide an API token!")
                        else:
                            result = summarize_api(api_token, model_name, text, max_length, min_length)
                    else:
                        summarizer_pipe = create_pipeline(model_name, device)
                        result = summarize_local(summarizer_pipe, text, max_length, min_length)
                    
                    # Display summary
                    if isinstance(result, list):
                        summary = result[0].get("summary_text", "")
                    else:
                        summary = result.get("summary_text", "")
                    
                    st.success("Summary generated successfully!")
                    st.markdown("### 📝 Summary:")
                    st.write(summary)
                    
                    # Show statistics
                    col_a, col_b, col_c = st.columns(3)
                    with col_a:
                        st.metric("Original length", f"{len(text)} chars")
                    with col_b:
                        st.metric("Summary length", f"{len(summary)} chars")
                    with col_c:
                        compression_ratio = len(summary) / len(text) * 100
                        st.metric("Compression", f"{compression_ratio:.1f}%")
                    
                    # Show raw JSON if requested
                    if st.checkbox("Show raw JSON"):
                        st.json(result)
                        
                except Exception as e:
                    st.error(f"Error: {str(e)}")

# Example section
with st.expander("📚 Examples"):
    st.markdown("""
    **Example 1: News Article**
    - Input: Long news article about climate change
    - Output: Concise summary of key points
    
    **Example 2: Academic Paper**
    - Input: Research paper abstract and introduction
    - Output: Brief overview of main findings
    
    **Example 3: Business Report**
    - Input: Quarterly earnings report
    - Output: Key financial highlights and metrics
    
    **Example 4: Blog Post**
    - Input: Long tutorial or guide
    - Output: Step-by-step summary
    """)

# Tips section
with st.expander("💡 Tips for Better Summaries"):
    st.markdown("""
    - **Use longer texts**: Summarization works best with substantial content (500+ words)
    - **Choose the right model**: 
      - `facebook/bart-large-cnn` for news articles
      - `facebook/bart-large-xsum` for abstractive summaries
      - `google/pegasus-xsum` for extreme summarization
    - **Adjust length settings**: Longer summaries preserve more detail
    - **Clean input**: Remove formatting issues for better results
    """)

# Footer
st.markdown("---")
st.markdown("Built with ❤️ using Streamlit and Hugging Face Transformers")
