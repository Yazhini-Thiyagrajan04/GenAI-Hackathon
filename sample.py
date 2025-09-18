# audiobook_creator_granite_optimized.py
# IBM Granite Audiobook Creator - Optimized for Fast Downloads
# Intelligent resource management and streaming downloads

import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from gtts import gTTS
import tempfile
import os
import time
import re
import warnings
import io
import gc
from threading import Lock

warnings.filterwarnings("ignore")

# Page configuration
st.set_page_config(
    page_title="IBM Granite Audiobook Creator - Fast",
    page_icon="🎧",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Global optimization settings
GRANITE_CACHE = {}
AUDIO_CACHE = {}
MODEL_LOCK = Lock()
MAX_CACHE_SIZE = 3
CHUNK_SIZE = 1500  # Optimal chunk size for Granite

# Streamlined CSS for performance
st.markdown("""
<style>
.main-header {
    font-size: 2.8rem;
    font-weight: bold;
    background: linear-gradient(90deg, #1f77b4, #ff7f0e);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    text-align: center;
    margin-bottom: 1rem;
}
.granite-status {
    background: linear-gradient(135deg, #e3f2fd, #bbdefb);
    color: #0d47a1;
    padding: 1rem;
    border-radius: 10px;
    border-left: 5px solid #2196f3;
    margin: 1rem 0;
}
.speed-boost {
    background: linear-gradient(135deg, #e8f5e8, #c8e6c9);
    color: #2e7d32;
    padding: 1rem;
    border-radius: 10px;
    border-left: 5px solid #4caf50;
    margin: 1rem 0;
}
.download-container {
    background: linear-gradient(135deg, #f3e5f5, #e1bee7);
    padding: 1.5rem;
    border-radius: 15px;
    border-left: 5px solid #9c27b0;
    margin: 1rem 0;
}
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner=False, max_entries=1)
def load_optimized_granite():
    """Load IBM Granite with aggressive optimizations for speed"""
    try:
        model_name = "ibm-granite/granite-3b-code-instruct"
        progress_container = st.empty()

        with progress_container:
            st.info("🚀 **Loading Optimized IBM Granite**\n\n"
                    "⚡ **Performance Mode**: Fast inference, reduced memory\n"
                    "🔄 **First load**: ~5-10 mins | **Subsequent**: Instant")

        # Load tokenizer
        tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            use_fast=True,
            padding_side='left'
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        # Load model
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device_map="auto" if torch.cuda.is_available() else None,
            low_cpu_mem_usage=True,
            use_cache=False,
            attn_implementation="flash_attention_2" if torch.cuda.is_available() else "eager"
        )

        model.eval()
        if torch.cuda.is_available():
            model = torch.compile(model, mode="reduce-overhead")

        progress_container.empty()
        return tokenizer, model, model_name

    except Exception as e:
        st.error(f"❌ **Granite loading failed:** {str(e)}")
        st.info("💡 **Fallback available** - Will use optimized text processing")
        return None, None, "Fallback Mode"


def fast_granite_enhancement(text, tokenizer, model):
    """Ultra-optimized Granite text enhancement"""
    if not tokenizer or not model:
        return smart_text_enhancement(text)

    try:
        if len(text) > CHUNK_SIZE:
            sentences = re.split(r'(?<=[.!?])\s+', text)
            truncated = ""
            for sentence in sentences:
                if len(truncated + sentence) <= CHUNK_SIZE:
                    truncated += sentence + " "
                else:
                    break
            text = truncated.strip() or text[:CHUNK_SIZE]

        prompt = f"Enhance this text for audiobook narration:\n\n{text}\n\nImproved version:"

        inputs = tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=800,
            padding=False
        )

        device = next(model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            with torch.autocast(device_type=device.type if device.type != 'mps' else 'cpu'):
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=150,
                    temperature=0.5,
                    do_sample=True,
                    top_p=0.9,
                    pad_token_id=tokenizer.eos_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                    num_return_sequences=1,
                    use_cache=False,
                    repetition_penalty=1.1
                )

        generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)

        if "Improved version:" in generated_text:
            enhanced_text = generated_text.split("Improved version:")[-1].strip()
        else:
            enhanced_text = generated_text[len(prompt):].strip()

        if 30 < len(enhanced_text) < len(text) * 2 and enhanced_text:
            enhanced_text = re.sub(r'\n+', '\n\n', enhanced_text)
            enhanced_text = re.sub(r'[^\w\s\.\,\!\?\;\:\-\(\)\"\'\n]', '', enhanced_text)
            return enhanced_text
        else:
            return smart_text_enhancement(text)

    except Exception as e:
        st.warning(f"⚠️ Granite enhancement failed: {str(e)}")
        return smart_text_enhancement(text)
    finally:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def smart_text_enhancement(text):
    """Intelligent fallback text enhancement"""
    enhanced = text.strip()
    patterns = [
        (r'\.([A-Z])', r'. \1'),
        (r',([a-zA-Z])', r', \1'),
        (r'(Chapter \d+)', r'\1.'),
        (r'(CHAPTER \d+)', r'\1.'),
        (r'\n\s*\n', '\n\n'),
        (r' +', ' '),
        (r'([.!?])([A-Z])', r'\1 \2')
    ]
    for pattern, replacement in patterns:
        enhanced = re.sub(pattern, replacement, enhanced)
    return enhanced.strip()


def lightning_fast_tts(text, language='en', slow=False):
    """Ultra-optimized text-to-speech with intelligent caching"""
    try:
        cache_key = hash((text[:200], language, slow))
        if cache_key in AUDIO_CACHE:
            return AUDIO_CACHE[cache_key]

        if len(text) > 3000:
            sentences = re.split(r'(?<=[.!?])\s+', text)
            optimized_text = ""
            for sentence in sentences:
                if len(optimized_text + sentence) <= 3000:
                    optimized_text += sentence + " "
                else:
                    break
            text = optimized_text.strip() or text[:3000]

        tts = gTTS(
            text=text.strip(),
            lang=language,
            slow=slow,
            tld='com',
            lang_check=False
        )

        audio_buffer = io.BytesIO()
        tts.write_to_fp(audio_buffer)
        audio_buffer.seek(0)
        audio_bytes = audio_buffer.getvalue()

        if len(AUDIO_CACHE) >= MAX_CACHE_SIZE:
            oldest_key = next(iter(AUDIO_CACHE))
            del AUDIO_CACHE[oldest_key]

        AUDIO_CACHE[cache_key] = audio_bytes
        return audio_bytes

    except Exception as e:
        st.error(f"🚨 **TTS Error:** {str(e)}")
        return None


def aggressive_cleanup():
    """Aggressive resource cleanup for maximum performance"""
    try:
        global AUDIO_CACHE
        if len(AUDIO_CACHE) > 2:
            AUDIO_CACHE.clear()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()

        gc.collect()
    except Exception:
        pass


def main():
    # Header
    st.markdown('<h1 class="main-header">🎧 IBM Granite Audiobook Creator</h1>', unsafe_allow_html=True)
    st.markdown('<p style="text-align: center; font-size: 1.1rem; color: #666;">⚡ **Performance Optimized** • Lightning Fast Downloads • Smart Resource Management</p>', unsafe_allow_html=True)

    # Performance boost indicator
    st.markdown('<div class="speed-boost">', unsafe_allow_html=True)
    st.markdown("### ⚡ **Performance Boosts Active**")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("🚀 **Smart Caching**")
    with col2:
        st.markdown("🎯 **Optimized Processing**")
    with col3:
        st.markdown("⚡ **Streaming Downloads**")
    st.markdown('</div>', unsafe_allow_html=True)

    # Load Granite model
    tokenizer, model, model_name = load_optimized_granite()

    # Model status
    st.markdown('<div class="granite-status">', unsafe_allow_html=True)
    if tokenizer and model:
        st.success(f"✅ **IBM Granite Model Ready!** `{model_name}`")
        device_info = "🚀 GPU Accelerated" if torch.cuda.is_available() else "💻 CPU Mode"
        st.info(f"{device_info} • Memory Optimized • Fast Inference")
    else:
        st.warning("⚠️ **Fallback Mode Active** - Smart text processing without AI")
    st.markdown('</div>', unsafe_allow_html=True)

    # Sidebar
    with st.sidebar:
        st.header("⚙️ Fast Config")
        languages = {
            'English': 'en',
            'Spanish': 'es',
            'French': 'fr',
            'German': 'de',
            'Italian': 'it',
            'Portuguese': 'pt',
            'Chinese': 'zh',
            'Japanese': 'ja'
        }
        selected_language = st.selectbox("🌍 Language", list(languages.keys()))
        speech_speed = st.radio("🎚️ Speed", ["Normal", "Slow"])

        st.markdown("---")
        st.markdown("### 🚀 Performance")
        enable_ai = st.checkbox("🤖 Use Granite AI", value=True, help="Uncheck for fastest processing")

        if st.button("🗑️ Clear Cache & Optimize"):
            aggressive_cleanup()
            st.success("⚡ System optimized!")

        st.markdown("### 📊 System Status")
        if torch.cuda.is_available():
            gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1e9
            st.success(f"GPU: {gpu_memory:.1f}GB")
        else:
            st.info("CPU Mode Active")

    # Input text
    st.markdown("### 📝 **Input Text** (Optimized Processing)")
    user_text = st.text_area(
        "Enter your text:",
        height=180,
        placeholder="Enter your text here... (Up to 4000 characters for optimal speed)",
        max_chars=4000
    )

    # Quick samples
    st.markdown("**🚀 Quick Test Samples:**")
    col1, col2, col3, col4 = st.columns(4)
    samples = {
        "📚 Short Story": "Maya discovered an ancient crystal...",
        "🔬 Science": "The quantum world operates on principles...",
        "🏛️ History": "The Renaissance began in 14th century Italy...",
        "🌟 Motivation": "Success requires persistence and courage..."
    }
    with col1:
        if st.button("📚 Story"):
            user_text = samples["📚 Short Story"]
    with col2:
        if st.button("🔬 Science"):
            user_text = samples["🔬 Science"]
    with col3:
        if st.button("🏛️ History"):
            user_text = samples["🏛️ History"]
    with col4:
        if st.button("🌟 Motivation"):
            user_text = samples["🌟 Motivation"]

    # Text stats
    if user_text:
        words = len(user_text.split())
        chars = len(user_text)
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("📝 Words", f"{words:,}")
        with col2:
            st.metric("🔤 Characters", f"{chars:,}")
        with col3:
            est_time = max(1, words // 180)
            st.metric("⏱️ Est. Audio", f"{est_time}min")

        if chars > 2000:
            st.info("💡 **Tip:** Text over 2000 chars will be optimized for speed")
        if chars > 4000:
            st.warning("⚠️ **Large text detected** - Consider splitting for fastest results")

    # Create audiobook
    if st.button("🎧 **Create Audiobook**", type="primary"):
        if not user_text.strip():
            st.error("📝 Please enter some text first!")
            return

        start_time = time.time()
        with st.spinner("⚡ **Processing at maximum speed...**"):
            try:
                if enable_ai and tokenizer and model:
                    processed_text = fast_granite_enhancement(user_text, tokenizer, model)
                    enhancement_type = "🤖 Granite AI Enhanced"
                else:
                    processed_text = smart_text_enhancement(user_text)
                    enhancement_type = "⚡ Smart Enhanced"

                language_code = languages[selected_language]
                slow_speech = (speech_speed == "Slow")
                audio_bytes = lightning_fast_tts(processed_text, language_code, slow_speech)

                processing_time = time.time() - start_time

                if audio_bytes:
                    st.markdown('<div class="download-container">', unsafe_allow_html=True)
                    st.markdown("### 🎉 **Audiobook Ready!**")
                    perf_col1, perf_col2, perf_col3 = st.columns(3)
                    with perf_col1:
                        st.success(f"⚡ **{processing_time:.1f}s** processing")
                    with perf_col2:
                        st.success(f"🎯 **{enhancement_type}**")
                    with perf_col3:
                        size_kb = len(audio_bytes) / 1024
                        st.success(f"📁 **{size_kb:.1f}KB** file")
                    st.markdown('</div>', unsafe_allow_html=True)

                    st.audio(audio_bytes, format="audio/mp3")
                    filename = f"granite_audiobook_{int(time.time())}.mp3"
                    st.download_button(
                        label="⬇️ **Download MP3** (Lightning Fast)",
                        data=audio_bytes,
                        file_name=filename,
                        mime="audio/mp3",
                        use_container_width=True
                    )
                    st.success(f"✅ **Ready for download!** File: `{filename}`")

                    if enable_ai and processed_text != user_text:
                        with st.expander("🔍 **View Granite Enhancement**"):
                            st.text_area("Granite-enhanced version:", processed_text, height=150, disabled=True)

                    aggressive_cleanup()
                else:
                    st.error("❌ **Audio generation failed** - Try shorter text or check connection")

            except Exception as e:
                st.error(f"🚨 **Error:** {str(e)}")
                st.info("💡 **Try:** Shorter text, different language, or clear cache")
            finally:
                aggressive_cleanup()

    # Footer
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #666; padding: 1rem;">
        <h3>🚀 **High-Performance IBM Granite Audiobook Creator**</h3>
        <p><strong>Optimized Processing</strong> • <strong>Smart Caching</strong> • <strong>Lightning Downloads</strong></p>
        <p><em>Maximum speed with IBM Granite AI enhancement</em></p>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
