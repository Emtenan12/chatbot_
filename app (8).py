#!/usr/bin/env python3
"""
Lima Doctrine Assistant — Hugging Face Spaces
"""

import gradio as gr
from huggingface_hub import hf_hub_download
import subprocess
import time

print("🚀 Initializing Lima Doctrine Assistant...")

model_path = hf_hub_download(
    repo_id="Emtenan/lima-doctrine",
    filename="qwen2.5-1.5b-instruct.F16.gguf",
    local_dir="."
)
print(f"✅ Model downloaded: {model_path}")

subprocess.Popen(['ollama', 'serve'], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
time.sleep(5)

with open("Modelfile", "w") as f:
    f.write(f"FROM {model_path}\nPARAMETER temperature 0.1\nPARAMETER num_predict 500\n")

subprocess.run(['ollama', 'create', 'lima-model', '-f', 'Modelfile'], check=True)
print("✅ Model loaded!")

from rag_inference import RAGDoctrineAssistant
assistant = RAGDoctrineAssistant(
    vectordb_path='doctrine_vectordb.pkl',
    model_name='lima-model',
    embedding_model_name='all-MiniLM-L6-v2'
)
print("✅ System ready!")

# ── Backend unchanged ──────────────────────────────────────
def respond(message, history):
    if not message.strip():
        return ""
    return assistant.answer(message, show_sources=False)


# ══════════════════════════════════════════════════════════
#  CSS STRATEGY:
#  - Only style elements I own (.lima-* classes)
#  - Dark theme on Gradio container (safe globals)
#  - Minimal [data-testid] targeting for bubbles ONLY
#  - No internal Gradio class names
#  - No position:absolute, no z-index stacks, no height hacks
# ══════════════════════════════════════════════════════════
custom_css = """

/* ── 1. PAGE BACKGROUND ── */
body,
.gradio-container {
    background-color: #0D1117 !important;
    font-family: 'Segoe UI', system-ui, sans-serif !important;
    color: #E6EDF3 !important;
}

.gradio-container {
    max-width: 100% !important;
    padding: 0 !important;
    margin: 0 !important;
}

/* ── 2. MAKE ROOM FOR THE FIXED SIDEBAR ── */
.gradio-container > .main > .wrap {
    padding-right: 290px !important;
    padding-top: 0 !important;
    padding-bottom: 0 !important;
    padding-left: 0 !important;
}

/* ── 3. HEADER (my own element) ── */
.lima-header {
    background: #161B22;
    border-bottom: 1px solid #21262D;
    padding: 14px 24px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    width: 100%;
    box-sizing: border-box;
    margin: 0;
}

/* Force the Gradio block wrapping the header to have no padding/margin */
.lima-header-block,
.lima-header-block > div,
.lima-header-block .block {
    padding: 0 !important;
    margin: 0 !important;
    border: none !important;
    box-shadow: none !important;
    background: transparent !important;
    gap: 0 !important;
}
.lima-header-title {
    font-size: 16px;
    font-weight: 700;
    color: #E6EDF3;
    margin: 0;
}
.lima-header-sub {
    font-size: 11px;
    color: #8B949E;
    margin: 3px 0 0 0;
}
.lima-live {
    display: flex;
    align-items: center;
    gap: 6px;
    font-size: 12px;
    color: #3FB950;
    font-weight: 600;
}
.lima-live-dot {
    width: 7px;
    height: 7px;
    background: #3FB950;
    border-radius: 50%;
}

/* ── 4. FIXED SIDEBAR (my own element) ── */
.lima-sidebar {
    position: fixed;
    top: 0;
    right: 0;
    width: 290px;
    height: 100vh;
    background: #161B22;
    border-left: 1px solid #21262D;
    padding: 20px 16px;
    overflow-y: auto;
    overflow-x: hidden;
    z-index: 50;
    display: flex;
    flex-direction: column;
    gap: 6px;
    box-sizing: border-box;
}
.lima-sb-section {
    font-size: 9px;
    font-weight: 700;
    letter-spacing: 1.5px;
    text-transform: uppercase;
    color: #484F58;
    margin: 10px 0 8px 0;
}
.lima-sb-section:first-child { margin-top: 0; }
.lima-sb-card {
    background: #1C2128;
    border: 1px solid #21262D;
    border-radius: 8px;
    padding: 10px 12px;
    display: flex;
    align-items: center;
    gap: 10px;
    margin-bottom: 4px;
}
.lima-sb-icon {
    width: 28px;
    height: 28px;
    background: #0D1117;
    border-radius: 6px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 13px;
    flex-shrink: 0;
}
.lima-sb-label { font-size: 10px; color: #484F58; margin-bottom: 2px; }
.lima-sb-value { font-size: 13px; font-weight: 700; color: #E6EDF3; }
.lima-sb-scope {
    background: #161005;
    border: 1px solid #2D2100;
    border-radius: 8px;
    padding: 10px 12px;
    margin: 4px 0;
}
.lima-sb-scope-title {
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 1px;
    text-transform: uppercase;
    color: #D29922;
    margin-bottom: 5px;
}
.lima-sb-scope-text { font-size: 11px; color: #7D6B4A; line-height: 1.5; }
.lima-sb-cap {
    background: #1C2128;
    border: 1px solid #21262D;
    border-radius: 6px;
    padding: 7px 12px;
    display: flex;
    align-items: center;
    gap: 8px;
    font-size: 12px;
    color: #8B949E;
    margin-bottom: 4px;
}
.lima-sb-dot {
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: #D29922;
    flex-shrink: 0;
}
.lima-sb-footer {
    margin-top: auto;
    text-align: center;
    font-size: 10px;
    color: #21262D;
    padding-top: 12px;
}

/* ── 5. CHATBOT AREA ── */

#lima-chatbot {
    background: #0D1117 !important;
}

/* FIX 1: Kill white/beige wrapper backgrounds at any nesting depth */
#lima-chatbot .message-wrap,
#lima-chatbot .message-row,
#lima-chatbot .message,
#lima-chatbot [data-testid="user"],
#lima-chatbot [data-testid="bot"],
#lima-chatbot [data-testid="user"] *,
#lima-chatbot [data-testid="bot"] * {
    background: transparent !important;
    background-color: transparent !important;
    border: none !important;
    box-shadow: none !important;
}

/* OUTER ROW — make fully transparent, no box */
#lima-chatbot [data-testid="user"],
#lima-chatbot [data-testid="bot"] {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    padding: 2px 0 !important;
    margin: 0 !important;
    display: flex !important;
    width: 100% !important;
}

#lima-chatbot [data-testid="user"] { justify-content: flex-end !important; }
#lima-chatbot [data-testid="bot"]  { justify-content: flex-start !important; }

/* INNER BUBBLE — the only visible element */
#lima-chatbot [data-testid="user"] > div:first-child {
    background: #1F3A6E !important;
    color: #E6EDF3 !important;
    border: 1px solid #264680 !important;
    border-radius: 12px 12px 2px 12px !important;
    padding: 10px 16px !important;
    font-size: 14px !important;
    line-height: 1.6 !important;
    max-width: 65% !important;
    min-width: 60px !important;
    width: auto !important;
    word-break: normal !important;
    word-wrap: break-word !important;
    overflow-wrap: break-word !important;
    white-space: normal !important;
    box-shadow: none !important;
}

#lima-chatbot [data-testid="bot"] > div:first-child {
    background: #1C2128 !important;
    color: #E6EDF3 !important;
    border: 1px solid #21262D !important;
    border-left: 2px solid #7A5D00 !important;
    border-radius: 2px 12px 12px 12px !important;
    padding: 10px 16px !important;
    font-size: 14px !important;
    line-height: 1.7 !important;
    max-width: 68% !important;
    min-width: 60px !important;
    width: auto !important;
    word-break: normal !important;
    word-wrap: break-word !important;
    overflow-wrap: break-word !important;
    white-space: normal !important;
    box-shadow: none !important;
}

/* FIX 3: Text color inside bubbles (including lists) */
#lima-chatbot [data-testid="user"] > div:first-child p,
#lima-chatbot [data-testid="user"] > div:first-child span,
#lima-chatbot [data-testid="user"] > div:first-child li,
#lima-chatbot [data-testid="bot"] > div:first-child p,
#lima-chatbot [data-testid="bot"] > div:first-child span,
#lima-chatbot [data-testid="bot"] > div:first-child li,
#lima-chatbot [data-testid="bot"] > div:first-child ol,
#lima-chatbot [data-testid="bot"] > div:first-child ul {
    color: #E6EDF3 !important;
    white-space: normal !important;
    opacity: 1 !important;
}

/* ── 6. INPUT BAR ── */

textarea {
    background: #161B22 !important;
    border: 1px solid #30363D !important;
    border-radius: 8px !important;
    color: #E6EDF3 !important;
    font-size: 14px !important;
    padding: 12px 16px !important;
    min-height: 48px !important;
    resize: none !important;
    line-height: 1.5 !important;
}
textarea:focus {
    border-color: #D29922 !important;
    outline: none !important;
    box-shadow: 0 0 0 2px rgba(210,153,34,0.15) !important;
}
textarea::placeholder { color: #484F58 !important; }

/* ── 7. EXAMPLE CHIPS ── */
.example {
    background: #161B22 !important;
    border: 1px solid #21262D !important;
    border-radius: 16px !important;
    color: #8B949E !important;
    font-size: 12px !important;
    padding: 5px 12px !important;
    cursor: pointer !important;
    transition: border-color 0.15s, color 0.15s !important;
}
.example:hover {
    border-color: #D29922 !important;
    color: #E6EDF3 !important;
}

/* ── 8. HIDE GRADIO FOOTER ── */
footer { display: none !important; }

"""

# ── SIDEBAR HTML (my own markup, stable) ──────────────────
SIDEBAR = """
<div class="lima-sidebar">

  <div class="lima-sb-section">System Status</div>

  <div class="lima-sb-card">
    <div class="lima-sb-icon">⚡</div>
    <div>
      <div class="lima-sb-label">Model</div>
      <div class="lima-sb-value">Qwen 2.5-1.5B</div>
    </div>
  </div>

  <div class="lima-sb-card">
    <div class="lima-sb-icon">🗄️</div>
    <div>
      <div class="lima-sb-label">Knowledge Base</div>
      <div class="lima-sb-value">25,645 Chunks</div>
    </div>
  </div>

  <div class="lima-sb-card">
    <div class="lima-sb-icon">🛡️</div>
    <div>
      <div class="lima-sb-label">Mode</div>
      <div class="lima-sb-value">RAG-Enhanced</div>
    </div>
  </div>

  <div class="lima-sb-scope">
    <div class="lima-sb-scope-title">⚠ Scope Notice</div>
    <div class="lima-sb-scope-text">
      Trained on US Army doctrine. Questions outside military scope will be rejected.
    </div>
  </div>

  <div class="lima-sb-section">Capabilities</div>
  <div class="lima-sb-cap"><span class="lima-sb-dot"></span> Fine-Tuned Model</div>
  <div class="lima-sb-cap"><span class="lima-sb-dot"></span> RAG-Enhanced</div>
  <div class="lima-sb-cap"><span class="lima-sb-dot"></span> Production Ready</div>

  <div class="lima-sb-footer">NWTC Team · Lima Project · For official use</div>
</div>
"""

# ── BUILD INTERFACE ────────────────────────────────────────
with gr.Blocks(title="Lima Doctrine Assistant") as demo:

    # Sidebar — fixed, zero layout impact
    gr.HTML(SIDEBAR)

    # Header
    with gr.Row(elem_classes=["lima-header-block"]):
        gr.HTML("""
        <div class="lima-header">
          <div>
            <div class="lima-header-title">Lima Doctrine Assistant</div>
            <div class="lima-header-sub">AI-Powered Military Doctrine Reference</div>
          </div>
          <div class="lima-live">
            <span class="lima-live-dot"></span> Live
          </div>
        </div>
        """)

    # ChatInterface — untouched, exactly as original
    gr.ChatInterface(
        fn=respond,
        chatbot=gr.Chatbot(
            elem_id="lima-chatbot",
            show_label=False,
            height=560,
            placeholder="""<div style="text-align:center; padding:60px 20px;">
  <div style="font-size:30px; margin-bottom:12px;">🎖️</div>
  <div style="font-size:15px; font-weight:600; color:#D29922; margin-bottom:6px;">Lima Doctrine Assistant</div>
  <div style="font-size:13px; color:#484F58; line-height:1.6;">
    Ask anything about US Army doctrine, tactics, and procedures.
  </div>
</div>""",
        ),
        textbox=gr.Textbox(
            placeholder="Ask about US Army doctrine, tactics, or procedures...",
            container=False, # Reverted to False for compact layout
            show_label=False,
        ),
        # Removed explicit submit_btn to rely on Enter key and avoid misplaced button
        examples=[
            "What is General Support?",
            "What is the primary responsibility of General Support in providing fire support?",
            "What does Offense list?",
            
        ],
    )


if __name__ == "__main__":
    print("=" * 60)
    print("🎖️  LAUNCHING LIMA DOCTRINE ASSISTANT")
    print("=" * 60)
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        css=custom_css,
    )