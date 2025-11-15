import os
import tempfile
from flask import Flask, render_template_string, request, send_file, redirect, url_for

from rag_core import (
    EDUCATION_LEVELS,
    process_files,
    answer_question,
    summarize_topic,
    generate_pdf,
)

app = Flask(__name__)

# Store last generated summary PDF path (single-user demo)
LAST_SUMMARY_PDF = None

TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>AI Study Assistant · Dashboard</title>
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <!-- Bootstrap -->
  <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.2/dist/css/bootstrap.min.css" rel="stylesheet"/>
  <style>
    :root {
      --bg-body: #0f172a;
      --bg-surface: #0b1220;
      --bg-card: #020617;
      --text-main: #e5e7eb;
      --text-muted: #9ca3af;
      --accent: #3b82f6;
      --accent-soft: rgba(59,130,246,0.12);
    }
    body.light-mode {
      --bg-body: #f5f5f7;
      --bg-surface: #f3f4f6;
      --bg-card: #ffffff;
      --text-main: #111827;
      --text-muted: #6b7280;
      --accent: #2563eb;
      --accent-soft: rgba(37,99,235,0.08);
    }
    body {
      background: radial-gradient(circle at top, #1f2937 0, var(--bg-body) 40%, #020617 100%);
      color: var(--text-main);
      font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      min-height: 100vh;
    }
    .app-shell {
      max-width: 1240px;
      margin: 0 auto;
      padding: 16px 16px 32px;
    }
    .nav-shell {
      backdrop-filter: blur(18px);
      background: linear-gradient(to right, rgba(15,23,42,0.9), rgba(15,23,42,0.7));
      border-radius: 18px;
      border: 1px solid rgba(148,163,184,0.25);
      padding: 10px 18px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      margin-bottom: 20px;
      box-shadow: 0 24px 60px rgba(15,23,42,0.55);
    }
    .nav-brand {
      display: flex;
      align-items: center;
      gap: 10px;
    }
    .nav-logo {
      width: 32px;
      height: 32px;
      border-radius: 10px;
      background: radial-gradient(circle at 20% 20%, #60a5fa, #7c3aed);
      display: flex;
      align-items: center;
      justify-content: center;
      font-size: 18px;
      color: #f9fafb;
      font-weight: 700;
    }
    .nav-title {
      font-size: 1.05rem;
      font-weight: 600;
      letter-spacing: .04em;
    }
    .nav-subtitle {
      font-size: 0.78rem;
      color: var(--text-muted);
    }
    .btn-toggle {
      border-radius: 999px;
      font-size: 0.8rem;
      border: 1px solid rgba(148,163,184,0.5);
      color: var(--text-muted);
      background: rgba(15,23,42,0.6);
      padding-inline: 12px;
    }

    .main-layout {
      display: grid;
      grid-template-columns: minmax(260px, 320px) minmax(0, 1fr);
      gap: 18px;
    }
    @media (max-width: 900px) {
      .main-layout {
        grid-template-columns: 1fr;
      }
    }

    .card-glass {
      background: radial-gradient(circle at top left, rgba(59,130,246,0.14), rgba(15,23,42,0.98));
      border-radius: 18px;
      border: 1px solid rgba(148,163,184,0.5);
      box-shadow: 0 24px 70px rgba(15,23,42,0.8);
    }
    .card-inner {
      background: radial-gradient(circle at top, var(--bg-card), #020617);
      border-radius: 16px;
      border: 1px solid rgba(148,163,184,0.3);
    }
    .sidebar-card {
      position: sticky;
      top: 90px;
    }
    .section-title {
      font-size: 0.8rem;
      letter-spacing: .15em;
      text-transform: uppercase;
      color: var(--text-muted);
      font-weight: 600;
    }
    .form-control, .form-select {
      background-color: rgba(15,23,42,0.85);
      border-radius: 10px;
      border: 1px solid rgba(148,163,184,0.4);
      color: var(--text-main);
      font-size: 0.9rem;
    }
    body.light-mode .form-control,
    body.light-mode .form-select {
      background-color: #ffffff;
    }
    .form-control:focus, .form-select:focus {
      border-color: var(--accent);
      box-shadow: 0 0 0 1px var(--accent-soft);
    }
    .btn-primary {
      background: linear-gradient(90deg, #2563eb, #4f46e5);
      border: none;
      font-weight: 600;
    }
    .btn-success {
      background: linear-gradient(90deg, #22c55e, #16a34a);
      border: none;
      font-weight: 600;
    }
    .btn-warning {
      background: linear-gradient(90deg, #f97316, #eab308);
      border: none;
      font-weight: 600;
      color: #111827;
    }
    .badge-level {
      border-radius: 999px;
      background: var(--accent-soft);
      color: var(--accent);
      font-weight: 500;
      font-size: 0.75rem;
      padding: 4px 10px;
    }
    pre {
      white-space: pre-wrap;
      word-wrap: break-word;
      margin: 0;
      font-size: 0.9rem;
      color: var(--text-main);
    }
    .answer-block {
      background: rgba(15,23,42,0.9);
      border-radius: 12px;
      border: 1px solid rgba(148,163,184,0.35);
    }
    body.light-mode .answer-block {
      background: #f9fafb;
    }
    .footer-note {
      margin-top: 16px;
      font-size: 0.78rem;
      color: var(--text-muted);
      text-align: center;
    }
  </style>
</head>
<body class="dark-mode">
  <div class="app-shell">
    <!-- Top nav -->
    <div class="nav-shell">
      <div class="nav-brand">
        <div class="nav-logo">S</div>
        <div>
          <div class="nav-title">Study Assistant</div>
          <div class="nav-subtitle">AI workspace for your learning content</div>
        </div>
      </div>
      <button id="modeToggle" type="button" class="btn btn-sm btn-toggle">
        🌙 Dark
      </button>
    </div>

    <!-- Main layout -->
    <div class="main-layout mt-3">
      <!-- LEFT: Sidebar -->
      <div class="sidebar-card">
        <div class="card-glass">
          <div class="p-3 pb-2 border-bottom border-secondary-subtle d-flex justify-content-between align-items-center">
            <div>
              <div class="section-title mb-1">Workspace</div>
              <h5 class="mb-0">Documents &amp; Settings</h5>
            </div>
            <span class="badge-level js-level-label">{{ level }}</span>
          </div>
          <div class="p-3">
            <form method="POST" enctype="multipart/form-data" action="{{ url_for('home') }}">
              <div class="mb-3">
                <label class="form-label">Upload documents</label>
                <input type="file" class="form-control" name="files" multiple>
                <div class="form-text" style="font-size: 0.75rem; color: var(--text-muted);">
                  PDF, PPTX, DOCX, XLSX, CSV, TXT, etc.
                </div>
              </div>

              <div class="mb-3">
                <label class="form-label">Education level</label>
                <select id="levelSelect" name="level" class="form-select">
                  {% for lvl in levels %}
                    <option value="{{ lvl }}" {% if lvl == level %}selected{% endif %}>{{ lvl }}</option>
                  {% endfor %}
                </select>
              </div>

              <button class="btn btn-primary w-100 mb-2" name="action" value="process">
                🔧 Process Documents &amp; Build Index
              </button>
            </form>

            {% if status %}
              <div class="alert alert-info py-2 px-3 mb-0 mt-2" style="font-size: 0.8rem;">
                {{ status }}
              </div>
            {% endif %}
          </div>
        </div>
      </div>

      <!-- RIGHT: Main content -->
      <div class="d-flex flex-column gap-3">
        <!-- Q&A -->
        <div class="card-inner p-3">
          <div class="d-flex justify-content-between align-items-center mb-2">
            <div>
              <div class="section-title mb-1">Chat</div>
              <h5 class="mb-0">Ask a Question</h5>
            </div>
            <span class="badge-level js-level-label">Level: {{ level }}</span>
          </div>
          <p class="text-muted mb-3" style="font-size: 0.8rem;">
            Ask anything about your uploaded material. Answers are grounded in your documents.
          </p>
          <form method="POST" action="{{ url_for('home') }}">
            <input type="hidden" name="level" value="{{ level }}" class="js-level-input">
            <div class="mb-3">
              <textarea
                class="form-control"
                name="question"
                rows="3"
                placeholder="e.g., Explain overfitting in simple terms.">{{ question }}</textarea>
            </div>
            <button class="btn btn-success w-100" name="action" value="ask">
              ✨ Get Answer
            </button>
          </form>

          {% if answer %}
            <div class="answer-block mt-3 p-3">
              <div class="d-flex justify-content-between align-items-center mb-2">
                <span style="font-size: 0.8rem; color: var(--text-muted);">Assistant</span>
              </div>
              <pre>{{ answer }}</pre>
            </div>
          {% endif %}
        </div>

        <!-- Summary -->
        <div class="card-inner p-3">
          <div class="d-flex justify-content-between align-items-center mb-2">
            <div>
              <div class="section-title mb-1">Summaries</div>
              <h5 class="mb-0">Summarize &amp; Download PDF</h5>
            </div>
            <span class="badge-level js-level-label">Level: {{ level }}</span>
          </div>
          <p class="text-muted mb-3" style="font-size: 0.8rem;">
            Generate a short, level-appropriate summary of any topic found in your documents.
          </p>
          <form method="POST" action="{{ url_for('home') }}">
            <input type="hidden" name="level" value="{{ level }}" class="js-level-input">
            <div class="mb-3">
              <input
                class="form-control"
                name="topic"
                placeholder="e.g., Backpropagation algorithm"
                value="{{ topic }}">
            </div>
            <button class="btn btn-warning w-100" name="action" value="summarize">
              📄 Generate Summary
            </button>
          </form>

          {% if summary %}
            <div class="answer-block mt-3 p-3">
              <div class="d-flex justify-content-between align-items-center mb-2">
                <span style="font-size: 0.8rem; color: var(--text-muted);">Summary</span>
              </div>
              <pre>{{ summary }}</pre>
              {% if pdf_ready %}
                <a href="{{ url_for('download_pdf') }}" class="btn btn-outline-light btn-sm mt-3">
                  ⬇️ Download Summary PDF
                </a>
              {% endif %}
            </div>
          {% endif %}
        </div>

        <div class="footer-note">
          AI Study Assistant · Flask · FAISS · SentenceTransformers · Groq
        </div>
      </div>
    </div>
  </div>

  <script>
    // Dark / light mode toggle
    const body = document.body;
    const toggleBtn = document.getElementById('modeToggle');

    function setMode(mode) {
      if (mode === 'light') {
        body.classList.add('light-mode');
        toggleBtn.textContent = '☀️ Light';
      } else {
        body.classList.remove('light-mode');
        toggleBtn.textContent = '🌙 Dark';
      }
    }

    let currentMode = 'dark';
    setMode(currentMode);

    toggleBtn.addEventListener('click', () => {
      currentMode = currentMode === 'dark' ? 'light' : 'dark';
      setMode(currentMode);
    });

    // Sync education level between sidebar select, badges, and hidden inputs
    const levelSelect = document.getElementById('levelSelect');
    const levelBadges = document.querySelectorAll('.js-level-label');
    const levelInputs = document.querySelectorAll('.js-level-input');

    function syncLevelUI(value) {
      levelBadges.forEach(badge => {
        // show "Level: X" on right, just "X" on left
        if (badge.closest('.sidebar-card')) {
          badge.textContent = value;
        } else {
          badge.textContent = 'Level: ' + value;
        }
      });
      levelInputs.forEach(input => {
        input.value = value;
      });
    }

    if (levelSelect) {
      // initial sync
      syncLevelUI(levelSelect.value);
      levelSelect.addEventListener('change', (e) => {
        syncLevelUI(e.target.value);
      });
    }
  </script>
</body>
</html>
"""


def save_uploaded_files(files):
    """
    Save uploaded FileStorage objects to temp files, return list of paths.
    """
    saved_paths = []
    tmp_dir = tempfile.gettempdir()
    for f in files:
        if not f.filename:
            continue
        dest_path = os.path.join(tmp_dir, f.filename)
        f.save(dest_path)
        saved_paths.append(dest_path)
    return saved_paths


@app.route("/", methods=["GET", "POST"])
def home():
    global LAST_SUMMARY_PDF

    status = ""
    answer = ""
    summary = ""
    question = ""
    topic = ""
    level = "Undergraduate"

    if request.method == "POST":
        action = request.form.get("action")
        level = request.form.get("level", "Undergraduate")

        # Process documents and build index
        if action == "process":
            files = request.files.getlist("files")
            file_paths = save_uploaded_files(files)
            status = process_files(file_paths)

        # Ask question
        if action == "ask":
            question = request.form.get("question", "")
            answer = answer_question(question, level)

        # Summarize topic
        if action == "summarize":
            topic = request.form.get("topic", "")
            summary = summarize_topic(topic, level)
            if not summary.startswith("❗"):
                LAST_SUMMARY_PDF = generate_pdf(summary, topic)

    pdf_ready = LAST_SUMMARY_PDF is not None

    return render_template_string(
        TEMPLATE,
        levels=EDUCATION_LEVELS,
        status=status,
        answer=answer,
        summary=summary,
        question=question,
        topic=topic,
        level=level,
        pdf_ready=pdf_ready,
    )


@app.route("/download_pdf")
def download_pdf():
    global LAST_SUMMARY_PDF
    if not LAST_SUMMARY_PDF or not os.path.exists(LAST_SUMMARY_PDF):
        return redirect(url_for("home"))
    return send_file(LAST_SUMMARY_PDF, as_attachment=True, download_name="summary.pdf")


if __name__ == "__main__":
    if not os.getenv("GROQ_API_KEY"):
        print("WARNING: GROQ_API_KEY is not set. Set it before running.")
    app.run(host="0.0.0.0", port=5000, debug=True)
