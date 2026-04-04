const API_BASE = window.API_BASE || "http://127.0.0.1:8000";
const ANALYZE_URL = `${API_BASE}/analyze`;
const TRAIN_URL = `${API_BASE}/train-example`;

const form = document.getElementById("analyze-form");
const resumeFileInput = document.getElementById("resume-file");
const jdInput = document.getElementById("jd-text");

const statusMessage = document.getElementById("status-message");
const scoreText = document.getElementById("score-text");
const scoreRing = document.getElementById("score-ring");
const scoreBand = document.getElementById("score-band");
const summaryText = document.getElementById("summary-text");
const progressBar = document.getElementById("score-bar-fill");

const matchedSkillsEl = document.getElementById("matched-skills");
const missingSkillsEl = document.getElementById("missing-skills");
const suggestionsList = document.getElementById("suggestions-list");
const planList = document.getElementById("plan-list");
const resumePreview = document.getElementById("resume-preview");
const jdPreview = document.getElementById("jd-preview");

const targetScoreInput = document.getElementById("target-score");
const targetScoreValue = document.getElementById("target-score-value");
const trainButton = document.getElementById("train-button");
const trainStatus = document.getElementById("train-status");
const trainedCount = document.getElementById("trained-count");

let lastAnalysisPayload = null;

function setStatus(el, text, type) {
  el.textContent = text;
  el.className = `status ${type}`;
}

function renderChips(container, items, variant) {
  if (!items || !items.length) {
    container.innerHTML = `<span class="chip ${variant}">None</span>`;
    return;
  }
  container.innerHTML = items
    .map((item) => `<span class="chip ${variant}">${item}</span>`)
    .join("");
}

function renderList(container, items, fallbackText) {
  if (!items || !items.length) {
    container.innerHTML = `<li>${fallbackText}</li>`;
    return;
  }
  container.innerHTML = items.map((item) => `<li>${item}</li>`).join("");
}

function scoreLabel(score) {
  if (score >= 80) return "Strong match";
  if (score >= 65) return "Competitive";
  if (score >= 45) return "Borderline";
  return "Needs significant improvement";
}

function animateScore(finalScore) {
  const target = Math.max(0, Math.min(100, Math.round(finalScore)));
  const start = Number(scoreText.textContent.replace("%", "")) || 0;
  const step = target >= start ? 1 : -1;
  let current = start;

  const timer = setInterval(() => {
    if (current === target) {
      clearInterval(timer);
      return;
    }
    current += step;
    scoreText.textContent = `${current}%`;
    scoreRing.style.setProperty("--score", String(current));
    progressBar.style.width = `${current}%`;
  }, 10);
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();

  const resumeFile = resumeFileInput.files[0];
  const jdText = jdInput.value.trim();

  if (!resumeFile || !jdText) {
    setStatus(statusMessage, "Please upload a resume and paste a job description.", "error");
    return;
  }

  const fd = new FormData();
  fd.append("resume", resumeFile);
  fd.append("jd_text", jdText);

  setStatus(statusMessage, "Analyzing resume against the job description...", "loading");

  try {
    const response = await fetch(ANALYZE_URL, { method: "POST", body: fd });
    if (!response.ok) {
      throw new Error(`Analyze request failed (${response.status})`);
    }

    const data = await response.json();
    const score = Number(data.score || 0);

    animateScore(score);
    scoreBand.textContent = scoreLabel(score);
    summaryText.textContent = data.summary || "Analysis completed.";

    renderChips(matchedSkillsEl, data.matched_skills, "good");
    renderChips(missingSkillsEl, data.missing_skills, "warn");
    renderList(suggestionsList, data.suggestions, "No suggestions generated.");
    renderList(planList, data.improvement_plan, "No plan available.");

    resumePreview.textContent = (data.meta && data.meta.resume_excerpt) || "Resume preview unavailable.";
    jdPreview.textContent = jdText;
    trainedCount.textContent = `Trained samples: ${(data.meta && data.meta.trained_samples) || 0}`;

    lastAnalysisPayload = {
      features: data.features || null,
      observed_score: score,
      resume_text: (data.meta && data.meta.resume_excerpt) || "",
      jd_text: jdText,
    };

    setStatus(statusMessage, "Analysis complete. Review suggestions and train the model if needed.", "ok");
  } catch (error) {
    console.error(error);
    setStatus(statusMessage, "Could not analyze. Confirm backend is running on port 8000.", "error");
  }
});

targetScoreInput.addEventListener("input", () => {
  targetScoreValue.textContent = targetScoreInput.value;
});

trainButton.addEventListener("click", async () => {
  if (
    !lastAnalysisPayload ||
    (!lastAnalysisPayload.features &&
      (!lastAnalysisPayload.resume_text || !lastAnalysisPayload.jd_text))
  ) {
    setStatus(trainStatus, "Run an analysis first so we can save a training sample.", "error");
    return;
  }

  setStatus(trainStatus, "Saving training sample and recalibrating model...", "loading");

  try {
    const response = await fetch(TRAIN_URL, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        ...lastAnalysisPayload,
        target_score: Number(targetScoreInput.value),
      }),
    });

    if (!response.ok) {
      throw new Error(`Train request failed (${response.status})`);
    }

    const result = await response.json();
    trainedCount.textContent = `Trained samples: ${result.trained_samples || 0}`;
    setStatus(trainStatus, result.message || "Training sample saved.", "ok");
  } catch (error) {
    console.error(error);
    setStatus(trainStatus, "Failed to save sample. Check backend logs.", "error");
  }
});
