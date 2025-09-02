// ✅ Backend endpoint
const API_URL = "http://127.0.0.1:8000/analyze";

// Form elements
const form = document.getElementById("analyze-form");
const resumeFileInput = document.getElementById("resume-file");
const jdInput = document.getElementById("jd-text");
const statusMessage = document.getElementById("status-message");
const scoreText = document.getElementById("score-text");
const ringProgress = document.getElementById("ring-progress");
const progressBar = document.getElementById("score-bar-fill");
const suggestionsSection = document.getElementById("suggestions-section");
const suggestionsList = document.getElementById("suggestions-list");
const resumeBody = document.getElementById("resume-body");
const jdPreview = document.getElementById("jd-preview");

form.addEventListener("submit", async (e) => {
  e.preventDefault();

  const resumeFile = resumeFileInput.files[0];
  const jdText = jdInput.value.trim();

  if (!resumeFile || !jdText) {
    alert("Please upload a resume and paste a job description.");
    return;
  }

  const fd = new FormData();
  fd.append("resume", resumeFile);
  fd.append("jd_text", jdText);

  statusMessage.textContent = "Analyzing...";
  suggestionsSection.style.display = "none";

  try {
    const resp = await fetch(API_URL, { method: "POST", body: fd });
    if (!resp.ok) throw new Error(`HTTP error! ${resp.status}`);
    const data = await resp.json();
    renderResult(data, resumeFile, jdText);
  } catch (err) {
    console.error(err);
    statusMessage.textContent = "❌ Something went wrong. Check the backend console.";
  }
});

function renderResult(data, resumeFile, jdText) {
  const score = Math.round(data.score);

  // ✅ Animate score ring
  const radius = 48;
  const circumference = 2 * Math.PI * radius;
  ringProgress.style.strokeDasharray = `${circumference} ${circumference}`;
  let progress = 0;
  const interval = setInterval(() => {
    if (progress >= score) {
      clearInterval(interval);
    } else {
      progress++;
      scoreText.textContent = `${progress}%`;
      const offset = circumference - (circumference * progress) / 100;
      ringProgress.style.strokeDashoffset = offset;
      progressBar.style.width = `${progress}%`;
    }
  }, 15);

  // ✅ ATS message
  if (score >= 70) {
    statusMessage.textContent = "✅ You can pass the ATS!";
    statusMessage.style.color = "lightgreen";
  } else {
    statusMessage.textContent = "❌ Needs Improvement!";
    statusMessage.style.color = "tomato";
    suggestionsSection.style.display = "block";
    suggestionsList.innerHTML = data.suggestions.map(s => `<li>${s}</li>`).join("");
  }

  // ✅ Resume preview (plain text)
  const reader = new FileReader();
  reader.onload = () => {
    resumeBody.innerHTML = `<pre>${reader.result}</pre>`;
  };
  reader.readAsText(resumeFile);

  // ✅ JD Preview side-by-side
  jdPreview.innerHTML = `<pre>${jdText}</pre>`;

  // ✅ Skills and Keywords summary
  const skillSummary = `
    <h4>Matched Skills:</h4><p>${data.matched_skills.join(", ") || "None"}</p>
    <h4>Missing Skills:</h4><p>${data.missing_skills.join(", ") || "None"}</p>
    <h4>Top JD Keywords:</h4><p>${data.jd_top_keywords.join(", ")}</p>
  `;
  resumeBody.innerHTML += skillSummary;

  // ✅ Meta info
  resumeBody.innerHTML += `<small>
    Resume: ${data.meta.resume_filename} (${data.meta.resume_kind}) · 
    Resume tokens: ${data.meta.resume_tokens} · JD tokens: ${data.meta.jd_tokens}
  </small>`;
}
