const API_BASE = "https://agromultiagent.onrender.com";
const $ = (selector) => document.querySelector(selector);
const views = ["overview", "reports"];
let allCases = [];
let selectedCaseId = null;

const escapeHTML = (value) => String(value ?? "—").replace(/[&<>"']/g, (char) => ({
  "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
}[char]));

const prettyDate = (value) => {
  if (!value) return "Date not recorded";
  const date = new Date(value);
  return Number.isNaN(date.getTime())
    ? String(value)
    : date.toLocaleString([], { dateStyle: "medium", timeStyle: "short" });
};

const statusLabel = (value) => ({
  treatment_blocked: "Needs local expert advice",
  evidence_insufficient: "Needs local expert advice",
  reassessment_required: "Needs another check",
  not_indicated: "No treatment suggested",
  healthy: "No disease found in this sample",
  completed: "Report ready"
}[String(value || "").toLowerCase()] || "Report ready");

async function requestOnce(path, options = {}) {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 100000);
  try {
    const response = await fetch(API_BASE + path, {
      ...options,
      headers: { Accept: "application/json", ...(options.headers || {}) },
      signal: controller.signal
    });
    const raw = await response.text();
    let data;
    try { data = raw ? JSON.parse(raw) : {}; }
    catch { throw new Error("The service sent an unreadable reply. Please try again."); }
    if (!response.ok) {
      const error = new Error(typeof data.detail === "string" ? data.detail : "Could not load the information. Please try again.");
      error.status = response.status;
      throw error;
    }
    return data;
  } catch (error) {
    if (error.name === "AbortError") throw new Error("The service took too long to respond. Please try again.");
    if (error instanceof TypeError) throw new Error("Could not connect. Please check your internet connection.");
    throw error;
  } finally {
    clearTimeout(timeout);
  }
}

async function request(path, attempts = 3) {
  let lastError;
  for (let attempt = 0; attempt < attempts; attempt += 1) {
    try {
      return await requestOnce(path);
    } catch (error) {
      lastError = error;
      if ((error.status && error.status < 500) || attempt === attempts - 1) break;
      await new Promise(resolve => setTimeout(resolve, 2000 * (attempt + 1)));
    }
  }
  throw lastError;
}

function showView(view) {
  if (!views.includes(view)) return;
  views.forEach(name => $("#" + name)?.classList.toggle("hidden", name !== view));
  document.querySelectorAll(".nav[data-view]").forEach(button => {
    const active = button.dataset.view === view;
    button.classList.toggle("active", active);
    button.setAttribute("aria-current", active ? "page" : "false");
  });
  $("#heading").textContent = view === "reports" ? "Your crop reports" : "Your crop health";
  if (view === "reports") loadAllCases();
}

document.querySelectorAll("[data-view]").forEach(button =>
  button.addEventListener("click", () => showView(button.dataset.view))
);
document.querySelectorAll("[data-open]").forEach(button =>
  button.addEventListener("click", () => showView(button.dataset.open))
);

function caseButton(item) {
  const active = item.id === selectedCaseId ? " selected" : "";
  return '<button class="case-row' + active + '" data-case-id="' + escapeHTML(item.id) + '">' +
    '<span class="case-crop">' + escapeHTML(item.crop || "Crop not identified") + '</span>' +
    '<strong>' + escapeHTML(item.disease || "Result not available") + '</strong>' +
    '<small>' + escapeHTML(prettyDate(item.created_at)) + '</small>' +
    '<span class="status">' + escapeHTML(statusLabel(item.status)) + '</span></button>';
}

async function loadAllCases() {
  const list = $("#reports-list");
  if (list) list.innerHTML = '<div class="empty">Loading crop reports…</div>';
  try {
    const collected = [];
    let offset = 0;
    while (true) {
      const page = await request("/cases?limit=100&offset=" + offset);
      const items = Array.isArray(page.items) ? page.items : [];
      collected.push(...items);
      if (!page.has_more || items.length === 0) break;
      offset += items.length;
    }
    allCases = collected;
    $("#report-count").textContent = allCases.length;
    renderCaseLists();
  } catch (error) {
    const message = '<div class="error">' + escapeHTML(error.message) + '</div>';
    if (list) list.innerHTML = message;
    $("#recent-reports").innerHTML = message;
  }
}

function renderCaseLists() {
  const query = ($("#report-search")?.value || "").trim().toLowerCase();
  const filtered = allCases.filter(item =>
    [item.crop, item.disease].join(" ").toLowerCase().includes(query)
  );
  $("#reports-list").innerHTML = filtered.length
    ? filtered.map(caseButton).join("")
    : '<div class="empty">No reports found. Try another crop or disease name.</div>';

  const recent = [...allCases].slice(0, 4);
  $("#recent-reports").innerHTML = recent.length
    ? recent.map(caseButton).join("")
    : '<div class="empty">There are no crop reports yet.</div>';
}

$("#report-search")?.addEventListener("input", renderCaseLists);
$("#reports-list")?.addEventListener("click", event => {
  const button = event.target.closest("[data-case-id]");
  if (button) openCase(button.dataset.caseId);
});
$("#recent-reports")?.addEventListener("click", event => {
  const button = event.target.closest("[data-case-id]");
  if (button) {
    showView("reports");
    openCase(button.dataset.caseId);
  }
});

async function openCase(caseId) {
  selectedCaseId = caseId;
  renderCaseLists();
  const detail = $("#report-detail");
  detail.innerHTML = '<div class="empty">Opening report…</div>';
  try {
    const item = await request("/cases/" + encodeURIComponent(caseId));
    renderCaseDetail(item);
  } catch (error) {
    detail.innerHTML = '<div class="error">' + escapeHTML(error.message) + '</div>';
  }
}

function renderCaseDetail(item) {
  const report = item.report || {};
  const diagnosis = report.diagnosis || {};
  const evidence = report.evidence || {};
  const treatment = report.treatment || {};
  const disease = diagnosis.disease || item.disease || "Result not available";
  const crop = diagnosis.crop || item.crop || "Crop not identified";
  const severity = diagnosis.severity_assessment || { level: "unknown", affected_area_percent: null };
  const severityLevel = ["low", "moderate", "high"].includes(String(severity.level).toLowerCase()) ? String(severity.level).toLowerCase() : "unknown";
  const severityText = severityLevel === "unknown" ? "Not estimated" : severityLevel[0].toUpperCase() + severityLevel.slice(1);
  const severityPercent = severity.affected_area_percent !== null && severity.affected_area_percent !== undefined && Number.isFinite(Number(severity.affected_area_percent)) ? Number(severity.affected_area_percent).toFixed(1) + "% estimated affected leaf area" : "Insufficient visual evidence";
  const severityVerification = severity.validated === true
    ? "Validation: validated"
    : severity.status === "estimated"
      ? "Validation: not validated — experimental estimate only"
      : severity.status === "not_estimated"
        ? "Validation: not validated — no estimate was produced"
        : "Validation: unavailable — this report has no verified severity result";
  const isHealthy = String(disease).toLowerCase().includes("healthy");
  const treatmentStatus = String(treatment.status || treatment.treatment_status || treatment.plan?.status || "").toLowerCase();
  const isBlocked = treatmentStatus.includes("blocked") || Boolean(treatment.reason);
  const treatmentMessage = isHealthy
    ? "No treatment is suggested for this result. If you still notice a problem, speak to a local agriculture officer."
    : isBlocked
      ? "AgroMind has not approved a treatment for this report. Please speak to a local agriculture officer before using any spray or medicine."
      : "Please confirm the right treatment with a local agriculture officer before applying anything.";

  const sources = (evidence.sources || []).filter(source =>
    source && source.matches_predicted_crop_and_disease === true && /^https?:\/\//i.test(source.url || "")
  );
  const sourceLinks = sources.length
    ? '<section class="report-section"><h3>More information</h3><ul class="source-list">' +
      sources.map(source => '<li><a href="' + escapeHTML(source.url) +
        '" target="_blank" rel="noopener noreferrer">' + escapeHTML(source.title || "Read crop information") +
        '</a></li>').join("") + '</ul></section>'
    : "";

  const imageUrl = API_BASE + "/cases/" + encodeURIComponent(item.id) + "/image";
  $("#report-detail").innerHTML =
    '<div class="detail-head"><div><span class="eyebrow">CROP REPORT</span><h2>' +
    escapeHTML(crop + " · " + disease) + '</h2><p>' +
    escapeHTML(prettyDate(item.created_at)) + '</p></div></div>' +
    '<div class="severity-panel"><span class="severity-label">Experimental visual severity</span><strong class="severity-pill severity-' + escapeHTML(severityLevel) + '">' + escapeHTML(severityText) + '</strong><p>' + escapeHTML(severityPercent) + '</p><p class="helper"><strong>' + escapeHTML(severityVerification) + '</strong></p><small>' + escapeHTML(severity.note || "Experimental segmentation estimate only. Not validated and not used to decide treatment.") + ' This estimate is not validated and is not used to decide treatment.</small></div>' +
    '<figure class="sample-image"><img src="' + escapeHTML(imageUrl) + '" alt="Sample crop image used for this report" loading="lazy" onerror="this.closest(\'figure\').remove()"><figcaption>Sample image used for this report</figcaption></figure>' +
    '<section class="report-section"><h3>What AgroMind found</h3><p>' +
    escapeHTML("The system identified " + disease.replaceAll("_", " ") + " in a sample image of " + crop + ".") +
    '</p><p class="helper">This is a computer result, not a confirmed diagnosis of your plant.</p></section>' +
    '<section class="report-section"><h3>What should you do?</h3><p>' +
    escapeHTML(treatmentMessage) + '</p></section>' +
    sourceLinks;
}

$("#reload-reports")?.addEventListener("click", loadAllCases);

request("/health").then(() => {
  $("#api-status").textContent = "Connected";
  $("#api-status").className = "online";
  loadAllCases();
}).catch(error => {
  $("#api-status").textContent = "Not connected";
  $("#api-status").className = "offline";
  $("#api-status").title = error.message;
  $("#recent-reports").innerHTML = '<div class="error">' + escapeHTML(error.message) + '</div>';
});
