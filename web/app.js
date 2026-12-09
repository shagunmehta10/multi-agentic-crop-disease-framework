const API_BASE = "https://agromultiagent.onrender.com";
const $ = (selector) => document.querySelector(selector);
const views = ["overview", "datasets", "analysis", "reports"];
let allCases = [];
let selectedCaseId = null;
let busy = false;
let resumeOffset = Number(sessionStorage.getItem("agromind_dataset_resume_offset") || "0");

const escapeHTML = (value) => String(value ?? "—").replace(/[&<>"']/g, (char) => ({
  "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
}[char]));
const label = (value) => String(value || "Not available").replaceAll("_", " ");
const prettyDate = (value) => {
  if (!value) return "Date not recorded";
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? String(value) : date.toLocaleString([], {dateStyle:"medium", timeStyle:"short"});
};
const trendLabel = (value) => ({
  improving:"Getting better", stable:"No change", worsening:"Getting worse", uncertain:"Not sure",
  not_indicated:"No treatment needed", treatment_blocked:"Treatment not approved", awaiting_follow_up:"Waiting for update",
  reassessment_required:"Needs expert review", follow_up_recorded:"Update saved"
}[value] || label(value));

async function request(path, options = {}) {
  const { timeoutMs = 45000, ...fetchOptions } = options;
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const response = await fetch(API_BASE + path, {
      ...fetchOptions,
      headers: { Accept:"application/json", ...(fetchOptions.headers || {}) },
      signal: controller.signal
    });
    const raw = await response.text();
    let data;
    try { data = raw ? JSON.parse(raw) : {}; }
    catch { throw new Error("The server sent an unreadable reply. Please try again."); }
    if (!response.ok) throw new Error(typeof data.detail === "string" ? data.detail : "Request failed (" + response.status + ").");
    return data;
  } catch (error) {
    if (error.name === "AbortError") throw new Error("The server took too long. Please try again.");
    if (error instanceof TypeError) throw new Error("Internet connection could not reach AgroMind. Check your connection and try again.");
    throw error;
  } finally { clearTimeout(timeout); }
}

function showView(view) {
  if (!views.includes(view)) return;
  views.forEach((name) => $("#" + name)?.classList.toggle("hidden", name !== view));
  document.querySelectorAll(".nav[data-view]").forEach((button) => {
    const active = button.dataset.view === view;
    button.classList.toggle("active", active);
    button.setAttribute("aria-current", active ? "page" : "false");
  });
  $("#heading").textContent = ({
    overview:"Your crop health home",
    datasets:"Where the information comes from",
    analysis:"Check the saved crop images",
    reports:"All crop reports and updates"
  })[view];
  if (view === "datasets") loadRegistry();
  if (view === "reports") loadAllCases();
}
document.querySelectorAll("[data-view]").forEach(button => button.addEventListener("click", () => showView(button.dataset.view)));
document.querySelectorAll("[data-open]").forEach(button => button.addEventListener("click", () => showView(button.dataset.open)));

function renderDataset(dataset) {
  const roles = Array.isArray(dataset.role) ? dataset.role : [];
  const tags = (dataset.modalities || []).map(item => '<span class="tag">' + escapeHTML(label(item)) + "</span>").join("");
  const link = /^https?:\/\//i.test(dataset.url || "") ? '<a href="' + escapeHTML(dataset.url) + '" target="_blank" rel="noopener noreferrer">Open source</a>' : "";
  return '<article class="record"><div><strong>' + escapeHTML(dataset.name) + '</strong><small>' +
    escapeHTML(dataset.publisher || "Publisher not confirmed") + '</small><p>' + escapeHTML(roles.join(" · ")) +
    '</p><div class="tags">' + tags + '</div><small>Coverage: ' +
    escapeHTML(dataset.coverage?.reported_crops ?? "Not verified") + ' crops · ' +
    escapeHTML(dataset.coverage?.reported_classes ?? "—") + ' classes</small><br>' + link +
    '</div><span class="status">' + escapeHTML(label(dataset.status)) + "</span></article>";
}
async function loadRegistry() {
  const node = $("#dataset-list");
  node.innerHTML = '<div class="empty">Loading information sources…</div>';
  try {
    const data = await request("/datasets/registry");
    node.innerHTML = (data.datasets || []).map(renderDataset).join("") || '<div class="empty">No sources are listed yet.</div>';
  } catch (error) { node.innerHTML = '<div class="error">' + escapeHTML(error.message) + "</div>"; }
}

async function loadOverview() {
  try {
    const [workflow, catalog, cases] = await Promise.all([
      request("/workflow/status"), request("/datasets"), request("/cases?limit=100&offset=0")
    ]);
    $("#file-count").textContent = catalog.total_files ?? 0;
    $("#usable-count").textContent = workflow.dataset_images_available ?? 0;
    $("#case-count").textContent = cases.items?.length ?? 0;
    $("#api-status").textContent = "Service connected";
    $("#api-status").className = "online";
  } catch (error) {
    $("#api-status").textContent = "Connection issue";
    $("#api-status").className = "offline";
    $("#api-status").title = error.message;
  }
}

async function loadAllCases() {
  const list = $("#reports-list");
  list.innerHTML = '<div class="empty">Loading all saved crop reports…</div>';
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
    renderCaseList();
    $("#report-count").textContent = allCases.length;
  } catch (error) {
    list.innerHTML = '<div class="error">' + escapeHTML(error.message) + "</div>";
  }
}
function renderCaseList() {
  const query = ($("#report-search").value || "").trim().toLowerCase();
  const filter = $("#report-filter").value;
  const filtered = allCases.filter(item => {
    const haystack = [item.crop, item.disease, item.id, item.status].join(" ").toLowerCase();
    const matchesQuery = !query || haystack.includes(query);
    const matchesFilter = filter === "all" || (filter === "needs-update" && ["awaiting_follow_up","reassessment_required"].includes(item.status)) ||
      (filter === "healthy" && String(item.disease || "").toLowerCase().includes("healthy")) ||
      (filter === "review" && ["treatment_blocked","evidence_insufficient","reassessment_required"].includes(item.status));
    return matchesQuery && matchesFilter;
  });
  $("#reports-list").innerHTML = filtered.length ? filtered.map(item => {
    const active = item.id === selectedCaseId ? " selected" : "";
    return '<button class="case-row' + active + '" data-case-id="' + escapeHTML(item.id) + '">' +
      '<span class="case-crop">' + escapeHTML(item.crop || "Crop not identified") + '</span>' +
      '<strong>' + escapeHTML(item.disease || "Prediction unavailable") + '</strong>' +
      '<small>' + escapeHTML(prettyDate(item.created_at)) + '</small>' +
      '<span class="status">' + escapeHTML(trendLabel(item.status)) + '</span></button>';
  }).join("") : '<div class="empty">No reports match this search. Try another crop name or filter.</div>';
}
$("#report-search")?.addEventListener("input", renderCaseList);
$("#report-filter")?.addEventListener("change", renderCaseList);
$("#reports-list")?.addEventListener("click", event => {
  const button = event.target.closest("[data-case-id]");
  if (button) openCase(button.dataset.caseId);
});

async function openCase(caseId) {
  selectedCaseId = caseId;
  renderCaseList();
  const detail = $("#report-detail");
  detail.innerHTML = '<div class="empty">Opening this crop report…</div>';
  try {
    const item = await request("/cases/" + encodeURIComponent(caseId));
    renderCaseDetail(item);
  } catch (error) { detail.innerHTML = '<div class="error">' + escapeHTML(error.message) + "</div>"; }
}
function renderCaseDetail(item) {
  const detail = $("#report-detail");
  const report = item.report || {};
  const diagnosis = report.diagnosis || {};
  const evidence = report.evidence || {};
  const treatment = report.treatment || {};
  const feedback = item.feedback || [];
  const sources = (evidence.sources || []).filter(s => s && /^https?:\/\//i.test(s.url || ""));
  const sourceHTML = sources.length ? sources.map(source =>
    '<li><a href="' + escapeHTML(source.url) + '" target="_blank" rel="noopener noreferrer">' + escapeHTML(source.title) +
    '</a><small>' + escapeHTML(source.publisher || "Publisher not listed") + ' · ' +
    escapeHTML(label(source.review_status)) + ' · Treatment permission: ' +
    (source.treatment_authorized_by_record ? "Yes" : "No") + '</small></li>').join("") :
    '<li>No matching reference is attached to this report yet.</li>';
  const historyHTML = feedback.length ? feedback.map(entry =>
    '<li><b>' + escapeHTML(prettyDate(entry.observed_on)) + ' — ' + escapeHTML(trendLabel(entry.reported_trend)) +
    '</b><span>' + escapeHTML(entry.notes || "No extra notes") + '</span></li>').join("") :
    '<li>No farmer updates have been saved for this case.</li>';
  const isHealthy = String(diagnosis.disease || "").toLowerCase().includes("healthy");
  const treatmentText = isHealthy ? "No treatment is indicated by this healthy-class prediction." :
    (treatment.reason || (treatment.status === "treatment_blocked" ? "Treatment is blocked until a verified source is approved." : "Follow local agricultural expert advice."));
  detail.innerHTML = '<div class="detail-head"><div><span class="eyebrow">CROP REPORT</span><h2>' +
    escapeHTML([diagnosis.crop || item.crop, diagnosis.disease || item.disease].filter(Boolean).join(" · ")) +
    '</h2><p>Report created ' + escapeHTML(prettyDate(item.created_at)) + '</p></div><span class="status">' +
    escapeHTML(trendLabel(item.status)) + '</span></div>' +
    '<div class="detail-grid"><article class="info-tile"><small>Evidence check</small><b>' + escapeHTML(label(evidence.status)) +
    '</b></article><article class="info-tile"><small>Treatment safety</small><b>' +
    escapeHTML(trendLabel(treatment.status || "not checked")) + '</b></article><article class="info-tile"><small>Farmer updates</small><b>' +
    feedback.length + '</b></article></div>' +
    '<section class="report-section"><h3>What AgroMind found</h3><p>' +
    escapeHTML(diagnosis.interpretation || "This is a research model prediction, not a confirmed diagnosis.") +
    '</p><p class="helper">Model score: ' + escapeHTML(diagnosis.confidence ?? "Not available") +
    ' · This score is not a disease probability.</p></section>' +
    '<section class="report-section"><h3>Evidence and references</h3><ul class="source-list">' + sourceHTML + '</ul></section>' +
    '<section class="report-section"><h3>Treatment safety</h3><p>' + escapeHTML(treatmentText) +
    '</p><p class="helper">AgroMind does not issue pesticide doses or spray schedules. Ask a local agriculture officer before acting.</p></section>' +
    '<section class="report-section"><h3>Farmer update history</h3><ol class="feedback-history">' + historyHTML + '</ol></section>' +
    '<section class="feedback-box"><h3>How is this plant today?</h3><p>Record what you observe. If the plant is getting worse or you are unsure, AgroMind will recheck the evidence and mark the case for expert review.</p>' +
    '<form id="feedback-form" data-case-id="' + escapeHTML(item.id) + '">' +
    '<label>Observation date<input type="date" name="observed_on" required></label>' +
    '<label>What changed? <select name="reported_trend" required><option value="improving">It is getting better</option><option value="stable">No change</option><option value="worsening">It is getting worse</option><option value="uncertain">I am not sure</option></select></label>' +
    '<label>Anything else? (optional)<textarea name="notes" rows="3" maxlength="1000" placeholder="Describe what you noticed"></textarea></label>' +
    '<button class="primary" type="submit">Save plant update</button><p class="helper">Updates are saved with this report. They are farmer-reported, not automatic image comparisons.</p></form><div id="feedback-result" aria-live="polite"></div></section>';
  const dateInput = $("#feedback-form input[name=observed_on]");
  const latest = feedback.reduce((maxDate, entry) =>
    !maxDate || entry.observed_on > maxDate ? entry.observed_on : maxDate, "");
  const baseline = latest || (item.report?.observation?.observation_date || item.created_at?.slice(0,10));
  if (baseline) {
    const firstAllowedDate = new Date(baseline + "T00:00:00Z");
    firstAllowedDate.setUTCDate(firstAllowedDate.getUTCDate() + 1);
    dateInput.min = firstAllowedDate.toISOString().slice(0,10);
  }
  $("#feedback-form").addEventListener("submit", submitFeedback);
}
async function submitFeedback(event) {
  event.preventDefault();
  const form = event.currentTarget;
  const button = form.querySelector("button");
  const result = $("#feedback-result");
  button.disabled = true;
  button.textContent = "Saving update…";
  const payload = Object.fromEntries(new FormData(form).entries());
  try {
    const saved = await request("/cases/" + encodeURIComponent(form.dataset.caseId) + "/feedback", {
      method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(payload)
    });
    result.innerHTML = '<p class="success">Your update has been saved to this crop report.</p>' +
      (saved.feedback_reassessment ? '<p class="helper">' + escapeHTML(saved.feedback_reassessment.message) + '</p>' : "");
    await loadAllCases();
    await openCase(form.dataset.caseId);
    await loadOverview();
  } catch (error) {
    result.innerHTML = '<p class="error">' + escapeHTML(error.message) + "</p>";
  } finally {
    button.disabled = false;
    button.textContent = "Save plant update";
  }
}

function renderRunSummary(results, total, offset, status) {
  const node = $("#analysis-result");
  const statusMessage = status === "already_processed"
    ? "All images in the approved folder already have saved reports. No duplicate reports were created."
    : status === "no_images_found"
      ? "No image files were found in the approved folder. Check dataset provisioning and model configuration."
      : "";
  const cards = results.map(item => {
    const diagnosis = item.diagnosis || {};
    const safeSources = (item.evidence_sources || []).filter(s => s && s.matches_predicted_crop_and_disease);
    return '<article class="run-card"><b>' + escapeHTML([diagnosis.crop, diagnosis.disease].filter(Boolean).join(" · ") || "Prediction needs review") +
      '</b><small>Case ' + escapeHTML(item.case_id) + '</small><div class="tags"><span class="tag">Evidence: ' +
      escapeHTML(label(item.evidence_status)) + '</span><span class="tag">Treatment: ' +
      escapeHTML(trendLabel(item.treatment_status)) + '</span><span class="tag">Monitoring: ' +
      escapeHTML(trendLabel(item.monitoring_status)) + '</span></div>' +
      '<p>' + safeSources.length + ' matching reference(s) found. Open the report to read the details.</p>' +
      '<button class="text-button" data-open-case="' + escapeHTML(item.case_id) + '">Open crop report</button></article>';
  }).join("");
  node.innerHTML = '<div class="run-progress"><b>' + results.length + ' new image report(s) created</b><span>' +
    (total ? 'Dataset progress: ' + Math.min(offset,total) + ' of ' + total + ' images' : 'Dataset scan complete') +
    '</span><div class="progress-track"><i style="width:' + (total ? Math.min(100, offset/total*100) : 100) + '%"></i></div></div>' +
    (status ? '<p class="helper">' + escapeHTML(label(status)) + '</p>' : '') +
    (statusMessage ? '<p class="helper">' + escapeHTML(statusMessage) + '</p>' : '') +
    (cards || '<div class="empty">No new reports were created in this batch.</div>') +
    '<button class="primary" id="view-all-reports">View all crop reports</button>';
  $("#view-all-reports").addEventListener("click", () => showView("reports"));
  node.querySelectorAll("[data-open-case]").forEach(button => button.addEventListener("click", async () => {
    showView("reports"); await loadAllCases(); await openCase(button.dataset.openCase);
  }));
  node.classList.remove("hidden");
}

const runButton = $("#run-analysis");
runButton?.addEventListener("click", async () => {
  if (busy) return;
  busy = true;
  runButton.disabled = true;
  const status = $("#run-status");
  const node = $("#analysis-result");
  node.classList.remove("hidden");
  const results = [];
  let offset = 0;
  let total = 0;
  let finalStatus = "running";
  runButton.textContent = "Checking images…";
  try {
    const readiness = await request("/workflow/status");
    total = Number(readiness.dataset_images_available || 0);
    const newImagesAvailable = Number(readiness.dataset_new_images_available ?? total);
    if (total > 0 && newImagesAvailable === 0) {
      finalStatus = "already_processed";
      offset = total;
      renderRunSummary(results, total, offset, finalStatus);
      status.textContent = "All available images already have saved reports. No duplicate reports were created.";
      await loadAllCases();
      await loadOverview();
      return;
    }
    if (offset > total) offset = 0;
    let first = true;
    while (first || offset < total) {
      first = false;
      status.textContent = total ? 'Checking images ' + (offset + 1) + ' to ' + Math.min(offset + 5,total) + ' of ' + total : "Preparing the approved sample and checking it…";
      const batch = await request("/workflow/run?limit=5&offset=" + offset, {method:"POST", timeoutMs:240000});
      results.push(...(batch.results || []));
      finalStatus = batch.status;
      total = Number(batch.total_images_available ?? total);
      offset = Number(batch.next_offset ?? (offset + Number(batch.images_processed || 0)));
      resumeOffset = offset;
      sessionStorage.setItem("agromind_dataset_resume_offset", String(resumeOffset));
      renderRunSummary(results, total, offset, finalStatus);
      if (!batch.has_more || Number(batch.images_processed || 0) === 0) break;
      if (batch.memory_guard_triggered) {
        finalStatus = "Paused to protect server memory. Press Run again to continue from the next unprocessed image.";
        break;
      }
    }
    if (offset >= total && total > 0 && finalStatus === "completed") {
      resumeOffset = 0;
      sessionStorage.removeItem("agromind_dataset_resume_offset");
      status.textContent = "All available images have been checked.";
    } else {
      status.textContent = finalStatus === "completed"
        ? "This batch is complete. Press the button again to continue from image " + (offset + 1) + "."
        : label(finalStatus);
    }
    await loadAllCases();
    await loadOverview();
  } catch (error) {
    node.innerHTML = '<div class="error">' + escapeHTML(error.message) + '</div>';
    node.classList.remove("hidden");
  } finally {
    busy = false;
    runButton.disabled = false;
    runButton.textContent = "Check all available images";
  }
});
$("#refresh-datasets")?.addEventListener("click", loadRegistry);
$("#reload-reports")?.addEventListener("click", loadAllCases);
request("/health").then(() => loadOverview()).catch(error => {
  $("#api-status").textContent = "Connection issue";
  $("#api-status").title = error.message;
});
