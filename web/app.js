const API_BASE = "https://agromultiagent.onrender.com";
const $ = (selector) => document.querySelector(selector);
const views = ["overview", "datasets", "analysis"];
let requestController = null;

const escapeHTML = (value) => String(value ?? "—").replace(/[&<>"']/g, (char) => ({
  "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
}[char]));

const statusLabel = (value) => String(value || "—").replaceAll("_", " ");

async function request(path, options = {}) {
  const { timeoutMs = 30000, ...fetchOptions } = options;
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const response = await fetch(API_BASE + path, {
      ...fetchOptions,
      headers: { Accept: "application/json", ...(fetchOptions.headers || {}) },
      signal: controller.signal
    });
    const raw = await response.text();
    let data;
    try { data = raw ? JSON.parse(raw) : {}; }
    catch { throw new Error("The server returned an unreadable response. Please refresh and try again."); }
    if (!response.ok) {
      const detail = typeof data.detail === "string" ? data.detail : "Request failed (" + response.status + ").";
      throw new Error(detail);
    }
    return data;
  } catch (error) {
    if (error.name === "AbortError") throw new Error("The server took too long to respond. Please try again.");
    if (error instanceof TypeError) throw new Error("Could not connect to the API. Check your connection and try again.");
    throw error;
  } finally {
    clearTimeout(timeout);
  }
}

function showView(view) {
  if (!views.includes(view)) return;
  views.forEach((name) => {
    const section = $("#" + name);
    if (section) section.classList.toggle("hidden", name !== view);
  });
  document.querySelectorAll(".nav[data-view]").forEach((button) => {
    const active = button.dataset.view === view;
    button.classList.toggle("active", active);
    button.setAttribute("aria-current", active ? "page" : "false");
  });
  const heading = $("#heading");
  if (heading) heading.textContent = ({
    overview: "A clearer view of crop health.",
    datasets: "Dataset catalogue",
    analysis: "Run automated analysis"
  })[view];
  if (view === "datasets") loadRegistry();
}

document.querySelectorAll("[data-view]").forEach((button) => {
  button.addEventListener("click", () => showView(button.dataset.view));
});
document.querySelectorAll("[data-open]").forEach((button) => {
  button.addEventListener("click", () => showView(button.dataset.open));
});

function renderDataset(dataset) {
  const coverage = dataset.coverage || {};
  const modalities = Array.isArray(dataset.modalities) ? dataset.modalities : [];
  const roles = Array.isArray(dataset.role) ? dataset.role : [];
  const tags = modalities.map((item) => '<span class="tag">' + escapeHTML(item.replaceAll("_", " ")) + "</span>").join("");
  const sourceLink = /^https?:\/\//i.test(dataset.url || "")
    ? '<a href="' + escapeHTML(dataset.url) + '" target="_blank" rel="noopener noreferrer">Open source ↗</a>'
    : "";
  const count = coverage.reported_images ?? coverage.reported_records ?? coverage.catalogue_reported_records ?? "Not reported";
  return '<article class="record dataset-record"><div><strong>' + escapeHTML(dataset.name) +
    '</strong><small>' + escapeHTML(dataset.publisher || "Publisher not confirmed") +
    '</small><p>' + escapeHTML(roles.join(" · ")) + '</p><div class="tags">' + tags +
    '</div><small>Coverage: ' + escapeHTML(coverage.reported_crops ?? "Not verified") +
    ' crops · ' + escapeHTML(coverage.reported_classes ?? "—") + ' classes · ' +
    escapeHTML(count) + ' images / records</small><br>' + sourceLink +
    '</div><span class="status">' + escapeHTML(statusLabel(dataset.status)) + "</span></article>";
}

async function loadRegistry() {
  const container = $("#dataset-list");
  if (!container) return;
  container.innerHTML = '<div class="empty">Loading the dataset register…</div>';
  try {
    const response = await request("/datasets/registry");
    const datasets = Array.isArray(response.datasets) ? response.datasets : [];
    container.innerHTML = datasets.length
      ? datasets.map(renderDataset).join("")
      : '<div class="empty">No datasets are registered yet.</div>';
  } catch (error) {
    container.innerHTML = '<div class="error">' + escapeHTML(error.message) + '</div>';
  }
}

async function loadOverview() {
  const apiStatus = $("#api-status");
  try {
    const [workflow, catalog] = await Promise.all([
      request("/workflow/status"),
      request("/datasets")
    ]);
    $("#file-count").textContent = catalog.total_files ?? 0;
    $("#usable-count").textContent = workflow.dataset_images_available ?? 0;
    if (apiStatus) {
      apiStatus.textContent = "API: online";
      apiStatus.classList.remove("error");
    }
    const imageCount = Number(workflow.dataset_images_available || 0);
    const existing = $("#dataset-readiness");
    if (existing) existing.remove();
    if (imageCount === 0) {
      const notice = document.createElement("div");
      notice.id = "dataset-readiness";
      notice.className = "note";
      notice.textContent = "The API is online, but no dataset images are installed yet. Add approved image files to the backend data/image_datasets/ folder before running the Vision Agent.";
      $("#overview .stats")?.insertAdjacentElement("afterend", notice);
    }
  } catch (error) {
    if (apiStatus) {
      apiStatus.textContent = "API: unavailable";
      apiStatus.title = error.message;
    }
    ["file-count", "usable-count"].forEach((id) => {
      const element = $("#" + id);
      if (element) element.textContent = "—";
    });
  }
}

function renderAnalysis(data) {
  const results = Array.isArray(data.results) ? data.results : [];
  const history = Array.isArray(data.case_history) ? data.case_history : [];
  const limitations = Array.isArray(data.limitations) ? data.limitations : [];
  const resultCards = results.map((item) => {
    const diagnosis = item.diagnosis || {};
    const messages = Array.isArray(item.messages) ? item.messages.join(" ") : "";
    const sources = Array.isArray(item.evidence_sources) ? item.evidence_sources : [];
    const sourceRows = sources.filter((source) => source && source.matches_predicted_crop_and_disease)
      .map((source) => '<li><a href="' + escapeHTML(source.url) +
        '" target="_blank" rel="noopener noreferrer">' + escapeHTML(source.title) +
        '</a> · ' + escapeHTML(source.publisher || "Publisher not specified") +
        ' · ' + escapeHTML(source.region || "Region not specified") +
        '<small>Review: ' + escapeHTML(statusLabel(source.review_status)) +
        ' · Treatment authorized: ' + (source.treatment_authorized_by_record ? "Yes" : "No") +
        '</small></li>').join("");
    const evidenceDetails = sourceRows.length
      ? '<details class="evidence-sources"><summary>View matching evidence source(s)</summary><ul>' + sourceRows + '</ul></details>'
      : '<p class="note">No reviewed crop-and-disease source is currently available for this prediction.</p>';
    const treatmentReason = item.treatment_reason
      ? '<p class="note">Treatment safety check: ' + escapeHTML(item.treatment_reason) + '</p>' : "";
    return '<article class="record"><div><strong>' +
      escapeHTML([diagnosis.crop, diagnosis.disease].filter(Boolean).join(" · ") || "Unclassified image") +
      '</strong><small>Case ' + escapeHTML(item.case_id) + ' · ' + escapeHTML(item.dataset_image) +
      '</small><p>Evidence: ' + escapeHTML(statusLabel(item.evidence_status)) +
      ' · Treatment: ' + escapeHTML(statusLabel(item.treatment_status)) +
      ' · Monitoring: ' + escapeHTML(statusLabel(item.monitoring_status)) +
      '</p><p>' + escapeHTML(messages) + '</p>' + evidenceDetails + treatmentReason +
      '</div><span class="status">' + escapeHTML(statusLabel(item.status)) + "</span></article>";
  }).join("");
  const historyCards = history.map((item) =>
    '<article class="record"><div><strong>' +
    escapeHTML([item.crop, item.disease].filter(Boolean).join(" · ") || "Saved case") +
    '</strong><small>' + escapeHTML(item.id) + ' · ' + escapeHTML(item.created_at) +
    '</small></div><span class="status">' + escapeHTML(statusLabel(item.status)) + '</span></article>'
  ).join("");
  const emptyMessage = data.status === "no_images_found"
    ? "No dataset images were found. The workflow completed safely, but the Vision Agent had no images to inspect. Add approved images to the backend data/image_datasets/ folder and run again."
    : "No new case records were created by this run.";
  const diagnostic = data.status === "dataset_bootstrap_failed"
    ? '<div class="error"><strong>Dataset bootstrap failed:</strong> ' +
      escapeHTML(data.bootstrap_error_detail || data.message || data.bootstrap_error || "No diagnostic was returned.") +
      '</div>'
    : "";
  const databaseLine = data.database_status
    ? '<p class="note">Database connected · ' + escapeHTML(data.database_status.saved_cases_returned) +
      ' saved case records loaded.</p>'
    : '<p class="note">Saved case history is unavailable in this response.</p>';
  const result = $("#analysis-result");
  result.innerHTML = '<h3>Dataset image run</h3><div class="stats">' +
    '<article><small>Images processed</small><strong>' + escapeHTML(data.images_processed ?? 0) + '</strong></article>' +
    '<article><small>Run status</small><strong>' + escapeHTML(statusLabel(data.status)) + '</strong></article>' +
    '<article><small>Batch limit</small><strong>' + escapeHTML(data.limit ?? "—") + '</strong></article></div>' +
    diagnostic + databaseLine +
    '<p class="note">The system reads existing backend dataset images. No browser image upload is used.</p>' +
    '<h3>New case results</h3>' + (resultCards || '<div class="empty">' + escapeHTML(emptyMessage) + '</div>') +
    '<h3>Saved case history</h3>' + (historyCards || '<div class="empty">No saved cases are available yet.</div>') +
    (limitations.length ? '<h3>Research limitations</h3><ul>' + limitations.map((item) => "<li>" + escapeHTML(item) + "</li>").join("") + "</ul>" : "");
  result.classList.remove("hidden");
}

const runButton = $("#run-analysis");
if (runButton) {
  runButton.addEventListener("click", async () => {
    runButton.disabled = true;
    runButton.textContent = "Running four agents…";
    const result = $("#analysis-result");
    result.classList.add("hidden");
    try {
      const response = await request("/workflow/run?limit=25", { method: "POST", timeoutMs: 180000 });
      renderAnalysis(response);
      await loadOverview();
    } catch (error) {
      result.innerHTML = '<div class="error">' + escapeHTML(error.message) + '</div>';
      result.classList.remove("hidden");
    } finally {
      runButton.disabled = false;
      runButton.textContent = "Run four-agent dataset analysis";
    }
  });
}

$("#refresh-datasets")?.addEventListener("click", loadRegistry);
request("/health").then(() => loadOverview()).catch((error) => {
  const apiStatus = $("#api-status");
  if (apiStatus) {
    apiStatus.textContent = "API: unavailable";
    apiStatus.title = error.message;
  }
});
