const API_BASE = "https://agromultiagent.onrender.com";
const $ = (selector) => document.querySelector(selector);
const views = ["overview", "datasets", "analysis", "reports"];
let allCases = [];
let selectedCaseId = null;
let busy = false;

const escapeHTML = (value) => String(value ?? "—").replace(/[&<>"']/g, (char) => ({
  "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
}[char]));
const label = (value) => String(value || "Not available").replaceAll("_", " ");
const evidenceLabel = (value) => ({
  disease_specific_evidence_missing:"No verified crop-and-disease guide",
  disease_specific_evidence_available:"Related crop-and-disease information found",
  not_applicable_healthy_prediction:"No disease guide needed for this healthy-class result"
}[value] || label(value));
const datasetPurpose = (dataset) => ({
  plantvillage:"Leaf photos used by the existing image model",
  plantdoc:"Farm photos for checking how the model works outside a lab",
  eth_wheat_timeseries:"Wheat photos over time · future research",
  zenodo_soil_weather_disease:"Possible crop, soil and weather records · not checked yet",
  india_data_gov:"Government data portal",
  icar_guidance:"Official crop and disease information",
  soil_health_card:"Soil test information · access needs checking",
  imd:"Official India weather information",
  ixr_crop_disease_qa:"Crop and disease questions for background help only",
  cabi_plantwiseplus:"Crop care guides · each guide needs review",
  icar_iasri_rice_maize_images:"Indian field photos of rice and maize",
  plant_expert_vqa:"203 expert-reviewed disease cards for background help only",
  nasa_power_daily_weather:"Weather records · not used by the treatment check",
  imd_winds_weather:"India weather records · connection pending"
}[dataset.id] || (Array.isArray(dataset.role) ? dataset.role.map(label).join(" · ") : "Agriculture information source"));
const datasetStatus = (value) => ({
  used_for_existing_baseline:"Used for the existing image model",
  candidate_data_download_and_mapping_review_required:"Not added yet · needs checking",
  candidate_download_and_provenance_audit_required:"Not added yet · source check needed",
  high_priority_candidate_unverified:"Not trusted yet · files need checking",
  source_portal_not_a_single_dataset:"Information portal · choose a dataset",
  knowledge_source_not_training_dataset:"Official agriculture information",
  source_portal_access_and_data_rights_unverified:"Access and permission need checking",
  source_portal_data_product_selection_required:"Official weather source · data selection needed",
  candidate_card_reviewed_source_documents_not_included:"Context only · original guides not included",
  loaded_context_only_source_documents_not_included:"Loaded for context only · original guides not included",
  authoritative_retrieval_source_manual_ingestion_and_rights_review_required:"Trusted source library · guides need review",
  official_dataset_download_and_file_validation_required:"Official image set · files need checking",
  separate_context_loader_only_not_evidence:"Research context only · cannot approve treatment",
  integrated_api_source:"Connected data source",
  official_source_access_integration_pending:"Official source · connection pending"
}[value] || label(value));
const prettyDate = (value) => {
  if (!value) return "Date not recorded";
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? String(value) : date.toLocaleString([], {dateStyle:"medium", timeStyle:"short"});
};
const trendLabel = (value) => ({
  improving:"Getting better", stable:"No change", worsening:"Getting worse", uncertain:"Not sure",
  not_indicated:"No treatment needed", treatment_blocked:"Treatment not approved", awaiting_follow_up:"Monitoring location unavailable", monitoring_unavailable_missing_location:"Location needed for monitoring", monitoring_weather_not_retrieved:"Weather not retrieved", weather_context_only:"Weather context available",
  reassessment_required:"Needs expert review", follow_up_recorded:"Update saved"
}[value] || label(value));

async function request(path, options = {}) {
  const { timeoutMs = 120000, ...fetchOptions } = options;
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
    if (!response.ok) {
      const error = new Error(typeof data.detail === "string" ? data.detail : "Request failed (" + response.status + ").");
      error.status = response.status;
      throw error;
    }
    return data;
  } catch (error) {
    if (error.name === "AbortError") throw new Error("The server took too long. Please try again.");
    if (error instanceof TypeError) throw new Error("Internet connection could not reach AgroMind. Check your connection and try again.");
    throw error;
  } finally { clearTimeout(timeout); }
}


async function requestWithRetry(path, options = {}) {
  const attempts = options.attempts ?? 3;
  const { attempts: _attempts, baseDelayMs = 2500, ...requestOptions } = options;
  let lastError;
  for (let attempt = 0; attempt < attempts; attempt += 1) {
    try {
      return await request(path, { timeoutMs: 100000, ...requestOptions });
    } catch (error) {
      lastError = error;
      const retryable = !error.status || error.status >= 500;
      if (!retryable || attempt === attempts - 1) break;
      await new Promise(resolve => setTimeout(resolve, baseDelayMs * (attempt + 1)));
    }
  }
  throw lastError;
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
    escapeHTML(dataset.publisher || "Publisher not confirmed") + '</small><p>' + escapeHTML(datasetPurpose(dataset)) +
    '</p><div class="tags">' + tags + '</div><small>Coverage: ' +
    escapeHTML(dataset.coverage?.reported_crops ?? "Not verified") + ' crops · ' +
    escapeHTML(dataset.coverage?.reported_classes ?? "—") + ' classes</small><br>' + link +
    '</div><span class="status">' + escapeHTML(datasetStatus(dataset.status)) + "</span></article>";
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
  const [workflowResult, casesResult, registryResult] = await Promise.allSettled([
    request("/workflow/status"),
    request("/cases?limit=100&offset=0"),
    request("/datasets/registry")
  ]);

  if (workflowResult.status === "fulfilled") {
    const workflow = workflowResult.value;
    const evidence = workflow.evidence_metrics || {};
    $("#file-count").textContent = evidence.catalogued_data_sources ?? 0;
    $("#usable-count").textContent = workflow.dataset_images_available ?? 0;
    $("#evidence-count").textContent = evidence.installed_crop_disease_references ?? 0;
    $("#reviewed-count").textContent = evidence.full_text_reviewed_references ?? 0;
    $("#treatment-source-count").textContent = evidence.sources_with_treatment_scope ?? 0;
  } else {
    ["file-count","usable-count","evidence-count","reviewed-count","treatment-source-count"].forEach(id => {
      const node = $("#" + id);
      if (node) { node.textContent = "—"; node.title = workflowResult.reason?.message || "This section could not be loaded."; }
    });
  }

  if (casesResult.status === "fulfilled") {
    const cases = casesResult.value;
    $("#case-count").textContent = cases.total ?? cases.items?.length ?? "—";
  } else {
    $("#case-count").textContent = "—";
    $("#case-count").title = casesResult.reason?.message || "Report count could not be loaded.";
  }

  if (registryResult.status === "fulfilled") {
    const datasets = registryResult.value.datasets || [];
    const plantVillage = datasets.find(item => item.id === "plantvillage");
    $("#plantvillage-image-count").textContent =
      Number(plantVillage?.coverage?.reported_images || 0).toLocaleString();
  } else {
    $("#plantvillage-image-count").textContent = "—";
    $("#plantvillage-image-count").title = registryResult.reason?.message || "Dataset information could not be loaded.";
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
    const matchesFilter = filter === "all" || (filter === "needs-update" && ["monitoring_unavailable_missing_location","monitoring_weather_not_retrieved","reassessment_required"].includes(item.status)) ||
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
  const sourceHTML = sources.length ? sources.map(source => {
    const exactMatch = source.matches_predicted_crop_and_disease === true;
    const fullTextReviewed = source.review_status === "reviewed_full_text";
    const treatmentAllowed = source.treatment_authorized_by_record === true && fullTextReviewed && exactMatch;
    const sourceUse = treatmentAllowed ? "Eligible for the safety check · not an automatic prescription" :
      exactMatch && !fullTextReviewed ? "Related reference only · full text not checked" :
      exactMatch ? "Crop-and-disease reference · treatment not approved" :
      "General background only · not a crop-and-disease match";
    return '<li><a href="' + escapeHTML(source.url) + '" target="_blank" rel="noopener noreferrer">' + escapeHTML(source.title) +
      '</a><small>' + escapeHTML(source.publisher || "Publisher not listed") + ' · ' +
      escapeHTML(label(source.review_status)) + ' · ' + escapeHTML(sourceUse) +
      ' · Treatment permission: ' + (treatmentAllowed ? "Recorded" : "No") + '</small></li>';
  }).join("") : '<li>No linked references are available for this report yet.</li>';
  const historyHTML = feedback.length ? feedback.map(entry =>
    '<li><b>' + escapeHTML(prettyDate(entry.observed_on)) + ' — ' + escapeHTML(trendLabel(entry.reported_trend)) +
    '</b><span>' + escapeHTML(entry.notes || "No extra notes") + '</span></li>').join("") :
    '<li>No farmer updates have been saved for this case.</li>';
  const isHealthy = String(diagnosis.disease || "").toLowerCase().includes("healthy");
  const treatmentReason = String(treatment.reason || "");
  const reasoningSummary = evidence.reasoning_summary || report.reasoning?.summary || {};
  const exactSourceCount = Number(reasoningSummary.exact_match_source_count ?? reasoningSummary.specific_source_count ?? 0);
  const reviewedSourceCount = Number(reasoningSummary.reviewed_source_count ?? 0);
  const authorisedSourceCount = Number(reasoningSummary.treatment_authorized_source_count ?? reasoningSummary.verified_treatment_source_count ?? 0);
  const contextCardCount = Number(reasoningSummary.context_card_count ?? 0);
  const treatmentText = isHealthy ? "The computer predicted a healthy class. No treatment is suggested. This result does not prove the plant is disease-free." :
    treatmentReason.toLowerCase().includes("farm location is missing") ? "A checked guide may exist, but the farm location is missing. We cannot check whether regional advice applies, so treatment stays blocked." :
    treatmentReason.toLowerCase().includes("different region") ? "The available treatment guide is for a different area. Treatment stays blocked. Ask a local agriculture officer." :
    exactSourceCount > 0 && reviewedSourceCount === 0 ? "We found " + exactSourceCount + " related reference(s), but their full text has not been checked. They are background information only. No treatment is suggested." :
    exactSourceCount > reviewedSourceCount ? "Some related references still need full-text review. Only fully checked, crop-specific and locally applicable sources can pass the safety check. No treatment is suggested." :
    authorisedSourceCount === 0 ? "Related information may be available, but no fully checked source currently approves care advice for this crop and disease. No treatment is suggested." :
    (treatmentReason || "Treatment is blocked until a trusted source and the farm's local area are checked. Ask a local agriculture officer.");
  detail.innerHTML = '<div class="detail-head"><div><span class="eyebrow">CROP REPORT</span><h2>' +
    escapeHTML([diagnosis.crop || item.crop, diagnosis.disease || item.disease].filter(Boolean).join(" · ")) +
    '</h2><p>Report created ' + escapeHTML(prettyDate(item.created_at)) + '</p></div><span class="status">' +
    escapeHTML(trendLabel(item.status)) + '</span></div>' +
    '<div class="detail-grid"><article class="info-tile"><small>Information found</small><b>' +
    exactSourceCount + ' related reference(s)</b></article><article class="info-tile"><small>Read in full</small><b>' +
    reviewedSourceCount + ' checked guide(s)</b></article><article class="info-tile"><small>Treatment safety</small><b>' +
    escapeHTML(trendLabel(treatment.status || treatment.treatment_status || treatment.plan?.status || (treatment.reason ? "treatment_blocked" : "not checked")) ) + '</b></article></div>' +
    '<p class="helper">Background cards: ' + contextCardCount + ' · Approved care sources: ' + authorisedSourceCount +
    '. Finding information does not mean treatment is approved.</p>' +
    '<section class="report-section"><h3>What the computer found</h3><p>' +
    escapeHTML(diagnosis.interpretation || "This is a research model prediction, not a confirmed diagnosis.") +
    '</p><p class="helper">Computer score: ' + escapeHTML(diagnosis.confidence ?? "Not available") +
    ' · This is not the chance that the plant has this disease.</p></section>' +
    '<section class="report-section"><h3>Information used for this result</h3><ul class="source-list">' + sourceHTML + '</ul></section>' +
    '<section class="report-section"><h3>Treatment check</h3><p>' + escapeHTML(treatmentText) +
    '</p><p class="helper">AgroMind does not issue pesticide doses or spray schedules. Ask a local agriculture officer before acting.</p></section>' +
    '<section class="report-section"><h3>Automatic follow-up</h3><p><b>Planned for a later phase</b></p>' +
    '<p>AgroMind is currently completing crop identification, evidence checking and treatment safety. Automatic monitoring is not running yet.</p></section>';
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
      escapeHTML(trendLabel(item.treatment_status)) + '</span></div>' +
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
    // The backend skips already-processed image paths, so every new run starts
    // from the first manifest-approved image. This also survives a stale cursor.
    offset = 0;
    let first = true;
    while (first || offset < total) {
      first = false;
      status.textContent = total ? 'Checking images ' + (offset + 1) + ' to ' + Math.min(offset + 5,total) + ' of ' + total : "Preparing the approved sample and checking it…";
      const batch = await request("/workflow/run?limit=5&offset=" + offset, {method:"POST", timeoutMs:240000});
      results.push(...(batch.results || []));
      finalStatus = batch.status;
      total = Number(batch.total_images_available ?? total);
      offset = Number(batch.next_offset ?? (offset + Number(batch.images_processed || 0)));
      renderRunSummary(results, total, offset, finalStatus);
      if (!batch.has_more || Number(batch.images_processed || 0) === 0) break;
      if (batch.memory_guard_triggered) {
        finalStatus = "Paused to protect server memory. Press Run again to continue from the next unprocessed image.";
        break;
      }
    }
    if (offset >= total && total > 0 && finalStatus === "completed") {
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
requestWithRetry("/health", { attempts: 3 }).then(() => {
  $("#api-status").textContent = "Service connected";
  $("#api-status").className = "online";
  loadOverview();
}).catch(error => {
  $("#api-status").textContent = "Service unavailable";
  $("#api-status").className = "offline";
  $("#api-status").title = error.message;
});
