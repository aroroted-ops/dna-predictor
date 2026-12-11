const $ = s => document.querySelector(s);
const esc = v => String(v ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const ICON = {High: "▲", Medium: "●", Low: "○"};
const BAR = {High: "var(--high-bar)", Medium: "var(--med-bar)", Low: "var(--low-bar)"};
let META = null, DATA = null, BAND = "";

async function api(path, opts = {}) {
  const key = sessionStorage.getItem("dnaKey");
  const res = await fetch(path, {...opts, headers: {"Content-Type": "application/json", ...(key ? {"X-API-Key": key} : {})}});
  if (res.status === 401) {
    const k = prompt("This service needs an API key (X-API-Key):");
    if (k) { sessionStorage.setItem("dnaKey", k); return api(path, opts); }
  }
  const body = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(body.detail || res.statusText);
  return body;
}
function toast(msg) { const t = $("#toast"); t.textContent = msg; t.classList.add("show"); clearTimeout(t._h); t._h = setTimeout(() => t.classList.remove("show"), 2600); }
const fmtDate = d => new Date(d + "T00:00").toLocaleDateString("en-GB", {weekday: "short", day: "numeric", month: "short", year: "numeric"});
const pct = x => (x * 100).toFixed(1) + "%";

async function init() {
  META = await api("/api/meta");
  $("#meta").innerHTML = `Data as of ${esc(fmtDate(META.as_of))} · model <code>${esc(META.model_version)}</code>
    <span class="pill ${META.notify_mode === "simulated" ? "sim" : ""}">Reminders: ${META.notify_mode === "simulated" ? "simulated" : "GOV.UK Notify"}</span>
    <span class="pill sim">Synthetic data</span>`;
  $("#date").innerHTML = META.upcoming_dates.map(d => `<option value="${d}" ${d === META.default_date ? "selected" : ""}>${fmtDate(d)}${d === META.default_date ? " (next working day)" : ""}</option>`).join("");
  META.sites.forEach(s => $("#site").insertAdjacentHTML("beforeend", `<option>${esc(s)}</option>`));
  fillClinics();
  ["#date", "#site", "#clinic"].forEach(s => $(s).addEventListener("change", () => { if (s === "#site") fillClinics(); load(); }));
  $("#band").addEventListener("click", e => { const b = e.target.closest("button"); if (!b) return;
    BAND = b.dataset.v; [...$("#band").children].forEach(x => x.setAttribute("aria-pressed", x === b)); render(); });
  $("#q").addEventListener("input", render);
  $("#bulk").addEventListener("click", bulkRemind);
  $("#scrim").addEventListener("click", closeDrawer);
  document.addEventListener("keydown", e => e.key === "Escape" && closeDrawer());
  load();
}
function fillClinics() {
  const site = $("#site").value, cur = $("#clinic").value;
  $("#clinic").innerHTML = `<option value="">All clinics</option>` + META.clinics.filter(c => !site || c.site_name === site)
    .map(c => `<option value="${esc(c.clinic_code)}" ${c.clinic_code === cur ? "selected" : ""}>${esc(c.clinic_name)}</option>`).join("");
}
async function load() {
  $("#rows").innerHTML = `<tr><td colspan="8" class="empty">Scoring appointments…</td></tr>`;
  const p = new URLSearchParams({date: $("#date").value});
  if ($("#site").value) p.set("site_name", $("#site").value);
  if ($("#clinic").value) p.set("clinic_code", $("#clinic").value);
  try { DATA = await api("/api/clinic-list?" + p); render(); }
  catch (e) { $("#rows").innerHTML = `<tr><td colspan="8" class="empty">Could not load: ${esc(e.message)}</td></tr>`; }
}
function render() {
  const s = DATA.summary;
  $("#t-appts").textContent = s.appointments; $("#t-appts-s").textContent = `${DATA.clinics.length} clinics · ${fmtDate(DATA.date)}`;
  $("#t-high").textContent = s.high; $("#t-med").textContent = s.medium;
  $("#t-exp").textContent = s.expected_dnas.toFixed(1); $("#t-exp-s").textContent = `≈ ${s.minutes_at_risk} clinic minutes at risk`;
  $("#t-done").textContent = `${s.actioned} / ${s.high + s.medium}`; $("#t-done-s").textContent = "calls, reminders or notes logged";
  const pending = DATA.appointments.filter(a => a.risk_band === "Medium" && !a.reminders_sent && a.has_mobile !== 0);
  $("#bulk").disabled = !pending.length;
  $("#bulk").textContent = `Send extra reminder to ${pending.length} Medium-risk patient${pending.length === 1 ? "" : "s"}`;
  $("#bulk-hint").textContent = pending.length ? "Medium-risk patients with a mobile number who have not had an extra reminder yet." : "All Medium-risk patients with a mobile have had an extra reminder.";

  const q = $("#q").value.trim().toLowerCase();
  const rows = DATA.appointments.filter(a => (!BAND || a.risk_band === BAND) &&
     (!q || a.patient_ref.toLowerCase().includes(q) || (a.nhs_masked || "").endsWith(q)));
  if (!rows.length) { $("#rows").innerHTML = `<tr><td colspan="8" class="empty">No appointments match these filters.</td></tr>`; return; }
  const clin = Object.fromEntries(DATA.clinics.map(c => [c.clinic_code, c]));
  let html = "", last = null;
  for (const a of rows) {
    if (a.clinic_code !== last) {
      const c = clin[a.clinic_code]; last = a.clinic_code;
      html += `<tr class="clinic"><td colspan="8">${esc(c.clinic_name)}<span class="sub">${esc(c.site_name)} · ${c.appointments} appointments ·
        ${c.high} high · ${c.medium} medium · expected missed: ${c.expected_dnas}</span></td></tr>`;
    }
    const flagged = a.risk_band !== "Low";
    const reasons = flagged ? `<ul class="reasons">${[a.reason_1, a.reason_2, a.reason_3].filter(Boolean).map(r => `<li>${esc(r)}</li>`).join("")}</ul>` : `<span class="muted">–</span>`;
    const canOffer = ["call_cancelled", "call_rebooked"].includes(a.status_code);
    const weeks = Math.round(a.lead_time_days / 7);
    html += `<tr class="row" data-id="${esc(a.appointment_id)}">
      <td class="time">${esc(a.appointment_datetime.slice(11, 16))}</td>
      <td>${esc(a.patient_ref)}<div class="muted">NHS ${esc(a.nhs_masked)} · ${esc(a.age_band ?? "age unknown")}</div></td>
      <td>${a.is_first_attendance ? "First" : "Follow-up"}<div class="muted">${esc(a.consultation_medium)} · booked ${weeks >= 2 ? weeks + " wks" : a.lead_time_days + " days"} ahead</div></td>
      <td><div class="risk"><span class="chip ${a.risk_band}"><span aria-hidden="true">${ICON[a.risk_band]}</span>${a.risk_band}</span>
          <span class="muted">${pct(a.risk_score)} chance missed</span>
          <span class="bar" aria-hidden="true"><i style="width:${Math.min(100, a.risk_score / 0.4 * 100)}%;background:${BAR[a.risk_band]}"></i></span></div></td>
      <td>${reasons}</td>
      <td>${flagged ? esc(a.suggested_action) : `<span class="muted">${esc(a.suggested_action)}</span>`}</td>
      <td class="status ${a.status ? "done" : ""}">${a.status ? "✓ " + esc(a.status) : (flagged ? "To do" : "")}
          ${a.reminders_sent ? `<div class="muted">${a.reminders_sent} reminder${a.reminders_sent > 1 ? "s" : ""} sent</div>` : ""}</td>
      <td><div class="acts">
        <select aria-label="Log call outcome" data-act="call">
          <option value="">Log call…</option>
          ${Object.entries(META.action_types).filter(([k]) => k.startsWith("call_")).map(([k, v]) => `<option value="${k}">${esc(v.replace("Called: ", ""))}</option>`).join("")}
        </select>
        <button class="btn" data-act="remind" ${a.has_mobile === 0 ? `disabled title="No mobile number on record"` : ""}>Remind</button>
        <button class="btn" data-act="offer" ${canOffer ? "" : `disabled title="Available after the patient cancels or rebooks"`}>Offer slot</button>
        <button class="btn" data-act="details">Details</button>
      </div></td></tr>`;
  }
  $("#rows").innerHTML = html;
  $("#rows").querySelectorAll("[data-act]").forEach(el => el.addEventListener(el.tagName === "SELECT" ? "change" : "click", onAct));
}
async function onAct(e) {
  const el = e.currentTarget, id = el.closest("tr").dataset.id, act = el.dataset.act;
  try {
    if (act === "call" && el.value) { const r = await api(`/api/appointments/${id}/actions`, {method: "POST", body: JSON.stringify({action_type: el.value})}); toast(r.label + " · logged"); await load(); }
    if (act === "remind") { const r = await api("/api/reminders/send", {method: "POST", body: JSON.stringify({appointment_ids: [id]})}); toast(`Reminder ${r.results[0].status} (${r.provider})`); await load(); }
    if (act === "offer" && confirm("Release this slot to the waiting list? (Simulated: nothing is sent to the PAS.)")) {
      await api(`/api/appointments/${id}/actions`, {method: "POST", body: JSON.stringify({action_type: "slot_offered"})}); toast("Slot offered to waiting list (simulated)"); await load(); }
    if (act === "details") openDrawer(id);
  } catch (err) { toast(err.message); }
}
async function bulkRemind() {
  const ids = DATA.appointments.filter(a => a.risk_band === "Medium" && !a.reminders_sent && a.has_mobile !== 0).map(a => a.appointment_id);
  if (!ids.length || !confirm(`Send the extra reminder to ${ids.length} patients?`)) return;
  $("#bulk").disabled = true;
  try { const r = await api("/api/reminders/send", {method: "POST", body: JSON.stringify({appointment_ids: ids})}); toast(`${r.sent} of ${ids.length} reminders sent (${r.provider})`); }
  catch (e) { toast(e.message); }
  load();
}
function travelText(s) {
  if (s.distance_km == null) return `<span class="muted">Distance not known (no postcode match).</span>`;
  const parts = [`${Number(s.distance_km).toFixed(1)} km straight line`];
  if (s.travel_minutes != null) parts.push(`about ${Math.round(s.travel_minutes)} min by car`);
  if (s.public_transport_minutes != null) parts.push(`about ${Math.round(s.public_transport_minutes)} min by public transport`);
  const src = s.distance_source === "postcode" ? "from the patient's and the site's postcodes" : "from the extract (postcode not matched)";
  return `${esc(parts.join(" · "))} <span class="muted">(${esc(src)})</span>`;
}

async function openDrawer(id) {
  const d = await api(`/api/appointments/${id}`), s = d.score;
  $("#drawer").innerHTML = `
    <button class="btn" style="float:right" id="drawer-close">Close</button>
    <h2>${esc(s.clinic_name)} · ${esc(s.appointment_datetime.replace("T", " "))}</h2>
    <div class="muted">${esc(id)} · ${esc(s.site_name)} · ${s.is_first_attendance ? "first" : "follow-up"} · ${esc(s.consultation_medium)}</div>
    <h3>Risk</h3>
    <span class="chip ${s.risk_band}">${ICON[s.risk_band]} ${s.risk_band}</span> <strong>${pct(s.risk_score)}</strong> chance this appointment is missed
    <ul class="reasons" style="margin-top:8px">${[s.reason_1, s.reason_2, s.reason_3].filter(Boolean).map(r => `<li>${esc(r)}</li>`).join("") || "<li>No single strong factor</li>"}</ul>
    <div class="muted">Suggested: ${esc(s.suggested_action)}</div>
    <h3>Travel to ${esc(s.site_name)}</h3>
    <div>${travelText(s)}</div>
    <h3>Recent appointments</h3>
    ${d.history.length ? `<table><tr><th>Date</th><th>Clinic</th><th>Outcome</th></tr>${d.history.map(h => `<tr><td>${esc(h.appointment_datetime.slice(0, 10))}</td><td>${esc(h.clinic_name)}</td><td>${esc({dna: "Missed", attended: "Attended", cancelled: "Cancelled"}[h.outcome_group] || h.outcome_group)}</td></tr>`).join("")}</table>` : `<div class="muted">No previous appointments.</div>`}
    <h3>Actions</h3>
    ${d.actions.length ? d.actions.map(a => `<div>${esc(a.performed_at.replace("T", " "))} · ${esc(META.action_types[a.action_type] || a.action_type)} · ${esc(a.performed_by)}${a.note ? ` · ${esc(a.note)}` : ""}</div>`).join("") : `<div class="muted">None yet.</div>`}
    <h3>Reminders</h3>
    ${d.reminders.length ? d.reminders.map(r => `<div class="muted">${esc(r.requested_at.replace("T", " "))} · ${esc(r.provider)} · ${esc(r.status)} · to ${esc(r.recipient_masked || "–")}</div><div class="msg">${esc(r.message_preview)}</div>`).join("") : `<div class="muted">None sent from this app.</div>`}`;
  $("#drawer-close").addEventListener("click", closeDrawer);
  $("#drawer").classList.add("open"); $("#scrim").classList.add("open"); $("#drawer").setAttribute("aria-hidden", "false");
}
function closeDrawer() { $("#drawer").classList.remove("open"); $("#scrim").classList.remove("open"); $("#drawer").setAttribute("aria-hidden", "true"); }
init().catch(e => { $("#meta").textContent = "Could not start: " + e.message; });
