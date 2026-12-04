"use strict";
const $ = (id) => document.getElementById(id);
const state = { data: null, tab: "results", version: 0, pairVersion: 0, episode: null, episodeVersion: 0, timer: null };
const colors = ["#087f7b", "#42649a", "#bc7042", "#7e668f"];
const esc = (value) => String(value).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
const pct = (value, digits = 2) => (100 * value).toFixed(digits) + "%";
const signed = (value) => (value >= 0 ? "+" : "−") + Math.abs(100 * value).toFixed(2);
const count = (value) => value.toLocaleString("en-US");
const keyName = (key) => key === -1 ? "Empty" : ["A", "B", "C", "D"][key];
const active = () => state.data.settings[$("setting").value];
const params = (extra = {}) => new URLSearchParams({ study: $("study").value, setting: $("setting").value, ...extra });
async function api(path, query) {
  const response = await fetch(path + "?" + query);
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "Could not read saved evidence.");
  return data;
}
function svg(width, height, content, label) {
  return `<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="${esc(label)}">${content}</svg>`;
}
function text(x, y, value, extra = "") { return `<text x="${x}" y="${y}" ${extra}>${esc(value)}</text>`; }
function line(x1, y1, x2, y2, extra = "") { return `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" ${extra}/>`; }
function accuracyChart() {
  const methods = active().methods, width = 820, left = 205, right = 68, top = 22;
  const height = methods.length * 44 + 83, bottom = height - 54;
  const low = Math.max(0, Math.min(...methods.map((r) => r.accuracy[0] - r.accuracy[1])) - .03);
  const high = Math.min(1, Math.max(...methods.map((r) => r.accuracy[0] + r.accuracy[1])) + .03);
  const x = (value) => left + (value - low) / (high - low) * (width - left - right);
  let marks = "";
  for (let i = 0; i <= 5; i++) {
    const value = low + (high - low) * i / 5;
    marks += line(x(value), 5, x(value), bottom, 'stroke="#e9eeeb"');
    marks += text(x(value), bottom + 23, (value * 100).toFixed(0) + "%", 'text-anchor="middle"');
  }
  methods.forEach((row, i) => {
    const y = top + 44 * i, color = row.id === active().primary ? colors[0] : "#526174";
    marks += text(left - 13, y + 4, row.label, 'text-anchor="end" class="method-label"');
    const a = x(row.accuracy[0] - row.accuracy[1]), b = x(row.accuracy[0] + row.accuracy[1]);
    marks += line(a, y, b, y, `stroke="${color}" stroke-width="2"`);
    marks += line(a, y - 4, a, y + 4, `stroke="${color}"`);
    marks += line(b, y - 4, b, y + 4, `stroke="${color}"`);
    marks += `<circle cx="${x(row.accuracy[0])}" cy="${y}" r="4.2" fill="${color}"><title>${esc(row.label)}: ${pct(row.accuracy[0])} ± ${(row.accuracy[1] * 100).toFixed(2)} points</title></circle>`;
    if ($("show-seeds").checked) row.per_seed.forEach((value, j) => {
      marks += `<circle cx="${x(value)}" cy="${y + 10 + (j % 3 - 1) * 3}" r="2" fill="${color}" opacity=".4"><title>Run ${j + 1}: ${pct(value)}</title></circle>`;
    });
    marks += text(width - 4, y + 4, pct(row.accuracy[0]), 'text-anchor="end"');
  });
  marks += text((left + width - right) / 2, height - 5, "Test quiz accuracy (%)", 'text-anchor="middle" class="axis-title"');
  $("accuracy-chart").innerHTML = svg(width, height, marks, "Final test accuracy: means, 95% intervals, and training-seed scores");
}
function learningChart() {
  const width = 820, height = 430, left = 75, right = 18, top = 20, bottom = 365;
  const x = (value) => left + value / state.data.budget * (width - left - right);
  const y = (value) => bottom - value * (bottom - top);
  let marks = `<defs><clipPath id="learningClip"><rect x="${left}" y="${top}" width="${width - left - right}" height="${bottom - top}"/></clipPath></defs>`;
  for (let i = 0; i <= 5; i++) {
    marks += line(left, y(i / 5), width - right, y(i / 5), 'stroke="#e9eeeb"');
    marks += text(left - 12, y(i / 5) + 4, i * 20 + "%", 'text-anchor="end"');
    const value = state.data.budget * i / 5;
    marks += text(x(value), bottom + 25, value === 0 ? "0" : (value / 1000).toFixed(0) + "k", 'text-anchor="middle"');
  }
  const legends = [];
  active().methods.filter((row) => row.curve).forEach((row, i) => {
    const curve = row.curve, color = colors[i % colors.length];
    const upper = curve.episodes.map((value, j) => `${x(value)},${y(curve.mean[j] + curve.interval[j])}`);
    const lower = curve.episodes.map((value, j) => `${x(value)},${y(curve.mean[j] - curve.interval[j])}`).reverse();
    const points = curve.episodes.map((value, j) => `${x(value)},${y(curve.mean[j])}`).join(" ");
    marks += `<g clip-path="url(#learningClip)"><polygon points="${upper.concat(lower).join(" ")}" fill="${color}" opacity=".1"/><polyline points="${points}" fill="none" stroke="${color}" stroke-width="2.5"/></g>`;
    legends.push(`<span><i style="background:${color}"></i>${esc(row.label)}</span>`);
  });
  Object.entries(active().validation_references).filter(([key]) => [active().baseline, "bayes_planner"].includes(key)).forEach(([key, value]) => {
    marks += line(left, y(value), width - right, y(value), 'stroke="#89928f" stroke-dasharray="5 4"');
    const label = active().methods.find((row) => row.id === key).label;
    legends.push(`<span><i style="background:#89928f"></i>${esc(label)} (validation)</span>`);
  });
  marks += text((left + width - right) / 2, height - 8, "Training episodes", 'text-anchor="middle" class="axis-title"');
  marks += `<text transform="translate(16 200) rotate(-90)" text-anchor="middle" class="axis-title">Validation quiz accuracy (%)</text>`;
  $("learning-chart").innerHTML = svg(width, height, marks, "Validation learning curves and 95% seed intervals");
  $("learning-legend").innerHTML = legends.join("");
}
function updateLinks() {
  document.querySelectorAll("[data-figure]").forEach((link) => {
    link.href = "/api/export?" + params({ figure: link.dataset.figure, format: $("export-format").value });
  });
  $("bundle-link").href = "/api/report.zip?" + new URLSearchParams({ study: $("study").value });
  $("csv-link").href = "/api/table.csv?" + params();
  $("json-link").href = "/api/study?" + params();
}
async function renderContrast() {
  if (!state.data) return;
  const token = ++state.pairVersion;
  const left = $("left-method").value, right = $("right-method").value;
  if (left === right) {
    $("right-method").value = active().methods.find((row) => row.id !== left).id;
    return renderContrast();
  }
  try {
    const result = await api("/api/paired", params({ left, right }));
    if (token !== state.pairVersion) return;
    $("contrast-number").textContent = signed(result.mean) + " points";
    $("contrast-interval").textContent = "95% interval: " + signed(result.mean - result.interval) + " to " + signed(result.mean + result.interval) + " points";
    $("contrast-reading").textContent = result.mean - result.interval > 0 ? "The interval is entirely above zero for this matched comparison." : result.mean + result.interval < 0 ? "The interval is entirely below zero for this matched comparison." : "The interval includes zero; this comparison does not establish a directional difference.";
    const lo = Math.min(0, result.mean - result.interval), hi = Math.max(0, result.mean + result.interval), span = Math.max(.0001, hi - lo), min = lo - span * .2, max = hi + span * .2;
    const x = (value) => 30 + (value - min) / (max - min) * 480;
    let marks = line(30, 32, 510, 32, 'stroke="#dce1df"') + line(x(0), 13, x(0), 60, 'stroke="#89928f" stroke-dasharray="3 3"');
    marks += line(x(result.mean - result.interval), 32, x(result.mean + result.interval), 32, 'stroke="#087f7b" stroke-width="3"');
    marks += `<circle cx="${x(result.mean)}" cy="32" r="5" fill="#087f7b"/>` + text(x(0), 78, "0", 'text-anchor="middle"');
    $("contrast-chart").innerHTML = svg(540, 88, marks, "Paired accuracy difference and 95% interval; dashed line is zero");
  } catch (error) {
    if (token === state.pairVersion) $("contrast-reading").textContent = error.message;
  }
}
function renderData() {
  const data = state.data, group = active(), primary = group.methods.find((row) => row.id === group.primary);
  const baseline = group.methods.find((row) => row.id === group.baseline);
  $("verified").textContent = data.verified_reproduction ? "Independently reproduced · verified" : "Preserved scientific results";
  $("budget").textContent = count(data.budget) + " training episodes";
  $("cohort-meta").textContent = "10 training seeds · " + count(data.validation_episodes) + " validation episodes";
  $("primary-label").textContent = primary.label;
  $("primary-score").textContent = pct(primary.accuracy[0]);
  $("primary-ci").textContent = "± " + (primary.accuracy[1] * 100).toFixed(2) + " percentage points · 95% seed interval";
  $("test-count").textContent = count(data.test_episodes);
  $("gap-score").textContent = signed(primary.accuracy[0] - baseline.accuracy[0]) + " points";
  $("gap-ci").textContent = "Compared with " + baseline.label.toLowerCase();
  $("result-rows").innerHTML = group.methods.map((row) => `<tr class="${row.id === group.primary ? "primary" : ""}"><td>${esc(row.label)}</td><td>${pct(row.accuracy[0])}</td><td>± ${(100 * row.accuracy[1]).toFixed(2)} pp</td><td>${pct(row.missing[0])}</td><td>${pct(row.stale[0])}</td><td>${row.per_seed.length}</td></tr>`).join("");
  $("uncertainty").textContent = data.uncertainty;
  $("left-method").innerHTML = group.methods.filter((row) => row.learner).map((row) => `<option value="${esc(row.id)}">${esc(row.label)}</option>`).join("");
  $("right-method").innerHTML = group.methods.map((row) => `<option value="${esc(row.id)}">${esc(row.label)}</option>`).join("");
  $("left-method").value = group.primary;
  $("right-method").value = group.baseline;
  $("source").textContent = "Source: " + data.source;
  $("report-caption").textContent = `${data.title}, ${$("setting").value} setting. ${count(data.budget)} training episodes per seed, ten training seeds, ${count(data.test_episodes)} matched test episodes, and ${count(data.validation_episodes)} separate validation episodes.`;
  $("export-command").textContent = `bounded-memory-dashboard --study ${data.id} \\\n  --export-report artifacts/report-${data.id}-001`;
  $("policy").querySelector('[value="seen_count"]').disabled = $("setting").value !== "context";
  if ($("policy").value === "seen_count" && $("setting").value === "fixed") $("policy").value = "planner";
  accuracyChart(); learningChart(); updateLinks(); renderContrast();
}
async function loadStudy() {
  const token = ++state.version;
  state.pairVersion++;
  $("status").hidden = false; $("status").className = "";
  $("status").textContent = "Loading saved evidence…";
  $("workspace").hidden = true;
  stopPlayback();
  try {
    const data = await api("/api/study", params());
    if (token !== state.version) return;
    state.data = data; state.episode = null; state.episodeVersion++;
    $("episode-content").hidden = true;
    $("episode-status").textContent = "Load an episode to inspect the selected environment.";
    renderData();
    $("workspace").hidden = false; $("status").hidden = true;
    if (state.tab === "episode") loadEpisode();
  } catch (error) {
    if (token !== state.version) return;
    $("workspace").hidden = true;
    $("status").textContent = error.message;
    $("status").className = "error";
  }
}
function stopPlayback() { clearInterval(state.timer); state.timer = null; $("play").textContent = "Play episode"; }
async function loadEpisode() {
  stopPlayback();
  const seed = Number($("episode-seed").value);
  if (!Number.isInteger(seed) || seed < 0 || seed > 999999999) {
    $("episode-status").textContent = "Choose a whole episode seed from 0 to 999999999.";
    $("episode-status").className = "error"; return;
  }
  const token = ++state.episodeVersion;
  $("episode-status").className = ""; $("episode-status").textContent = "Replaying the observation-only policy…";
  $("load-episode").disabled = true;
  try {
    const episode = await api("/api/episode", params({ seed, policy: $("policy").value }));
    if (token !== state.episodeVersion) return;
    state.episode = episode; $("step").value = "0";
    $("episode-content").hidden = false; $("episode-status").textContent = "";
    renderEpisode();
  } catch (error) {
    if (token === state.episodeVersion) { $("episode-status").textContent = error.message; $("episode-status").className = "error"; }
  } finally { $("load-episode").disabled = false; }
}
function renderReward() {
  const episode = state.episode;
  if (!episode) return;
  const rule = $("credit-rule").value, rewards = episode.steps.map((row) => row.rewards[rule]);
  const width = 820, height = 300, left = 75, top = 20, bottom = 240;
  const min = Math.min(-.1, ...rewards) - .05, max = Math.max(.25, ...rewards) + .05;
  const y = (value) => bottom - (value - min) / (max - min) * (bottom - top);
  let marks = line(left, y(0), width - 20, y(0), 'stroke="#89928f"');
  for (let j = 0; j <= 4; j++) {
    const value = min + (max - min) * j / 4;
    marks += text(left - 10, y(value) + 4, value.toFixed(2), 'text-anchor="end"');
  }
  rewards.forEach((value, index) => {
    const x = left + 20 + index * 90;
    marks += `<rect x="${x}" y="${Math.min(y(value), y(0))}" width="43" height="${Math.max(1, Math.abs(y(value) - y(0)))}" fill="${value < 0 ? "#b26938" : "#087f7b"}" opacity=".85"><title>Decision ${index + 1}: ${value.toFixed(3)}</title></rect>`;
    marks += text(x + 21, bottom + 25, index + 1, 'text-anchor="middle"');
  });
  marks += text(430, height - 8, "Decision step", 'text-anchor="middle" class="axis-title"');
  marks += '<text transform="translate(16 140) rotate(-90)" text-anchor="middle" class="axis-title">Reward (quiz-score fraction)</text>';
  $("reward-chart").innerHTML = svg(width, height, marks, "Post-episode reward credit by decision step; green is positive, brown is negative");
  $("reward-total").textContent = `Total episode return: ${rewards.reduce((sum, value) => sum + value, 0).toFixed(2)}. Every rule preserves the terminal return. Green indicates credit; brown indicates a debit. This is one illustrative trajectory, not a learning curve.`;
}
function renderEpisode() {
  const episode = state.episode;
  if (!episode) return;
  const step = Number($("step").value), row = episode.steps[Math.max(0, step - 1)];
  const slots = step ? row.after : [-1, -1, -1, -1];
  $("timeline").innerHTML = episode.steps.map((item, i) => `<button class="${i < step ? "done" : ""} ${i === step - 1 ? "current" : ""}" data-step="${i + 1}" aria-label="Show decision ${i + 1}">STEP ${i + 1}<strong>${i < step ? keyName(item.incoming[0]) + " v" + item.incoming[1] : "·"}</strong></button>`).join("");
  $("arrival-heading").textContent = step ? "INCOMING AT DECISION " + step : "NEXT INCOMING FACT";
  $("incoming").textContent = keyName(row.incoming[0]) + " · version " + row.incoming[1];
  $("event-type").textContent = row.event;
  $("action-label").textContent = step ? (row.action === 0 ? "Skip arrival" : "Write slot " + row.action) : "Before any decision";
  $("slots").innerHTML = [0, 1].map((i) => `<div class="slot"><span>Memory slot ${i + 1}</span><strong>${keyName(slots[2 * i])}</strong><small>${slots[2 * i] === -1 ? "No fact retained" : "Version " + slots[2 * i + 1]}</small></div>`).join("");
  $("step-label").textContent = step + " / 8";
  $("previous-step").disabled = step === 0; $("next-step").disabled = step === 8;
  $("quiz").innerHTML = step < 8 ? '<p class="quiz-locked">Complete all eight decisions to reveal the terminal quiz.</p>' : episode.quiz.map((q, i) => `<div class="quiz-card"><span>Question ${i + 1} · key ${keyName(q.key)}</span><span class="${esc(q.outcome)}">${esc(q.outcome)}</span></div>`).join("") + `<div class="quiz-score">${pct(episode.accuracy, 0)}</div><p class="caption">Quiz accuracy for this episode</p>`;
  renderReward();
}
document.querySelectorAll("[data-tab]").forEach((button) => button.addEventListener("click", () => {
  state.tab = button.dataset.tab; stopPlayback();
  document.querySelectorAll("[data-tab]").forEach((item) => { item.classList.toggle("active", item === button); item.setAttribute("aria-selected", String(item === button)); });
  document.querySelectorAll(".view").forEach((view) => { view.hidden = view.id !== state.tab; });
  if (state.tab === "episode" && !state.episode && state.data) loadEpisode();
}));
$("study").addEventListener("change", loadStudy);
$("setting").addEventListener("change", loadStudy);
$("show-seeds").addEventListener("change", accuracyChart);
$("left-method").addEventListener("change", renderContrast);
$("right-method").addEventListener("change", renderContrast);
$("export-format").addEventListener("change", updateLinks);
$("load-episode").addEventListener("click", loadEpisode);
$("credit-rule").addEventListener("change", renderReward);
$("step").addEventListener("input", () => { stopPlayback(); renderEpisode(); });
$("previous-step").addEventListener("click", () => { stopPlayback(); $("step").value = Math.max(0, Number($("step").value) - 1); renderEpisode(); });
$("next-step").addEventListener("click", () => { stopPlayback(); $("step").value = Math.min(8, Number($("step").value) + 1); renderEpisode(); });
$("timeline").addEventListener("click", (event) => { const target = event.target.closest("[data-step]"); if (target) { stopPlayback(); $("step").value = target.dataset.step; renderEpisode(); } });
$("play").addEventListener("click", () => {
  if (state.timer) return stopPlayback();
  if (!state.episode) return;
  if (Number($("step").value) === 8) $("step").value = "0";
  $("play").textContent = "Pause";
  state.timer = setInterval(() => { $("step").value = Number($("step").value) + 1; renderEpisode(); if (Number($("step").value) === 8) stopPlayback(); }, 700);
});
loadStudy();
