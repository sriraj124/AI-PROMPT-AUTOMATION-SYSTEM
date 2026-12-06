const TASK_METADATA = {
  ecommerce_automation: {
    label: "Task 1 — Ecommerce Automation",
    criticality: "Medium Criticality",
    description:
      "Feasibility, benefits, operational risks, and mitigation strategies for medium-criticality ecommerce workflows.",
    samplePrompt:
      "Analyze feasibility, benefits, risks, and mitigation strategies for automating order support triage, catalog tagging, and standard return pre-screening in a mid-sized ecommerce store.",
  },
  medical_automation: {
    label: "Task 2 — Medical Domain Automation",
    criticality: "High Criticality",
    description:
      "5 advantages, 5 disadvantages, risks, and mitigations—emphasizing human oversight, patient safety, privacy, and AI strictly as decision support.",
    samplePrompt:
      "Evaluate AI-assisted clinical documentation and radiology triage decision support under mandatory physician supervision, highlighting 5 advantages, 5 disadvantages, safety/privacy risks, and mitigations.",
  },
  quantum_vs_ai: {
    label: "Task 3 — AI vs Quantum Computing",
    criticality: "Low / Medium / High",
    description:
      "Compares Low, Medium, and High criticality applications with 5 comparison points per tier, strengths, limitations, and suitable use cases.",
    samplePrompt:
      "Compare AI vs Quantum Computing across low-criticality content tasks, medium-criticality logistics optimization, and high-criticality clinical/financial workloads with 5 comparison points per tier.",
  },
};

function apiUrl(endpoint) {
  const cleanEndpoint = endpoint.replace(/^\/+/, "");
  const path = window.location.pathname || "/";
  const base = path.endsWith("/") ? path : `${path}/`;
  return `${base}${cleanEndpoint}`;
}

function isFileMode() {
  return window.location.protocol === "file:";
}

document.addEventListener("DOMContentLoaded", () => {
  const form = document.getElementById("chatForm");
  const taskSelect = document.getElementById("taskSelect");
  const modeSelect = document.getElementById("modeSelect");
  const criticalityBadge = document.getElementById("criticalityBadge");
  const taskSummaryLine = document.getElementById("taskSummaryLine");
  const medicalSafetyBanner = document.getElementById("medicalSafetyBanner");
  const demoModeBanner = document.getElementById("demoModeBanner");
  const promptInput = document.getElementById("promptInput");
  const charCounter = document.getElementById("charCounter");
  const useSampleBtn = document.getElementById("useSampleBtn");
  const generateBtn = document.getElementById("generateBtn");
  const errorBanner = document.getElementById("errorBanner");
  const welcomeCard = document.getElementById("welcomeCard");
  const messagesList = document.getElementById("messagesList");
  const statusDot = document.getElementById("statusDot");
  const statusLabel = document.getElementById("statusLabel");
  const hubBackLink = document.getElementById("hubBackLink");
  const themeToggleBtn = document.getElementById("themeToggleBtn");

  let liveStatusState = {
    dotClass: "status-dot is-pending",
    label: "Checking Gemini status...",
  };

  initTheme(themeToggleBtn);

  function updateTaskUI() {
    const taskId = taskSelect.value;
    const meta = TASK_METADATA[taskId];
    if (!meta) return;

    criticalityBadge.textContent = meta.criticality;
    taskSummaryLine.textContent = meta.description;
    medicalSafetyBanner.classList.toggle("hidden", taskId !== "medical_automation");
  }

  function updateModeUI() {
    const isDemo = modeSelect && modeSelect.value === "demo";
    if (demoModeBanner) {
      demoModeBanner.classList.toggle("hidden", !isDemo);
    }

    if (isDemo) {
      statusDot.className = "status-dot is-pending";
      statusLabel.textContent = "Offline Demo Mode · Local Samples";
    } else {
      statusDot.className = liveStatusState.dotClass;
      statusLabel.textContent = liveStatusState.label;
    }
  }

  function updateCounter() {
    charCounter.textContent = `${promptInput.value.length} / 2000 · Ctrl+Enter to send`;
  }

  function showError(message) {
    errorBanner.textContent = message;
    errorBanner.classList.remove("hidden");
  }

  function clearError() {
    errorBanner.textContent = "";
    errorBanner.classList.add("hidden");
  }

  function setBusy(busy) {
    generateBtn.disabled = busy;
    taskSelect.disabled = busy;
    if (modeSelect) modeSelect.disabled = busy;
    generateBtn.textContent = busy ? "Generating..." : "Generate Response";
  }

  async function refreshStatus() {
    if (isFileMode()) {
      liveStatusState = {
        dotClass: "status-dot is-pending",
        label: "Preview Mode (run run.bat for live backend)",
      };
      updateModeUI();
      return;
    }

    try {
      const response = await fetch(apiUrl("api/status"), { method: "GET" });
      const data = await response.json();
      if (!response.ok || !data.ok) {
        throw new Error("Status check failed");
      }

      if (data.is_combined && hubBackLink) {
        hubBackLink.classList.remove("hidden");
      }

      const gemini = data.gemini || {};
      if (gemini.configured) {
        liveStatusState = {
          dotClass: "status-dot is-ready",
          label: `Gemini Ready · ${gemini.model || "gemini-2.5-flash"}`,
        };
      } else {
        liveStatusState = {
          dotClass: "status-dot is-pending",
          label: "API Key Missing (.env)",
        };
      }
    } catch (_err) {
      liveStatusState = {
        dotClass: "status-dot is-error",
        label: "Backend Unavailable",
      };
    }

    updateModeUI();
  }

  document.querySelectorAll(".starter-card").forEach((btn) => {
    btn.addEventListener("click", () => {
      const taskId = btn.dataset.taskId;
      if (!taskId || !TASK_METADATA[taskId]) return;
      taskSelect.value = taskId;
      updateTaskUI();
      promptInput.value = TASK_METADATA[taskId].samplePrompt;
      updateCounter();
      clearError();
      promptInput.focus();
    });
  });

  taskSelect.addEventListener("change", () => {
    updateTaskUI();
    clearError();
  });

  if (modeSelect) {
    modeSelect.addEventListener("change", () => {
      updateModeUI();
      clearError();
    });
  }

  promptInput.addEventListener("input", () => {
    updateCounter();
    if (promptInput.value.trim()) {
      clearError();
    }
  });

  promptInput.addEventListener("keydown", (event) => {
    if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
      event.preventDefault();
      form.requestSubmit();
    }
  });

  useSampleBtn.addEventListener("click", () => {
    const meta = TASK_METADATA[taskSelect.value];
    if (!meta) return;
    promptInput.value = meta.samplePrompt;
    updateCounter();
    clearError();
    promptInput.focus();
  });

  form.addEventListener("submit", async (event) => {
    event.preventDefault();

    const taskId = taskSelect.value;
    const mode = modeSelect ? modeSelect.value : "live";
    const promptText = promptInput.value.trim();

    if (!promptText) {
      showError("Please enter a prompt or describe your scenario before generating a response.");
      promptInput.focus();
      return;
    }

    if (promptText.length > 2000) {
      showError("Prompt input must be 2,000 characters or fewer.");
      return;
    }

    if (isFileMode()) {
      showError(
        "The page was opened directly as a local file. Double-click run.bat in project1_prompt_automation to start the Flask backend."
      );
      return;
    }

    clearError();
    setBusy(true);
    if (welcomeCard) {
      welcomeCard.classList.add("hidden");
    }

    const modeTag = mode === "demo" ? "Offline Demo" : "Live Gemini";
    appendUserBubble(
      messagesList,
      `${TASK_METADATA[taskId]?.label || taskId} · ${modeTag}`,
      promptText
    );
    const thinkingCard = appendThinkingCard(messagesList, mode);
    thinkingCard.scrollIntoView({ behavior: "smooth", block: "end" });

    try {
      const controller = new AbortController();
      const timeoutId = setTimeout(() => controller.abort(), 190000);
      const response = await fetch(apiUrl("api/run"), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          task_id: taskId,
          prompt: promptText,
          mode,
        }),
        signal: controller.signal,
      });
      clearTimeout(timeoutId);

      const rawText = await response.text();
      let payload = null;
      try {
        payload = rawText ? JSON.parse(rawText) : null;
      } catch (_parseErr) {
        throw new Error(`Server returned an unexpected non-JSON response (HTTP ${response.status}).`);
      }

      if (!response.ok || !payload || !payload.ok || !payload.result) {
        throw new Error((payload && payload.error) || `Request failed with HTTP ${response.status}.`);
      }

      renderAssistantCard(thinkingCard, payload, showError);
      promptInput.value = "";
      updateCounter();
      thinkingCard.scrollIntoView({ behavior: "smooth", block: "start" });
    } catch (err) {
      thinkingCard.remove();
      if (err && err.name === "AbortError") {
        showError("Request timed out waiting for Gemini (190s). Please try again.");
      } else {
        showError((err && err.message) || "Unable to fetch response from the Flask backend.");
      }
    } finally {
      setBusy(false);
    }
  });

  updateTaskUI();
  updateModeUI();
  updateCounter();
  refreshStatus();
});

function initTheme(button) {
  const saved = localStorage.getItem("promptStudioTheme");
  const initial = saved === "light" ? "light" : "dark";
  applyTheme(initial, button);

  button.addEventListener("click", () => {
    const current = document.documentElement.getAttribute("data-theme") === "light" ? "light" : "dark";
    const next = current === "dark" ? "light" : "dark";
    localStorage.setItem("promptStudioTheme", next);
    applyTheme(next, button);
  });
}

function applyTheme(theme, button) {
  document.documentElement.setAttribute("data-theme", theme);
  button.textContent = theme === "dark" ? "Light Mode" : "Dark Mode";
}

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined && text !== null) node.textContent = text;
  return node;
}

function appendUserBubble(container, taskLabel, promptText) {
  const row = el("div", "user-row");
  const bubble = el("div", "user-bubble");
  bubble.appendChild(el("div", "user-bubble-meta", taskLabel));
  bubble.appendChild(el("div", "user-bubble-text", promptText));
  row.appendChild(bubble);
  container.appendChild(row);
}

function appendThinkingCard(container, mode) {
  const card = el("article", "assistant-card");
  const row = el("div", "thinking-row");
  const dots = el("div", "typing-dots");
  dots.appendChild(document.createElement("span"));
  dots.appendChild(document.createElement("span"));
  dots.appendChild(document.createElement("span"));
  row.appendChild(dots);
  const label =
    mode === "demo"
      ? "Preparing Offline Demo sample response..."
      : "Generating structured response with Gemini & LangChain...";
  row.appendChild(el("span", null, label));
  card.appendChild(row);
  container.appendChild(card);
  return card;
}

function createListBlock(title, items, ordered = false) {
  const block = el("div", "result-block");
  block.appendChild(el("h4", null, title));
  const list = document.createElement(ordered ? "ol" : "ul");
  (items || []).forEach((item) => {
    list.appendChild(el("li", null, item));
  });
  block.appendChild(list);
  return block;
}

function renderAssistantCard(card, payload, onError) {
  card.replaceChildren();

  const header = el("div", "assistant-card-header");
  const titleWrap = el("div", "assistant-title-wrap");
  titleWrap.appendChild(el("h3", "assistant-title", payload.title || "Generated Response"));
  if (payload.criticality) {
    titleWrap.appendChild(el("span", "assistant-badge", payload.criticality));
  }
  if (payload.is_demo) {
    titleWrap.appendChild(el("span", "assistant-badge is-demo", "Offline Demo"));
  }
  header.appendChild(titleWrap);

  const copyBtn = el("button", "copy-btn", "Copy Response");
  copyBtn.type = "button";
  const formattedText = formatPayloadAsText(payload);
  copyBtn.addEventListener("click", async () => {
    const ok = await copyToClipboard(formattedText);
    if (ok) {
      copyBtn.textContent = "Copied!";
      copyBtn.classList.add("is-copied");
      setTimeout(() => {
        copyBtn.textContent = "Copy Response";
        copyBtn.classList.remove("is-copied");
      }, 2000);
    } else if (onError) {
      onError("Unable to copy automatically. Please select and copy the response text.");
    }
  });
  header.appendChild(copyBtn);
  card.appendChild(header);

  if (payload.is_demo) {
    const demoNote = el("div", "summary-box demo-highlight");
    demoNote.appendChild(el("strong", null, "Offline Demo Mode: "));
    demoNote.appendChild(
      document.createTextNode(
        payload.demo_notice ||
          "Deterministic local sample response (not generated by Gemini AI)."
      )
    );
    card.appendChild(demoNote);
  }

  const body = el("div", "assistant-body");
  renderTaskBody(body, payload);
  card.appendChild(body);
}

function renderTaskBody(container, payload) {
  const { task_id: taskId, result } = payload;

  if (taskId === "ecommerce_automation") {
    const summary = el("div", "summary-box");
    summary.appendChild(el("strong", null, "Summary: "));
    summary.appendChild(document.createTextNode(result.summary || ""));
    container.appendChild(summary);

    if (result.feasibility_rating) {
      container.appendChild(el("div", "rating-pill", `Feasibility: ${result.feasibility_rating}`));
    }

    const grid = el("div", "result-grid");
    grid.appendChild(createListBlock("Feasibility Assessment", result.feasibility_points));
    grid.appendChild(createListBlock("Key Benefits", result.benefits));
    grid.appendChild(createListBlock("Operational Risks", result.risks));
    grid.appendChild(createListBlock("Mitigation Strategies", result.mitigations));
    container.appendChild(grid);
    return;
  }

  if (taskId === "medical_automation") {
    const notice = el("div", "summary-box oversight-highlight");
    notice.appendChild(el("strong", null, "Human Oversight, Patient Safety & Privacy: "));
    notice.appendChild(document.createTextNode(result.human_oversight_notice || ""));
    container.appendChild(notice);

    const grid = el("div", "result-grid");
    grid.appendChild(createListBlock("5 Advantages (Decision Support)", result.pros, true));
    grid.appendChild(createListBlock("5 Disadvantages & Limitations", result.cons, true));
    grid.appendChild(createListBlock("Clinical & Privacy Risks", result.risks));
    grid.appendChild(createListBlock("Mitigation Strategies", result.mitigations));
    container.appendChild(grid);
    return;
  }

  if (taskId === "quantum_vs_ai") {
    const overview = el("div", "summary-box");
    overview.appendChild(el("strong", null, "Overview: "));
    overview.appendChild(document.createTextNode(result.overview || ""));
    container.appendChild(overview);

    const tableWrap = el("div", "table-wrap");
    const table = el("table", "comparison-table");

    const thead = document.createElement("thead");
    const headRow = document.createElement("tr");
    [
      "Criticality Level",
      "Suitable Use Cases",
      "AI Strengths & Limitations",
      "Quantum Strengths & Limitations",
      "Recommended Choice",
    ].forEach((heading) => {
      headRow.appendChild(el("th", null, heading));
    });
    thead.appendChild(headRow);
    table.appendChild(thead);

    const tbody = document.createElement("tbody");
    (result.comparisons || []).forEach((row) => {
      const tr = document.createElement("tr");
      tr.appendChild(el("td", "tier-cell", row.criticality_level));
      tr.appendChild(el("td", null, row.suitable_use_cases));
      tr.appendChild(el("td", null, row.ai_strengths_and_limitations));
      tr.appendChild(el("td", null, row.quantum_strengths_and_limitations));
      tr.appendChild(el("td", null, row.recommended_choice));
      tbody.appendChild(tr);
    });
    table.appendChild(tbody);
    tableWrap.appendChild(table);
    container.appendChild(tableWrap);

    container.appendChild(
      el("h4", "section-subheading", "Five Comparison Points per Criticality Level")
    );
    const tierGrid = el("div", "result-grid");
    (result.comparisons || []).forEach((row) => {
      tierGrid.appendChild(
        createListBlock(`${row.criticality_level} — 5 Comparison Points`, row.five_comparison_points, true)
      );
    });
    container.appendChild(tierGrid);

    container.appendChild(createListBlock("Key Takeaways", result.key_takeaways));
    return;
  }

  throw new Error(`Unsupported task_id '${taskId}' in response.`);
}

function formatPayloadAsText(payload) {
  const { task_id: taskId, title, prompt, is_demo: isDemo, demo_notice: demoNotice, result } = payload;
  const lines = [`# ${title}`];
  if (isDemo) {
    lines.push(`[Offline Demo Mode] ${demoNotice || "Local sample response (not generated by Gemini AI)."}`);
  }
  lines.push(`Prompt: ${prompt || ""}`, "");

  const appendList = (heading, items, ordered = false) => {
    lines.push(`## ${heading}`);
    (items || []).forEach((item, idx) => {
      lines.push(ordered ? `${idx + 1}. ${item}` : `- ${item}`);
    });
    lines.push("");
  };

  if (taskId === "ecommerce_automation") {
    lines.push(`Summary: ${result.summary || ""}`);
    lines.push(`Feasibility Rating: ${result.feasibility_rating || ""}`, "");
    appendList("Feasibility Assessment", result.feasibility_points);
    appendList("Key Benefits", result.benefits);
    appendList("Operational Risks", result.risks);
    appendList("Mitigation Strategies", result.mitigations);
  } else if (taskId === "medical_automation") {
    lines.push(`Human Oversight, Patient Safety & Privacy: ${result.human_oversight_notice || ""}`, "");
    appendList("5 Advantages (Decision Support)", result.pros, true);
    appendList("5 Disadvantages & Limitations", result.cons, true);
    appendList("Clinical & Privacy Risks", result.risks);
    appendList("Mitigation Strategies", result.mitigations);
  } else if (taskId === "quantum_vs_ai") {
    lines.push(`Overview: ${result.overview || ""}`, "");
    (result.comparisons || []).forEach((row) => {
      lines.push(`## ${row.criticality_level}`);
      lines.push(`- Suitable Use Cases: ${row.suitable_use_cases}`);
      lines.push(`- AI Strengths & Limitations: ${row.ai_strengths_and_limitations}`);
      lines.push(`- Quantum Strengths & Limitations: ${row.quantum_strengths_and_limitations}`);
      lines.push(`- Recommended Choice: ${row.recommended_choice}`);
      lines.push("");
      appendList(`${row.criticality_level} — 5 Comparison Points`, row.five_comparison_points, true);
    });
    appendList("Key Takeaways", result.key_takeaways);
  }

  return lines.join("\n").trim();
}

async function copyToClipboard(text) {
  if (navigator.clipboard && window.isSecureContext) {
    try {
      await navigator.clipboard.writeText(text);
      return true;
    } catch (_err) {
      // Fallback below
    }
  }

  const temp = document.createElement("textarea");
  temp.value = text;
  temp.setAttribute("readonly", "");
  temp.style.position = "fixed";
  temp.style.left = "-9999px";
  document.body.appendChild(temp);
  temp.select();
  let ok = false;
  try {
    ok = document.execCommand("copy");
  } catch (_err) {
    ok = false;
  }
  document.body.removeChild(temp);
  return ok;
}
