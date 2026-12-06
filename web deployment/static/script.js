document.addEventListener("DOMContentLoaded", () => {
  const form = document.getElementById("predict-form");
  const submitBtn = document.getElementById("submit-btn");

  const placeholder = document.getElementById("result-placeholder");
  const resultContent = document.getElementById("result-content");
  const errorBox = document.getElementById("result-error");

  const badge = document.getElementById("result-badge");
  const riskFill = document.getElementById("risk-bar-fill");
  const riskValue = document.getElementById("risk-score-value");
  const summaryEl = document.getElementById("result-summary");
  const factorsList = document.getElementById("factors-list");

  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    hide(errorBox);
    setLoading(true);

    const payload = collectPayload(form);

    try {
      const res = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await res.json();

      if (!res.ok) {
        throw new Error(data.error || "Prediction failed.");
      }

      renderResult(data);
    } catch (err) {
      showError(err.message || "Something went wrong. Please check your inputs and try again.");
    } finally {
      setLoading(false);
    }
  });

  function collectPayload(form) {
    const formData = new FormData(form);
    const payload = {};

    for (const [key, value] of formData.entries()) {
      payload[key] = value;
    }

    // Checkboxes that are unchecked don't appear in FormData at all —
    // explicitly set them to false so the backend always receives every field.
    form.querySelectorAll('input[type="checkbox"]').forEach((cb) => {
      payload[cb.name] = cb.checked;
    });

    return payload;
  }

  function renderResult(data) {
    hide(placeholder);
    show(resultContent);

    badge.textContent = data.will_fail ? "⚠ Failure Likely" : "✓ Operating Normally";
    badge.className = "badge " + (data.will_fail ? "danger" : "safe");

    const pct = Math.round(data.risk_score * 100);
    riskFill.style.width = pct + "%";
    riskValue.textContent = `${pct}% estimated risk of failure`;

    summaryEl.textContent = data.summary;

    factorsList.innerHTML = "";
    const maxAbs = Math.max(...data.top_factors.map((f) => Math.abs(f.contribution)), 0.0001);

    data.top_factors.forEach((f) => {
      const widthPct = Math.min(100, Math.round((Math.abs(f.contribution) / maxAbs) * 100));
      const el = document.createElement("div");
      el.className = "factor";
      el.innerHTML = `
        <div class="factor-top">
          <span>${escapeHtml(f.label)}</span>
          <span>${f.contribution > 0 ? "+" : ""}${f.contribution.toFixed(3)}</span>
        </div>
        <div class="factor-bar-track">
          <div class="factor-bar-fill ${f.contribution > 0 ? "up" : "down"}" style="width:${widthPct}%"></div>
        </div>
        <div class="factor-detail">${escapeHtml(f.sentence)}</div>
      `;
      factorsList.appendChild(el);
    });

    if (data.top_factors.length === 0) {
      factorsList.innerHTML = `<div class="factor-detail">No single factor stood out — all readings are close to typical.</div>`;
    }
  }

  function showError(msg) {
    hide(placeholder);
    hide(resultContent);
    errorBox.textContent = msg;
    show(errorBox);
  }

  function setLoading(isLoading) {
    submitBtn.disabled = isLoading;
    submitBtn.textContent = isLoading ? "Predicting…" : "Predict Failure Risk";
  }

  function show(el) { el.classList.remove("hidden"); }
  function hide(el) { el.classList.add("hidden"); }

  function escapeHtml(str) {
    const div = document.createElement("div");
    div.textContent = str;
    return div.innerHTML;
  }
});
