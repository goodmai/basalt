import Foundation

extension WebAdminAssets {
    public static let chatJS = #"""
\#(workspaceJS)
(function () {
  "use strict";

  const THEME_KEY = "basalt.admin.theme.v1";
  const TOKEN_KEY = "basalt.admin.token.v1";

  let messages = [];
  let activeController = null;
  let pendingAttachment = null;

  function authHeaders(extra) {
    const headers = Object.assign({}, extra || {});
    const token = sessionStorage.getItem(TOKEN_KEY) || "";
    if (token) { headers["Authorization"] = "Bearer " + token; }
    return headers;
  }

  function sanitizeText(raw) {
    return String(raw || "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function resolveToolMediaURL(url) {
    if (typeof url === "string" && url.indexOf("basalt-tool-media:") === 0) {
      return "/tool-media/" + encodeURIComponent(url.slice("basalt-tool-media:".length));
    }
    return url;
  }

  function renderSafeRichText(container, rawText) {
    container.textContent = "";
    const parts = String(rawText || "").split("```");
    parts.forEach(function (segment, idx) {
      if (idx % 2 === 1) {
        const pre = document.createElement("pre");
        const code = document.createElement("code");
        const newline = segment.indexOf("\n");
        code.textContent = newline >= 0 ? segment.slice(newline + 1) : segment;
        pre.appendChild(code);
        container.appendChild(pre);
      } else if (segment.length > 0) {
        const p = document.createElement("p");
        p.textContent = segment;
        container.appendChild(p);
      }
    });
  }

  function appendMessageBubble(role, text, reasoning) {
    const transcript = document.getElementById("chat-transcript");
    const bubble = document.createElement("div");
    bubble.className = "msg " + (role === "user" ? "msg-user" : "msg-assistant");
    const reasonEl = document.createElement("div");
    reasonEl.className = "msg-reasoning" + (reasoning ? "" : " hidden");
    reasonEl.textContent = reasoning || "";
    const bodyEl = document.createElement("div");
    renderSafeRichText(bodyEl, text);
    bubble.appendChild(reasonEl);
    bubble.appendChild(bodyEl);
    transcript.appendChild(bubble);
    transcript.scrollTop = transcript.scrollHeight;
    return { bubble: bubble, reasonEl: reasonEl, bodyEl: bodyEl };
  }

  async function loadModels() {
    const res = await fetch("/v1/models", { headers: authHeaders() });
    if (!res.ok) { return; }
    const data = await res.json();
    const select = document.getElementById("chat-model-select");
    select.textContent = "";
    (data.data || []).forEach(function (m) {
      const opt = document.createElement("option");
      opt.value = m.id;
      opt.textContent = m.display_name || m.id;
      select.appendChild(opt);
    });
  }

  function downloadFile(filename, content, mime) {
    const blob = new Blob([content], { type: mime });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  }

  async function sendPrompt(ev) {
    ev.preventDefault();
    const input = document.getElementById("chat-input");
    const prompt = input.value.trim();
    if (!prompt || activeController) { return; }

    const effort = document.getElementById("reasoning-effort-toggle").value || "medium";
    const model = document.getElementById("chat-model-select").value || "local";
    const userContent = pendingAttachment
      ? [{ type: "text", text: prompt }, pendingAttachment]
      : prompt;
    messages.push({ role: "user", content: userContent, reasoning_effort: effort });
    appendMessageBubble("user", prompt, "");
    input.value = "";
    pendingAttachment = null;
    document.getElementById("attachment-pill").textContent = "";

    const assistantUI = appendMessageBubble("assistant", "", "");
    let fullText = "";
    let fullReason = "";
    activeController = new AbortController();
    document.getElementById("chat-stop").classList.remove("hidden");
    document.getElementById("chat-send").disabled = true;

    try {
      const res = await fetch("/v1/chat/completions", {
        method: "POST",
        signal: activeController.signal,
        headers: authHeaders({ "Content-Type": "application/json" }),
        body: JSON.stringify({
          model: model,
          stream: true,
          reasoning_effort: effort,
          messages: messages.map(function (m) { return { role: m.role, content: m.content }; })
        })
      });
      if (!res.ok || !res.body) {
        renderSafeRichText(assistantUI.bodyEl, "Request failed (" + res.status + ")");
      } else {
        const reader = res.body.getReader();
        const decoder = new TextDecoder();
        let buffer = "";
        while (true) {
          const step = await reader.read();
          if (step.done) { break; }
          buffer += decoder.decode(step.value, { stream: true });
          const lines = buffer.split("\n");
          buffer = lines.pop() || "";
          lines.forEach(function (line) {
            if (!line.startsWith("data: ")) { return; }
            const payload = line.slice(6).trim();
            if (!payload || payload === "[DONE]") { return; }
            try {
              const chunk = JSON.parse(payload);
              const delta = (chunk.choices && chunk.choices[0] && chunk.choices[0].delta) || {};
              if (delta.reasoning_content || delta.reasoning) {
                fullReason += (delta.reasoning_content || delta.reasoning);
                assistantUI.reasonEl.textContent = fullReason;
                assistantUI.reasonEl.classList.remove("hidden");
              }
              if (delta.content) {
                fullText += delta.content;
                renderSafeRichText(assistantUI.bodyEl, fullText);
              }
            } catch (_) {}
          });
        }
        messages.push({ role: "assistant", content: fullText, reasoning: fullReason });
      }
    } catch (err) {
      if (err && err.name === "AbortError") {
        renderSafeRichText(assistantUI.bodyEl, fullText + "\n[cancelled]");
      } else {
        renderSafeRichText(assistantUI.bodyEl, "Stream error: " + sanitizeText(err));
      }
    } finally {
      activeController = null;
      document.getElementById("chat-stop").classList.add("hidden");
      document.getElementById("chat-send").disabled = false;
    }
  }

  document.addEventListener("DOMContentLoaded", function () {
    const savedTheme = localStorage.getItem(THEME_KEY) || "light";
    document.documentElement.setAttribute("data-theme", savedTheme);
    document.getElementById("theme-toggle").addEventListener("click", function () {
      const next = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
      document.documentElement.setAttribute("data-theme", next);
      localStorage.setItem(THEME_KEY, next);
    });
    document.getElementById("chat-form").addEventListener("submit", sendPrompt);
    document.getElementById("chat-stop").addEventListener("click", function () {
      if (activeController) { activeController.abort(); }
    });
    document.getElementById("media-upload").addEventListener("change", function (ev) {
      const file = ev.target.files && ev.target.files[0];
      if (!file) { return; }
      const reader = new FileReader();
      reader.onload = function () {
        if (file.type.startsWith("image/")) {
          pendingAttachment = { type: "image_url", image_url: { url: String(reader.result) } };
        } else {
          pendingAttachment = { type: "input_audio", input_audio: { data: String(reader.result), format: file.type } };
        }
        document.getElementById("attachment-pill").textContent = file.name;
      };
      reader.readAsDataURL(file);
    });
    document.getElementById("chat-export-json").addEventListener("click", function () {
      downloadFile("basalt-chat.json", JSON.stringify(messages, null, 2), "application/json");
    });
    document.getElementById("chat-export-md").addEventListener("click", function () {
      const md = messages.map(function (m) {
        return "## " + m.role + "\n\n" + (typeof m.content === "string" ? m.content : JSON.stringify(m.content));
      }).join("\n\n");
      downloadFile("basalt-chat.md", md, "text/markdown");
    });
    const locale = localStorage.getItem("basalt.admin.locale.v1") || "en";
    fetch("/admin/assets/i18n.json", { headers: authHeaders() })
      .then(response => {
        if (!response.ok) throw new Error("Localization unavailable");
        return response.json();
      })
      .then(({ locales }) => {
        const dict = locales[locale] || locales.en;
        document.documentElement.lang = locales[locale] ? locale : "en";
        document.documentElement.dir = document.documentElement.lang === "ar" ? "rtl" : "ltr";
        document.querySelectorAll("[data-i18n]").forEach(element => {
          const key = element.dataset.i18n;
          if (Object.hasOwn(dict, key)) element.textContent = dict[key];
        });
      }).catch(() => {});
    loadModels();
  });
})();
"""#
}
