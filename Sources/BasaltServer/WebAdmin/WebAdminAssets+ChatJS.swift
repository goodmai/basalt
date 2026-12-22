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

  let i18nCatalog = {};
  let chatRoute, displayedRoute, assets, pendingFile;
  let chatMessage = "", revoked = false;
\#(simpleJS)

  function showRoute(message = "", route = chatRoute) {
    chatMessage = message;
    displayedRoute = route;
    const label = document.getElementById("simple-chat");
    label.dataset.bound = String(!message && !!route?.current);
    label.dataset.access = String(message === "access");
    if (message) {
      const hint = message === "waiting" || message === "unbound" || message === "access" ? "" : " " + simple.text("retry");
      label.textContent = simple.text(message) + hint;
    } else if (route?.current) {
      label.textContent = [simple.text("chat"), simple.describe(route.current), simple.text("version"), route.version].join(" · ");
    } else {
      label.textContent = "";
    }
  }

  function blockChat() {
    revoked = true;
    activeController?.abort();
    assets?.abort();
    chatRoute = null;
    simple.reset("access");
    const select = document.getElementById("chat-model-select");
    select.replaceChildren();
    select.disabled = true;
    document.getElementById("chat-retry-assets").hidden = true;
    document.getElementById("chat-error").textContent = "";
    showRoute("access");
  }

  function onAccessDenied(failedOwner) {
    if (failedOwner !== simple.key()) return;
    sessionStorage.removeItem(TOKEN_KEY);
    blockChat();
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

  function applyCatalog(locales) {
    const locale = localStorage.getItem("basalt.admin.locale.v1") || "en";
    const dict = locales[locale] || locales.en;
    if (!dict || typeof dict !== "object") throw new Error();
    i18nCatalog = locales;
    document.documentElement.lang = locales[locale] ? locale : "en";
    document.documentElement.dir = document.documentElement.lang === "ar" ? "rtl" : "ltr";
    simple.render();
    showRoute(chatMessage, displayedRoute);
    document.querySelectorAll("[data-i18n]").forEach(element => {
      const key = element.dataset.i18n;
      if (Object.hasOwn(dict, key)) element.textContent = dict[key];
    });
  }

  function applyModels(models) {
    if (chatRoute?.current || displayedRoute?.current) return;
    if (!Array.isArray(models)) throw new Error();
    const select = document.getElementById("chat-model-select");
    const current = select.value;
    const options = models.map(m => {
      if (typeof m.id !== "string" || !m.id) throw new Error();
      const opt = document.createElement("option");
      opt.value = m.id;
      opt.textContent = m.display_name || m.id;
      opt.selected = m.id === current;
      return opt;
    });
    select.replaceChildren(...options);
  }

  async function loadAsset(op, url, apply) {
    const response = await simple.request(url, op);
    const data = await response.json();
    simple.checkOwner(op);
    apply(data);
  }

  async function loadAssets() {
    if (revoked || assets) return;
    const retry = document.getElementById("chat-retry-assets");
    retry.hidden = true;
    const controller = assets = new AbortController();
    const op = {owner: simple.key(), signal: controller.signal};
    const results = await Promise.allSettled([
      loadAsset(op, "/admin/assets/i18n.json", data => applyCatalog(data.locales)),
      loadAsset(op, "/v1/models", data => applyModels(data.data))
    ]);
    if (controller !== assets) return;
    assets = null;
    if (!op.signal.aborted && op.owner === simple.key()) retry.hidden = results.every(r => r.status === "fulfilled");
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

  function setAttachment(file) {
    pendingAttachment = file;
    pendingFile = null;
    document.getElementById("media-upload").value = "";
    document.getElementById("attachment-pill").textContent = file?.name || "";
    document.getElementById("chat-remove").hidden = !file;
  }

  function readAttachment(ev) {
    const file = ev.target.files?.[0];
    if (!file) return;
    pendingFile?.abort();
    document.getElementById("chat-error").textContent = "";
    setAttachment({name: file.name, type: file.type});
    if (file.size > 25 * 1024 * 1024 || !file.type) {
      document.getElementById("chat-error").textContent = simple.text("attachment");
      return;
    }
    const reader = pendingFile = new FileReader();
    reader.onload = () => {
      if (pendingFile === reader) setAttachment({type: file.type, name: file.name, url: String(reader.result)});
    };
    reader.onerror = () => {
      if (pendingFile !== reader) return;
      pendingFile = null;
      document.getElementById("chat-error").textContent = simple.text("attachment");
    };
    reader.readAsDataURL(file);
  }

  function mediaPart(file, compose) {
    const formats = {
      "audio/wav": "wav", "audio/x-wav": "wav", "audio/wave": "wav", "audio/vnd.wave": "wav",
      "audio/mp3": "mp3", "audio/mpeg": "mp3", "audio/mpga": "mpga", "audio/m4a": "m4a",
      "audio/x-m4a": "m4a", "audio/mp4": "mp4", "audio/aac": "aac", "audio/flac": "flac",
      "audio/x-flac": "flac", "audio/aif": "aif", "audio/aiff": "aiff", "audio/x-aiff": "aiff",
      "audio/caf": "caf", "audio/x-caf": "caf"
    };
    const image = ["image/jpeg", "image/png", "image/webp", "image/heic"].includes(file.type);
    const format = Object.hasOwn(formats, file.type) && formats[file.type];
    const prefix = "data:" + file.type + ";base64,";
    if (!image && (!format || (!compose && !["wav", "mp3"].includes(format)))) throw "attachment";
    if (!file.url?.startsWith(prefix)) throw "attachment";
    const data = file.url.slice(prefix.length);
    const pad = data.endsWith("==") ? 2 : data.endsWith("=") ? 1 : 0;
    const count = data.length * 3 / 4 - pad;
    if (!data || data.length % 4 || count > (image ? 20 : 25) * 1024 * 1024 ||
        !/^[A-Za-z0-9+/]+={0,2}$/.test(data) || (pad === 2 && !/[AQgw]==$/.test(data)) ||
        (pad === 1 && !/[AEIMQUYcgkosw048]=$/.test(data))) throw "attachment";
    if (compose) return image ? {kind: "image", data} : {kind: "audio", data, format};
    return image ? {type: "image_url", image_url: {url: file.url}} : {type: "input_audio", input_audio: {data, format}};
  }

  function composeBody(prompt, media) {
    const turns = messages.map(({role, content}) => ({role, content}));
    turns.push({role: "user", content: prompt});
    return {text: turns.length === 1 ? prompt : JSON.stringify(turns), task: prompt, attachments: media ? [media] : []};
  }

  function composeAnswer(data) {
    if (data?.cancelled || data?.error) throw "pipelineError";
    const output = data?.output;
    for (const candidate of [output?.text, output?.system2?.text, data?.pipeline_response?.system2?.text, data?.system2?.text]) {
      if (typeof candidate === "string" && candidate.trim()) return candidate;
    }
    for (const key of ["json", "decision", "approval", "answers"]) {
      if (output && Object.hasOwn(output, key) && (key === "json" || output[key] != null)) {
        const value = output[key];
        if (typeof value !== "string") return JSON.stringify(value, null, 2);
        if (value.trim()) return value;
      }
    }
    throw "pipelineError";
  }

  function consumeDelta(payload, assistant, ui) {
    const chunk = JSON.parse(payload);
    if (chunk.error) throw "incomplete";
    const delta = chunk.choices?.[0]?.delta;
    const reason = delta?.reasoning_content || delta?.reasoning;
    if (typeof reason === "string" && reason) {
      assistant.reasoning += reason;
      ui.reasonEl.textContent = assistant.reasoning;
      ui.reasonEl.classList.remove("hidden");
    }
    if (typeof delta?.content === "string" && delta.content) {
      assistant.content += delta.content;
      renderSafeRichText(ui.bodyEl, assistant.content);
    }
  }

  async function streamReply(res, ui) {
    if (res.headers.get("Content-Type")?.split(";")[0].trim().toLowerCase() !== "text/event-stream") throw "incomplete";
    const assistant = {role: "assistant", content: "", reasoning: ""};
    const decoder = new TextDecoder("utf-8", {fatal: true});
    const reader = res.body.getReader();
    let buffer = "";
    try {
      while (true) {
        const {value, done} = await reader.read();
        buffer += decoder.decode(value, {stream: !done});
        const lines = buffer.split("\n");
        buffer = done ? "" : lines.pop();
        for (const line of lines) {
          if (/^event:\s*error$/.test(line.trim())) throw "incomplete";
          if (!line.startsWith("data:")) continue;
          const payload = line.slice(5).trim();
          if (payload === "[DONE]") {
            if (!assistant.content.trim()) throw "incomplete";
            return assistant;
          }
          if (payload) consumeDelta(payload, assistant, ui);
        }
        if (done) throw "incomplete";
      }
    } catch {
      throw "incomplete";
    } finally {
      try { await reader.cancel(); } catch {}
      reader.releaseLock();
    }
  }

  async function sendTurn(op, route, input, prompt) {
    const effort = document.getElementById("reasoning-effort-toggle").value || "medium";
    const target = route.current;
    const compose = target?.kind === "compose";
    const media = pendingAttachment && mediaPart(pendingAttachment, compose);
    const content = media && !compose ? [{type: "text", text: prompt}, media] : prompt;
    const user = {role: "user", content, reasoning_effort: effort};
    const body = compose ? composeBody(prompt, media) : {
      model: target?.modelID || document.getElementById("chat-model-select").value || "local",
      stream: true, reasoning_effort: effort,
      messages: [...messages, user].map(({role, content}) => ({role, content}))
    };
    const headers = target?.kind === "adapter" ? {"X-Basalt-Adapter": target.id} : {};
    const res = await simple.request(compose ? "/v1/pipeline" : "/v1/chat/completions", op, body, headers);
    simple.checkOwner(op);
    if (!res.body) throw "incomplete";
    const sent = appendMessageBubble("user", prompt, "");
    const ui = appendMessageBubble("assistant", "", "");
    try {
      let assistant;
      if (compose) {
        const answer = composeAnswer(await res.json());
        assistant = {role: "assistant", content: answer};
        ui.bodyEl.textContent = answer;
      } else {
        assistant = await streamReply(res, ui);
      }
      simple.checkOwner(op);
      if (!chatRoute) pinRoute(route);
      messages.push(user, assistant);
      input.value = "";
      setAttachment(null);
    } catch (error) {
      sent.bubble.remove();
      ui.bubble.remove();
      throw error;
    }
  }

  function pinRoute(route) {
    chatRoute = route;
    if (!route.current) return;
    const select = document.getElementById("chat-model-select");
    const option = document.createElement("option");
    option.value = option.textContent = route.current.modelID;
    select.replaceChildren(option);
    select.disabled = true;
  }

  function reportFailure(reason, resolving) {
    if (resolving) return showRoute(reason);
    showRoute(chatRoute?.unbound ? "unbound" : "");
    const code = ["incomplete", "attachment", "pipelineError", "stopped"].includes(reason)
      ? reason : typeof reason === "number" ? simple.failure(reason) : "failed";
    document.getElementById("chat-error").textContent = simple.text(code) + " " + simple.text("retry");
  }

  async function sendPrompt(ev) {
    ev.preventDefault();
    const input = document.getElementById("chat-input");
    const prompt = input.value.trim();
    const mode = document.documentElement.dataset.workspace;
    if (!prompt || activeController || pendingFile || mode === "labs") return;
    const owner = simple.key();
    if (revoked || (chatRoute && owner !== chatRoute.owner)) return blockChat();
    const controller = activeController = new AbortController();
    const op = {owner, signal: controller.signal};
    const select = document.getElementById("chat-model-select");
    document.getElementById("chat-error").textContent = "";
    document.getElementById("chat-stop").classList.remove("hidden");
    document.getElementById("chat-send").disabled = true;
    let resolving = !chatRoute && mode === "simple" && !!owner;
    try {
      let choice;
      if (resolving) {
        const attachment = pendingAttachment;
        showRoute("waiting");
        choice = await simple.resolve(op);
        simple.checkOwner(op);
        if (mode !== document.documentElement.dataset.workspace || input.value.trim() !== prompt ||
            pendingFile || pendingAttachment !== attachment) return showRoute("stopped");
        resolving = false;
      }
      const route = chatRoute || {owner, current: choice?.current, version: choice?.version, unbound: mode === "simple" && !owner};
      showRoute(route.unbound ? "unbound" : "", route);
      select.disabled = !!route.current;
      input.readOnly = document.getElementById("media-upload").disabled = document.getElementById("chat-remove").disabled = true;
      await sendTurn(op, route, input, prompt);
    } catch (error) {
      if (revoked || owner !== simple.key()) return blockChat();
      reportFailure(op.signal.aborted ? "stopped" : resolving ? simple.failure(error) : error, resolving);
    } finally {
      activeController = null;
      input.readOnly = document.getElementById("media-upload").disabled = document.getElementById("chat-remove").disabled = false;
      select.disabled = revoked || !!chatRoute?.current;
      document.getElementById("chat-stop").classList.add("hidden");
      document.getElementById("chat-send").disabled = false;
    }
  }

  window.addEventListener("pagehide", () => {
    activeController?.abort();
    assets?.abort();
    assets = null;
  });
  window.addEventListener("pageshow", event => {
    if (!event.persisted) return;
    if (revoked || (chatRoute && chatRoute.owner !== simple.key())) return blockChat();
    showRoute(chatRoute?.unbound || (!chatRoute && !simple.key()) ? "unbound" : "");
    loadAssets();
  });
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
    document.getElementById("media-upload").addEventListener("change", readAttachment);
    document.getElementById("chat-remove").addEventListener("click", () => {
      pendingFile?.abort();
      setAttachment(null);
      document.getElementById("chat-error").textContent = "";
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
    document.getElementById("chat-retry-assets").addEventListener("click", loadAssets);
    if (!simple.key()) showRoute("unbound");
    loadAssets();
  });
})();
"""#
}
