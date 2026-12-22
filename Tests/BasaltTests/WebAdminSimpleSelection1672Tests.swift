import Foundation
import JavaScriptCore
import Testing
@testable import BasaltServer

@Suite("Web Admin selection for new Simple chats (#1672)")
struct WebAdminSimpleSelection1672Tests {
    private static let environment = #"""
    const nodes = {}, calls = [], resources = [], reads = [];
    let released = 0, cancelled = 0;
    function element() {
      const flags = new Set();
      return {
        children: [], events: {}, dataset: {}, value: "", textContent: "", disabled: false,
        classList: {remove: k => flags.delete(k), add: k => flags.add(k), contains: k => flags.has(k), toggle() {}},
        setAttribute() {}, removeAttribute() {}, reset() {}, focus() { document.activeElement = this; },
        addEventListener(name, fn) {
          const first = this.events[name];
          this.events[name] = first ? ev => { first(ev); fn(ev); } : fn;
        },
        append(...items) { this.children.push(...items); },
        appendChild(child) { child.parent = this; this.children.push(child); },
        remove() { this.parent.children = this.parent.children.filter(c => c !== this); },
        replaceChildren(...items) { this.children = items.filter(Boolean); },
        querySelector() { return element(); }, querySelectorAll() { return []; }
      };
    }
    const el = id => nodes[id] ??= element();
    const field = id => el("simple-" + id);
    const root = {...element(), lang:"en", dataset:{workspace:"simple"}};
    const document = {...element(), documentElement:root, getElementById:el, createElement:element};
    const choices = ["simple", "advanced", "pro", "labs"].map(mode => ({...element(), dataset:{mode}}));
    const choose = mode => choices.find(item => item.dataset.mode === mode).events.click();
    document.querySelectorAll = selector => selector === ".workspace [data-mode]" ? choices : [];
    const window = {...element(), location:{origin:"admin"}, clearTimeout() {}, setInterval(fn) { this.tick = fn; }};
    class MutationObserver { observe() {} }
    const tokenKey = "basalt.admin.token.v1";
    const sessionStorage = {
      token:"fixture", removed:0,
      getItem(key) { return key === tokenKey ? this.token : null; },
      setItem(key, value) { if (key === tokenKey) this.token = value; },
      removeItem(key) { if (key === tokenKey) { this.token = null; this.removed++; } }
    };
    const localStorage = {getItem() { return null; }, setItem() {}};
    if (typeof AbortController === "undefined") {
      globalThis.AbortController = class {
        constructor() { this.signal = {aborted:false}; }
        abort() { this.signal.aborted = true; }
      };
    }
    if (typeof TextDecoder === "undefined") {
      globalThis.TextDecoder = class {
        constructor() { this.pending = ""; }
        decode(bytes = [], options = {}) {
          const encoded = Array.from(bytes, b => "%" + b.toString(16).padStart(2, "0")).join("");
          this.pending += encoded;
          try {
            const value = decodeURIComponent(this.pending);
            this.pending = "";
            return value;
          } catch (e) {
            if (!options.stream) throw e;
            return "";
          }
        }
      };
    }
    function utf8(text) {
      const bytes = encodeURIComponent(text).replace(/%([\da-f]{2})/ig, (_, hex) => String.fromCharCode(parseInt(hex, 16)));
      return Uint8Array.from(bytes, c => c.charCodeAt(0));
    }
    class FileReader { readAsDataURL(file) { this.result = file.url; this.onload(); } }
    const fetch = (url, opts) => new Promise((ok, fail) => {
      const destination = ["/admin/assets/i18n.json", "/v1/models"].includes(url) ? resources : calls;
      destination.push({url, opts, ok, fail});
    });
    function respond(call, data, status = 200) {
      call.ok({
        status, ok:status >= 200 && status < 300, body:status === 204 ? null : {},
        json:async () => data === undefined ? JSON.parse("bad") : JSON.parse(JSON.stringify(data))
      });
    }
    const reply = (n, data, status) => respond(calls[n], data, status);
    const privateFetch = c => c.opts.cache === "no-store" && c.opts.mode === "same-origin" && c.opts.redirect === "error";
    const body = n => JSON.parse(calls[n].opts.body);
    const tap = id => field(id).events.click();
    const uid = n => "ABCDEF00-0000-4000-8000-" + String(n).padStart(12, "0");
    const empty = {version:"empty", canRollback:false};
    const base = {modelID:"org/base", id:"org/base", kind:"model", revision:"a".repeat(64)};
    const adapter = {...base, id:"math", kind:"adapter", revision:"b".repeat(64)};
    const preset = {...base, id:"daily", kind:"compose", revision:"c".repeat(64)};
    const saved = current => ({version:uid(1), current, canRollback:true});
    const active = {name:"daily", pipelines:["default"], models:[{name:"chat", state:"ready", source:"org/base"}]};
    function openPanel(mode, state = empty, compose = active, id = "org/base") {
      root.dataset.workspace = mode;
      field("panel").open = true;
      const n = calls.length;
      field("panel").events.toggle();
      reply(n, state);
      reply(n + 1, {model_loaded:true, current_model_id:id});
      reply(n + 2, compose, compose ? 200 : 404);
    }
    const preview = (proposed, current) => ({
      version:current ? uid(1) : "empty", token:uid(2), rollback:!!current, current, proposed
    });
    function type(value) {
      field("name").value = value;
      field("name").events.input();
    }
    function send(text) {
      el("chat-input").value = text;
      el("chat-form").events.submit({preventDefault() {}});
    }
    function attach(type, url = "data:" + type + ";base64,QQ==") {
      const file = {type, name:"upload", url};
      el("media-upload").events.change({target:{files:[file]}});
    }
    function serve(n, parts, type = "text/event-stream; charset=utf-8") {
      const reader = {
        read() {
          if (!parts) return new Promise((ok, fail) => reads.push({ok, fail}));
          return Promise.resolve(parts.length ? {value:parts.shift(), done:false} : {done:true});
        },
        async cancel() { cancelled++; },
        releaseLock() { released++; }
      };
      calls[n].ok({status:200, ok:true, headers:{get:() => type}, body:{getReader:() => reader}});
    }
    const frame = text => "data: " + JSON.stringify({choices:[{delta:{content:text}}]}) + "\r\n\r\n";
    function stream(n, answer) {
      const bytes = utf8(frame(answer) + "data: [DONE]\n\n");
      const mid = Math.max(2, bytes.findIndex(v => v >= 128) + 1);
      serve(n, [bytes.slice(0,mid), bytes.slice(mid,-5), bytes.slice(-5)]);
    }
    const errorText = () => el("chat-error").textContent;
    const draft = () => el("chat-input").value;
    const transcript = () => el("chat-transcript").children.length;
    const bannerVisible = () => root.dataset.workspace === "simple" || field("chat").dataset.bound === "true" || field("chat").dataset.access === "true";
    const cached = () => window.events.pageshow({persisted:true});
    """#

    @MainActor
    func run(_ steps: [String], chat: Bool = false) throws -> String {
        let context = try #require(JSContext())
        var result = ""
        let boot = chat
            ? [Self.environment, WebAdminAssets.chatJS, "document.events.DOMContentLoaded();"]
            : [Self.environment, WebAdminAssets.dashboardJS]
        for script in boot + steps {
            let value = context.evaluateScript(script)
            try #require(context.exception == nil)
            result = value?.toString() ?? ""
        }
        return result
    }

    @Test("History never points back to the same selection or to a reserved adapter")
    @MainActor
    func invalidHistory() throws {
        let result = try run([
            #"openPanel("pro", {...saved(adapter),previous:adapter});"#,
            #"const rejected = field("state").hidden; openPanel("pro",saved({...adapter,id:"none"}));"#,
            #"[rejected,field("state").hidden,field("confirm").disabled,calls.length].join(",")"#
        ])
        #expect(result == "true,true,true,6")
    }

    @Test("Both offline pages include the same localized controls and styling")
    func assets() throws {
        for page in [WebAdminAssets.dashboardHTML, WebAdminAssets.chatHTML] {
            #expect(page.contains(WebAdminAssets.simpleHTML))
            #expect(page.contains("id=\"simple-heading\" tabindex=\"-1\""))
        }
        for script in [WebAdminAssets.dashboardJS, WebAdminAssets.chatJS] {
            #expect(script.contains(WebAdminAssets.simpleJS))
        }
        #expect(WebAdminAssets.stylesheetCSS.contains(WebAdminAssets.simpleCSS))
        let visibility = #"html:not([data-workspace="simple"]) #simple-chat:not([data-bound="true"]):not([data-access="true"])"#
        #expect(WebAdminAssets.simpleCSS.contains(visibility))
        #expect(WebAdminI18n.verifyParity().isEmpty)
        #expect(!WebAdminI18n.simpleKeys.isEmpty)
        #expect(WebAdminI18n.simpleKeys == WebAdminI18n.simpleRussian.keys.sorted())
        for key in WebAdminI18n.canonicalKeys where key.hasPrefix("simple.") {
            let english = try #require(WebAdminI18n.locales["en"]?[key])
            let russian = try #require(WebAdminI18n.locales["ru"]?[key])
            #expect(english != russian)
        }
    }
}

extension WebAdminSimpleSelection1672Tests {
    @Test("Advanced sends only the loaded model and explicit cancellation discards the preview")
    @MainActor
    func modelPreview() throws {
        let result = try run([
            #"openPanel("advanced");"#,
            #"tap("model"); reply(3, preview(base));"#,
            #"""
            const visible = field("proposed").textContent.includes(base.revision) && document.activeElement === field("heading");
            tap("cancel");
            reply(4, empty);
            """#,
            #"""
            [calls.length, calls.every(c => c.opts.headers.Authorization === "Bearer fixture"),
                calls[0].url, calls[0].opts.method, body(3).kind, body(3).modelID, body(3).id,
                body(3).version, visible, body(4).action, body(4).token === uid(2), field("review").hidden,
                field("version").textContent].join(",")
            """#
        ])
        #expect(result == "5,true,/admin/api/simple/selection,GET,model,org/base,org/base,empty,true,cancel,true,true,empty")
    }

    @Test("Labs validates the registered adapter name and cannot confirm the same preview twice")
    @MainActor
    func adapterPromotion() throws {
        let result = try run([
            #"openPanel("labs");"#,
            #"""
            type("../invalid");
            tap("adapter");
            const invalid = field("adapter").disabled && calls.length === 3;
            type("math");
            tap("adapter");
            reply(3, preview(adapter));
            """#,
            #"tap("confirm"); tap("confirm"); reply(4, saved(adapter));"#,
            #"""
            [invalid, body(3).kind, body(3).id, body(4).action, body(4).token === uid(2),
                body(4).version, calls.length, field("version").textContent === uid(1),
                field("current").textContent.includes("math"), field("rollback").disabled].join(",")
            """#
        ])
        #expect(result == "true,adapter,math,confirm,true,empty,5,true,true,false")
    }

    @Test("Pro offers a ready default Compose pipeline by preset name without applying a recipe")
    @MainActor
    func composePromotion() throws {
        let result = try run([
            #"openPanel("pro");"#,
            #"tap("compose"); reply(3, preview(preset));"#,
            #"tap("confirm"); reply(4, saved(preset));"#,
            #"""
            [calls[2].url, calls[2].opts.method, calls[3].url, body(3).action, body(3).kind, body(3).id,
                body(3).modelID, Object.keys(body(3)).length,
                field("current").textContent.includes("daily")].join(",")
            """#
        ])
        #expect(result == "/v1/compose,GET,/admin/api/simple/selection,preview,compose,daily,org/base,5,true")
    }

    @Test("Missing, refused, multi-model and non-default presets do not offer a Compose preview")
    @MainActor
    func unavailableCompose() throws {
        let result = try run([
            #"openPanel("pro", empty, null);"#,
            #"""
            const hidden = () => { tap("compose");
            return field("preset").hidden && field("compose").disabled;
            };
            const checks = [hidden()];
            openPanel("pro", empty, {...active,pipelines:["other"]});
            """#,
            #"checks.push(hidden()); openPanel("pro", empty, {...active,models:[active.models[0],active.models[0]]});"#,
            #"checks.push(hidden()); openPanel("pro", empty, {...active,models:[{...active.models[0], refusal:"busy"}]});"#,
            #"checks.push(hidden()); openPanel("pro", empty, {...active,models:[{...active.models[0], source:"org/other"}]});"#,
            #"checks.push(hidden()); [checks.every(Boolean), calls.length].join(",")"#
        ])
        #expect(result == "true,15")
    }

    @Test("The first rollback explicitly previews and confirms restoration of an empty choice")
    @MainActor
    func rollback() throws {
        let result = try run([
            #"openPanel("labs", saved(adapter));"#,
            #"tap("rollback"); reply(3, preview(undefined, adapter));"#,
            #"const before = field("proposed").textContent; tap("confirm"); reply(4, {version:uid(3),canRollback:false});"#,
            #"""
            [before, body(3).action, Object.keys(body(3)).length, body(4).action,
                body(4).version === uid(1), field("rollback").disabled,
                field("current").textContent === before].join(",")
            """#
        ])
        #expect(result == "No saved choice,rollback,2,confirm,true,true,true")
    }
}

extension WebAdminSimpleSelection1672Tests {
    @Test("A preview restores the exact former revision and consumes rollback after confirmation")
    @MainActor
    func previousChoice() throws {
        let result = try run([
            #"openPanel("labs", {...saved(adapter), previous:base});"#,
            #"tap("rollback"); reply(3, preview(base,adapter));"#,
            #"""
            const before = field("proposed").textContent.includes(base.revision);
            tap("confirm");
            reply(4, {version:uid(3),current:base,canRollback:false});
            """#,
            #"""
            [before, field("current").textContent.includes(base.revision), field("rollback").disabled,
                field("review").hidden].join(",")
            """#
        ])
        #expect(result == "true,true,true,true")
    }

    @Test("A rollback preview cannot replace the prior revision with a different one")
    @MainActor
    func staleRollback() throws {
        let result = try run([
            #"openPanel("pro", {...saved(adapter), previous:base});"#,
            #"tap("rollback"); reply(3, preview({...base,revision:"c".repeat(64)},adapter));"#,
            #"tap("confirm"); [calls.length, field("confirm").disabled, field("review").hidden].join(",")"#
        ])
        #expect(result == "4,true,true")
    }

    @Test("An uncertain commit requires a fresh GET and cannot replay a token")
    @MainActor
    func lostConfirmation() throws {
        let result = try run([
            #"openPanel("advanced");"#,
            #"tap("model"); reply(3, preview(base));"#,
            #"tap("confirm"); calls[4].fail(new Error());"#,
            #"""
            tap("confirm");
            const failed = field("review").hidden && field("status").textContent.includes("Confirmation");
            tap("refresh");
            reply(5, saved(base));
            reply(6, null, 503);
            reply(7, null, 404);
            """#,
            #"""
            [failed, calls.length, calls[5].opts.method,
                field("current").textContent.includes("org/base"), field("rollback").disabled].join(",")
            """#
        ])
        #expect(result == "true,8,GET,true,false")
    }

    @Test("An account change during preview cannot reveal or reuse the prior token")
    @MainActor
    func identity() throws {
        let result = try run([
            #"openPanel("advanced");"#,
            #"tap("model"); sessionStorage.token = "other"; reply(3,preview(base));"#,
            #"""
            tap("confirm");
            [calls.length, field("current").textContent, field("review").hidden,
                field("confirm").disabled].join(",")
            """#
        ])
        #expect(result == "4,,true,true")
    }

    @Test("A mismatched proposal cannot be confirmed and filesystem paths remain local")
    @MainActor
    func wrongTarget() throws {
        let result = try run([
            #"openPanel("advanced", empty, null, "/private/models/a");"#,
            #"tap("model"); reply(3, preview(base));"#,
            #"""
            tap("confirm");
            [field("review").hidden, calls.length, body(3).id, body(3).modelID,
                calls[3].opts.body.includes("/private/")].join(",")
            """#
        ])
        #expect(result == "true,4,local,local,false")
    }
}

extension WebAdminSimpleSelection1672Tests {
    @Test("A concurrent edit rejects the old proposal without retry or optimistic updates")
    @MainActor
    func staleConfirmation() throws {
        let result = try run([
            #"openPanel("pro");"#,
            #"tap("model"); reply(3, preview(base));"#,
            #"tap("confirm"); reply(4,null,409);"#,
            #"""
            tap("confirm");
            tap("model");
            [calls.length, field("review").hidden, field("state").hidden,
                field("status").textContent.includes("version")].join(",")
            """#
        ])
        #expect(result == "5,true,true,true")
    }

    @Test("Without credentials the panel makes no requests and cannot offer a preview")
    @MainActor
    func noAccess() throws {
        let result = try run([
            #"""
            sessionStorage.token = "";
            root.dataset.workspace = "advanced";
            field("panel").open = true;
            field("panel").events.toggle();
            """#,
            #"""
            tap("model");
            [calls.length,
                field("status").textContent.includes("administrator"),field("confirm").disabled].join(",")
            """#
        ])
        #expect(result == "0,true,true")
    }

    @Test("A 401 clears the current key, preview, history and pauses dashboard polling")
    @MainActor
    func expiredAccess() throws {
        let result = try run([
            #"document.visibilityState = "hidden"; document.events.DOMContentLoaded(); document.visibilityState = "visible";"#,
            #"el("auth-banner").classList.add("hidden"); el("history-baseline").appendChild(element()); openPanel("advanced");"#,
            #"tap("model"); reply(3, preview(base));"#,
            #"tap("confirm"); reply(4, null, 401);"#,
            #"""
            window.tick();
            tap("confirm");
            [calls.length, sessionStorage.removed, !sessionStorage.getItem(tokenKey),
                field("review").hidden, field("state").hidden,
                field("status").textContent.includes("administrator"),
                el("history-baseline").children.length,
                el("auth-banner").classList.contains("hidden")].join(",")
            """#
        ])
        #expect(result == "5,1,true,true,true,true,0,false")
    }

    @Test("A 403 on a parallel lookup revokes the same owner and aborts the selection read")
    @MainActor
    func forbiddenOverview() throws {
        let result = try run([
            #"root.dataset.workspace = "pro"; field("panel").open = true; field("panel").events.toggle(); reply(1, null, 403);"#,
            #"reply(0, saved(adapter)); reply(2, active);"#,
            #"""
            [calls[0].opts.signal.aborted, sessionStorage.removed, field("state").hidden,
                field("current").textContent, calls.every(privateFetch)].join(",")
            """#
        ])
        #expect(result == "true,1,true,,true")
    }

    @Test("A dashboard response cannot invalidate a credential installed after the request")
    @MainActor
    func staleDashboardAccess() throws {
        let result = try run([
            #"document.visibilityState = "hidden"; document.events.DOMContentLoaded();"#,
            #"el("auth-banner").classList.add("hidden"); sessionStorage.token = "new"; respond(resources[0], null, 401);"#,
            #"[sessionStorage.token, sessionStorage.removed, el("auth-banner").classList.contains("hidden")].join(",")"#
        ])
        #expect(result == "new,0,true")
    }

    @Test("A late 403 after a key switch cannot remove a newer credential")
    @MainActor
    func staleForbidden() throws {
        let result = try run([
            #"openPanel("labs");"#,
            #"tap("model"); sessionStorage.token = "new"; reply(3, null, 403);"#,
            #"[sessionStorage.token, sessionStorage.removed, field("review").hidden, calls.length].join(",")"#
        ])
        #expect(result == "new,0,true,4")
    }
}

extension WebAdminSimpleSelection1672Tests {
    @Test("Returning from the browser cache discards previews and refreshes the open panel")
    @MainActor
    func restoredPage() throws {
        let result = try run([
            #"openPanel("advanced");"#,
            #"tap("model"); reply(3, preview(base));"#,
            #"""
            window.events.pagehide();
            sessionStorage.token = "new";
            cached();
            reply(4, saved(adapter));
            reply(5, null, 404);
            reply(6, null, 404);
            """#,
            #"""
            tap("confirm");
            [calls.length, calls[4].opts.method, calls[4].opts.headers.Authorization,
                field("current").textContent.includes("math"), field("review").hidden,
                field("confirm").disabled].join(",")
            """#
        ])
        #expect(result == "7,GET,Bearer new,true,true,true")
    }

    @Test("Server validation, throttling, temporary unavailability and other server errors are distinct")
    @MainActor
    func serverMessages() throws {
        let result = try run([
            #"""
            const fail = code => { const n = calls.length;
            tap("refresh");
            reply(n, null, code);
            reply(n+1, null, 404);
            reply(n+2, null, 404);
            };
            root.dataset.workspace = "pro";
            field("panel").open = true;
            fail(400);
            """#,
            #"const matches = text => field("status").textContent.includes(text); const bad = matches("rejected"); fail(429);"#,
            #"const limited = matches("Too many"); fail(503);"#,
            #"const busy = matches("Service unavailable"); fail(500);"#,
            #"[bad, limited, busy, matches("could not complete"), calls.length, calls.every(privateFetch)].join(",")"#
        ])
        #expect(result == "true,true,true,true,12,true")
    }
}
