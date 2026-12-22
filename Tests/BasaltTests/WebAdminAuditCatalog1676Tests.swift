import BasaltCore
import Foundation
import Testing
@testable import BasaltServer

@Suite("Web Admin audit methods #1676")
struct WebAdminAuditCatalog1676Tests {
    @Test("The authenticated panel is dashboard-only with matching EN and RU keys")
    func assets() {
        #expect(WebAdminAssets.dashboardHTML.contains(WebAdminAssets.auditCatalogHTML))
        #expect(!WebAdminAssets.chatHTML.contains(WebAdminAssets.auditCatalogHTML))
        #expect(WebAdminAssets.stylesheetCSS.contains(WebAdminAssets.auditCatalogCSS))
        #expect(WebAdminAssets.dashboardJS.contains(WebAdminAssets.auditCatalogJS))
        #expect(!WebAdminAssets.dashboardJS.contains(#""reportInputKeySets":"#))
        #expect(WebAdminI18n.verifyParity().isEmpty)
        #expect(WebAdminI18n.auditCatalogEnglish.keys.sorted() == WebAdminI18n.auditCatalogRussian.keys.sorted())
        for method in AuditCapabilityInventory.current.methods {
            let key = "auditCatalog.category." + method.category.rawValue
            #expect(WebAdminI18n.auditCatalogEnglish[key] != nil)
        }
    }

    @MainActor
    private func run(_ steps: [String]) throws -> String {
        let data = try WebAdminController.encodedJSON(AuditCapabilityInventory.current)
        let quoted = try JSONEncoder().encode(String(decoding: data, as: UTF8.self))
        let locales = try JSONEncoder().encode(["en": WebAdminI18n.auditCatalogEnglish, "ru": WebAdminI18n.auditCatalogRussian])
        let script = """
        const canonical = \(String(decoding: quoted, as: UTF8.self));
        const known = "\(CanonicalManifestDigest.sha256Hex(of: data))";
        const locales = \(String(decoding: locales, as: UTF8.self));
        """
        return try WebAdminSimpleSelection1672Tests().run([script, Self.fixture] + steps)
    }

    private static let fixture = #"""
    if (typeof Event === "undefined") globalThis.Event = class { constructor(type) { this.type = type; } };
    document.dispatchEvent = event => document.events[event.type]?.(event);
    window.crypto = {subtle: {async digest(algorithm, bytes) {
      const match = algorithm === "SHA-256" && new TextDecoder().decode(bytes) === canonical;
      return match ? Uint8Array.from(known.match(/../g), h => parseInt(h, 16)).buffer : new ArrayBuffer(32);
    }}};
    const audit = id => el("audit-catalog-" + id);
    const read = id => audit(id).textContent;
    const picker = audit("method");
    const entries = () => picker.children.length;
    const cleared = () => audit("result").hidden && !entries() &&
        ["inputs","limits","flags","unavailable"].every(id => !read(id));
    function openCatalog() {
      choose("pro");
      audit("panel").open = true;
      audit("panel").events.toggle();
    }
    const loadCatalog = () => audit("load").events.click();
    function pick(value) {
      picker.value = value;
      picker.events.change();
    }
    const endpoint = "/admin/api/audit/methods";
    const requests = () => calls.filter(c => c.url === endpoint);
    function deliver(raw = canonical, changes = {}, call = requests().at(-1)) {
      const bytes = utf8(raw);
      const chunks = raw ? [bytes.slice(0, 3), bytes.slice(3)].filter(chunk => chunk.length) : [];
      const reader = {
        async read() { return chunks.length ? {done:false, value:chunks.shift()} : {done:true}; },
        releaseLock() { released++; }
      };
      call.ok({
        ok:true, status:200, redirected:false, url:window.location.origin + endpoint,
        headers:{get: k => k === "content-type" ? "application/json; charset=utf-8" : "no-store"},
        body:{getReader:() => reader}, ...changes
      });
    }
    function overview(id, version = "1", call = calls.at(-1)) {
      el("uma-bar-fill").style = {};
      respond(call, {
        version, current_model_id:id, model_loaded:!!id, tokens_per_second:1, cache_efficiency_pct:0,
        native_kernel_status:{}, settings:{}, uma:{ceiling_gib:1, used_gib:0}
      });
    }
    """#

    @Test("One explicit Pro read uses the pinned inventory and exposes no write controls")
    @MainActor
    func explicitLoad() throws {
        let result = try run([
            #"loadCatalog(); openCatalog(); const idle = calls.length === 0 && !audit("panel").hidden;"#,
            #"loadCatalog(); loadCatalog(); deliver();"#,
            #"""
            const c = calls[0], opts = c.opts;
            const complete = [86,85,84].every(n => read("status").includes(String(n))) && entries() === 86;
            const mode = privateFetch(c) && opts.method === "GET" && !opts.body && opts.credentials === "omit";
            const auth = opts.headers.Authorization === "Bearer fixture" && !read("status").includes("fixture");
            [idle, mode, auth, complete, requests().length, calls.length, resources.length, released].join(",")
            """#
        ])
        #expect(result == "true,true,true,true,1,1,0,1")
    }

    @Test("Aggregate-only, unavailable, direct and alternate inputs have separate requirements")
    @MainActor
    func methods() throws {
        let result = try run([
            #"openCatalog(); loadCatalog(); deliver();"#,
            #"""
            pick("anomaly");
            const aggregate = read("inputs").includes("tp, tn, fp, fn, unreviewed") &&
                read("inputs").includes("without --audit") && !read("flags").includes("bench report");
            pick("trojai");
            const blocked = read("inputs").includes("No native handler") && audit("contract").hidden && !read("flags");
            pick("rlace");
            const sample = read("inputs").includes("revision, samples, step_limit") && read("inputs").includes("requires --audit");
            const limits = ["16777216","96","32","1…1000000000","basalt:audit","no dataset"].every(x => read("limits").includes(x));
            const flags = ["bench report --audit --method --input [--compose]", "compose plan --audit|--audit-only --file|-f",
                "compose bench --audit|--audit-only --file|-f --suite [--run-id]"].every(x => read("flags").includes(x));
            const missing = ["Model evaluation","Submission","Export","Signing"].every(x => read("unavailable").includes(x));
            [aggregate, blocked, sample, limits, flags, missing, calls.length].join(",")
            """#
        ])
        #expect(result == "true,true,true,true,true,true,1")
    }

    @Test("Missing key or insecure Web Crypto results in zero reads")
    @MainActor
    func access() throws {
        let result = try run([
            #"""
            openCatalog(); sessionStorage.token = ""; loadCatalog();
            const key = read("status").includes("Connect");
            sessionStorage.token = "new"; window.isSecureContext = false; loadCatalog();
            const secure = read("status").includes("HTTPS");
            window.isSecureContext = true; window.crypto = undefined; loadCatalog();
            [key, secure, read("status").includes("Web Crypto"), cleared(), calls.length].join(",")
            """#
        ])
        #expect(result == "true,true,true,true,0")
    }

    @Test("Access denial clears the catalog and requests a fresh credential", arguments: [401, 403])
    @MainActor
    func revoked(_ code: Int) throws {
        let result = try run([
            "const code = \(code);",
            #"openCatalog(); loadCatalog(); deliver();"#,
            #"el("auth-banner").classList.add("hidden"); loadCatalog(); deliver("private", {status:code, ok:false});"#,
            #"""
            [cleared(), sessionStorage.removed, read("status").includes("Connect"),
             !el("auth-banner").classList.contains("hidden"), calls.length].join(",")
            """#
        ])
        #expect(result == "true,1,true,true,2")
    }

    @Test("Late replies cannot cross a key change or clear the new session", arguments: [200, 401, 403])
    @MainActor
    func stale(_ code: Int) throws {
        let result = try run([
            "const code = \(code);",
            #"openCatalog(); loadCatalog(); sessionStorage.token = "new"; deliver(canonical, {status:code});"#,
            #"[cleared(), sessionStorage.token, sessionStorage.removed, calls.length].join(",")"#
        ])
        #expect(result == "true,new,0,1")
    }

    @Test("Hidden, restored and rapidly switched workspaces discard stale reads")
    @MainActor
    func workspace() throws {
        let result = try run([
            #"""
            openCatalog(); loadCatalog(); choose("advanced"); openCatalog(); loadCatalog();
            deliver(canonical, {status:403}, calls[0]); deliver();
            """#,
            #"""
            const newer = entries() === 86 && sessionStorage.token === "fixture" && calls[0].opts.signal.aborted;
            window.events.pagehide(); cached();
            const hidden = cleared(); openCatalog(); loadCatalog(); deliver();
            """#,
            #"""
            choose("simple"); const left = cleared() && audit("panel").hidden;
            openCatalog(); loadCatalog(); window.events.storage({key:tokenKey}); deliver();
            """#,
            #"[newer, hidden, left, cleared(), calls.length].join(",")"#
        ])
        #expect(result == "true,true,true,true,4")
    }

    @Test("Model changes and server revisions invalidate results including late reads")
    @MainActor
    func scope() throws {
        let result = try run([
            #"document.events.DOMContentLoaded(); overview("m1", "1", calls.find(c => c.url === "/admin/api/overview"));"#,
            #"openCatalog(); loadCatalog(); deliver();"#,
            #"const loaded = entries() === 86; window.tick(); overview("m1");"#,
            #"const retained = entries() === 86; window.tick(); overview("m2");"#,
            #"const removed = cleared(); loadCatalog(); window.tick(); overview("m2", "2");"#,
            #"deliver();"#,
            #"[loaded, retained, removed, cleared(), requests()[1].opts.signal.aborted, requests().length].join(",")"#
        ])
        #expect(result == "true,true,true,true,true,2")
    }

    @Test("Redirects, altered bytes, wrong types and caching are rejected before display")
    @MainActor
    func unexpected() throws {
        let result = try run([
            #"openCatalog(); loadCatalog(); deliver();"#,
            #"""
            const tested = [entries() === 86];
            function reject(raw, changes) { loadCatalog(); deliver(raw, changes); }
            const check = () => tested.push(cleared() && !read("status").includes("private"));
            reject("");
            """#,
            #"check(); reject("false");"#,
            #"check(); reject(canonical.replace('"schema":1', '"schema":2'));"#,
            #"check(); reject(canonical.replace('"mute"', '"fake"'));"#,
            #"check(); reject(canonical.slice(0,-1) + ',"passed":true,"private":true}');"#,
            #"check(); reject(canonical, {redirected:true});"#,
            #"check(); reject(canonical, {url:"admin/other"});"#,
            #"check(); reject(canonical, {headers:{get:() => "application/json"}});"#,
            #"check(); reject(canonical, {headers:{get:() => "no-store"}});"#,
            #"check(); [tested.every(Boolean), calls.length].join(",")"#
        ])
        #expect(result == "true,10")
    }

    @Test("A locale change reuses the loaded methods and preserves keyboard selection")
    @MainActor
    func localization() throws {
        let result = try run([
            #"document.visibilityState = "hidden"; document.events.DOMContentLoaded(); respond(resources[0], {locales});"#,
            #"document.visibilityState = "visible"; openCatalog(); loadCatalog(); deliver();"#,
            #"""
            pick("rlace"); picker.focus();
            el("locale-select").value = "ru"; el("locale-select").events.change();
            [picker.value, document.activeElement === picker, read("status").includes("Всего"),
             read("inputs").includes("Ключи"), read("limits").includes("Бюджет"),
             read("unavailable").includes("Оценка на модели"), calls.length].join(",")
            """#
        ])
        #expect(result == "rlace,true,true,true,true,true,1")
    }

    @Test("The first valid model baseline binds active and pending results after Labs and page restoration")
    @MainActor
    func baseline() throws {
        let result = try run([
            #"choose("labs"); document.events.DOMContentLoaded(); openCatalog(); loadCatalog(); deliver();"#,
            #"const loaded = entries(); window.tick(); overview("first");"#,
            #"const held = entries(); window.events.pageshow({persisted:true}); openCatalog(); loadCatalog(); window.tick(); overview("second");"#,
            #"deliver();"#,
            #"const retained = entries(); window.tick(); overview("third");"#,
            #"[loaded, held, retained, cleared(), requests().length].join(",")"#
        ])
        #expect(result == "86,86,86,true,2")
    }

    @Test("Older overview responses cannot displace the current model")
    @MainActor
    func ordering() throws {
        let result = try run([
            #"document.events.DOMContentLoaded(); const older = calls[0]; window.tick(); overview("new");"#,
            #"openCatalog(); loadCatalog(); deliver();"#,
            #"overview("older", "0", older);"#,
            #"[el("active-model-id").textContent, entries(), requests().length].join(",")"#
        ])
        #expect(result == "new,86,1")
    }

    @Test("Closing while a stream is pending cancels the read and releases its lock")
    @MainActor
    func reading() throws {
        let result = try run([
            #"""
            openCatalog(); loadCatalog();
            let resolve;
            deliver(canonical, {body:{getReader:() => ({
                read:() => new Promise(ok => { resolve = ok; }), releaseLock() { released++; }
            })}});
            """#,
            #"""
            audit("panel").open = false; audit("panel").events.toggle();
            resolve({value:utf8(canonical),done:false});
            """#,
            #"[cleared(), calls[0].opts.signal.aborted, released, calls.length].join(",")"#
        ])
        #expect(result == "true,true,1,1")
    }

    @Test("A completed digest cannot reveal the previous session after a key switch")
    @MainActor
    func digestSession() throws {
        let result = try run([
            #"""
            const crypto = window.crypto;
            let resume;
            window.crypto = {subtle:{digest:(...args) => new Promise(ok => { resume = () => ok(crypto.subtle.digest(...args)); })}};
            openCatalog(); loadCatalog(); deliver();
            """#,
            #"sessionStorage.token = "next"; resume();"#,
            #"[cleared(), sessionStorage.token, calls.length].join(",")"#
        ])
        #expect(result == "true,next,1")
    }

    @Test("Keyboard shortcuts open Pro without fetching and clear the panel on exit")
    @MainActor
    func keyboard() throws {
        let result = try run([
            #"""
            const event = {metaKey:true, code:"Digit3", preventDefault(){this.used=true}};
            document.events.keydown(event);
            const pro = root.dataset.workspace==="pro" && event.used && !audit("panel").hidden && calls.length===0;
            audit("panel").open=true;audit("panel").events.toggle();loadCatalog();deliver();
            """#,
            #"""
            const complete=entries()===86;
            document.events.keydown({ctrlKey:true,altKey:true,code:"Digit4",preventDefault(){}});
            [pro,complete,cleared(),audit("panel").hidden,calls.length].join(",")
            """#
        ])
        #expect(result == "true,true,true,true,1")
    }

    @Test("Every native method retains its input keys, category and audit flag policy")
    @MainActor
    func everyRow() throws {
        let result = try run([
            #"const data=JSON.parse(canonical); openCatalog(); loadCatalog(); deliver();"#,
            #"""
            const verified=data.methods.filter(method=>{
             pick(method.id);
             const direct=method.reportInputKeySets.length>0;
             return !audit("contract").hidden && read("flags").includes("bench report")===direct &&
               read("flags").includes("compose plan") && read("flags").includes("compose bench") &&
               !read("flags").includes("--submit") && !read("flags").includes("--output") &&
               (method.reportInputKeySets.every(list=> read("inputs").includes(list.join(", ")))) &&
               (direct||read("inputs").includes(method.aggregateOnlyCounts.join(", "))) &&
               (read("inputs").includes("requires --audit")===method.cliComposeRequiresAudit) &&
               Array.from(picker.children).some(o=>o.value===method.id&&o.textContent.endsWith(locales.en["auditCatalog.category."+method.category]));
            });
            pick("trojai");
            [verified.length,audit("contract").hidden,!read("limits"),!read("flags"),calls.length].join(",")
            """#
        ])
        #expect(result == "85,true,true,true,1")
    }
}
