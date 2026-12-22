import Foundation
import JavaScriptCore
import Testing
@testable import BasaltServer

@Suite("Offline Studio training wizard (#1671)")
struct WebAdminTrainingWizard1671Tests {
    private static let environment = #"""
    const nodes = {}, calls = [], catalogs = [], reads = [], timers = [], delays = [];
    let cancelled = 0, released = 0, ids = 0;
    function element() {
      const flags = new Set();
      return {
        events: {}, count: {}, children: [], textContent: "", checked: false, value: "",
        append(...items) { this.children.push(...items); },
        appendChild(item) { this.append(item); },
        replaceChildren(...items) { this.children = items; },
        addEventListener(name, fn) { this.events[name] = fn; this.count[name] = (this.count[name] || 0) + 1; },
        classList: {toggle() {}, add: x => flags.add(x), remove: x => flags.delete(x), contains: x => flags.has(x)},
        focus() {}, reset() {}, setAttribute() {}, removeAttribute() {}, querySelectorAll() { return []; }
      };
    }
    const el = key => nodes[key] ??= element();
    const field = id => el("studio-" + id);
    const root = {...element(), lang: "en", dataset: {workspace: "advanced"}};
    const document = {...element(), documentElement: root, getElementById: el, createElement: element, visibilityState: "hidden"};
    const window = {
      ...element(), location: {hash: "#studio", origin: "admin"}, setInterval() {},
      setTimeout(fn, delay) { delays.push(delay); return timers.push(fn) - 1; },
      clearTimeout(id) { delete timers[id]; }
    };
    const storage = () => {
      const values = new Map();
      return {getItem: key => values.get(key), setItem: (key, value) => values.set(key, value), removeItem: key => values.delete(key)};
    };
    const localStorage = storage(), sessionStorage = storage(), tokenKey = "basalt.admin.token.v1";
    sessionStorage.setItem(tokenKey, "fixture");
    const locales = {en: new Proxy({}, {get: (_, key) => key}), ru: {"studio.running": "Идёт обучение"}};
    class MutationObserver { observe() {} }
    class AbortController {
      constructor() { this.signal = {aborted: false}; }
      abort() { this.signal.aborted = true; }
    }
    if (typeof TextDecoder === "undefined") {
      globalThis.TextDecoder = class {
        decode(bytes) { return decodeURIComponent(Array.from(bytes, b => "%" + b.toString(16).padStart(2, "0")).join("")); }
      };
    }
    function utf8(text) {
      const octets = encodeURIComponent(text).replace(/%([\da-f]{2})/ig, (_, hex) => String.fromCharCode(parseInt(hex, 16)));
      return Uint8Array.from(octets, c => c.charCodeAt(0));
    }
    const uid = n => "ABCDEF00-0000-4000-8000-" + String(n).padStart(12, "0");
    globalThis.crypto = {randomUUID() { return uid(++ids).toLowerCase(); }};
    const form = field("form"), rows = field("sources");
    form.elements = {};
    for (const [key, value] of Object.entries({rank:8, alpha:16, learningRate:0.0001, steps:200, batchSize:1, sequenceLength:512})) {
      form.elements[key] = {value};
    }
    form.reportValidity = () => true;
    function source(locator, kind, weight) {
      const fields = {locator: {value: locator}, kind: {value: kind}, weight: {value: weight}};
      return {querySelector: selector => fields[selector.slice(6, -1)] || {}};
    }
    rows.firstElementChild = source("train.jsonl", "localJSONL", 3);
    rows.append(rows.firstElementChild, source("proof.jsonl", "leanMathRepo", 1));
    const fetch = (url, opts) => new Promise((ok, fail) => {
      (url === "/admin/assets/i18n.json" ? catalogs : calls).push({url, opts, ok, fail});
    });
    const body = i => JSON.parse(calls[i].opts.body);
    const tap = id => field(id).events.click();
    const agree = () => { field("agree").checked = true; field("agree").events.change(); };
    const connect = token => { el("api-key-input").value = token; el("api-key-save").events.click(); };
    const catalog = (i, data = locales) => catalogs[i].ok({ok:true, json:async () => ({locales:data})});
    const respond = (i, data, status = 200) => calls[i].ok({
      ok:status < 300, status, json:async () => data === undefined ? JSON.parse("bad") : data
    });
    function stream(i, type = "text/event-stream; charset=utf-8", present = true) {
      const reader = {
        read:() => new Promise(ok => reads.push(ok)),
        async cancel() { cancelled++; },
        releaseLock() { released++; }
      };
      calls[i].ok({ok:true, headers:{get:() => type}, body:present ? {getReader:() => reader} : null});
    }
    const write = data => reads.shift()({value:typeof data === "string" ? utf8(data) : data, done:data === null});
    const frame = data => "id: " + data.sequence + "\r\ndata: " + JSON.stringify(data) + "\r\n\r\n";
    const snapshot = (sequence, step, phase) => {
      const event = {sequence, step, elapsedSeconds:sequence, phase, loss:step ? 0.125 : null};
      return {...event, jobID:uid(3), requestID:uid(1), sessionID:uid(2), totalSteps:200, events:[event]};
    };
    const details = id => field(id).children.map(row => row.children[1].textContent).join("|");
    """#

    private static let validate = #"""
    tap("validate");
    const normalizedCorpus = body(0).corpus;
    normalizedCorpus.entries.forEach(e => e.weight /= 4);
    respond(0, {valid:true, normalizedCorpus});
    """#

    private static let inspect = #"""
    tap("inspect");
    const recipe = {...body(1), modelID:"org/actual"};
    const preview = {recipe, sessionID:uid(2), fingerprint:"a".repeat(64), tokenizerRevision:"b".repeat(64),
      accepted:12, malformed:2, duplicates:3, filtered:4, trainCount:10, validationCount:2, histogram:[6,3,2,1]};
    """#

    private static let reviewed = [validate, inspect + "\nrespond(1, preview);"]
    private static let started = reviewed + ["agree(); tap('start'); respond(2, snapshot(1, 0, 'queued'));"]
    private static let submitted = started + ["stream(3);"]

    @MainActor
    private func run(_ scripts: [String], translated: Bool = true) throws -> String {
        let context = try #require(JSContext())
        var result = ""
        let boot = [Self.environment, WebAdminAssets.dashboardJS, "document.events.DOMContentLoaded();"]
        for script in boot + (translated ? ["catalog(0);"] : []) + scripts {
            let value = context.evaluateScript(script)
            try #require(context.exception == nil)
            result = value?.toString() ?? ""
        }
        return result
    }

    @Test("The dashboard exposes the localized wizard through the existing offline assets")
    func assets() throws {
        #expect(WebAdminAssets.dashboardHTML.contains("href=\"#studio\""))
        #expect(WebAdminAssets.dashboardJS.contains(WebAdminAssets.studioJS))
        #expect(WebAdminAssets.stylesheetCSS.contains(WebAdminAssets.studioCSS))
        #expect(WebAdminI18n.verifyParity().isEmpty)
        for key in ["studio.validate", "studio.inspect", "studio.start", "studio.cancel", "studio.reconnect"] {
            let english = try #require(WebAdminI18n.locales["en"]?[key])
            let russian = try #require(WebAdminI18n.locales["ru"]?[key])
            #expect(english != russian)
        }
    }
}

extension WebAdminTrainingWizard1671Tests {
    @Test("Validation and inspection cannot start training. An edit invalidates consent and the preview")
    @MainActor
    func review() throws {
        let result = try run(Self.reviewed + [#"""
        tap("start");
        const values = [calls.length, calls[0].url, calls[1].url, body(1).modelID,
          details("mix").includes("0.75"), details("details").includes("org/actual"),
          details("details").includes("2049+ · 1"), field("start").disabled];
        agree();
        field("edit").events.input();
        tap("start");
        values.push(field("review").hidden, field("agree").checked, calls.length);
        values.join(",");
        """#])
        #expect(result == "2,/admin/api/studio/validate,/admin/api/studio/inspect,local,true,true,true,true,true,false,2")
    }

    @Test("Local inputs stay inside the corpus directory and inspection must match validation")
    @MainActor
    func mismatch() throws {
        let paths = try run([#"""
        const file = rows.firstElementChild.querySelector("[name=locator]");
        for (const name of ["../train.jsonl", "dir\\train.jsonl", "raw.txt", "a\x00.jsonl", "a\x7f.jsonl",
          "proof.jsonl", "Proof.jsonl", ".hidden.jsonl", "a.jsonl\n", "a:b.jsonl", "имя.jsonl", "a.JSONL", "a".repeat(250) + ".jsonl"]) {
          file.value = name;
          tap("validate");
        }
        calls.length;
        """#])
        #expect(paths == "0")
        let mismatch = try run([Self.validate, Self.inspect, #"""
        recipe.corpus.entries.reverse();
        respond(1, preview);
        """#, "agree(); tap('start'); [field('review').hidden, calls.length].join(',');"])
        #expect(mismatch == "true,2")
    }

    @Test("Inspection receives the normalized validation result and Start reuses the inspected fractional mix")
    @MainActor
    func fractionalWeights() throws {
        let result = try run([#"""
        const names = ["a".repeat(249), "_b", "-c", "d.e"];
        const weights = [0.1, 0.2, 0.3, 0.4];
        rows.replaceChildren(...weights.map((w, index) => source(names[index] + ".jsonl", "localJSONL", w)));
        tap("validate");
        const normalizedCorpus = body(0).corpus;
        normalizedCorpus.entries[2].weight = 0.29999999999999993;
        respond(0, {valid:true, normalizedCorpus});
        """#, Self.inspect, #"""
        recipe.corpus.entries[2].weight = 0.3;
        recipe.modelID = "qwen3:4b";
        respond(1, {...preview, fingerprint:"sha256:v4", tokenizerRevision:"v1.2"});
        """#, #"""
        agree(); tap("start");
        [body(1).corpus.entries[2].weight, body(2).recipe.corpus.entries[2].weight,
         body(2).fingerprint, body(2).requestID === uid(1), details("details").includes("qwen3:4b")].join(",");
        """#])
        #expect(result == "0.29999999999999993,0.3,sha256:v4,true,true")
    }

    @Test("A weight drift outside the tolerance and a lowercase session ID invalidate inspection",
          arguments: ["drift", "lowercase"])
    @MainActor
    func malformedInspection(_ fault: String) throws {
        let result = try run([Self.validate, Self.inspect, #"""
        if ("\#(fault)" === "lowercase") preview.sessionID = uid(2).toLowerCase();
        else {
          recipe.corpus.entries[0].weight += 17 * Number.EPSILON;
          recipe.corpus.entries[1].weight -= 17 * Number.EPSILON;
        }
        respond(1, preview);
        """#, "agree(); tap('start'); [field('review').hidden,field('message').textContent,calls.length].join(',');"])
        #expect(result == "true,studio.stale,2")
    }

    @Test("An empty partition remains visible for inspection and cannot start training", arguments: [0, 12])
    @MainActor
    func missingSplit(_ train: Int) throws {
        let result = try run([Self.validate, Self.inspect, #"""
        respond(1, {...preview, trainCount:\#(train), validationCount:12 - \#(train)});
        """#, #"""
        agree(); tap("start");
        [field("review").hidden, details("details").split("|").includes("0"), field("message").textContent,
         field("agree").disabled, field("start").disabled, calls.length].join(",");
        """#])
        #expect(result == "false,true,studio.split,true,true,2")
    }
}

extension WebAdminTrainingWizard1671Tests {
    @Test("An ambiguous Start retries the identical resolved admission and ignores another Start")
    @MainActor
    func retry() throws {
        let result = try run(Self.reviewed + [#"""
        agree(); tap("start"); tap("start");
        calls[2].fail(new Error("lost"));
        """#, #"""
        const before = calls.length;
        tap("retry");
        const start = body(2), request = calls[3];
        [before, ids, calls.length, request.url, request.opts.method, request.opts.cache, request.opts.mode,
         request.opts.headers["Content-Type"], start.sessionID === preview.sessionID,
         start.fingerprint === preview.fingerprint, JSON.stringify(start.recipe) === JSON.stringify(recipe),
         request.opts.body === calls[2].opts.body].join(",");
        """#])
        #expect(result == "3,1,4,/admin/api/studio/jobs,POST,no-store,same-origin,application/json,true,true,true,true")
    }

    @Test("A definitive rejection cannot turn into an ambiguous retry for a missing or null error body",
          arguments: [409, 503])
    @MainActor
    func definitiveStatus(_ status: Int) throws {
        let result = try run(Self.reviewed + [#"""
        const code = \#(status);
        const reason = code === 409 ? "studio.busy" : "studio.unavailable";
        agree(); tap("start"); respond(2, undefined, code);
        """#, #"""
        tap("retry");
        const first = field("message").textContent === reason && calls.length === 3 && field("uncertain").hidden;
        tap("validate"); respond(3, {valid:true, normalizedCorpus});
        """#, "tap('inspect'); respond(4, null, code);", #"""
        [first, field("message").textContent === reason, field("review").hidden, calls.length].join(",");
        """#])
        #expect(result == "true,true,true,5")
    }

    @Test("A lowercase job ID in a Start response never becomes a URL or a new operation")
    @MainActor
    func malformedStart() throws {
        let result = try run(Self.reviewed + [#"""
        agree(); tap("start");
        respond(2, {...snapshot(1, 0, "queued"), jobID:uid(3).toLowerCase()});
        """#, #"""
        const before = calls.length;
        tap("retry");
        [before, ids, calls[3].url, calls[3].opts.body === calls[2].opts.body].join(",");
        """#])
        #expect(result == "3,1,/admin/api/studio/jobs,true")
    }

    @Test("The job cap blocks a fresh Start until inspection reports a new server session")
    @MainActor
    func sessionLimit() throws {
        let result = try run(Self.reviewed + [
            "agree(); tap('start'); respond(2, null, 429);",
            "tap('retry'); const refused = field('message').textContent; tap('validate'); respond(3, {valid:true, normalizedCorpus});",
            "tap('inspect'); respond(4, preview);",
            "agree(); tap('start'); const blocked = calls.length; tap('validate'); respond(5, {valid:true, normalizedCorpus});",
            "tap('inspect'); respond(6, {...preview, sessionID:uid(8)});",
            "agree(); tap('start'); [refused, blocked, calls.length, body(7).sessionID === uid(8), timers.length].join(',');"
        ])
        #expect(result == "studio.limit,5,8,true,0")
    }

    @Test("A fragmented stream recovers from its cursor, catches up past history rollover and resumes after the snapshot")
    @MainActor
    func reconnect() throws {
        let result = try run(Self.submitted + [#"""
        root.dataset.workspace = "simple";
        tap("cancel");
        const event = frame(snapshot(2, 1, "running"));
        write(event.slice(0, -1));
        """#, #"""
        write(event.slice(-1) + frame(snapshot(1, 0, "queued")));
        """#, "write(null);", #"""
        root.dataset.workspace = "pro";
        timers[0]();
        const latest = snapshot(140, 139, "running");
        latest.events = Array.from({length:128}, (_, i) => snapshot(i+13, i+12, "running").events[0]);
        respond(4, latest);
        """#, #"""
        el("locale-select").value = "ru";
        el("locale-select").events.change();
        const prefix = "/admin/api/studio/jobs/" + uid(3);
        [calls[3].url === prefix + "/events?after=1", calls[4].url === prefix + "?after=2",
         calls[5].url === prefix + "/events?after=140", field("bar").value, field("phase").textContent,
         details("latest").includes("0.125")].join(",");
        """#])
        #expect(result == "true,true,true,139,Идёт обучение,true")
    }
}

extension WebAdminTrainingWizard1671Tests {
    @Test("A late event cannot supersede a cancellation or falsely claim publication")
    @MainActor
    func cancel() throws {
        let result = try run(Self.submitted + [#"""
        tap("cancel"); tap("cancel");
        write(frame({...snapshot(3, 200, "succeeded"), artifactID:uid(4)}));
        respond(4, snapshot(2, 0, "cancelling"));
        """#, #"""
        const intermediate = field("phase").textContent;
        stream(5);
        """#, "write(frame({...snapshot(3, 0, 'cancelled'), failure:'cancelled'}));", #"""
        [calls.length, calls[3].opts.signal.aborted, calls[4].url.endsWith("/" + uid(3) + "/cancel"),
         calls[4].opts.method, calls[4].opts.body, intermediate, field("phase").textContent,
         field("cancel").disabled, details("latest").includes(uid(4))].join(",");
        """#])
        #expect(result == "6,true,true,POST,{},studio.cancelling,studio.cancelled,true,false")
    }

    @Test("A stale admission invalidates consent without retrying Start")
    @MainActor
    func staleStart() throws {
        let result = try run(Self.reviewed + [#"""
        agree(); tap("start");
        respond(2, {error:"stale"}, 409);
        """#, #"""
        tap("start");
        [field("review").hidden, field("message").textContent, calls.length].join(",");
        """#])
        #expect(result == "true,studio.stale,3")
    }

    @Test("An inspection from a former endpoint cannot publish a preview")
    @MainActor
    func endpointChange() throws {
        let result = try run([Self.validate, Self.inspect, #"""
        window.location.origin = "changed";
        respond(1, preview);
        """#, "field('review').hidden;"])
        #expect(result == "true")
    }

    @Test("A failed job displays only its safe failure code")
    @MainActor
    func failure() throws {
        let result = try run(Self.submitted + [#"""
        write(frame({...snapshot(2, 0, "failed"), failure:"training"}));
        """#, "[field('phase').textContent, field('cancel').disabled, field('validate').disabled].join(',');"])
        #expect(result == "studio.failed · studio.training,true,false")
    }

    @Test("The server may have committed publication before receiving the cancellation")
    @MainActor
    func published() throws {
        let result = try run(Self.submitted + [#"""
        tap("cancel"); respond(4, {...snapshot(3, 200, "succeeded"), artifactID:uid(4)});
        """#, #"""
        [calls.length, field("phase").textContent, details("latest").includes(uid(4))].join(",");
        """#])
        #expect(result == "5,studio.succeeded,true")
    }

    @Test("Snapshots from another session, request or job are discarded", arguments: ["sessionID", "requestID", "jobID"])
    @MainActor
    func wrongOwner(_ key: String) throws {
        let result = try run(Self.submitted + [
            "write(frame({...snapshot(2, 1, 'running'), \(key):uid(9)}));",
            "[field('bar').value,field('phase').textContent].join(',');"
        ])
        #expect(result == "0,studio.queued")
    }

    @Test("A lost cancellation response requires a confirmed snapshot before another cancellation")
    @MainActor
    func cancellationUnknown() throws {
        let result = try run(Self.submitted + [
            "tap('cancel'); calls[4].fail(new Error());",
            "tap('cancel'); const message = field('message').textContent; tap('reconnect'); calls[5].fail(new Error());",
            "tap('cancel'); const blocked = calls.length; timers[0](); respond(6, snapshot(2, 1, 'running'));",
            "tap('cancel'); [message, blocked, calls[6].opts.method, calls[8].url.endsWith('/cancel')].join(',');"
        ])
        #expect(result == "studio.cancelUnknown,6,GET,true")
    }

    @Test("A missing or expired job clears the stale selection without a retry", arguments: [404, 410])
    @MainActor
    func missingJob(_ status: Int) throws {
        let result = try run(Self.submitted + ["write(null);", "timers[0](); respond(4, null, \(status));", #"""
        [field("job").hidden, details("latest"), field("message").textContent, calls.length, timers.filter(Boolean).length].join(",");
        """#])
        #expect(result == "true,,studio.stale,5,0")
    }

    @Test("Three unsuccessful recovery reads go offline until a manual reconnect")
    @MainActor
    func offline() throws {
        let result = try run(Self.submitted + [
            "write(null);",
            "timers[0](); calls[4].fail(new Error());",
            "timers[1](); calls[5].fail(new Error());",
            "timers[2](); calls[6].fail(new Error());",
            "const message = field('message').textContent; tap('reconnect'); respond(7, snapshot(2, 1, 'running'));", #"""
            [delays.join("/"), message, calls.slice(4).every(c => c.opts.method === "GET"),
             calls[7].url.endsWith("?after=1"), calls[8].url.endsWith("events?after=2"), ids].join(",");
            """#
        ])
        #expect(result == "1000/2000/4000,studio.offline,true,true,true,1")
    }
}

extension WebAdminTrainingWizard1671Tests {
    @Test("A UTF-8 scalar, CRLF and multiline data can cross chunks, and only the last ID matters")
    @MainActor
    func splitUTF8() throws {
        let result = try run(Self.submitted + [#"""
        const final = {...snapshot(2, 200, "succeeded"), loss:null, artifactID:"adapter-Я"};
        final.events[0].loss = null;
        const json = JSON.stringify(final).replace(",", ",\rdata: ");
        const data = utf8("\nid: 9\r\nid: 2\r\ndata: " + json + "\r\r");
        const split = data.indexOf(0xd0) + 1;
        write(":keepalive\r\rdata: \r\n\r");
        """#, "write(data.subarray(0, split));", "write(data.subarray(split));", #"""
        [field("phase").textContent, details("latest").includes("adapter-Я"), details("latest").includes("—"),
         split > 0, cancelled, released, timers.length].join(",");
        """#])
        #expect(result == "studio.succeeded,true,true,true,1,1,0")
    }

    @Test("Invalid stream content types or a missing body never open a reader", arguments: [true, false])
    @MainActor
    func streamType(_ present: Bool) throws {
        let result = try run(Self.started + [#"""
        stream(3, \#(present) ? "application/json" : "text/event-stream", \#(present));
        """#, "[reads.length, timers.length, calls[3].opts.signal.aborted].join(',');"])
        #expect(result == "0,1,true")
    }

    @Test("Malformed or oversized records release the reader and recover without applying progress",
          arguments: ["oversize", "utf8", "id", "uuid"])
    @MainActor
    func malformedFrame(_ fault: String) throws {
        let result = try run(Self.submitted + [#"""
        const event = snapshot(2, 1, "running");
        switch ("\#(fault)") {
        case "oversize": write(utf8(":" + "Я".repeat(131072))); break;
        case "utf8": write(new Uint8Array([0xc3, 10, 10])); break;
        case "id": write(frame(event).replace("id: 2", "id: 2\nid: 3")); break;
        case "uuid": write(frame({...event, jobID:event.jobID.toLowerCase()})); break;
        }
        """#, "[field('bar').value, cancelled, released, timers.length].join(',');"])
        #expect(result == "0,1,1,1")
    }

    @Test("A later sequence cannot move a cancelling job back to running")
    @MainActor
    func cancellationOrder() throws {
        let result = try run(Self.submitted + [
            "tap('cancel'); write(null); respond(4, snapshot(2, 0, 'cancelling'));",
            "stream(5);",
            "write(frame(snapshot(3, 0, 'running')));",
            "[field('phase').textContent, field('cancel').disabled, timers.length].join(',');"
        ])
        #expect(result == "studio.cancelling,true,1")
    }

    @Test("Leaving the page aborts an open stream or an outstanding recovery timer", arguments: [true, false])
    @MainActor
    func pageHide(_ disconnected: Bool) throws {
        let result = try run(Self.submitted + [
            "if (\(disconnected)) write(null);",
            "window.events.pagehide(); if (reads.length) write(frame(snapshot(2, 1, 'running')));",
            "[calls[3].opts.signal.aborted, timers.filter(Boolean).length, cancelled, released, field('bar').value].join(',');"
        ])
        #expect(result == "true,0,1,1,0")
    }
}

extension WebAdminTrainingWizard1671Tests {
    @Test("A dashboard authorization failure wipes the current account and every private Studio field",
          arguments: [401, 403])
    @MainActor
    func authFailure(_ status: Int) throws {
        let result = try run(Self.started + [#"""
        el("api-key-input").value = "discard";
        el("auth-banner").classList.add("hidden");
        respond(3, null, \#(status));
        """#, #"""
        tap("validate");
        [sessionStorage.getItem(tokenKey), el("api-key-input").value, el("auth-banner").classList.contains("hidden"),
         calls[3].opts.signal.aborted, field("job").hidden, details("latest"), details("mix"),
         field("message").textContent, calls.length, timers.length].join(",");
        """#])
        #expect(result == ",,false,true,true,,,studio.access,4,0")
    }

    @Test("Connect isolates requests and only the newest translation response wins")
    @MainActor
    func accountChangeDuringCatalogLoad() throws {
        let result = try run([#"""
        tap("validate");
        connect("second");
        connect("third");
        catalog(2);
        """#, #"""
        catalog(1, {en:{"studio.checking":"stale"}});
        catalogs[0].ok({ok:false, status:403});
        respond(0, null, 401);
        """#, #"""
        tap("validate");
        [el("locale-select").count.change, catalogs[1].opts.signal.aborted, calls[0].opts.signal.aborted,
         calls[1].opts.headers.Authorization, el("api-key-input").value, field("message").textContent].join(",");
        """#], translated: false)
        #expect(result == "1,true,true,Bearer third,,studio.checking")
    }

    @Test("The wizard remains usable in English after a failed catalog load and localizes when the retry succeeds")
    @MainActor
    func catalogRetry() throws {
        let result = try run([
            "catalogs[0].fail(new Error());",
            "tap('validate'); const fallback = field('message').textContent; catalog(1);",
            "[calls.length, catalogs.length, fallback, field('message').textContent, el('locale-select').count.change].join(',');"
        ], translated: false)
        #expect(result == "1,2,Checking the recipe…,studio.checking,1")
    }

    @Test("Changing accounts aborts the old stream and clears private state")
    @MainActor
    func changeAccount() throws {
        let result = try run(Self.submitted + [#"""
        connect("");
        write(frame({...snapshot(2, 1, "failed"), failure:"training"}));
        """#, #"""
        [calls[3].opts.signal.aborted, field("job").hidden, details("latest"), details("mix"),
         field("message").textContent, timers.length].join(",");
        """#])
        #expect(result == "true,true,,,studio.access,0")
    }
}
