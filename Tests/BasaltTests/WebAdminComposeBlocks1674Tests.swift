import Testing
@testable import BasaltServer

@Suite("Web Admin Compose blocks #1674")
struct WebAdminComposeBlocks1674Tests {
    @Test("The dashboard and both translations include the graph and YAML controls")
    func assets() {
        #expect(WebAdminAssets.dashboardHTML.contains(WebAdminAssets.composeBlocksHTML))
        #expect(!WebAdminAssets.chatHTML.contains(WebAdminAssets.composeBlocksHTML))
        #expect(WebAdminAssets.stylesheetCSS.contains(WebAdminAssets.composeBlocksCSS))
        #expect(WebAdminAssets.dashboardJS.contains(WebAdminAssets.composeBlocksJS))
        #expect(WebAdminI18n.verifyParity().isEmpty)
        #expect(WebAdminI18n.composeBlocksEnglish.keys.sorted() == WebAdminI18n.composeBlocksRussian.keys.sorted())
        #expect(!WebAdminAssets.composeBlocksJS.contains("/apply"))
    }

    @MainActor
    private func run(_ steps: [String]) throws -> String {
        try WebAdminSimpleSelection1672Tests().run([Self.fixture] + steps)
    }

    private static let fixture = #"""
    if (typeof Event === "undefined") globalThis.Event = class { constructor(type) { this.type = type; } };
    document.dispatchEvent = event => document.events[event.type]?.(event);
    const c = id => el("blocks-" + id);
    const click = id => c(id).events.click();
    const fire = (id, value) => { c(id).value = value; c(id).events.input(); };
    const block = index => c("list").children[index].children[0];
    const yaml = "version: 3\nname: sample\n";
    const other = "version: 3\nname: changed\n";
    const panel = el("compose-blocks");
    const editGraph = (mode = "pro") => { choose(mode); panel.open = true; panel.events.toggle(); };
    const compileReply = (n, source = yaml) => ({yaml:source, topologicalOrder:body(n).graph.nodes.map(n => n.id), warnings:[]});
    const impact = {status:"ready", switchesChat:false, added:0, removed:1, reloaded:0, kept:1, pipelines:1};
    const returns = (n, data, status = 200, changes = {}) => {
      const request = calls[n], values = [utf8(JSON.stringify(data))];
      const reader = {
        read:async () => values.length ? {done:false,value:values.shift()} : {done:true},
        cancel:async () => { cancelled++; }, releaseLock:() => { released++; }
      };
      request.ok({
        ok:status === 200, status, url:window.location.origin + request.url,
        headers:{get:name => name === "cache-control" ? "no-store" : "application/json"},
        body:{getReader:() => reader}, ...changes
      });
    };
    const toast = () => c("message").textContent;
    const validate = (mode = "pro") => { editGraph(mode); click("validation"); returns(0, compileReply(0)); };
    """#
}

extension WebAdminComposeBlocks1674Tests {
    @Test
    @MainActor
    func control() throws {
        let result = try run([
            #"""
            editGraph("advanced");
            click("dry");
            click("import");
            const n = calls.length;
            click("validation");
            click("validation");
            returns(0, compileReply(0));
            """#,
            #"""
            [n, calls.length, privateFetch(calls[0]), calls[0].opts.credentials, body(0).graph.nodes.length, body(0).graph.edges.length, c("source").textContent===yaml, c("dry").disabled, released].join(",")
            """#
        ])
        #expect(result == "0,1,true,omit,4,3,true,false,1")
    }

    @Test
    @MainActor
    func preview() throws {
        let result = try run([
            #"validate();"#,
            #"click("dry"); click("dry"); returns(1,impact);"#,
            #"""
            [calls.length, calls.every(privateFetch), calls.map(c=>c.url.split("/").at(-1)).join(";"), Object.keys(body(1)), body(1).yaml === yaml, c("impact").hidden, !!toast()].join(",")
            """#
        ])
        #expect(result == "2,true,compile;preview,yaml,true,false,true")
    }

    @Test
    @MainActor
    func editGraph() throws {
        let result = try run([
            #"""
            editGraph();
            click("down");
            const moved = block(1).textContent.includes("rag_lookup");
            c("kind").value="model";
            click("add");
            fire("reference","a/local");
            c("from").value="final_out";
            click("connect");
            """#,
            #"""
            const link=c("links").children[0].children[0].children[0];
            link.value="ok";
            link.events.input();
            click("validation");
            const g=body(0).graph;
            click("remove");
            returns(0,compileReply(0));
            """#,
            #"""
            [moved,g.nodes.length,g.nodes.at(-1).modelOrRef,g.edges.at(-1).condition,c("list").children.length, calls[0].opts.signal.aborted,c("source").textContent==="",c("dry").disabled].join(",")
            """#
        ])
        #expect(result == "true,5,a/local,ok,4,true,true,true")
    }

    @Test
    @MainActor
    func importProposal() throws {
        let result = try run([
            #"validate();"#,
            #"click("edit"); fire("draft",other); click("import"); returns(1,{name:"changed",graph:body(0).graph});"#,
            #"returns(2,compileReply(2,other));"#,
            #"const waiting = !c("review").hidden && c("name").value==="my-compose" && c("dry").disabled; click("change");"#,
            #"""
            [calls.map(c=>c.url.split("/").at(-1)),waiting,body(1).yaml===other, c("review").hidden,c("name").value,c("dry").disabled].join(",")
            """#
        ])
        #expect(result == "compile,import,compile,true,true,true,changed,true")
    }

    @Test
    @MainActor
    func refuseLoss() throws {
        let result = try run([
            #"validate();"#,
            #"fire("draft",other); click("import"); returns(1,{name:"other",graph:body(0).graph});"#,
            #"returns(2,compileReply(2));"#,
            #"""
            click("change");
            const loss = c("review").hidden && c("name").value === "my-compose" && c("draft").value === other;
            choose("advanced");
            click("dry");
            """#,
            #"[loss, c("dry").disabled, toast().includes("Pro"), calls.length].join(",")"#
        ])
        #expect(result == "true,true,true,3")
    }

    @Test
    @MainActor
    func cancelImport() throws {
        let result = try run([
            #"validate();"#,
            #"fire("draft",other); click("import"); returns(1,{name:"other",graph:body(0).graph});"#,
            #"returns(2,compileReply(2,other));"#,
            #"const waiting = !c("review").hidden; click("keep"); click("change"); click("discard");"#,
            #"[waiting, c("name").value, c("draft").value.length, c("dry").disabled, c("source").textContent === yaml].join(",")"#
        ])
        #expect(result == "true,my-compose,0,false,true")
    }

    @Test
    @MainActor
    func previewLoss() throws {
        let result = try run([
            #"validate();"#,
            #"click("dry"); returns(1,{...impact, removed:-1});"#,
            #"const rejected = c("impact").hidden; click("dry"); returns(2,{...impact,status:"restart",switchesChat:true});"#,
            #"const needsRestart = !c("impact").hidden; fire("reference","a/new"); click("dry");"#,
            #"[rejected, needsRestart, c("impact").hidden, c("source").textContent.length, calls.length].join(",")"#
        ])
        #expect(result == "true,true,true,0,3")
    }
}

extension WebAdminComposeBlocks1674Tests {
    @Test
    @MainActor
    func rejectGraph() throws {
        let result = try run([
            #"""
            editGraph();
            fire("draft",yaml);
            click("import");
            returns(0, {name:"wrong",graph:{nodes:[{id:"node",kind:"tool",modelOrRef:"a"}],edges:[{from:"node",to:"node"}]}});
            """#,
            #"""
            const missing = c("review").hidden;
            click("discard");
            click("validation");
            returns(1,{...compileReply(1),topologicalOrder:["bad"]});
            """#,
            #"[missing,c("dry").disabled,c("result").hidden,c("source").textContent.length,calls.length].join(",")"#
        ])
        #expect(result == "true,true,true,0,2")
    }

    @Test
    @MainActor
    func redirectCache() throws {
        let result = try run([
            #"editGraph(); click("validation"); returns(0,compileReply(0),200,{redirected:true});"#,
            #"const closed = c("result").hidden; click("validation"); returns(1,compileReply(1),200,{headers:{get:()=>"public"}});"#,
            #"const refused = c("dry").disabled; click("validation"); returns(2,compileReply(2),200,{url:"admin/fake"});"#,
            #"[closed, refused, c("dry").disabled, c("result").hidden, released, calls.length].join(",")"#
        ])
        #expect(result == "true,true,true,true,0,3")
    }

    @Test
    @MainActor
    func cycle() throws {
        let result = try run([
            #"editGraph(); click("validation"); returns(0,{field_errors:[{field:"edges[0]",message:"invalid_cycle"}]},400);"#,
            #"""
            const cycle = c("label").textContent.includes(body(0).graph.edges[0].to);
            click("validation");
            returns(1,{field_errors:[{field:"nodes[3]",message:"invalid_kind"}]},400);
            """#,
            #"[cycle,c("label").textContent.includes("final_out"),c("dry").disabled, document.activeElement===c("reference")].join(",")"#
        ])
        #expect(result == "true,true,true,true")
    }

    @Test
    @MainActor
    func stale() throws {
        let result = try run([
            #"editGraph(); click("validation"); click("stop"); click("validation"); returns(1,compileReply(1,other));"#,
            #"returns(0,compileReply(0));"#,
            #"""
            const latest = c("source").textContent===other && calls[0].opts.signal.aborted;
            click("dry");
            choose("labs");
            returns(2,impact);
            """#,
            #"[latest, calls[2].opts.signal.aborted, c("impact").hidden, calls.length].join(",")"#
        ])
        #expect(result == "true,true,true,3")
    }

    @Test
    @MainActor
    func access() throws {
        let result = try run([
            #"validate();"#,
            #"fire("draft",other); click("import"); returns(1,{},403);"#,
            #"[c("review").hidden, c("source").textContent.length, c("draft").value.length, c("dry").disabled, calls.length].join(",")"#
        ])
        #expect(result == "true,0,0,true,2")
    }

    @Test
    @MainActor
    func limits() throws {
        let result = try run([
            #"editGraph(); fire("draft","🌅".repeat(65536)); click("import");"#,
            #"""
            const limited = !calls.length && !!toast();
            click("discard");
            click("validation");
            returns(0,{...compileReply(0),other:"x".repeat(2097153)});
            """#,
            #"[limited, c("dry").disabled, c("result").hidden, released].join(",")"#
        ])
        #expect(result == "true,true,true,1")
    }

    @Test
    @MainActor
    func drag() throws {
        let result = try run([
            #"""
            editGraph();
            const evt = {preventDefault(){}};
            block(1).events.dragstart(evt);
            block(0).events.drop(evt);
            const moved = block(0).textContent.includes("primary_llm");
            block(0).events.click();
            click("up");
            click("validation");
            returns(0,compileReply(0));
            """#,
            #"[moved,body(0).graph.nodes[0].id, body(0).graph.edges.length, c("dry").disabled].join(",")"#
        ])
        #expect(result == "true,primary_llm,3,false")
    }
}

extension WebAdminComposeBlocks1674Tests {
    @Test
    @MainActor
    func statuses() throws {
        let result = try run([
            #"validate();"#,
            #"click("dry"); returns(1,{},409);"#,
            #"const stale = toast(); click("dry"); returns(2,{},422);"#,
            #"const refused = toast(); click("dry"); returns(3,{},503);"#,
            #"""
            [new Set([stale,refused,toast()]).size,c("impact").hidden,calls.length,calls.slice(1).every(req=>req.url.endsWith("/preview"))].join(",")
            """#
        ])
        #expect(result == "3,true,4,true")
    }
}

extension WebAdminComposeBlocks1674Tests {
    @Test
    @MainActor
    func ownerIdle() throws {
        let result = try run([
            #"validate();"#,
            #"click("dry"); returns(1,impact);"#,
            #"""
            const wasReady = !c("impact").hidden;
            el("auth-banner").classList.add("hidden");
            sessionStorage.token = "new";
            click("dry");
            const cleared = () => !c("draft").value && ["source","impact","diff"].every(id => !c(id).textContent);
            const changed = cleared() && !el("auth-banner").classList.contains("hidden");
            fire("draft",other);
            sessionStorage.token = "";
            click("import");
            const gone = cleared();
            sessionStorage.token = "  ";
            fire("draft",other);
            click("validation");
            [wasReady,changed,gone,cleared(),calls.length].join(",")
            """#
        ])
        #expect(result == "true,true,true,true,2")
    }

    @Test
    @MainActor
    func ownerInFlight() throws {
        let result = try run([
            #"validate();"#,
            #"fire("draft",other); click("import"); sessionStorage.token = "new"; returns(1,{name:"other",graph:body(0).graph});"#,
            #"""
            const stopped = calls[1].opts.signal.aborted && !c("draft").value && !c("source").textContent;
            click("validation");
            sessionStorage.token = "";
            returns(2,compileReply(2));
            """#,
            #"[stopped,calls[2].opts.signal.aborted,c("review").hidden,c("source").textContent.length,calls.length].join(",")"#
        ])
        #expect(result == "true,true,true,0,3")
    }

    @Test
    @MainActor
    func unauthorized() throws {
        let result = try run([
            #"validate();"#,
            #"fire("draft",other); click("import"); returns(1,{},401);"#,
            #"""
            sessionStorage.token = "next";
            fire("draft",other);
            click("validation");
            [sessionStorage.removed,c("draft").value.length,c("source").textContent.length,calls.length].join(",")
            """#
        ])
        #expect(result == "1,0,0,2")
    }

    @Test
    @MainActor
    func history() throws {
        let result = try run([
            #"validate();"#,
            #"fire("draft",other); click("import"); window.events.pagehide(); returns(1,{name:"other",graph:body(0).graph});"#,
            #"""
            const left = calls[1].opts.signal.aborted && !c("draft").value && !c("source").textContent;
            fire("draft",other);
            window.events.pageshow({persisted:false});
            const retained = c("draft").value === other;
            cached();
            const restored = !c("draft").value;
            fire("draft",other);
            window.events.storage({key:tokenKey});
            [left,retained,restored,c("draft").value.length,calls.length].join(",")
            """#
        ])
        #expect(result == "true,true,true,0,2")
    }

    @Test
    @MainActor
    func errorLocation() throws {
        let result = try run([
            #"""
            document.visibilityState = "hidden"; document.events.DOMContentLoaded();
            localStorage.getItem = key => key === "basalt.admin.locale.v1" ? "ru" : null;
            respond(resources.find(item => item.url.includes("i18n")), {locales:{en:{},ru:{
              "blocks.invalid":"Поле", "blocks.sensitive":"Секрет", "blocks.loss":"Потери"
            }}});
            """#,
            #"""
            editGraph();
            const fail = (n, field, message) => returns(n,{field_errors:[{field,message}]},400);
            click("validation"); fail(0,"edges[0]","invalid_condition");
            """#,
            #"""
            const edge = toast() === "Поле" && c("label").textContent.includes(body(0).graph.edges[0].to);
            click("validation"); fail(1,"nodes[3]","invalid_sensitive");
            """#,
            #"""
            const secret = toast() === "Секрет";
            click("validation"); fail(2,"nodes[2]","invalid_position");
            """#,
            #"""
            const selected = c("label").textContent;
            fire("draft",other); click("import"); returns(3,{name:"other",graph:body(0).graph});
            """#,
            #"fail(4,"nodes[3]","invalid_position");"#,
            #"[root.lang,edge,secret,selected.includes("safety_gate"),toast(),selected === c("label").textContent,c("review").hidden].join(",")"#
        ])
        #expect(result == "ru,true,true,true,Потери,true,true")
    }
}
