import Testing

extension WebAdminComposeBlocks1674Tests {
    @Test
    @MainActor
    func knownAndUncertainFailures() throws {
        let result = try run([
            #"""
            const ticketDetails = {...impact,canRollback:true,operation:"rollback",token:"12345678-ABCD-EFFF-ABCD-123456789012"};
            const discover = () => { click("discover"); returns(calls.length-1,ticketDetails); };
            const restore = (status, cached=false) => {
              click("ask"); click("confirm");
              const body = {error:"unavailable",line:7,field_errors:[{node:"2",port:"ref"}]};
              returns(calls.length-1,body,status,cached ? {headers:{get:()=>"public"}} : {});
            };
            const unknown = () => !c("uncertain").hidden && !toast();
            const failureStates = [];
            editGraph(); discover();
            """#,
            #"restore(413);"#,
            #"failureStates.push(c("uncertain").hidden && toast().includes("limit")); discover();"#,
            #"restore(503);"#,
            #"failureStates.push(c("uncertain").hidden && toast().includes("apply or restore")); discover();"#,
            #"restore(413,true);"#,
            #"failureStates.push(unknown()); click("dismiss"); discover();"#,
            #"restore(503,true);"#,
            #"failureStates.push(unknown()); click("dismiss"); discover();"#,
            #"restore(500);"#,
            #"failureStates.push(unknown()); click("dismiss"); discover();"#,
            #"restore(400);"#,
            #"[...failureStates,unknown(),calls.length].join(",")"#
        ])
        #expect(result == "true,true,true,true,true,true,12")
    }

    @Test
    @MainActor
    func restoreOptions() throws {
        let result = try run([
            #"""
            const options = [];
            function check(status,canRollback) {
              click("discover");
              returns(calls.length-1,{...impact,status,canRollback});
            }
            editGraph(); check("unchanged",false);
            """#,
            #"options.push(c("ask").hidden && toast().includes("no previous")); check("unchanged",true);"#,
            #"options.push(c("ask").hidden && toast().includes("already matches")); check("restart",true);"#,
            #"options.push(c("ask").hidden && !!toast()); check("refused",true);"#,
            #"[...options,c("ask").hidden,!!toast(),calls.length].join(",")"#
        ])
        #expect(result == "true,true,true,true,true,4")
    }

    @Test
    @MainActor
    func keepWarningAcrossConnectionChanges() throws {
        let result = try run([
            #"""
            editGraph(); click("discover");
            const token = "12345678-ABCD-EFFF-ABCD-123456789012";
            returns(0,{...impact,canRollback:true,operation:"rollback",token});
            """#,
            #"""
            click("ask"); click("confirm"); click("stop");
            const before = !c("uncertain").hidden;
            sessionStorage.token = "";
            window.events.storage({key:tokenKey});
            const cleared = c("uncertain").hidden;
            sessionStorage.token = "fixture";
            window.events.storage({key:tokenKey});
            """#,
            #"""
            const after = !c("uncertain").hidden;
            click("ask"); click("confirm");
            sessionStorage.token = "new";
            window.events.storage({key:tokenKey});
            [before,cleared,after,c("uncertain").hidden,calls.length].join(",")
            """#
        ])
        #expect(result == "true,true,true,true,2")
    }

    @Test
    @MainActor
    func editorFocusAndComposition() throws {
        let result = try run([
            #"""
            if (typeof TextEncoder === "undefined") globalThis.TextEncoder = class { encode(s) { return utf8(s); } };
            globalThis.crypto = {subtle:{digest:async () => new Uint8Array(32).buffer}};
            editGraph(); fire("draft","🧱\ngra");
            const cursor = n => { c("draft").selectionStart = n; c("draft").selectionEnd = n; };
            Object.defineProperty(c("suggest"),"disabled",{
              get(){return this.locked;},
              set(value){
                this.locked=value;
                if (value && document.activeElement===this) c("pro").events.focusout({relatedTarget:null});
              }
            });
            const query = () => { cursor(6); c("suggest").focus(); click("suggest"); };
            const item = {start:3,end:6,digest:"0".repeat(64),candidates:["graphs:"]};
            cursor(1); click("suggest");
            """#,
            #"const split = calls.length===0; query();"#,
            #"returns(0,{...item,digest:"1".repeat(64)});"#,
            #"const mismatch = c("suggestions").hidden; query();"#,
            #"window.events.blur(); returns(1,item);"#,
            #"const blurred = c("suggestions").hidden; query();"#,
            #"returns(2,item);"#,
            #"""
            let blocked=0;
            const key = {key:"Escape",preventDefault:()=>blocked++};
            c("suggestions").events.mousedown(key);
            c("pro").events.keydown({...key,isComposing:true});
            c("pro").events.keydown({...key,defaultPrevented:true});
            const visible = !c("suggestions").hidden && blocked===1;
            c("pro").events.keydown(key);
            [split,mismatch,blurred,visible,c("suggestions").hidden,blocked,calls.length].join(",")
            """#
        ])
        #expect(result == "true,true,true,true,true,2,3")
    }
}

extension WebAdminComposeBlocks1674Tests {
    @Test @MainActor
    func rejectedPolicies() throws {
        let result = try run([
            #"""
            validate();
            const check = (idx,value) => {
              const graph = body(0).graph;
              graph.nodes[idx].enableThinking = value;
              fire("draft",other); click("import"); returns(calls.length-1,{name:"other",graph});
            };
            const rejected = () => c("review").hidden && c("draft").value === other && toast().includes("cannot be imported");
            check(1,null);
            """#,
            #"const nullRejected = rejected(); check(1,"false");"#,
            #"const stringRejected = rejected(); check(0,true);"#,
            #"[nullRejected,stringRejected,rejected(),calls.length].join(",")"#
        ])
        #expect(result == "true,true,true,4")
    }

    @Test @MainActor
    func policyFocusAndWrite() throws {
        let result = try run([
            #"""
            editGraph(); click("validation");
            returns(0,{field_errors:[{field:"nodes[0]",message:"invalid_thinking"}]},400);
            """#,
            #"""
            const focused = !c("policy").hidden && document.activeElement===c("thinking");
            const flag = v => { c("thinking").value = v; c("thinking").events.change(); };
            flag(""); const cleared = c("policy").hidden;
            block(3).events.click(); flag("true"); click("validation"); returns(1,compileReply(1));
            """#,
            #"""
            click("discover");
            const token = "12345678-ABCD-EFFF-ABCD-123456789012";
            returns(2,{...impact,canRollback:true,operation:"rollback",token});
            """#,
            #"""
            click("ask"); click("confirm"); flag("false");
            const live = calls.length===4 && !calls[3].opts.signal.aborted;
            returns(3,{},400);
            """#,
            #"click("validation"); [focused,cleared,live,body(1).graph.nodes[3].enableThinking,body(4).graph.nodes[3].enableThinking].join(",")"#
        ])
        #expect(result == "true,true,true,true,true")
    }

    @Test @MainActor
    func directThinking() throws {
        let result = try run([
            #"validate(); const hidden = c("policy").hidden; block(1).events.click();"#,
            #"const setFlag = v => { c("thinking").value = v; c("thinking").events.change(); }; setFlag("false");"#,
            #"const stale = c("dry").disabled; click("validation"); returns(1,compileReply(1));"#,
            #"block(0).events.click(); block(1).events.click(); const savedPolicy=c("thinking").value;"#,
            #"setFlag("true"); click("validation"); returns(2,compileReply(2));"#,
            #"setFlag(""); click("validation"); returns(3,compileReply(3));"#,
            #"[hidden,stale,savedPolicy,body(1).graph.nodes[1].enableThinking===false,body(2).graph.nodes[1].enableThinking===true,!("enableThinking" in body(3).graph.nodes[1])].join(",")"#
        ])
        #expect(result == "true,true,false,true,true,true")
    }
}
