import Testing

extension WebAdminSimpleSelection1672Tests {
    @Test("Rollback and workspace changes preserve an in-flight chat and its adapter on the next turn")
    @MainActor
    func activeChat() throws {
        let result = try run([
            #"send("first"); reply(0, saved(adapter));"#,
            #"reply(1, saved(adapter));"#,
            #"openPanel("labs", saved(adapter));"#,
            #"tap("rollback"); reply(6, preview(undefined, adapter));"#,
            #"tap("confirm"); reply(7, {version:uid(3),canRollback:false});"#,
            #"const running = !calls[2].opts.signal.aborted && el("chat-send").disabled; stream(2,"reply");"#,
            #"root.dataset.workspace = "simple"; send("next");"#,
            #"""
            [running, calls[0].url, body(1).action, body(1).version === uid(1), calls[2].url,
                body(2).model, calls[2].opts.headers["X-Basalt-Adapter"],
                calls[8].opts.headers["X-Basalt-Adapter"], body(8).messages[1].content,
                body(8).messages.length, calls.length].join(",")
            """#
        ], chat: true)
        #expect(result == "true,/admin/api/simple/selection,resolve,true,/v1/chat/completions,org/base,math,math,reply,3,9")
    }

    @Test("A new Simple chat sends the resolved model and no adapter header")
    @MainActor
    func modelChat() throws {
        let result = try run([
            #"send("hello"); reply(0,saved(base));"#,
            #"reply(1,saved(base));"#,
            #"""
            [calls.length, body(2).model, body(2).stream, "X-Basalt-Adapter" in calls[2].opts.headers,
                calls[2].opts.headers.Authorization, el("chat-model-select").disabled].join(",")
            """#
        ], chat: true)
        #expect(result == "3,org/base,true,false,Bearer fixture,true")
    }

    @Test("An explicitly resolved empty choice preserves the existing model picker")
    @MainActor
    func emptyChat() throws {
        let result = try run([
            #"el("chat-model-select").value = "org/manual"; send("hello"); reply(0,empty);"#,
            #"reply(1,empty);"#,
            #"[body(1).version, body(2).model, el("chat-model-select").disabled].join(",")"#
        ], chat: true)
        #expect(result == "empty,org/manual,false")
    }

    @Test("Keyless Simple chat remains unbound and never calls the selection endpoint")
    @MainActor
    func localChat() throws {
        let result = try run([
            #"sessionStorage.token = ""; send("local");"#,
            #"[calls.length, calls[0].url, body(0).model, field("chat").textContent.includes("administrator")].join(",")"#
        ], chat: true)
        #expect(result == "1,/v1/chat/completions,local,true")
    }

    @Test("An Advanced chat is never retroactively promoted when switching to Simple")
    @MainActor
    func manualChat() throws {
        let result = try run([
            #"root.dataset.workspace = "advanced"; send("one"); stream(0,"answer");"#,
            #"root.dataset.workspace = "simple"; send("two");"#,
            #"[calls.length, calls[1].url, body(1).messages.length].join(",")"#
        ], chat: true)
        #expect(result == "2,/v1/chat/completions,3")
    }
}

extension WebAdminSimpleSelection1672Tests {
    @Test("Compose uses the default pipeline, retained text and media, and handles both response shapes")
    @MainActor
    func composeChat() throws {
        let result = try run([
            #"""
            const file = {type:"image/png", name:"photo.png", url:"data:image/png;base64,QQ=="};
            el("media-upload").events.change({target:{files:[file]}});
            send("one");
            reply(0,saved(preset));
            """#,
            #"reply(1,saved(preset));"#,
            #"reply(2,{system2:{text:"response1"}});"#,
            #"send("two"); reply(3,{output:{text:"response2"},cancelled:false});"#,
            #"send("three");"#,
            #"""
            [calls[2].url, body(2).task, body(2).text, body(2).attachments[0].data, calls[3].url,
                body(3).text.includes("response1"), body(4).text.includes("response2"),
                calls.length].join(",")
            """#
        ], chat: true)
        #expect(result == "/v1/pipeline,one,one,QQ==,/v1/pipeline,true,true,5")
    }

    @Test("Stale or unavailable revisions preserve the draft without falling back to generation")
    @MainActor
    func unavailableChat() throws {
        let result = try run([
            #"send("keep"); reply(0,saved(base));"#,
            #"reply(1,null,422);"#,
            #"const unavailable = field("chat").textContent.includes("unavailable"); send("keep"); reply(2,saved(base));"#,
            #"reply(3,null,409);"#,
            #"""
            [unavailable, field("chat").textContent.includes("version"), calls.length,
                el("chat-input").value, el("chat-transcript").children.length,
                el("chat-send").disabled].join(",")
            """#
        ], chat: true)
        #expect(result == "true,true,4,keep,0,false")
    }

    @Test("The GET value alone cannot route a chat and a mismatched resolution preserves the draft")
    @MainActor
    func malformedResolve() throws {
        let result = try run([
            #"send("keep"); reply(0,saved(adapter));"#,
            #"reply(1,saved(base));"#,
            #"[calls.length, el("chat-input").value, el("chat-transcript").children.length].join(",")"#
        ], chat: true)
        #expect(result == "2,keep,0")
    }

    @Test("Stop while resolving cannot lose the draft or continue to generation")
    @MainActor
    func stopChat() throws {
        let result = try run([
            #"send("keep"); reply(0,saved(adapter));"#,
            #"el("chat-stop").events.click(); reply(1,saved(adapter));"#,
            #"[calls[1].opts.signal.aborted, calls.length, el("chat-input").value, el("chat-send").disabled].join(",")"#
        ], chat: true)
        #expect(result == "true,2,keep,false")
    }

    @Test("A draft edited during resolution cannot be silently replaced")
    @MainActor
    func editDraft() throws {
        let result = try run([
            #"send("first"); reply(0,saved(base));"#,
            #"el("chat-input").value = "new"; reply(1,saved(base));"#,
            #"[calls.length, el("chat-input").value, el("chat-transcript").children.length].join(",")"#
        ], chat: true)
        #expect(result == "2,new,0")
    }
}

extension WebAdminSimpleSelection1672Tests {
    @Test("An established chat cannot send its earlier messages under another key")
    @MainActor
    func changedAccount() throws {
        let result = try run([
            #"send("first"); reply(0,saved(adapter));"#,
            #"reply(1,saved(adapter));"#,
            #"stream(2,"reply");"#,
            #"sessionStorage.token = "other"; send("private");"#,
            #"[calls.length, el("chat-input").value, field("chat").textContent.includes("administrator")].join(",")"#
        ], chat: true)
        #expect(result == "3,private,true")
    }

    @Test("A malformed resolve success cannot apply the unverified GET value")
    @MainActor
    func badResolution() throws {
        let result = try run([
            #"send("first"); reply(0,saved(adapter));"#,
            #"reply(1,{...saved(adapter), current:{...adapter,revision:"broken"}});"#,
            #"[calls.length, el("chat-input").value, field("chat").textContent.includes("verify")].join(",")"#
        ], chat: true)
        #expect(result == "2,first,true")
    }

    @Test("Unauthorized resolution clears credentials and cannot fall back to an anonymous chat")
    @MainActor
    func expiredSelection() throws {
        let result = try run([
            #"send("keep"); reply(0, saved(base));"#,
            #"reply(1, null, 401);"#,
            #"""
            send("keep");
            [calls.length, draft(), transcript(), sessionStorage.removed, field("chat").dataset.bound,
                field("chat").textContent.includes("administrator"),
                el("chat-model-select").disabled].join(",")
            """#
        ], chat: true)
        #expect(result == "2,keep,0,1,false,true,true")
    }

    @Test("A forbidden reply clears the displayed adapter and blocks later turns under a different key")
    @MainActor
    func expiredChat() throws {
        let result = try run([
            #"send("first"); reply(0, saved(adapter));"#,
            #"reply(1, saved(adapter));"#,
            #"stream(2, "reply");"#,
            #"root.dataset.workspace = "advanced"; const bound = field("chat").dataset.bound; send("again"); reply(3, null, 403);"#,
            #"""
            sessionStorage.token = "new";
            send("again");
            const visible = bannerVisible();
            root.dataset.workspace = "pro";
            [visible, bannerVisible(), bound, field("chat").dataset.bound, field("chat").textContent.includes("math"),
                field("chat").textContent.includes("administrator"), sessionStorage.removed,
                el("chat-model-select").children.length, calls.length, transcript(), draft()].join(",")
            """#
        ], chat: true)
        #expect(result == "true,true,true,false,false,true,1,0,4,2,again")
    }

    @Test("Model listing authorization failure aborts an in-flight turn and hides the pin")
    @MainActor
    func modelDenial() throws {
        let result = try run([
            #"send("keep"); reply(0, saved(adapter));"#,
            #"reply(1, saved(adapter));"#,
            #"respond(resources[1], null, 401);"#,
            #"stream(2, "discarded");"#,
            #"""
            [sessionStorage.removed, calls[2].opts.signal.aborted, resources[0].opts.signal.aborted,
                field("chat").dataset.bound, draft(), transcript(),
                el("chat-retry-assets").hidden].join(",")
            """#
        ], chat: true)
        #expect(result == "1,true,true,false,keep,0,true")
    }
}

extension WebAdminSimpleSelection1672Tests {
    @Test("Asset retry uses the original origin without caching or repeating generation")
    @MainActor
    func privateLoads() throws {
        let result = try run([
            #"resources[0].fail(new Error()); respond(resources[1], null, 503);"#,
            #"const retry = el("chat-retry-assets"); const offered = !retry.hidden; retry.events.click(); retry.events.click();"#,
            #"respond(resources[2], {locales:{en:{}}}); respond(resources[3], {data:[{id:"org/base"}]});"#,
            #"""
            [offered, retry.hidden, resources.length, resources.map(c => c.url).join("|"),
                resources.every(privateFetch),
                resources.every(c => c.opts.headers.Authorization === "Bearer fixture"), calls.length,
                el("chat-model-select").children[0].value].join(",")
            """#
        ], chat: true)
        #expect(result == "true,true,4,/admin/assets/i18n.json|/v1/models|/admin/assets/i18n.json|/v1/models,true,true,0,org/base")
    }

    @Test("A late model list cannot replace the bound model and a real workspace switch preserves its badge")
    @MainActor
    func lateAsset() throws {
        let result = try run([
            #"send("hello"); reply(0, saved(adapter));"#,
            #"reply(1, saved(adapter));"#,
            #"stream(2, "answer");"#,
            #"respond(resources[1], {data:[{id:"org/other"}]}); choose("pro");"#,
            #"""
            [el("chat-model-select").children[0].value, field("chat").dataset.bound, bannerVisible(),
                calls.every(privateFetch), resources.every(privateFetch)].join(",")
            """#
        ], chat: true)
        #expect(result == "org/base,true,true,true,true")
    }

    @Test("The unbound banner is scoped to Simple after the user switches workspaces")
    @MainActor
    func anonymousBanner() throws {
        let result = try run([
            #"sessionStorage.token = ""; send("local"); stream(0, "answer");"#,
            #"""
            const simpleShown = bannerVisible() && field("chat").textContent.includes("administrator");
            choose("advanced");
            const a = bannerVisible();
            choose("pro");
            const p = bannerVisible();
            choose("simple");
            """#,
            #"[simpleShown, a, p, bannerVisible(), field("chat").dataset.bound, calls.length].join(",")"#
        ], chat: true)
        #expect(result == "true,false,false,true,false,1")
    }

    @Test("Selection errors are scoped to Simple on both Advanced and Pro")
    @MainActor
    func errorBanner() throws {
        let result = try run([
            #"send("keep"); reply(0, null, 409);"#,
            #"""
            const error = field("chat").textContent.includes("version");
            choose("advanced");
            const a = bannerVisible();
            choose("pro");
            """#,
            #"[error, a, bannerVisible(), field("chat").dataset.bound, draft()].join(",")"#
        ], chat: true)
        #expect(result == "true,false,false,false,keep")
    }

    @Test("A truncated reply releases the reader, removes both bubbles and retries the draft exactly once")
    @MainActor
    func partialStream() throws {
        let result = try run([
            #"send("first"); reply(0, saved(adapter));"#,
            #"reply(1, saved(adapter));"#,
            #"serve(2,[utf8(frame("partial"))]);"#,
            #"""
            const kept = draft() === "first" && !transcript() && errorText().includes("interrupted");
            send(draft());
            reply(3, saved(adapter));
            """#,
            #"reply(4, saved(adapter));"#,
            #"stream(5, "ёж 🐚");"#,
            #"send("next");"#,
            #"""
            [kept, released, cancelled, body(5).messages.length, body(6).messages[1].content,
                body(6).messages.length, transcript(), calls.length].join(",")
            """#
        ], chat: true)
        #expect(result == "true,2,2,1,ёж 🐚,3,2,7")
    }
}

extension WebAdminSimpleSelection1672Tests {
    @Test("Bodyless, failed, malformed, empty and explicit error responses preserve the prompt")
    @MainActor
    func streamErrors() throws {
        let result = try run([
            #"""
            choose("advanced");
            const intact = () => draft() === "retry" && transcript() === 0 && !el("chat-send").disabled;
            send("retry");
            reply(0, null, 204);
            """#,
            #"const checks = [intact()]; send(draft()); calls[1].fail(new Error());"#,
            #"checks.push(intact()); send(draft()); serve(2, [utf8("data: bad\n\ndata: [DONE]\n\n")]);"#,
            #"checks.push(intact()); send(draft()); stream(3, "");"#,
            #"checks.push(intact()); send(draft()); serve(4, [utf8(frame("partial") + "event: error\ndata: {}\n\n")]);"#,
            #"checks.push(intact()); send(draft()); serve(5, [], "application/json");"#,
            #"""
            [checks.every(Boolean), intact(), released, cancelled, calls.length,
                calls.every(c => body(calls.indexOf(c)).messages.length === 1)].join(",")
            """#
        ], chat: true)
        #expect(result == "true,true,3,3,6,true")
    }

    @Test("Page hide aborts a live reader on a pinned chat and cached restoration retains completed turns")
    @MainActor
    func pageHideStream() throws {
        let result = try run([
            #"send("one"); reply(0, saved(base));"#,
            #"reply(1, saved(base));"#,
            #"stream(2, "done");"#,
            #"send("two"); serve(3, null);"#,
            #"reads.shift().ok({done:false, value:utf8(frame("partial"))});"#,
            #"const provisional = transcript(); window.events.pagehide(); reads.shift().fail(new Error());"#,
            #"cached(); const kept = draft(); send(kept);"#,
            #"""
            [provisional, calls[3].opts.signal.aborted, resources[0].opts.signal.aborted,
                resources.length, released, cancelled, transcript(), draft(), body(4).messages.length,
                body(4).messages[1].content, calls.length].join(",")
            """#
        ], chat: true)
        #expect(result == "4,true,true,4,2,2,2,two,3,done,5")
    }

    @Test("Nine Compose turns include only the current attachment and never embed previous media in text")
    @MainActor
    func composeTurns() throws {
        let result = try run([
            #"attach("image/png"); send("one"); reply(0, saved(preset));"#,
            #"reply(1, saved(preset));"#,
            #"reply(2, {system2:{text:"response1"}});"#,
            #"const next = (n, type) => { attach(type); send("again"); reply(n, {system2:{text:"ok"}}); }; next(3,"audio/wave");"#,
            #"next(4,"audio/vnd.wave");"#,
            #"next(5,"audio/x-wav");"#,
            #"next(6,"audio/mpeg");"#,
            #"next(7,"audio/x-m4a");"#,
            #"next(8,"audio/mp4");"#,
            #"next(9,"audio/x-flac");"#,
            #"next(10,"image/jpeg");"#,
            #"send("last");"#,
            #"""
            const turns = calls.slice(2,11).map(c => JSON.parse(c.opts.body));
            [turns.every(t => t.attachments.length === 1),
                turns.map(t => t.attachments[0].format || t.attachments[0].kind).join("-"),
                body(11).attachments.length, body(11).text.includes("response1"),
                body(11).text.includes("QQ=="), calls.every(privateFetch)].join(",")
            """#
        ], chat: true)
        #expect(result == "true,image-wav-wav-wav-mp3-m4a-mp4-flac-image,0,true,false,true")
    }

    @Test("Unsupported MIME, mismatched data URLs and invalid base64 never reach the pipeline")
    @MainActor
    func rejectMedia() throws {
        let result = try run([
            #"send("start"); reply(0, saved(preset));"#,
            #"reply(1, saved(preset));"#,
            #"reply(2, {output:{text:"ok"}});"#,
            #"const attempt = (type, url) => { attach(type, url); send("keep"); }; attempt("audio/ogg");"#,
            #"attempt("audio/opus");"#,
            #"attempt("audio/webm");"#,
            #"attempt("");"#,
            #"attempt("application/pdf");"#,
            #"attempt("image/png", "data:image/png;base64");"#,
            #"attempt("image/png", "data:image/png;base64,");"#,
            #"attempt("image/png", "data:image/png;base64,AB==");"#,
            #"attempt("image/png", "data:image/png;base64,@@==");"#,
            #"attempt("image/png", "data:image/heic;base64,QQ==");"#,
            #"attempt("audio/wav", "data:audio/wav;base64,A");"#,
            #"""
            const kept = errorText().includes("attachment") && draft() === "keep" && el("attachment-pill").textContent === "upload";
            el("chat-remove").events.click();
            send(draft());
            """#,
            #"[kept, transcript(), calls.length, body(3).task, body(3).attachments.length, calls[3].url].join(",")"#
        ], chat: true)
        #expect(result == "true,2,4,keep,0,/v1/pipeline")
    }

    @Test("Failure retains a Compose file, draft and previous history for a manual retry")
    @MainActor
    func retryMedia() throws {
        let result = try run([
            #"attach("audio/vnd.wave"); send("keep"); reply(0, saved(preset));"#,
            #"reply(1, saved(preset));"#,
            #"reply(2, null, 503);"#,
            #"""
            const kept = draft() === "keep" && el("attachment-pill").textContent === "upload" && errorText().includes("unavailable");
            send(draft());
            reply(3, saved(preset));
            """#,
            #"reply(4, saved(preset));"#,
            #"reply(5, {output:{text:"answer"}});"#,
            #"""
            [kept, calls[2].opts.body === calls[5].opts.body, calls.length, transcript(), draft(),
                el("attachment-pill").textContent, el("chat-remove").hidden].join(",")
            """#
        ], chat: true)
        #expect(result == "true,true,6,2,,,true")
    }
}

extension WebAdminSimpleSelection1672Tests {
    @Test("Blank text falls through to System 2, JSON, decision or approval outputs")
    @MainActor
    func composeOutputs() throws {
        let result = try run([
            #"send("one"); reply(0, saved(preset));"#,
            #"reply(1, saved(preset));"#,
            #"reply(2, {output:{text:" ",system2:{text:"nested"}}});"#,
            #"send("two"); reply(3, {output:{text:""},pipeline_response:{system2:{text:"legacy"}}});"#,
            #"send("three"); reply(4, {output:{json:{ok:true}}});"#,
            #"send("four"); reply(5, {output:{decision:{answers:{key:"A"}}}});"#,
            #"send("five"); reply(6, {output:{approval:{approved:false}}});"#,
            #"send("six"); reply(7, {output:{json:0}});"#,
            #"send("seven"); reply(8, {output:{json:false}});"#,
            #"send("eight"); reply(9, {output:{json:null}});"#,
            #"send("end");"#,
            #"""
            const answers = JSON.parse(body(10).text).filter(t => t.role === "assistant").map(t => t.content);
            [answers[0], answers[1], JSON.parse(answers[2]).ok, JSON.parse(answers[3]).answers.key,
                JSON.parse(answers[4]).approved, answers.slice(5).join("-"), transcript()].join(",")
            """#
        ], chat: true)
        #expect(result == "nested,legacy,true,A,false,0-false-null,16")
    }

    @Test("Empty, failed, cancelled and invalid JSON results never commit an incomplete Compose exchange")
    @MainActor
    func invalidPipeline() throws {
        let result = try run([
            #"send("first"); reply(0, saved(preset));"#,
            #"reply(1, saved(preset));"#,
            #"reply(2, {system2:{text:"ok"}});"#,
            #"send("next"); reply(3, {output:{text:" "}});"#,
            #"""
            const emptyAnswer = errorText().includes("Compose");
            send(draft());
            reply(4, {cancelled:true, output:{text:"bad"}});
            """#,
            #"send(draft()); reply(5, {error:"internal", output:{text:"bad"}});"#,
            #"send(draft()); reply(6, undefined);"#,
            #"""
            send(draft());
            [emptyAnswer, draft(), transcript(), calls.length,
                calls.slice(3).every(c => c.opts.body === calls[3].opts.body)].join(",")
            """#
        ], chat: true)
        #expect(result == "true,next,2,8,true")
    }

    @Test("Page hide aborts an established Compose route before its delayed result commits")
    @MainActor
    func pageHidePipeline() throws {
        let result = try run([
            #"send("first"); reply(0, saved(preset));"#,
            #"reply(1, saved(preset));"#,
            #"reply(2, {output:{text:"last"}});"#,
            #"send("keep"); window.events.pagehide(); reply(3, {output:{text:"late"}});"#,
            #"""
            cached();
            send(draft());
            [calls[3].opts.signal.aborted, draft(), transcript(), body(4).text.includes("late"),
                body(4).text.includes("last"), calls.length].join(",")
            """#
        ], chat: true)
        #expect(result == "true,keep,2,false,true,5")
    }

    @Test("OpenAI input audio sends unprefixed base64 and an allowed extension")
    @MainActor
    func chatAudio() throws {
        let result = try run([
            #"choose("advanced"); attach("audio/mpeg"); send("listen");"#,
            #"""
            const media = body(0).messages[0].content[1].input_audio;
            [media.format, media.data, calls[0].url, calls.every(privateFetch)].join(",")
            """#
        ], chat: true)
        #expect(result == "mp3,QQ==,/v1/chat/completions,true")
    }

    @Test("A stale chat response cannot revoke a replacement key or post prior turns with it")
    @MainActor
    func lateChatDenial() throws {
        let result = try run([
            #"send("keep"); reply(0, saved(adapter));"#,
            #"reply(1, saved(adapter));"#,
            #"sessionStorage.token = "new"; reply(2, null, 403);"#,
            #"""
            send("keep");
            [calls.length, draft(), transcript(), sessionStorage.removed, sessionStorage.token,
                field("chat").dataset.bound].join(",")
            """#
        ], chat: true)
        #expect(result == "3,keep,0,0,new,false")
    }
}

extension WebAdminSimpleSelection1672Tests {
    @Test("A forbidden pipeline response drops the active route and keeps the selected file")
    @MainActor
    func expiredCompose() throws {
        let result = try run([
            #"send("one"); reply(0, saved(preset));"#,
            #"reply(1, saved(preset));"#,
            #"reply(2, {output:{text:"response"}});"#,
            #"attach("audio/wav"); send("two"); reply(3, null, 403);"#,
            #"""
            send("two");
            [calls.length, transcript(), draft(), sessionStorage.removed, field("chat").dataset.bound,
                el("attachment-pill").textContent, calls[3].url].join(",")
            """#
        ], chat: true)
        #expect(result == "4,2,two,1,false,upload,/v1/pipeline")
    }
}
