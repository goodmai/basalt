import BasaltCore
import Foundation
import JavaScriptCore
import Testing
@testable import BasaltServer

@Suite("Web Admin model filters (#1775)")
struct WebAdminModelFilterTests {
    @Test("The dashboard and both original locales carry the model panel")
    func assets() {
        #expect(WebAdminAssets.dashboardHTML.contains(WebAdminAssets.modelFilterHTML))
        #expect(WebAdminAssets.dashboardJS.contains(WebAdminAssets.modelFilterJS))
        #expect(WebAdminAssets.stylesheetCSS.contains(WebAdminAssets.modelFilterCSS))
        #expect(WebAdminI18n.verifyParity().isEmpty)
        #expect(Set(WebAdminI18n.modelFilterEnglish.keys) == Set(WebAdminI18n.modelFilterRussian.keys))
        #expect(WebAdminI18n.locales["ru"]?["models.download"] == "Скачать")
    }

    @Test("The Hub uses the server grammar and drops Hub-only fields on switching back")
    @MainActor
    func query() throws {
        let context = try boot()
        let url = try run(context, """
        hub.events.click()
        Object.assign(fields, {
          q: value("Q + Я"), author:value("org, lab"), quant:value("4bit, macaq"),
          bits:value("2..4"), params:value("7B..35B"), size:value("<=16GB"), fits_ram:value("true"),
          after:value("2026-01-01"), before:value("2026-12-31"),
          sort:value("likes"), direction:value("desc")
        })
        form.events.input()
        submit()
        requests[0].path
        """)
        let parts = url.components(separatedBy: "?")
        try #require(parts.count == 2)
        #expect(parts[0] == "/v1/models/hub")
        #expect(parts[1].contains("q=Q%20%2B%20%D0%AF"))
        let filter = try ModelRESTFilterParser.parse(queryString: parts[1])
        #expect(filter.search == "Q + Я")
        #expect(filter.authors == ["org", "lab"])
        #expect(filter.fitsRAM)
        #expect(filter.limit == 12)
        #expect(filter.sort == .likes)
        #expect(filter.sortDirection == .descending)
        let local = try run(context, "local.events.click(); requests[1].path")
        #expect(local.hasPrefix("/v1/models?q="))
        for key in ["sort=", "direction=", "limit="] {
            #expect(!local.contains(key))
        }
        let reset = try run(context, "clear.events.click(); requests[2].path")
        #expect(reset == "/v1/models")
    }

    @Test("Only explicit confirmation can load the local display name or download a Hub ID")
    @MainActor
    func actions() throws {
        let context = try boot()
        _ = try run(context, """
        local.events.click()
        answer(0, {data:[{id:"alias", display_name:"org/Repo"},{id:"../bad"}, {id:"org/.hidden"}]})
        """)
        let controls = try run(context, "list.children.map(item => item.children.length).join(',')")
        #expect(controls == "2,1,1")
        let denied = try run(context, "click(); requests.length")
        #expect(denied == "1")
        let load = try run(context, "confirmed=true; click(); post(1)")
        #expect(load == #"/v1/models/load POST {"model":"org/Repo"}"#)
        _ = try run(context, "click(); answer(1, {status:'loaded',display_name:'org/Repo'})")
        let posted = try run(context, "requests.length + ':' + refreshCount")
        #expect(posted == "2:1")
        _ = try run(context, "hub.events.click(); submit(); answer(2, {data:[{id:'hub/Test'}]})")
        let download = try run(context, "click(); post(3)")
        #expect(download == #"/v1/models/download POST {"model":"hub/Test","stream":false}"#)
        _ = try run(context, "accountVersion++; modelLibrary.reset('access'); answer(3, {status:'downloaded',display_name:'hub/Test'})")
        let final = try run(context, "list.children.length + ':' + message.textContent")
        let expected = try #require(WebAdminI18n.modelFilterEnglish["models.key"])
        #expect(final == "0:" + expected)
    }

    @Test("Late results, input changes and credentials cannot restore stale models")
    @MainActor
    func staleSearch() throws {
        let context = try boot()
        _ = try run(context, "submit(); submit(); answer(1, {data:[{id:'org/New'}]})")
        _ = try run(context, "answer(0, {data:[{id:'org/Old'}]})")
        let name = try run(context, "list.children[0].children[0].children[0].textContent")
        #expect(name == "org/New")
        let empty = try run(context, "form.events.input(); list.children.length")
        #expect(empty == "0")
        _ = try run(context, "submit(); accountVersion++; modelLibrary.reset('access'); answer(2,{data:[{id:'org/Private'}]})")
        let final = try run(context, "list.children.length + ':' + requests[2].options.signal.aborted")
        #expect(final == "0:true")
    }

    @MainActor
    private func boot() throws -> JSContext {
        let context = try #require(JSContext())
        _ = try run(context, Self.environment)
        _ = try run(context, WebAdminAssets.modelFilterJS)
        return context
    }

    @MainActor
    private func run(_ context: JSContext, _ code: String) throws -> String {
        let result = context.evaluateScript(code)
        try #require(context.exception == nil, "\(context.exception?.toString() ?? "")")
        return result?.toString() ?? ""
    }
}

extension WebAdminModelFilterTests {
    private static let environment = #"""
    const element = () => ({
      events:{}, children:[], dataset:{}, classList:{toggle(){}}, setAttribute(){},
      addEventListener(name,fn){this.events[name]=fn},
      append(...nodes){this.children.push(...nodes)},
      replaceChildren(...nodes){this.children=nodes}
    })
    let accountVersion=0, authPaused=false, confirmed=false, refreshCount=0, fields={}
    const requests=[], i18nCatalog={}, value=v=>({value:v})
    const local=element(), hub=element(), form=element(), panel=element()
    const message=element(), list=element(), clear=element()
    hub.dataset.source="hub"
    local.dataset.source="local"
    const document={documentElement:{lang:"en"},getElementById:()=>panel,createElement:element}
    const window={confirm:()=>confirmed}
    panel.open=true
    panel.querySelector=id=>({"form":form,"[role=status]":message,".model-matches":list}[id])
    panel.querySelectorAll=()=>[local,hub]
    form.elements={namedItem:k=>(fields[k]??=value(""))}
    form.querySelector=()=>clear
    form.querySelectorAll=()=>[{get selected(){return fields.sort?.value==="likes"}}]
    form.reset=()=>{fields={}}
    class FormData {
      *[Symbol.iterator]() {
        for(const [name,node] of Object.entries(fields)) if(!node.disabled) yield [name,node.value]
      }
    }
    class AbortController {
      constructor(){this.signal={aborted:false}}
      abort(){this.signal.aborted=true}
    }
    const apiFetch=(path,options)=>new Promise(resolve=>requests.push({path,options,resolve}))
    const answer=(i,data)=>requests[i].resolve({ok:true,json:async()=>data})
    const submit=()=>form.events.submit({preventDefault(){}})
    const click=()=>list.children[0].children[1].events.click()
    const post=i=>[requests[i].path,requests[i].options.method,requests[i].options.body].join(" ")
    const refreshOverview=()=>{refreshCount++}
    """#
}
