---
name: swiftui-pro
description: Native macOS SwiftUI (`BasaltMac`) and offline Web Admin (`/admin`) design, architecture, accessibility, and visual verification skill for basalt. Use whenever creating or modifying SwiftUI views, ViewModels, Menubar widgets, floating overlays (`AskAI`/`TalkAI`), themes, or Web Admin templates.
---

# SwiftUI & Basalt UI Pro (`BasaltMac` + Offline Web `/admin`)

## 1. Non-Negotiable Architecture Rules
1. **Strict REST Client Decoupling (`GEMINI.md`):** `BasaltMac` and Web `/admin` NEVER import or touch `ModelOrchestratorActor` or `MLXInferenceEngine`. Every action (load, unload, pin, TTL, stats, benchmarks, chat, quantization, logs) goes strictly through the versioned REST / Admin API (`/v1/...`, `/api/v1/...`, `/admin/api/...`) with Bearer authentication (never poll `/v1/models` unauthenticated -> `401` loops).
2. **`@MainActor` & Modern `@Observable` Only (`#300`):** Never use legacy `ObservableObject` / `@Published`. Use `@Observable` ViewModels isolated to `@MainActor`, with async REST calls offloaded cleanly and state re-checked after every `await`.
3. **Validate-Before-Mutate:** Disable Apply / surface inline validation errors before sending `PUT`/`POST` settings; never optimistically leave broken state live when the server returns `400`.
4. **Zero-CDN Offline Web Parity:** Any Web `/admin` asset (CSS, JS, fonts, KaTeX, Highlight.js, DOMPurify, Gridstack) MUST be vendored locally — 100% offline operation, zero external CDN requests.

## 2. High-Signal macOS & Dashboard UX Patterns (Audited from `jundot/omlx` + Apple HIG)
1. **Live Per-Request Prefill Progress & Active Models:** Show loaded RAM vs ceiling (`104.9 GB / 453.6 GB`), `N PP · M req` badges, and per-request prefill bars (`id`, `%`, `tok`, `tok/s`, `ETA`).
2. **Actionable Hardware Diagnostics (`iogpu.wired_limit_mb`):** When macOS wired GPU limit caps available UMA below physical RAM, show a crisp inline warning with a 1-click copyable `sudo sysctl iogpu.wired_limit_mb=<MB>` fix.
3. **Binary vs Decimal Unit Honesty:** Label `1024^3` values as `GiB` (or compute `1000^3` for `GB`) — never mix binary math with `GB` labels.
4. **Anti-Jitter Menubar Typography & Visibility-Gated Polling:** Reserve worst-case fixed-width columns (`monospacedDigit()` / fixed tag column) so live `tok/s` and GPU % never shift horizontally in the status bar; rebuild Serving Stats popovers ONLY while open (`0%` idle CPU when hidden).
5. **Clean Information Architecture:**
   - Group dense model knobs into 5 scannable tabs (`Profiles | Acceleration | Memory Saving | Advanced | Experimental`) with 3-scope pills (`Preset | Global | Model`).
   - Show row quick actions (Copy / Delete) ONLY on pointer hover to keep lists uncluttered.
   - Provide `SettingsSearch` across all screens, `ModelCardSheet` (`Card | Files | Tags`), `LogsScreen` (`Table` vs `Raw`), and `PortConflictResolver` on server startup.
6. **Color, OKLCH Dark Generation & WCAG Contrast Guard:**
   - Use semantic tokens (`--bg-primary`, `--text-primary`, `--success/-warning/-danger/-info`) — zero hardcoded hex literals in views.
   - Enforce **WCAG 4.5:1** contrast for text and **3:1** for controls/accents; support Enhanced Readability (`>= 12pt` captions) and OKLCH light-to-dark derivation.
7. **Localization Parity (`EN` / `RU` + i18n):** Every user-facing string in `BasaltMac` and `/admin` MUST exist in both `en` and `ru` `Localizable.strings` / i18n JSON catalogs (preserving format placeholders); use `Text(verbatim:)` for non-localized numeric tokens (`"2"`, `"4"`).

## 3. Mandatory Visual Verification Gate (`GEMINI.md`)
- **Never mark a UI task complete without visually inspecting rendered Light + Dark screenshots via `read_file`!**
- Capture both **Light** and **Dark** appearance snapshots (and before/after comparisons for PRs), verify alignment, contrast, truncation, Cyrillic/Russian string fit, and zero overlapping controls.
- Run `swift test --parallel --filter "BasaltApp|BasaltUI|Snapshot"` and confirm zero warnings (`swift build -Xswiftc -warnings-as-errors`) and zero Swift comments (`check_no_new_comments.swift`).
