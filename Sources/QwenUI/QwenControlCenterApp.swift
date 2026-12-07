import Foundation
import Dispatch
import Rune
import RuneKit
import RuneMotion
import QwenCUDA
import QwenTokenizer
import QwenNGram
import QwenCore

// MARK: - Actions & Conversation Helpers

private func createNewSession(_ st: inout QwenUIState) {
    guard !st.isGenerating else { return }
    let sid = st.nextSessionId
    st.nextSessionId += 1
    st.sessions.insert(ChatSession(id: sid, title: "New Conversation", turns: []), at: 0)
    st.activeSessionId = sid
    st.composer = TextEdit("", multiline: true)
    st.workspace = .chat
    st.statusBanner = "Started a fresh conversation"
}

private func deriveSessionTitle(from prompt: String) -> String {
    let cleaned = prompt
        .replacingOccurrences(of: "\n", with: " ")
        .trimmingCharacters(in: .whitespacesAndNewlines)
    if cleaned.count <= 34 { return cleaned }
    return String(cleaned.prefix(33)) + "…"
}

private func dispatchPrompt(_ st: inout QwenUIState, promptText: String, replacingTurnId: Int? = nil) {
    let trimmed = promptText.trimmingCharacters(in: .whitespacesAndNewlines)
    guard !trimmed.isEmpty, !st.isGenerating else { return }
    guard st.loadState == .ready else {
        st.composer = TextEdit(trimmed, multiline: true)
        st.statusBanner = "Prompt loaded — click Load Engine in the titlebar to run on \(st.shortGpuName)"
        return
    }
    if st.sessions.isEmpty {
        st.sessions.append(ChatSession(id: st.nextSessionId, title: "New Conversation", turns: []))
        st.activeSessionId = st.nextSessionId
        st.nextSessionId += 1
    }
    let sIdx = st.activeSessionIndex
    let sid = st.sessions[sIdx].id
    if let replaceId = replacingTurnId,
       let rIdx = st.sessions[sIdx].turns.firstIndex(where: { $0.id == replaceId }) {
        st.sessions[sIdx].turns.removeSubrange(rIdx...)
    }
    if st.sessions[sIdx].turns.isEmpty {
        st.sessions[sIdx].title = deriveSessionTitle(from: trimmed)
    }

    let tid = st.nextTurnId
    st.nextTurnId += 1
    let turn = ChatTurn(
        id: tid,
        userPrompt: trimmed,
        reasoning: "",
        answer: "",
        thinkingExpanded: st.reasoningEffort != .off,
        isStreaming: true,
        generatedTokens: 0,
        promptTokens: 0,
        cachedPromptTokens: 0,
        prefillTokPerSec: 0,
        decodeTokPerSec: 0,
        acceptanceLength: 0,
        usedDFlash2: st.useDFlash2,
        ttftMs: 0
    )
    st.sessions[sIdx].turns.append(turn)
    st.composer = TextEdit("", multiline: true)
    st.isGenerating = true
    st.workspace = .chat
    st.statusBanner = st.useDFlash2
        ? "Streaming with DFlash2 block-8 on \(st.shortGpuName)…"
        : "Streaming autoregressive (T=1) on \(st.shortGpuName)…"

    var cfg = GenerationConfig()
    cfg.maxNewTokens = st.maxTokOption.rawValue
    cfg.temperature = st.temperature
    cfg.topP = st.topP
    cfg.topK = st.topK
    cfg.presencePenalty = st.presencePenalty
    cfg.reasoningEffort = st.reasoningEffort
    cfg.useDFlash2 = st.useDFlash2

    st.controller?.sendPrompt(
        sessionId: sid,
        history: st.sessions[sIdx].turns,
        turnId: tid,
        systemPrompt: st.systemPrompt.text,
        config: cfg,
        tapMode: st.tapMode
    )
}

private func nextReasoningEffort(_ current: ReasoningEffort) -> ReasoningEffort {
    let all = ReasoningEffort.allCases
    guard let idx = all.firstIndex(of: current) else { return .high }
    return all[(idx + 1) % all.count]
}

// MARK: - Titlebar

private func studioTitlebar(_ s: QwenUIState, _ k: Kit, _ t: StudioTokens, insets: ChromeInsets) -> QEl {
    // Brand emblem with subtle gradient glow
    let brandEmblem: QEl = row()
        .size(28, 28)
        .rounded(8)
        .center()
        .linearGradient(top: t.accent, bottom: t.violet, angleRadians: .pi * 0.25)
        .border(1, Color.white.alpha(0.22))
        .shadow(Shadow(x: 0, y: 2, blur: 8, color: t.accent.alpha(0.35)))
        .child(icon(QwenIcons.boltSolid, size: 15).color(.white))

    let hwTag: QEl = row()
        .h(22)
        .px(8)
        .gap(5)
        .itemsCenter()
        .pill()
        .bg(t.well)
        .border(1, t.borderSubtle)
        .child(el().size(6, 6).pill().bg(t.emerald))
        .child(text("\(s.shortGpuName) · SM \(s.gpuComputeCap)").font(StudioFont.monoSmall).color(t.inkSecondary).noWrap())

    let leftGroup: QEl = row()
        .gap(10)
        .itemsCenter()
        .noWindowDrag()
        .child(
            studioIconButton(t, key: "btn-toggle-sidebar", svg: QwenIcons.sidebar, label: "Toggle Sidebar (Ctrl+B)", active: s.workspace == .chat && s.showSidebar, size: 28) { st, _ in
                if st.workspace != .chat {
                    st.workspace = .chat
                    st.showSidebar = true
                } else {
                    st.showSidebar.toggle()
                }
            }
        )
        .child(brandEmblem)
        .child(
            col().gap(0)
                .child(text("Qwen4 Studio").font(StudioFont.title).color(t.inkPrimary).noWrap())
        )
        .child(hwTag)

    // Center workspace switcher pill
    var navPill: QEl = row()
        .key("workspace-nav")
        .p(3)
        .gap(2)
        .rounded(10)
        .bg(t.well)
        .border(1, t.borderSubtle)
        .noWindowDrag()

    for ws in StudioWorkspace.allCases {
        let active = (s.workspace == ws)
        let fg = active ? t.inkPrimary : t.inkMuted
        let ic = active ? t.accent : t.inkMuted
        var item: QEl = row()
            .key("nav-\(ws.rawValue)")
            .role(.tab)
            .label(ws.title)
            .itemSelected(active)
            .h(26)
            .px(11)
            .gap(6)
            .itemsCenter()
            .rounded(7)
            .bg(active ? t.panel : .transparent)
            .border(1, active ? t.borderHairline : .transparent)
            .hover(active ? t.panel : t.panelHover.alpha(0.6))
            .focusRing(t.accent, offset: 1)
            .onClick { st, _ in st.workspace = ws }
            .child(icon(ws.icon, size: 13).color(ic).a11yHidden())
            .child(text(ws.title).font(active ? StudioFont.uiMedium : StudioFont.ui).color(fg).noWrap())

        if ws == .server && s.apiServerRunning {
            item = item.child(el().size(6, 6).pill().bg(t.emerald))
        }
        navPill = navPill.child(item)
    }

    // Engine state pill + Load/Download/Unload CTA
    let stateDot: Color
    let stateText: String
    switch s.loadState {
    case .unloaded:
        stateDot = t.inkMuted
        stateText = (s.modelsCachedLocally && s.dflashCachedLocally) ? "Standby" : "Not Downloaded"
    case .downloading(let p, _, _):
        stateDot = t.violet
        stateText = "Downloading \(Int((p * 100).rounded()))%"
    case .loading(let p, _):
        stateDot = t.sky
        stateText = "Loading \(Int((p * 100).rounded()))%"
    case .ready:
        stateDot = s.isGenerating ? t.accent : t.emerald
        stateText = s.isGenerating ? "Streaming" : "Ready"
    case .failed:
        stateDot = t.rose
        stateText = "Error"
    }

    let statusPill: QEl = studioPillBadge(
        stateText,
        fg: s.loadState == .ready ? t.inkPrimary : t.inkSecondary,
        bg: t.well,
        border: t.borderSubtle,
        dot: stateDot
    )

    let loadBtn: QEl
    switch s.loadState {
    case .unloaded, .failed:
        let needsDownload = !(s.modelsCachedLocally && s.dflashCachedLocally) && s.autoDownloadModels
        let ctaLabel = needsDownload ? "Download & Load" : "Load Engine"
        loadBtn = studioPrimaryButton(t, key: "btn-load-unload", label: ctaLabel, iconSvg: QwenIcons.bolt, height: 28, px: 11) { st, _ in
            st.controller?.loadEngine(
                cacheMiB: st.cacheSizeOption.rawValue,
                directSSD: st.directSSD,
                tapMode: st.tapMode,
                autoDownload: st.autoDownloadModels
            )
        }
    case .downloading:
        loadBtn = studioSecondaryButton(t, key: "btn-load-unload", label: "Pause Download", height: 28, px: 11) { st, _ in
            st.controller?.cancelDownload()
        }
    case .loading:
        loadBtn = studioSecondaryButton(t, key: "btn-load-unload", label: "Loading…", height: 28, px: 11) { _, _ in }
    case .ready:
        loadBtn = studioSecondaryButton(t, key: "btn-load-unload", label: "Unload", height: 28, px: 10) { st, _ in
            st.controller?.unloadEngine()
        }
    }

    var rightGroup: QEl = row()
        .gap(8)
        .itemsCenter()
        .noWindowDrag()
        .child(statusPill)
        .child(loadBtn)

    if s.workspace == .chat {
        rightGroup = rightGroup.child(
            studioIconButton(t, key: "btn-toggle-inspector", svg: QwenIcons.sliders, label: "Toggle Inspector (Ctrl+I)", active: s.showInspector, size: 28) { st, _ in
                st.showInspector.toggle()
            }
        )
    }

    rightGroup = rightGroup.child(
        studioIconButton(t, key: "btn-theme", svg: t.dark ? QwenIcons.sun : QwenIcons.moon, label: t.dark ? "Switch to Light Theme" : "Switch to Dark Theme", size: 28) { st, _ in
            st.darkOverride = !t.dark
        }
    )

    return row()
        .key("qwen-titlebar")
        .wFull()
        .h(48)
        .pl(max(12, insets.leading + 10))
        .pr(max(12, insets.trailing + 10))
        .gap(12)
        .itemsCenter()
        .justifyBetween()
        .bg(t.chrome)
        .borderSides(bottom: 1, color: t.borderSubtle)
        .windowDrag()
        .child(leftGroup)
        .child(navPill)
        .child(rightGroup)
}

// MARK: - Left Sessions Sidebar (Studio Tab)

private func sessionsSidebarView(_ s: QwenUIState, _ k: Kit, _ t: StudioTokens) -> QEl {
    let newChatBtn = studioPrimaryButton(
        t,
        key: "btn-new-session",
        label: "New Chat",
        iconSvg: QwenIcons.plus,
        height: 34,
        px: 12,
        disabled: s.isGenerating
    ) { st, _ in
        createNewSession(&st)
    }
    .wFull()

    var listCol: QEl = col().wFull().gap(4)
    for sess in s.sessions {
        let isSel = (sess.id == s.activeSessionId)
        let subStr: String
        if sess.turns.isEmpty {
            subStr = "Empty session"
        } else if sess.lastSpeedTokPerSec > 0 {
            subStr = String(format: "%d turn%@ · %.0f tok/s", sess.turns.count, sess.turns.count == 1 ? "" : "s", sess.lastSpeedTokPerSec)
        } else {
            subStr = "\(sess.turns.count) turn\(sess.turns.count == 1 ? "" : "s")"
        }

        let textCol: QEl = col()
            .grow(1)
            .minW(0)
            .gap(2)
            .child(text(sess.title).font(isSel ? StudioFont.uiMedium : StudioFont.ui).color(isSel ? t.inkPrimary : t.inkSecondary).singleLine().ellipsis())
            .child(text(subStr).font(StudioFont.monoSmall).color(t.inkMuted).singleLine().ellipsis())

        var rowItem: QEl = row()
            .key("session-\(sess.id)")
            .role(.button)
            .label(sess.title)
            .wFull()
            .px(10)
            .py(8)
            .gap(8)
            .itemsCenter()
            .rounded(9)
            .bg(isSel ? t.panel : .transparent)
            .border(1, isSel ? t.borderHairline : .transparent)
            .hover(isSel ? t.panel : t.panelHover.alpha(0.6))
            .onClick { st, _ in
                if !st.isGenerating { st.activeSessionId = sess.id }
            }
            .child(
                el()
                    .w(3)
                    .h(22)
                    .pill()
                    .bg(isSel ? t.accent : .transparent)
            )
            .child(textCol)

        if s.sessions.count > 1 && !s.isGenerating {
            rowItem = rowItem.child(
                row()
                    .key("del-session-\(sess.id)")
                    .role(.button)
                    .label("Delete chat")
                    .square(22)
                    .center()
                    .rounded(6)
                    .hover(t.rose.alpha(0.16))
                    .onClick { st, _ in
                        guard !st.isGenerating, st.sessions.count > 1 else { return }
                        st.sessions.removeAll { $0.id == sess.id }
                        if st.activeSessionId == sess.id, let first = st.sessions.first {
                            st.activeSessionId = first.id
                        }
                    }
                    .child(icon(QwenIcons.trash, size: 12).color(t.inkMuted))
            )
        }
        listCol = listCol.child(rowItem)
    }

    let sessionsScroll: QEl = col()
        .key("sessions-scroll")
        .wFull()
        .grow(1)
        .minH(0)
        .scrollY()
        .child(
            col().wFull().px(10).py(6).gap(8)
                .child(studioEyebrow(t, "Conversations").px(4))
                .child(listCol)
        )
        .scrollBar(k)

    // Bottom compact Hardware + API Glance Card
    let totalGiB = max(s.isUnifiedMemory ? 62.5 : 31.84, s.telemetry.vramTotalGiB)
    let usedGiB = s.vram.totalEngineGiB > 0.05 ? s.vram.totalEngineGiB : s.telemetry.vramUsedGiB
    let usedFrac = Float(max(0.02, min(1.0, usedGiB / max(1.0, totalGiB))))
    let thermals = s.telemetry.ok
        ? String(format: "%d°C · %.0fW", s.telemetry.tempC, s.telemetry.powerW)
        : "SM \(s.gpuComputeCap)"

    let memBar: QEl = row().wFull().h(5).pill().bg(t.dark ? Color.white.alpha(0.08) : Color.hex("#cbd5e1")!).clip()
        .child(el().wFrac(usedFrac).hFull().pill().bg(s.loadState == .ready ? t.emerald : t.inkMuted))

    let hwGlance: QEl = col()
        .key("sidebar-hw-glance")
        .wFull()
        .p(10)
        .gap(7)
        .rounded(10)
        .bg(t.panel)
        .border(1, t.borderHairline)
        .hover(t.panelHover)
        .role(.button)
        .label("Open Hardware Telemetry")
        .onClick { st, _ in st.workspace = .telemetry }
        .child(
            row().wFull().itemsCenter().justifyBetween().gap(6)
                .child(
                    row().gap(6).itemsCenter().minW(0).shrink(1)
                        .child(icon(QwenIcons.gpu, size: 13).color(t.emerald))
                        .child(text(s.shortGpuName).font(StudioFont.uiMedium).color(t.inkPrimary).singleLine().ellipsis())
                )
                .child(text(thermals).font(StudioFont.monoSmall).color(t.inkMuted).noWrap())
        )
        .child(memBar)
        .child(
            row().wFull().justifyBetween().itemsCenter()
                .child(text(s.memoryLabel).font(StudioFont.micro).color(t.inkMuted).singleLine().ellipsis())
                .child(text(String(format: "%.1f / %.1f GiB", usedGiB, totalGiB)).font(StudioFont.monoSmall).color(t.inkSecondary).noWrap())
        )

    let apiGlance: QEl = row()
        .key("sidebar-api-glance")
        .wFull()
        .px(10)
        .py(8)
        .rounded(9)
        .bg(s.apiServerRunning ? t.emerald.alpha(t.dark ? 0.12 : 0.10) : t.panel)
        .border(1, s.apiServerRunning ? t.emerald.alpha(0.32) : t.borderHairline)
        .hover(t.panelHover)
        .itemsCenter()
        .justifyBetween()
        .role(.button)
        .label("Open Local API Server")
        .onClick { st, _ in st.workspace = .server }
        .child(
            row().gap(6).itemsCenter().minW(0).shrink(1)
                .child(el().size(7, 7).pill().bg(s.apiServerRunning ? t.emerald : t.inkMuted))
                .child(text(s.apiServerRunning ? "API :\(s.apiServerPort)" : "API Server").font(StudioFont.uiMedium).color(t.inkPrimary).singleLine().ellipsis())
        )
        .child(text(s.apiServerRunning ? "LIVE" : "OFF").font(StudioFont.monoSmall).color(s.apiServerRunning ? t.emerald : t.inkMuted).noWrap())

    return col()
        .key("sessions-sidebar")
        .w(238)
        .hFull()
        .bg(t.chrome)
        .borderSides(right: 1, color: t.borderSubtle)
        .child(col().wFull().p(10).child(newChatBtn))
        .child(sessionsScroll)
        .child(
            col().wFull().p(10).gap(6)
                .borderSides(top: 1, color: t.borderSubtle)
                .child(hwGlance)
                .child(apiGlance)
        )
}

// MARK: - Studio Live Telemetry Ribbon

private func studioTelemetryRibbon(_ s: QwenUIState, _ k: Kit, _ t: StudioTokens) -> QEl {
    let m = s.lastMetrics

    func ribbonChip(key: String, dot: Color, label: String, value: String) -> QEl {
        row()
            .gap(6)
            .itemsCenter()
            .child(el().size(6, 6).pill().bg(dot))
            .child(text(label).font(StudioFont.micro).color(t.inkMuted).noWrap())
            .child(k.rollingText(key: key, value, font: StudioFont.mono, color: t.inkPrimary))
    }

    let decodeStr = m.decodeTokPerSec > 0 ? String(format: "%.1f tok/s", m.decodeTokPerSec) : "-- tok/s"
    let prefillStr = m.prefillTokPerSec > 0 ? String(format: "%.0f tok/s", m.prefillTokPerSec) : "-- tok/s"
    let ttftStr = m.ttftMs > 0 ? String(format: "%.0f ms", m.ttftMs) : "-- ms"
    let alStr = m.acceptanceLength > 0 ? String(format: "%.2f / 8", m.acceptanceLength) : "-- / 8"
    let ngramStr = s.ngramStats.totalLookups > 0 ? String(format: "%.0f%%", s.ngramStats.hitRatePct) : "0 GiB VRAM"

    let metricsRow: QEl = row()
        .gap(16)
        .itemsCenter()
        .minW(0)
        .shrink(1)
        .child(ribbonChip(key: "rib-dec", dot: t.emerald, label: "Decode", value: decodeStr))
        .child(el().w(1).h(12).bg(t.borderSubtle))
        .child(ribbonChip(key: "rib-pre", dot: t.sky, label: "Prefill", value: prefillStr))
        .child(el().w(1).h(12).bg(t.borderSubtle))
        .child(ribbonChip(key: "rib-ttft", dot: t.accent, label: "TTFT", value: ttftStr))
        .child(el().w(1).h(12).bg(t.borderSubtle))
        .child(ribbonChip(key: "rib-al", dot: t.violet, label: "DFlash2 AL", value: alStr))
        .child(el().w(1).h(12).bg(t.borderSubtle))
        .child(ribbonChip(key: "rib-ng", dot: t.amber, label: "SSD PLE", value: ngramStr))

    let monitorBtn: QEl = row()
        .key("rib-open-telemetry")
        .role(.button)
        .label("Open Telemetry")
        .h(24)
        .px(8)
        .gap(4)
        .itemsCenter()
        .rounded(6)
        .hover(t.panelHover)
        .onClick { st, _ in st.workspace = .telemetry }
        .child(text("Monitor").font(StudioFont.micro).color(t.inkSecondary).noWrap())
        .child(icon(QwenIcons.arrowUpRight, size: 11.5).color(t.inkMuted))

    return row()
        .key("studio-telemetry-ribbon")
        .wFull()
        .h(38)
        .px(18)
        .gap(12)
        .itemsCenter()
        .justifyBetween()
        .bg(t.panelSubtle)
        .borderSides(bottom: 1, color: t.borderSubtle)
        .child(metricsRow)
        .child(monitorBtn)
}

// MARK: - Chat Turn & Welcome Stage

private func studioWelcomeView(_ s: QwenUIState, _ t: StudioTokens) -> QEl {
    let quickPrompts: [(title: String, subtitle: String, prompt: String, badge: String, icon: SVGIcon, color: Color)] = [
        (
            "GSM8K Reasoning Trace",
            "High-effort chain-of-thought verifying DFlash2 AL 5.5+ and exact greedy parity.",
            "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?",
            "Math · High",
            QwenIcons.brain,
            t.violet
        ),
        (
            "Swift SIMD Engineering",
            "Generate a vectorized SIMD8<Float> dot product with remainder handling and analysis.",
            "Write a fast Swift function using SIMD8<Float> to compute a dot product with remainder handling and explain its memory throughput.",
            "Code",
            QwenIcons.code,
            t.sky
        ),
        (
            "Blackwell NVFP4 Architecture",
            "Concise architectural breakdown of 40-layer NVFP4 MoE, Tensor Core prefill, and SSD PLE.",
            "Explain in 3 concise bullet points why NVFP4 MoE, chunkwise DeltaNet prefill, and zero-VRAM SSD n-gram tables work well on NVIDIA Blackwell GPUs.",
            "Systems",
            QwenIcons.gpu,
            t.emerald
        ),
        (
            "Structured Analysis & Report",
            "Draft a crisp executive engineering summary showcasing fast speculative drafting.",
            "Write a concise release summary comparing Tensor Core prefill optimization against decode bandwidth optimization on unified-memory Blackwell silicon.",
            "Writing",
            QwenIcons.spark,
            t.amber
        ),
    ]

    func promptCard(_ idx: Int, _ qp: (title: String, subtitle: String, prompt: String, badge: String, icon: SVGIcon, color: Color)) -> QEl {
        let iconBox: QEl = row()
            .size(30, 30)
            .rounded(8)
            .center()
            .bg(qp.color.alpha(t.dark ? 0.14 : 0.10))
            .border(1, qp.color.alpha(0.28))
            .child(icon(qp.icon, size: 15).color(qp.color))

        let topRow: QEl = row()
            .wFull()
            .itemsCenter()
            .justifyBetween()
            .gap(8)
            .child(iconBox)
            .child(studioPillBadge(qp.badge, fg: qp.color, bg: qp.color.alpha(t.dark ? 0.12 : 0.08), border: qp.color.alpha(0.24)))

        return col()
            .key("qp-\(idx)")
            .grow(1)
            .minW(0)
            .p(15)
            .gap(10)
            .rounded(12)
            .bg(t.panel)
            .border(1, t.borderHairline)
            .shadows(t.cardShadows)
            .hover(t.panelHover)
            .pressScale(0.985)
            .role(.button)
            .label(qp.title)
            .onClick { st, _ in
                if st.loadState == .ready {
                    dispatchPrompt(&st, promptText: qp.prompt)
                } else {
                    st.composer = TextEdit(qp.prompt, multiline: true)
                    st.statusBanner = "Loaded starter prompt — click Load Engine to run on \(st.shortGpuName)"
                }
            }
            .child(topRow)
            .child(
                col().wFull().gap(4)
                    .child(text(qp.title).font(StudioFont.sectionTitle).color(t.inkPrimary).singleLine().ellipsis())
                    .child(text(qp.subtitle).font(StudioFont.small).color(t.inkSecondary).wrapText())
            )
    }

    let heroBadge: QEl = row()
        .size(48, 48)
        .rounded(14)
        .center()
        .linearGradient(top: t.accent, bottom: t.violet, angleRadians: .pi * 0.25)
        .border(1, Color.white.alpha(0.24))
        .shadow(Shadow(x: 0, y: 8, blur: 24, color: t.accent.alpha(0.35)))
        .child(icon(QwenIcons.boltSolid, size: 24).color(.white))

    let archPills: QEl = row()
        .gap(8)
        .itemsCenter()
        .child(studioPillBadge("40L NVFP4 MoE", fg: t.emerald, bg: t.emerald.alpha(t.dark ? 0.12 : 0.08), border: t.emerald.alpha(0.26)))
        .child(studioPillBadge("TC Prefill T=\(s.maxPrefillBatch)", fg: t.sky, bg: t.sky.alpha(t.dark ? 0.12 : 0.08), border: t.sky.alpha(0.26)))
        .child(studioPillBadge("DFlash2 Block-8", fg: t.violet, bg: t.violet.alpha(t.dark ? 0.12 : 0.08), border: t.violet.alpha(0.26)))
        .child(studioPillBadge("0 GiB VRAM NVMe PLE", fg: t.amber, bg: t.amber.alpha(t.dark ? 0.12 : 0.08), border: t.amber.alpha(0.26)))

    let gridRow1: QEl = row().wFull().gap(12)
        .child(promptCard(0, quickPrompts[0]))
        .child(promptCard(1, quickPrompts[1]))
    let gridRow2: QEl = row().wFull().gap(12)
        .child(promptCard(2, quickPrompts[2]))
        .child(promptCard(3, quickPrompts[3]))

    return col()
        .key("welcome-stage")
        .wFull()
        .pt(28)
        .pb(12)
        .gap(22)
        .itemsCenter()
        .child(
            col().itemsCenter().gap(10)
                .child(heroBadge)
                .child(text("Qwen4-35B-A3B · Blackwell Studio").font(StudioFont.hero).color(t.inkPrimary))
                .child(
                    text("Native Swift 6.4 inference on \(s.shortGpuName) (SM \(s.gpuComputeCap)) — hybrid DeltaNet + Sparse Attention, Tensor Core prefill, and parallel speculative decode.")
                        .font(StudioFont.body)
                        .color(t.inkSecondary)
                        .maxW(620)
                        .textAlign(.center)
                        .wrapText()
                )
                .child(archPills)
        )
        .child(
            col().wFull().gap(10)
                .child(studioEyebrow(t, "Starter Prompts").px(2))
                .child(gridRow1)
                .child(gridRow2)
        )
}

private func chatTurnView(_ turn: ChatTurn, _ s: QwenUIState, _ k: Kit, _ t: StudioTokens) -> QEl {
    // User prompt bubble (right-aligned, clean soft tint)
    let userBubble: QEl = row()
        .wFull()
        .justifyEnd()
        .child(
            col()
                .maxW(620)
                .px(15)
                .py(11)
                .rounded(14)
                .bg(t.accentSoft)
                .border(1, t.accentBorder)
                .child(text(turn.userPrompt).font(StudioFont.body).color(t.inkPrimary).wrapText())
        )

    // Assistant response card
    let modelAvatar: QEl = row()
        .size(22, 22)
        .rounded(6)
        .center()
        .linearGradient(top: t.accent, bottom: t.violet, angleRadians: .pi * 0.25)
        .child(icon(QwenIcons.boltSolid, size: 12).color(.white))

    var hdrLeft: QEl = row()
        .gap(8)
        .itemsCenter()
        .minW(0)
        .shrink(1)
        .child(modelAvatar)
        .child(text("Qwen4-35B-A3B").font(StudioFont.sectionTitle).color(t.inkPrimary).noWrap())
        .child(
            studioPillBadge(
                turn.usedDFlash2 ? "DFlash2" : "AR T=1",
                fg: turn.usedDFlash2 ? t.violet : t.inkSecondary,
                bg: turn.usedDFlash2 ? t.violet.alpha(t.dark ? 0.14 : 0.10) : t.well,
                border: turn.usedDFlash2 ? t.violet.alpha(0.30) : t.borderSubtle
            )
        )
    if turn.isStreaming {
        hdrLeft = hdrLeft.child(Spinner<QwenUIState>().size(14).color(t.accent).build(k, key: "spin-\(turn.id)"))
    }

    let hdrMetrics: String = turn.generatedTokens > 0
        ? String(format: "%d toks · %.1f tok/s · TTFT %.0f ms", turn.generatedTokens, turn.decodeTokPerSec, turn.ttftMs)
        : (turn.isStreaming ? "Prefilling on \(s.shortGpuName)…" : "")

    let asstHeader: QEl = row()
        .wFull()
        .itemsCenter()
        .justifyBetween()
        .gap(10)
        .child(hdrLeft)
        .child(text(hdrMetrics).font(StudioFont.monoSmall).color(t.inkMuted).singleLine().ellipsis())

    var bodyCol: QEl = col().wFull().gap(12)

    // Collapsible Reasoning Trace with sleek violet left rail
    if !turn.reasoning.isEmpty {
        let chevron = turn.thinkingExpanded ? KitIcons.chevronDown : KitIcons.chevronRight
        let thinkHdr: QEl = row()
            .key("think-hdr-\(turn.id)")
            .role(.button)
            .label("Toggle Reasoning Trace")
            .wFull()
            .px(10)
            .py(7)
            .itemsCenter()
            .justifyBetween()
            .rounded(8)
            .hover(t.panelHover)
            .onClick { st, _ in
                let si = st.activeSessionIndex
                if let ti = st.sessions[si].turns.firstIndex(where: { $0.id == turn.id }) {
                    st.sessions[si].turns[ti].thinkingExpanded.toggle()
                }
            }
            .child(
                row().gap(7).itemsCenter()
                    .child(icon(chevron, size: 12).color(t.violet))
                    .child(icon(QwenIcons.brain, size: 13).color(t.violet))
                    .child(text("Reasoning Trace").font(StudioFont.uiMedium).color(t.inkSecondary))
            )
            .child(text("\(turn.reasoning.count) chars").font(StudioFont.monoSmall).color(t.inkMuted))

        var thinkContent: QEl = col()
            .grow(1)
            .minW(0)
            .gap(6)
            .child(thinkHdr)

        if turn.thinkingExpanded {
            thinkContent = thinkContent.child(
                text(turn.reasoning)
                    .font(TextStyle(size: 12, weight: 400, lineHeight: 18.5))
                    .color(t.inkSecondary)
                    .wrapText()
                    .px(10)
                    .pb(8)
            )
        }

        let thinkBlock: QEl = row()
            .wFull()
            .px(8)
            .py(6)
            .gap(8)
            .rounded(10)
            .bg(t.well)
            .border(1, t.violet.alpha(t.dark ? 0.24 : 0.20))
            .child(el().w(2.5).hFull().my(4).pill().bg(t.violet.alpha(0.80)))
            .child(thinkContent)

        bodyCol = bodyCol.child(thinkBlock)
    }

    if !turn.answer.isEmpty {
        bodyCol = bodyCol.child(
            k.markdown(turn.answer, key: "md-ans-\(turn.id)", searchQuery: nil, streaming: turn.isStreaming)
        )
    } else if turn.isStreaming {
        bodyCol = bodyCol.child(
            row().gap(8).itemsCenter().py(4)
                .child(text("Generating on \(s.shortGpuName) Blackwell…").font(StudioFont.ui).color(t.inkMuted))
        )
    }

    // Completed turn footer with granular telemetry pills + Copy & Regenerate
    var cardInner: QEl = col()
        .wFull()
        .gap(12)
        .child(asstHeader)
        .child(bodyCol)

    if !turn.isStreaming && (!turn.answer.isEmpty || !turn.reasoning.isEmpty) {
        var footPills: QEl = row().gap(8).itemsCenter().minW(0).shrink(1)
        if turn.prefillTokPerSec > 0 {
            footPills = footPills.child(
                studioPillBadge(
                    String(format: "Prefill %.0f tok/s", turn.prefillTokPerSec),
                    fg: t.sky,
                    bg: t.sky.alpha(t.dark ? 0.11 : 0.08),
                    border: t.sky.alpha(0.22)
                )
            )
        }
        if turn.usedDFlash2 && turn.acceptanceLength > 0 {
            footPills = footPills.child(
                studioPillBadge(
                    String(format: "AL %.2f / 8", turn.acceptanceLength),
                    fg: t.violet,
                    bg: t.violet.alpha(t.dark ? 0.11 : 0.08),
                    border: t.violet.alpha(0.22)
                )
            )
        }
        if turn.cachedPromptTokens > 0 {
            footPills = footPills.child(
                studioPillBadge(
                    "Prefix +\(turn.cachedPromptTokens) tok",
                    fg: t.emerald,
                    bg: t.emerald.alpha(t.dark ? 0.11 : 0.08),
                    border: t.emerald.alpha(0.22)
                )
            )
        }

        let copyKey = "copy-turn-\(turn.id)"
        let copied = (s.copiedKey == copyKey)
        let copyBtn: QEl = studioGhostChip(
            t,
            key: copyKey,
            label: copied ? "Copied" : "Copy",
            iconSvg: copied ? QwenIcons.check : QwenIcons.copy,
            tint: copied ? t.emerald : t.inkSecondary,
            active: copied
        ) { st, tx in
            tx.copyText(turn.answer.isEmpty ? turn.reasoning : turn.answer)
            st.copiedKey = copyKey
            st.statusBanner = "Copied response to clipboard"
        }

        let regenBtn: QEl = studioGhostChip(
            t,
            key: "regen-turn-\(turn.id)",
            label: "Regenerate",
            iconSvg: QwenIcons.refresh,
            tint: t.inkSecondary
        ) { st, _ in
            if !st.isGenerating {
                dispatchPrompt(&st, promptText: turn.userPrompt, replacingTurnId: turn.id)
            }
        }

        let footerRow: QEl = row()
            .wFull()
            .pt(10)
            .itemsCenter()
            .justifyBetween()
            .gap(10)
            .borderSides(top: 1, color: t.borderSubtle)
            .child(footPills)
            .child(row().gap(6).itemsCenter().child(copyBtn).child(regenBtn))

        cardInner = cardInner.child(footerRow)
    }

    let asstCard = studioCard(t, key: "turn-asst-\(turn.id)", padding: 16, radius: 14, cardInner)

    return col()
        .key("chat-turn-\(turn.id)")
        .wFull()
        .gap(12)
        .child(userBubble)
        .child(asstCard)
}

// MARK: - Studio Composer Dock

private func studioComposerDock(_ s: QwenUIState, _ k: Kit, _ t: StudioTokens) -> QEl {
    let inputEl: QEl = Rune.textInput(key: "chat-composer", \QwenUIState.composer)
        .wFull()
        .h(56)
        .px(4)
        .py(2)
        .font(StudioFont.body)
        .color(t.inkPrimary)
        .caret(t.accent, selection: t.accent.alpha(0.28))
        .placeholder("Ask Qwen4-35B-A3B anything…", color: t.inkMuted)

    let dfChip = studioGhostChip(
        t,
        key: "comp-dflash",
        label: s.useDFlash2 ? "DFlash2 ON" : "AR T=1",
        iconSvg: QwenIcons.bolt,
        tint: s.useDFlash2 ? t.violet : t.inkMuted,
        active: s.useDFlash2
    ) { st, _ in
        st.useDFlash2.toggle()
        st.statusBanner = st.useDFlash2 ? "DFlash2 block-8 speculative decode enabled" : "Switched to autoregressive T=1 decode"
    }

    let effortChip = studioGhostChip(
        t,
        key: "comp-effort",
        label: "Effort: \(s.reasoningEffort.label)",
        iconSvg: QwenIcons.brain,
        tint: s.reasoningEffort == .off ? t.inkMuted : t.accent,
        active: s.reasoningEffort != .off
    ) { st, _ in
        st.reasoningEffort = nextReasoningEffort(st.reasoningEffort)
    }

    let tempChip = studioGhostChip(
        t,
        key: "comp-greedy",
        label: s.temperature <= 0.001 ? "Greedy 0.0" : String(format: "Temp %.1f", s.temperature),
        tint: t.sky,
        active: s.temperature <= 0.001
    ) { st, _ in
        if st.temperature <= 0.001 {
            st.temperature = 0.7
        } else {
            st.temperature = 0.0
        }
    }

    let actionBtn: QEl
    if s.isGenerating {
        actionBtn = studioPrimaryButton(
            t,
            key: "btn-stop",
            label: "Stop",
            iconSvg: QwenIcons.stop,
            fill: t.rose,
            fg: .white,
            height: 32,
            px: 14
        ) { st, _ in
            st.controller?.stopGeneration()
        }
    } else {
        actionBtn = studioPrimaryButton(
            t,
            key: "btn-send",
            label: "Send",
            iconSvg: QwenIcons.sendUp,
            height: 32,
            px: 14
        ) { st, _ in
            let p = st.composer.text
            dispatchPrompt(&st, promptText: p)
        }
    }

    let toolbar: QEl = row()
        .wFull()
        .pt(8)
        .itemsCenter()
        .justifyBetween()
        .gap(8)
        .borderSides(top: 1, color: t.borderSubtle)
        .child(
            row().gap(6).itemsCenter()
                .child(dfChip)
                .child(effortChip)
                .child(tempChip)
        )
        .child(
            row().gap(10).itemsCenter()
                .child(k.keybind(["Ctrl", "Enter"], variant: .subtle))
                .child(actionBtn)
        )

    let composerCard: QEl = col()
        .key("composer-card")
        .wFull()
        .maxW(840)
        .px(14)
        .py(11)
        .gap(6)
        .rounded(15)
        .bg(t.panel)
        .border(1, t.borderHairline)
        .shadows(t.floatShadows)
        .focusWithinRing(t.accent, width: 1.5, offset: 1)
        .child(inputEl)
        .child(toolbar)

    return row()
        .wFull()
        .px(20)
        .pt(8)
        .pb(14)
        .justifyCenter()
        .bg(t.canvas)
        .child(composerCard)
}

// MARK: - Right Inspector Drawer (Studio Tab)

private func studioInspectorView(_ s: QwenUIState, _ k: Kit, _ t: StudioTokens) -> QEl {
    let speedup = (s.arBaselineTokPerSec > 0 && s.lastMetrics.usedDFlash2 && s.lastMetrics.decodeTokPerSec > 0)
        ? (s.lastMetrics.decodeTokPerSec / s.arBaselineTokPerSec)
        : 0.0
    let alStr = s.lastMetrics.acceptanceLength > 0 ? String(format: "%.2f", s.lastMetrics.acceptanceLength) : "--"
    let dvStr = (s.lastVerifyMs > 0)
        ? String(format: "%.1f/%.1f", s.lastDraftMs, s.lastVerifyMs)
        : "--"
    let spStr = speedup > 0 ? String(format: "%.2fx", speedup) : "--"

    // 1. DFlash2 Speculation Section
    let tapOptions: [(DFlashTapMode, String)] = [
        (.nextAttnMixed, "NextMix"),
        (.finalHcMixed, "FinalHC"),
        (.streamMean, "Mean"),
    ]
    let dflashSection: QEl = col().wFull().gap(10)
        .child(
            row().wFull().itemsCenter().justifyBetween()
                .child(
                    row().gap(6).itemsCenter()
                        .child(icon(QwenIcons.bolt, size: 13.5).color(t.violet))
                        .child(text("Speculative Decode").font(StudioFont.sectionTitle).color(t.inkPrimary))
                )
                .child(
                    k.switchControl(key: "sw-dflash2", isOn: s.useDFlash2, label: "Enable DFlash2") { st, on in
                        st.useDFlash2 = on
                        st.statusBanner = on ? "DFlash2 block-8 speculative decode enabled" : "Switched to standard AR decode (T=1)"
                    }
                )
        )
        .child(
            row().wFull().gap(6)
                .child(studioStatWell(t, label: "AL / 8", value: alStr, valueColor: t.violet))
                .child(studioStatWell(t, label: "D/V ms", value: dvStr))
                .child(studioStatWell(t, label: "GAIN", value: spStr, valueColor: t.emerald))
        )
        .child(
            col().wFull().gap(5)
                .child(text("Aux Hidden State Tap ([19..35])").font(StudioFont.micro).color(t.inkMuted))
                .child(
                    k.segmentedControl(key: "seg-tap", options: tapOptions, selected: s.tapMode) { st, mode in
                        st.tapMode = mode
                        st.controller?.updateTapMode(mode)
                    }
                )
        )

    // 2. Reasoning & Sampling Section
    let presetRow: QEl = row().wFull().gap(6)
        .child(studioGhostChip(t, key: "pre-greedy", label: "Greedy", tint: t.accent, active: s.temperature <= 0.001) { st, _ in
            st.temperature = 0.0; st.topP = 0.95; st.presencePenalty = 0.0
        })
        .child(studioGhostChip(t, key: "pre-think", label: "Think", tint: t.violet, active: s.temperature >= 0.95 && s.reasoningEffort == .high) { st, _ in
            st.temperature = 1.0; st.topP = 0.95; st.topK = 20; st.presencePenalty = 0.0; st.reasoningEffort = .high
        })
        .child(studioGhostChip(t, key: "pre-fast", label: "Fast", tint: t.emerald, active: s.reasoningEffort == .off && s.temperature > 0.5) { st, _ in
            st.temperature = 0.7; st.topP = 0.80; st.presencePenalty = 1.5; st.reasoningEffort = .off
        })

    let tempText = s.temperature <= 0.001 ? "0.00 (Greedy)" : String(format: "%.2f", s.temperature)
    let samplingSection: QEl = col().wFull().gap(10)
        .child(
            row().wFull().itemsCenter().justifyBetween()
                .child(
                    row().gap(6).itemsCenter()
                        .child(icon(QwenIcons.brain, size: 13.5).color(t.accent))
                        .child(text("Reasoning & Sampling").font(StudioFont.sectionTitle).color(t.inkPrimary))
                )
        )
        .child(presetRow)
        .child(
            col().wFull().gap(5)
                .child(text("Reasoning Effort").font(StudioFont.micro).color(t.inkMuted))
                .child(
                    k.segmentedControl(
                        key: "seg-effort",
                        options: ReasoningEffort.allCases.map { ($0, $0.label) },
                        selected: s.reasoningEffort
                    ) { st, eff in
                        st.reasoningEffort = eff
                    }
                )
        )
        .child(
            col().wFull().gap(3)
                .child(
                    row().wFull().justifyBetween()
                        .child(text("Temperature").font(StudioFont.small).color(t.inkSecondary))
                        .child(text(tempText).font(StudioFont.monoSmall).color(t.inkPrimary))
                )
                .child(
                    k.slider(key: "sl-temp", value: s.temperature, range: 0.0...1.5, width: 268) { st, v in
                        st.temperature = (v * 20).rounded() / 20
                    }
                )
        )
        .child(
            col().wFull().gap(3)
                .child(
                    row().wFull().justifyBetween()
                        .child(text("Top-P Nucleus").font(StudioFont.small).color(t.inkSecondary))
                        .child(text(String(format: "%.2f", s.topP)).font(StudioFont.monoSmall).color(t.inkPrimary))
                )
                .child(
                    k.slider(key: "sl-topp", value: s.topP, range: 0.5...1.0, width: 268) { st, v in
                        st.topP = (v * 20).rounded() / 20
                    }
                )
        )
        .child(
            col().wFull().gap(5)
                .child(text("Max Output Tokens").font(StudioFont.micro).color(t.inkMuted))
                .child(
                    k.segmentedControl(
                        key: "seg-maxtok",
                        options: MaxTokOption.allCases.map { ($0, $0.label) },
                        selected: s.maxTokOption
                    ) { st, opt in
                        st.maxTokOption = opt
                    }
                )
        )

    // 3. System Prompt Section
    let sysInput: QEl = Rune.textInput(key: "sys-prompt-input", \QwenUIState.systemPrompt)
        .wFull()
        .h(54)
        .p(8)
        .rounded(8)
        .bg(t.well)
        .border(1, t.borderHairline)
        .font(TextStyle(size: 11.5, weight: 400, lineHeight: 16))
        .color(t.inkPrimary)
        .caret(t.accent, selection: t.accent.alpha(0.25))
        .placeholder("Optional system instructions…", color: t.inkMuted)

    let systemSection: QEl = col().wFull().gap(7)
        .child(
            row().wFull().itemsCenter().justifyBetween()
                .child(studioEyebrow(t, "System Prompt"))
                .child(
                    row().gap(4)
                        .child(studioGhostChip(t, key: "sys-eng", label: "Engineer") { st, _ in
                            st.systemPrompt = TextEdit("You are a concise, expert systems and GPU software engineer. Prefer exact numbers and minimal, clean code.", multiline: true)
                        })
                        .child(studioGhostChip(t, key: "sys-clr", label: "Clear") { st, _ in
                            st.systemPrompt = TextEdit("", multiline: true)
                        })
                )
        )
        .child(sysInput)

    // 4. Studio Accent Swatches
    var swatchRow: QEl = row().gap(8).itemsCenter()
    for preset in StudioAccent.allCases {
        let swatchCol = preset.color(dark: t.dark)
        let selected = (s.accentPreset == preset)
        let sw: QEl = row()
            .key("accent-\(preset.rawValue)")
            .role(.button)
            .label("\(preset.label) Accent")
            .square(22)
            .center()
            .pill()
            .bg(swatchCol)
            .border(selected ? 2 : 1, selected ? t.inkPrimary : Color.white.alpha(0.18))
            .pressScale(0.92)
            .onClick { st, _ in st.accentPreset = preset }
        swatchRow = swatchRow.child(sw)
    }

    let appearanceSection: QEl = row()
        .wFull()
        .itemsCenter()
        .justifyBetween()
        .child(studioEyebrow(t, "Studio Accent"))
        .child(swatchRow)

    let content: QEl = col()
        .wFull()
        .p(16)
        .gap(16)
        .child(dflashSection)
        .child(studioHairline(t))
        .child(samplingSection)
        .child(studioHairline(t))
        .child(systemSection)
        .child(studioHairline(t))
        .child(appearanceSection)

    return col()
        .key("inspector-drawer")
        .w(300)
        .hFull()
        .bg(t.chrome)
        .borderSides(left: 1, color: t.borderSubtle)
        .scrollY()
        .child(content)
        .scrollBar(k)
}

// MARK: - Workspace 1: Chat Studio

private func chatWorkspaceView(_ s: QwenUIState, _ k: Kit, _ t: StudioTokens) -> QEl {
    var centerCol: QEl = col()
        .grow(1)
        .minW(0)
        .hFull()
        .bg(t.canvas)
        .child(studioTelemetryRibbon(s, k, t))

    if case let .downloading(pct, msg, detail) = s.loadState {
        let progBar: QEl = row().wFull().h(6).pill().bg(t.well).clip()
            .child(el().wFrac(Float(max(0.02, min(1.0, pct)))).hFull().pill().bg(t.violet).animateLayout(k.motion.disclosure))
        let dlStrip: QEl = row()
            .wFull()
            .px(20)
            .pt(12)
            .justifyCenter()
            .child(
                studioCard(
                    t,
                    key: "download-progress-card",
                    padding: 12,
                    radius: 12,
                    borderColor: t.violet.alpha(0.35),
                    col().wFull().gap(7)
                        .child(
                            row().wFull().itemsCenter().justifyBetween().gap(8)
                                .child(
                                    row().gap(8).itemsCenter().minW(0).shrink(1)
                                        .child(Spinner<QwenUIState>().size(14).color(t.violet).build(k, key: "dl-spin"))
                                        .child(text(msg).font(StudioFont.uiMedium).color(t.inkPrimary).singleLine().ellipsis())
                                )
                                .child(
                                    row().gap(8).itemsCenter()
                                        .child(text("\(Int((pct * 100).rounded()))%").font(StudioFont.mono).color(t.violet).noWrap())
                                        .child(studioGhostChip(t, key: "btn-cancel-dl", label: "Pause", tint: t.rose) { st, _ in
                                            st.controller?.cancelDownload()
                                        })
                                )
                        )
                        .child(progBar)
                        .child(text("\(detail) · Resumable via Hugging Face").font(StudioFont.monoSmall).color(t.inkMuted).singleLine().ellipsis())
                )
                .maxW(840)
            )
        centerCol = centerCol.child(dlStrip)
    } else if case let .loading(pct, msg) = s.loadState {
        let progBar: QEl = row().wFull().h(6).pill().bg(t.well).clip()
            .child(el().wFrac(Float(max(0.02, min(1.0, pct)))).hFull().pill().bg(t.accent).animateLayout(k.motion.disclosure))
        let loadStrip: QEl = row()
            .wFull()
            .px(20)
            .pt(12)
            .justifyCenter()
            .child(
                studioCard(
                    t,
                    key: "load-progress-card",
                    padding: 12,
                    radius: 12,
                    borderColor: t.accentBorder,
                    col().wFull().gap(7)
                        .child(
                            row().wFull().itemsCenter().justifyBetween().gap(8)
                                .child(
                                    row().gap(8).itemsCenter().minW(0).shrink(1)
                                        .child(Spinner<QwenUIState>().size(14).color(t.accent).build(k, key: "load-spin"))
                                        .child(text(msg).font(StudioFont.uiMedium).color(t.inkPrimary).singleLine().ellipsis())
                                )
                                .child(text("\(Int((pct * 100).rounded()))%").font(StudioFont.mono).color(t.accent).noWrap())
                        )
                        .child(progBar)
                )
                .maxW(840)
            )
        centerCol = centerCol.child(loadStrip)
    }

    var feedInner: QEl = col()
        .wFull()
        .maxW(840)
        .py(18)
        .gap(18)

    let turns = s.activeTurns
    if turns.isEmpty {
        feedInner = feedInner.child(studioWelcomeView(s, t))
    } else {
        for turn in turns {
            feedInner = feedInner.child(chatTurnView(turn, s, k, t))
        }
    }

    let feedScroll: QEl = col()
        .key("chat-feed")
        .wFull()
        .grow(1)
        .minH(0)
        .scrollY()
        .child(
            row().wFull().px(20).justifyCenter().child(feedInner)
        )
        .scrollBar(k)

    centerCol = centerCol
        .child(feedScroll)
        .child(studioComposerDock(s, k, t))

    var shell: QEl = row().wFull().grow(1).minH(0)
    if s.showSidebar {
        shell = shell.child(sessionsSidebarView(s, k, t))
    }
    shell = shell.child(centerCol)
    if s.showInspector {
        shell = shell.child(studioInspectorView(s, k, t))
    }
    return shell
}

// MARK: - Workspace 2: Blackwell Hardware & Engine Telemetry

private func telemetryWorkspaceView(_ s: QwenUIState, _ k: Kit, _ t: StudioTokens) -> QEl {
    let m = s.lastMetrics
    let totalGiB = max(s.isUnifiedMemory ? 62.5 : 31.84, s.telemetry.vramTotalGiB)
    let usedGiB = s.telemetry.ok ? s.telemetry.vramUsedGiB : s.vram.totalEngineGiB

    // 1. Hardware Hero Banner
    let specLine = String(
        format: "SM %@ · %d SMs · %.0f MiB L2 · %@ (%.1f GB/s) · CUDA %@",
        s.gpuComputeCap, s.gpuSmCount, s.gpuL2MiB, s.gpuMemoryDesc, s.theoreticalBandwidthGBs, s.cudaDriver
    )
    let residencyStr = s.loadState == .ready
        ? (s.vram.pinnedExpertLayers == 0 ? "\(s.vram.residentExpertLayers)/40 MoE VRAM" : "\(s.vram.residentExpertLayers) VRAM · \(s.vram.pinnedExpertLayers) DDR5")
        : "Engine Standby"

    let heroBanner = studioCard(
        t,
        key: "tel-hero",
        padding: 14,
        radius: 13,
        borderColor: t.accentBorder,
        row().wFull().itemsCenter().justifyBetween().gap(14)
            .child(
                row().gap(14).itemsCenter().minW(0).shrink(1)
                    .child(
                        row().size(42, 42).rounded(11).center()
                            .bg(t.emerald.alpha(t.dark ? 0.14 : 0.10))
                            .border(1, t.emerald.alpha(0.30))
                            .child(icon(QwenIcons.gpu, size: 22).color(t.emerald))
                    )
                    .child(
                        col().minW(0).shrink(1).gap(3)
                            .child(text(s.gpuName).font(TextStyle(size: 16, weight: 700, lineHeight: 20)).color(t.inkPrimary).singleLine().ellipsis())
                            .child(text(specLine).font(StudioFont.monoSmall).color(t.inkSecondary).singleLine().ellipsis())
                    )
            )
            .child(
                row().gap(8).itemsCenter()
                    .child(studioPillBadge(residencyStr, fg: t.emerald, bg: t.emerald.alpha(t.dark ? 0.14 : 0.10), border: t.emerald.alpha(0.32), dot: t.emerald))
                    .child(studioPillBadge(s.packedExpertLayers > 0 ? "\(s.packedExpertLayers)/40 Packed Scales" : "NVFP4 Native", fg: t.sky, bg: t.sky.alpha(t.dark ? 0.12 : 0.08), border: t.sky.alpha(0.28)))
            )
    )

    // 2. Four Hero KPI Cards
    let speedup = (s.arBaselineTokPerSec > 0 && m.usedDFlash2 && m.decodeTokPerSec > 0)
        ? (m.decodeTokPerSec / s.arBaselineTokPerSec)
        : 0.0
    let roofShare = (s.lastTraceLimitTokPerSec > 0 && m.decodeTokPerSec > 0)
        ? (m.decodeTokPerSec / s.lastTraceLimitTokPerSec) * 100.0
        : 0.0

    func kpiCard(key: String, label: String, value: String, sub: String, color: Color, trailing: QEl? = nil) -> QEl {
        let topRow: QEl = row().wFull().itemsCenter().justifyBetween().gap(8)
            .child(studioEyebrow(t, label))
            .child(el().size(7, 7).pill().bg(color))
        var valRow: QEl = row().wFull().itemsCenter().justifyBetween().gap(8)
            .child(k.rollingText(key: "\(key)-val", value, font: StudioFont.monoMetric, color: t.inkPrimary))
        if let trailing {
            valRow = valRow.child(trailing)
        }
        return studioCard(
            t,
            key: key,
            padding: 13,
            radius: 12,
            col().wFull().gap(5)
                .child(topRow)
                .child(valRow)
                .child(text(sub).font(StudioFont.small).color(t.inkSecondary).singleLine().ellipsis())
        )
        .grow(1)
        .minW(0)
    }

    let decodeSub = speedup > 0
        ? (roofShare > 0
            ? String(format: "%.2fx vs AR · %.0f%% of trace limit", speedup, roofShare)
            : String(format: "%.2fx vs AR (%.0f tok/s)", speedup, s.arBaselineTokPerSec))
        : "AR baseline ~\(Int(s.arBaselineTokPerSec.rounded())) tok/s"

    let prefillVal = m.prefillTokPerSec > 0 ? String(format: "%.0f tok/s", m.prefillTokPerSec) : "-- tok/s"
    let prefillSub = m.ttftMs > 0
        ? String(format: "TTFT %.0f ms · %d prompt toks (T=%d TC)", m.ttftMs, m.promptTokens, s.maxPrefillBatch)
        : "Dedicated Blackwell TC prefill (T=\(s.maxPrefillBatch))"

    let alVal = m.acceptanceLength > 0 ? String(format: "AL %.2f", m.acceptanceLength) : "AL --"
    let alSub = s.lastVerifyMs > 0
        ? String(format: "Draft %.1f ms · Verify %.1f ms · Block-8", s.lastDraftMs, s.lastVerifyMs)
        : "1 anchor + 7 parallel proposals"

    let utilFrac = s.telemetry.ok ? Float(s.telemetry.gpuUtilPct) / 100.0 : 0.0
    let utilRing: QEl = k.progressCircle(key: "gpu-util-ring", fraction: utilFrac, diameter: 32, strokeWidth: 3.0)
    let thermVal = s.telemetry.ok ? String(format: "%d°C · %.0fW", s.telemetry.tempC, s.telemetry.powerW) : "--°C · --W"
    let thermSub = s.telemetry.ok
        ? "SM \(s.telemetry.smClockMhz) MHz · Util \(s.telemetry.gpuUtilPct)%"
        : "NVML polling active"

    let kpiRow: QEl = row().wFull().gap(12)
        .child(kpiCard(key: "kpi-dec", label: "Decode Speed", value: m.decodeTokPerSec > 0 ? String(format: "%.1f tok/s", m.decodeTokPerSec) : "-- tok/s", sub: decodeSub, color: t.emerald))
        .child(kpiCard(key: "kpi-pre", label: "TC Prefill", value: prefillVal, sub: prefillSub, color: t.sky))
        .child(kpiCard(key: "kpi-al", label: "DFlash2 Speculation", value: alVal, sub: alSub, color: t.violet))
        .child(kpiCard(key: "kpi-gpu", label: "Silicon Health", value: thermVal, sub: thermSub, color: t.amber, trailing: utilRing))

    // 3. Live Throughput LineChart Card
    let history = s.throughputHistory.isEmpty ? [Float](repeating: 0, count: 16) : s.throughputHistory
    let baselineSeries = [Float](repeating: Float(s.arBaselineTokPerSec), count: history.count)
    let xLabels = (1...history.count).map { "S\($0)" }
    let peakVal = history.max() ?? 0
    let avgVal = history.isEmpty ? 0 : history.reduce(0, +) / Float(history.count)

    let lineChart: QEl = LineChart<QwenUIState>("decode-cadence-chart")
        .label("Live Decode Cadence (tok/s)")
        .labels(xLabels)
        .seriesColored("Live Decode", history, t.emerald)
        .seriesColored("AR Baseline", baselineSeries, t.inkMuted.alpha(0.65))
        .height(122)
        .lineWidth(2.4)
        .format { String(format: "%.0f tok/s", $0) }
        .hovered(s.chartHoverIndex)
        .onHover { st, idx in st.chartHoverIndex = idx }
        .build(k)

    let chartCard = studioCard(
        t,
        key: "tel-chart-card",
        padding: 14,
        radius: 12,
        col().wFull().gap(8)
            .child(
                row().wFull().itemsCenter().justifyBetween().gap(8)
                    .child(
                        col().gap(2)
                            .child(text("Live Decode Throughput Cadence").font(StudioFont.sectionTitle).color(t.inkPrimary))
                            .child(text("Hover any step to inspect per-block throughput against the autoregressive T=1 baseline.").font(StudioFont.small).color(t.inkMuted))
                    )
                    .child(
                        row().gap(8).itemsCenter()
                            .child(studioPillBadge(peakVal > 0 ? String(format: "Peak %.1f tok/s", peakVal) : "Idle", fg: t.emerald, bg: t.emerald.alpha(t.dark ? 0.12 : 0.08), border: t.emerald.alpha(0.26)))
                            .child(studioPillBadge(avgVal > 0 ? String(format: "Avg %.1f tok/s", avgVal) : "Avg --", fg: t.sky, bg: t.sky.alpha(t.dark ? 0.12 : 0.08), border: t.sky.alpha(0.26)))
                    )
            )
            .child(col().wFull().pt(2).child(lineChart))
    )

    // 4. Memory Allocation Map (Left) + Zero-VRAM Host/NVMe Tiers (Right)
    let nvfp4F = Float(max(0.0, s.vram.nvfp4ExpertsGiB / totalGiB))
    let denseF = Float(max(0.0, (s.vram.bf16DenseGiB + s.vram.lmHeadGiB) / totalGiB))
    let cacheF = Float(max(0.0, s.vram.decodeCacheGiB / totalGiB))
    let dfF = Float(max(0.0, s.vram.dflash2GiB / totalGiB))
    let kvF = Float(max(0.0, (s.vram.kvAndStatesGiB + s.vram.scratchGiB) / totalGiB))

    var memBar: QEl = row().wFull().h(12).pill().bg(t.well).border(1, t.borderSubtle).clip().gap(1.5)
    if s.vram.totalEngineGiB > 0.05 {
        if nvfp4F > 0.004 { memBar = memBar.child(el().wFrac(nvfp4F).hFull().bg(t.emerald)) }
        if denseF > 0.004 { memBar = memBar.child(el().wFrac(denseF).hFull().bg(t.sky)) }
        if cacheF > 0.004 { memBar = memBar.child(el().wFrac(cacheF).hFull().bg(t.accent)) }
        if dfF > 0.004 { memBar = memBar.child(el().wFrac(dfF).hFull().bg(t.violet)) }
        if kvF > 0.004 { memBar = memBar.child(el().wFrac(kvF).hFull().bg(t.amber)) }
    } else if usedGiB > 0.1 {
        memBar = memBar.child(el().wFrac(Float(min(1.0, usedGiB / totalGiB))).hFull().bg(t.inkMuted.alpha(0.5)))
    }

    func memRow(_ dot: Color, _ name: String, _ detail: String, _ gib: Double) -> QEl {
        let pct = totalGiB > 0 ? (gib / totalGiB) * 100.0 : 0
        return row()
            .wFull()
            .py(5)
            .itemsCenter()
            .justifyBetween()
            .gap(8)
            .child(
                row().gap(8).itemsCenter().minW(0).shrink(1)
                    .child(el().size(8, 8).rounded(2.5).bg(dot))
                    .child(text(name).font(StudioFont.uiMedium).color(t.inkPrimary).noWrap())
                    .child(text(detail).font(StudioFont.small).color(t.inkMuted).singleLine().ellipsis())
            )
            .child(
                row().gap(10).itemsCenter()
                    .child(text(String(format: "%.2f GiB", gib)).font(StudioFont.mono).color(t.inkPrimary).noWrap())
                    .child(text(String(format: "%4.1f%%", pct)).font(StudioFont.monoSmall).color(t.inkMuted).w(40).textAlign(.trailing))
            )
    }

    let memMapCard = studioCard(
        t,
        key: "tel-mem-map",
        padding: 14,
        radius: 12,
        col().wFull().gap(8)
            .child(
                row().wFull().itemsCenter().justifyBetween().gap(8)
                    .child(
                        col().gap(2)
                            .child(text("\(s.shortGpuName) · \(s.memoryLabel)").font(StudioFont.sectionTitle).color(t.inkPrimary))
                            .child(text("Exact engine residency and decode weight cache footprint").font(StudioFont.small).color(t.inkMuted))
                    )
                    .child(text(String(format: "%.2f / %.1f GiB", s.vram.totalEngineGiB > 0 ? s.vram.totalEngineGiB : usedGiB, totalGiB)).font(StudioFont.mono).color(t.inkPrimary).noWrap())
            )
            .child(memBar)
            .child(
                col().wFull().gap(2)
                    .child(memRow(t.emerald, "NVFP4 Experts", "40 layers · 256 routed · FP4+FP8", s.vram.nvfp4ExpertsGiB))
                    .child(studioHairline(t))
                    .child(memRow(t.sky, "BF16 Dense + Head", "DeltaNet, QSA, HC, LM Head", s.vram.bf16DenseGiB + s.vram.lmHeadGiB))
                    .child(studioHairline(t))
                    .child(memRow(t.accent, "Lossless Decode Cache", "Packed BF16 tiles + vocab index", s.vram.decodeCacheGiB))
                    .child(studioHairline(t))
                    .child(memRow(t.violet, "DFlash2 Drafter", "5-layer parallel block-8 model", s.vram.dflash2GiB))
                    .child(studioHairline(t))
                    .child(memRow(t.amber, "KV Cache & Scratch", "Max context \(s.maxSeqLen) · T=\(s.maxPrefillBatch)", s.vram.kvAndStatesGiB + s.vram.scratchGiB))
            )
    )
    .grow(1)
    .minW(0)

    // Right Column: SSD N-Gram PLE + Prefix State Cache (Zero-VRAM Tiers)
    let ngHitFrac = Float(max(0.02, min(1.0, s.ngramStats.hitRatePct / 100.0)))
    let ngramCard = studioCard(
        t,
        key: "tel-ngram",
        padding: 13,
        radius: 12,
        col().wFull().gap(8)
            .child(
                row().wFull().itemsCenter().justifyBetween().gap(8)
                    .child(
                        row().gap(8).itemsCenter().minW(0).shrink(1)
                            .child(icon(QwenIcons.disk, size: 15).color(t.amber))
                            .child(text("SSD N-Gram PLE (19.07 GiB NVMe)").font(StudioFont.sectionTitle).color(t.inkPrimary).singleLine().ellipsis())
                    )
                    .child(studioPillBadge("0.00 GiB VRAM", fg: t.emerald, bg: t.emerald.alpha(t.dark ? 0.12 : 0.08), border: t.emerald.alpha(0.28)))
            )
            .child(
                col().wFull().gap(5)
                    .child(
                        row().wFull().justifyBetween().gap(8)
                            .child(text(String(format: "RAM Cache Hit: %.1f%%", s.ngramStats.hitRatePct)).font(StudioFont.small).color(t.inkSecondary))
                            .child(text(String(format: "%.0f µs avg · %llu SSD reads", s.ngramStats.avgLookupMicros, s.ngramStats.ssdReads)).font(StudioFont.monoSmall).color(t.inkPrimary).noWrap())
                    )
                    .child(
                        row().wFull().h(6).pill().bg(t.well).clip()
                            .child(el().wFrac(ngHitFrac).hFull().pill().bg(t.amber))
                    )
            )
            .child(
                row().wFull().itemsCenter().justifyBetween().gap(10)
                    .child(
                        col().grow(1).minW(0).gap(4)
                            .child(text("DDR5 Cache Budget").font(StudioFont.micro).color(t.inkMuted))
                            .child(
                                k.segmentedControl(
                                    key: "seg-ngram-cache",
                                    options: CacheSizeOption.allCases.map { ($0, $0.label) },
                                    selected: s.cacheSizeOption
                                ) { st, opt in
                                    st.cacheSizeOption = opt
                                    st.controller?.reconfigureNGram(cacheMiB: opt.rawValue)
                                }
                            )
                    )
            )
            .child(
                row().wFull().itemsCenter().justifyBetween().gap(8)
                    .child(
                        row().gap(10).itemsCenter()
                            .child(
                                k.switchControl(key: "sw-direct-ssd", isOn: s.directSSD, label: "Direct 4K NVMe") { st, on in
                                    st.directSSD = on
                                    st.controller?.reconfigureNGram(directSSD: on)
                                }
                            )
                            .child(
                                col().gap(1)
                                    .child(text("Direct SSD (No OS Cache)").font(StudioFont.ui).color(t.inkPrimary))
                                    .child(text("FILE_FLAG_NO_BUFFERING 4K NVMe").font(StudioFont.micro).color(t.inkMuted))
                            )
                    )
                    .child(
                        studioSecondaryButton(t, key: "btn-clear-ngram", label: "Clear RAM", height: 28, px: 10) { st, _ in
                            st.controller?.clearNGramCache()
                        }
                    )
            )
    )

    let pc = s.prefixCacheStats
    let pcMiB = Double(pc.pinnedBytesUsed) / (1024.0 * 1024.0)
    let prefixCard = studioCard(
        t,
        key: "tel-prefix",
        padding: 13,
        radius: 12,
        col().wFull().gap(8)
            .child(
                row().wFull().itemsCenter().justifyBetween().gap(8)
                    .child(
                        row().gap(8).itemsCenter().minW(0).shrink(1)
                            .child(icon(QwenIcons.layers, size: 15).color(t.sky))
                            .child(text("Prefix State Cache (Pinned DDR5)").font(StudioFont.sectionTitle).color(t.inkPrimary).singleLine().ellipsis())
                    )
                    .child(
                        k.switchControl(key: "sw-prefix-cache", isOn: s.enablePrefixCache, label: "Enable Prefix Cache") { st, on in
                            st.enablePrefixCache = on
                            st.controller?.setPrefixCacheEnabled(on)
                            st.statusBanner = on ? "Pinned-DDR5 automatic prefix caching enabled" : "Automatic prefix caching disabled"
                        }
                    )
            )
            .child(
                row().wFull().gap(8)
                    .child(studioStatWell(t, label: "SLOTS", value: "\(pc.entryCount)/\(pc.maxEntries)"))
                    .child(studioStatWell(t, label: "HIT RATE", value: String(format: "%.0f%%", pc.hitRatePct), valueColor: t.emerald))
                    .child(studioStatWell(t, label: "REUSED", value: "\(pc.totalCachedTokensReused) tok", valueColor: t.sky))
                    .child(studioStatWell(t, label: "DDR5", value: String(format: "%.0f MiB", pcMiB)))
            )
            .child(
                row().wFull().itemsCenter().justifyBetween().gap(8)
                    .child(text("Bit-exact snapshot of 30 DeltaNet + 10 QSA + DFlash2 rings (~0.9 ms restore)").font(StudioFont.micro).color(t.inkMuted).singleLine().ellipsis())
                    .child(
                        studioSecondaryButton(t, key: "btn-clear-prefix", label: "Clear", height: 26, px: 10) { st, _ in
                            st.controller?.clearPrefixCache()
                        }
                    )
            )
    )

    let memAndTiersRow: QEl = row().wFull().gap(12).itemsStart()
        .child(memMapCard)
        .child(
            col().grow(1).minW(0).gap(12)
                .child(ngramCard)
                .child(prefixCard)
        )

    // 5. Active Blackwell Kernel Suite Strip
    func kernelChip(_ title: String, _ detail: String, _ colTint: Color) -> QEl {
        col().grow(1).minW(0).p(11).gap(3).rounded(10).bg(t.well).border(1, t.borderSubtle)
            .child(
                row().gap(6).itemsCenter()
                    .child(el().size(6, 6).pill().bg(colTint))
                    .child(text(title).font(StudioFont.uiMedium).color(t.inkPrimary).singleLine().ellipsis())
            )
            .child(text(detail).font(StudioFont.monoSmall).color(t.inkMuted).singleLine().ellipsis())
    }

    let kernelSuiteCard = studioCard(
        t,
        key: "tel-kernels",
        padding: 15,
        radius: 12,
        col().wFull().gap(10)
            .child(
                row().wFull().itemsCenter().justifyBetween()
                    .child(text("Active Blackwell Phase-Specialized Kernels (sm_\(s.gpuComputeCap.replacingOccurrences(of: ".", with: ""))a)").font(StudioFont.sectionTitle).color(t.inkPrimary))
                    .child(studioPillBadge("Prefill + Decode Verified", fg: t.emerald, bg: t.emerald.alpha(t.dark ? 0.12 : 0.08), border: t.emerald.alpha(0.28)))
            )
            .child(
                row().wFull().gap(10)
                    .child(kernelChip("QSA FlashAttn TC", "BF16 mma.m16n8k16 · 16.4x speedup", t.sky))
                    .child(kernelChip("NVFP4 MoE TC", "32-pair expert tiles · T=\(s.maxPrefillBatch)", t.emerald))
                    .child(kernelChip("DeltaNet C=16 TC", "Zero-scratch FP16-TC + ParConv", t.violet))
                    .child(kernelChip("4-Stream HC TC", "Fused mix-up/reduce + 4-row inject", t.amber))
            )
    )

    let inner: QEl = col()
        .wFull()
        .maxW(1260)
        .px(20)
        .py(14)
        .gap(12)
        .child(heroBanner)
        .child(kpiRow)
        .child(chartCard)
        .child(memAndTiersRow)
        .child(kernelSuiteCard)

    return col()
        .key("telemetry-scroll")
        .wFull()
        .grow(1)
        .minH(0)
        .bg(t.canvas)
        .scrollY()
        .child(row().wFull().justifyCenter().child(inner))
        .scrollBar(k)
}

// MARK: - Workspace 3: Local Multi-Protocol API Server

private func curlSnippet(for tab: APIProtocolTab, host: String, port: UInt16) -> String {
    let base = "http://\(host):\(port)"
    switch tab {
    case .openaiChat:
        return """
        curl -s \(base)/v1/chat/completions \\
          -H "Content-Type: application/json" \\
          -d '{
            "model": "qwen4-35b-a3b-nvfp4",
            "reasoning_effort": "high",
            "stream": true,
            "messages": [
              {"role": "user", "content": "Explain NVFP4 MoE routing concisely."}
            ]
          }'
        """
    case .openaiResponses:
        return """
        curl -s \(base)/v1/responses \\
          -H "Content-Type: application/json" \\
          -d '{
            "model": "qwen4-35b-a3b-nvfp4",
            "reasoning": {"effort": "high"},
            "input": "Write a Swift binary search with bounds checks."
          }'
        """
    case .anthropic:
        return """
        curl -s \(base)/v1/messages \\
          -H "Content-Type: application/json" \\
          -H "anthropic-version: 2023-06-01" \\
          -d '{
            "model": "qwen4-35b-a3b-nvfp4",
            "max_tokens": 512,
            "thinking": {"type": "enabled", "budget_tokens": 4096},
            "messages": [{"role": "user", "content": "Solve 17 * 23 step by step."}]
          }'
        """
    case .gpuBatch:
        return """
        curl -s \(base)/v1/responses/batch \\
          -H "Content-Type: application/json" \\
          -d '{
            "requests": [
              {"id": "r1", "input": "List the 4 Galilean moons."},
              {"id": "r2", "input": "Convert 255 to hex and binary."}
            ]
          }'
        """
    }
}

private func apiServerWorkspaceView(_ s: QwenUIState, _ k: Kit, _ t: StudioTokens) -> QEl {
    let baseUrl = "http://\(s.apiServerHost):\(s.apiServerPort)"

    let toggleBtn: QEl = s.apiServerRunning
        ? studioPrimaryButton(t, key: "btn-api-toggle", label: "Stop API Server", iconSvg: QwenIcons.stop, fill: t.rose, fg: .white, height: 34, px: 14) { st, _ in
            st.controller?.toggleAPIServer(host: st.apiServerHost, port: st.apiServerPort)
        }
        : studioPrimaryButton(t, key: "btn-api-toggle", label: "Start Multi-Protocol Server", iconSvg: QwenIcons.server, height: 34, px: 14) { st, _ in
            st.controller?.toggleAPIServer(host: st.apiServerHost, port: st.apiServerPort)
        }

    let heroCard = studioCard(
        t,
        key: "srv-hero",
        padding: 18,
        radius: 14,
        borderColor: s.apiServerRunning ? t.emerald.alpha(0.36) : t.borderHairline,
        col().wFull().gap(14)
            .child(
                row().wFull().itemsCenter().justifyBetween().gap(12)
                    .child(
                        row().gap(12).itemsCenter().minW(0).shrink(1)
                            .child(
                                row().size(42, 42).rounded(11).center()
                                    .bg((s.apiServerRunning ? t.emerald : t.inkMuted).alpha(t.dark ? 0.14 : 0.10))
                                    .border(1, (s.apiServerRunning ? t.emerald : t.inkMuted).alpha(0.30))
                                    .child(icon(QwenIcons.server, size: 20).color(s.apiServerRunning ? t.emerald : t.inkSecondary))
                            )
                            .child(
                                col().minW(0).shrink(1).gap(3)
                                    .child(
                                        row().gap(8).itemsCenter()
                                            .child(text("Local Multi-Protocol Inference Gateway").font(TextStyle(size: 16, weight: 700, lineHeight: 20)).color(t.inkPrimary).singleLine().ellipsis())
                                            .child(studioPillBadge(s.apiServerRunning ? "LISTENING" : "OFFLINE", fg: s.apiServerRunning ? t.emerald : t.inkMuted, bg: (s.apiServerRunning ? t.emerald : t.inkMuted).alpha(0.14), border: (s.apiServerRunning ? t.emerald : t.inkMuted).alpha(0.30), dot: s.apiServerRunning ? t.emerald : t.inkMuted))
                                    )
                                    .child(text("Zero-dependency HTTP/1.1 + SSE server bound to \(baseUrl)").font(StudioFont.monoSmall).color(t.inkSecondary).singleLine().ellipsis())
                            )
                    )
                    .child(toggleBtn)
            )
            .child(
                row().gap(8).itemsCenter()
                    .child(studioPillBadge("SSE Streaming", fg: t.sky, bg: t.sky.alpha(t.dark ? 0.12 : 0.08), border: t.sky.alpha(0.24)))
                    .child(studioPillBadge("Native XML Tool Calls", fg: t.violet, bg: t.violet.alpha(t.dark ? 0.12 : 0.08), border: t.violet.alpha(0.24)))
                    .child(studioPillBadge("JSON Schema", fg: t.accent, bg: t.accentSoft, border: t.accentBorder))
                    .child(studioPillBadge("8-Slot GPU Batching", fg: t.emerald, bg: t.emerald.alpha(t.dark ? 0.12 : 0.08), border: t.emerald.alpha(0.24)))
                    .child(studioPillBadge("Shared Prefix Cache", fg: t.amber, bg: t.amber.alpha(t.dark ? 0.12 : 0.08), border: t.amber.alpha(0.24)))
            )
    )

    // Left: Endpoints Directory
    let endpoints: [(method: String, path: String, desc: String, color: Color)] = [
        ("POST", "/v1/chat/completions", "OpenAI Chat · streaming, tools, reasoning_effort, JSON schema", t.emerald),
        ("POST", "/v1/responses", "OpenAI Responses · stateful previous_response_id chaining", t.sky),
        ("POST", "/v1/messages", "Anthropic Messages · thinking blocks, tool_use, count_tokens", t.violet),
        ("POST", "/v1/responses/batch", "Synchronous 8-slot parallel GPU batch execution", t.amber),
        ("POST", "/v1/batches", "Async OpenAI & Anthropic batch job queues + NDJSON results", t.amber),
        ("GET", "/health · /metrics", "Live NVML GPU telemetry, Prefix Cache & Prometheus metrics", t.inkSecondary),
    ]

    var epList: QEl = col().wFull().gap(2)
    for (idx, ep) in endpoints.enumerated() {
        let rowEl: QEl = row()
            .wFull()
            .py(9)
            .gap(10)
            .itemsCenter()
            .child(
                row().w(46).h(22).center().rounded(6)
                    .bg(ep.color.alpha(t.dark ? 0.14 : 0.10))
                    .border(1, ep.color.alpha(0.28))
                    .child(text(ep.method).font(StudioFont.monoSmall).color(ep.color))
            )
            .child(
                col().grow(1).minW(0).gap(2)
                    .child(text(ep.path).font(StudioFont.mono).color(t.inkPrimary).singleLine().ellipsis())
                    .child(text(ep.desc).font(StudioFont.small).color(t.inkMuted).singleLine().ellipsis())
            )
        epList = epList.child(rowEl)
        if idx + 1 < endpoints.count {
            epList = epList.child(studioHairline(t))
        }
    }

    let endpointsCard = studioCard(
        t,
        key: "srv-endpoints",
        padding: 16,
        radius: 12,
        col().wFull().gap(10)
            .child(text("Supported Endpoints").font(StudioFont.sectionTitle).color(t.inkPrimary))
            .child(epList)
    )
    .grow(1)
    .minW(0)

    // Right: Interactive cURL Snippet Playground
    let snippet = curlSnippet(for: s.apiProtocolTab, host: s.apiServerHost, port: s.apiServerPort)
    let copyKey = "copy-curl-\(s.apiProtocolTab.rawValue)"
    let isCopied = (s.copiedKey == copyKey)

    let snippetCard = studioCard(
        t,
        key: "srv-snippets",
        padding: 16,
        radius: 12,
        col().wFull().gap(12)
            .child(
                row().wFull().itemsCenter().justifyBetween().gap(8)
                    .child(text("Quick Start Snippets").font(StudioFont.sectionTitle).color(t.inkPrimary))
                    .child(
                        studioGhostChip(
                            t,
                            key: copyKey,
                            label: isCopied ? "Copied cURL" : "Copy cURL",
                            iconSvg: isCopied ? QwenIcons.check : QwenIcons.copy,
                            tint: isCopied ? t.emerald : t.accent,
                            active: isCopied
                        ) { st, tx in
                            tx.copyText(snippet)
                            st.copiedKey = copyKey
                            st.statusBanner = "Copied \(st.apiProtocolTab.title) cURL snippet to clipboard"
                        }
                    )
            )
            .child(
                k.segmentedControl(
                    key: "seg-api-proto",
                    options: APIProtocolTab.allCases.map { ($0, $0.title) },
                    selected: s.apiProtocolTab
                ) { st, proto in
                    st.apiProtocolTab = proto
                }
            )
            .child(
                col().wFull().p(12).rounded(10).bg(t.well).border(1, t.borderSubtle)
                    .child(text(snippet).font(StudioFont.codeBlock).color(t.inkPrimary).wrapText())
            )
    )
    .grow(1)
    .minW(0)

    let copyUrlKey = "copy-api-url"
    let copiedUrl = (s.copiedKey == copyUrlKey)
    let copyModelKey = "copy-model-id"
    let copiedModel = (s.copiedKey == copyModelKey)

    let runtimeConfigCard = studioCard(
        t,
        key: "srv-runtime-config",
        padding: 16,
        radius: 12,
        col().wFull().gap(12)
            .child(
                row().wFull().itemsCenter().justifyBetween().gap(8)
                    .child(text("Client Connection & Active Engine Profile").font(StudioFont.sectionTitle).color(t.inkPrimary))
                    .child(
                        row().gap(6).itemsCenter()
                            .child(
                                studioGhostChip(
                                    t,
                                    key: copyUrlKey,
                                    label: copiedUrl ? "Copied Base URL" : "Copy Base URL",
                                    iconSvg: copiedUrl ? QwenIcons.check : QwenIcons.copy,
                                    tint: copiedUrl ? t.emerald : t.accent,
                                    active: copiedUrl
                                ) { st, tx in
                                    tx.copyText("\(baseUrl)/v1")
                                    st.copiedKey = copyUrlKey
                                    st.statusBanner = "Copied \(baseUrl)/v1 to clipboard"
                                }
                            )
                            .child(
                                studioGhostChip(
                                    t,
                                    key: copyModelKey,
                                    label: copiedModel ? "Copied Model ID" : "Copy Model ID",
                                    iconSvg: copiedModel ? QwenIcons.check : QwenIcons.copy,
                                    tint: copiedModel ? t.emerald : t.inkSecondary,
                                    active: copiedModel
                                ) { st, tx in
                                    tx.copyText("qwen4-35b-a3b-nvfp4")
                                    st.copiedKey = copyModelKey
                                    st.statusBanner = "Copied model ID qwen4-35b-a3b-nvfp4"
                                }
                            )
                    )
            )
            .child(
                row().wFull().gap(10)
                    .child(studioStatWell(t, label: "OPENAI BASE URL", value: "\(baseUrl)/v1", valueColor: t.sky))
                    .child(studioStatWell(t, label: "MODEL IDENTIFIER", value: "qwen4-35b-a3b-nvfp4"))
                    .child(studioStatWell(t, label: "MAX CONTEXT", value: "\(s.maxSeqLen) toks", valueColor: t.accent))
                    .child(studioStatWell(t, label: "BATCH SCHEDULER", value: "8 GPU Slots", valueColor: t.emerald))
                    .child(studioStatWell(t, label: "PREFIX CACHE", value: s.enablePrefixCache ? "\(s.prefixCacheStats.entryCount)/\(s.prefixCacheStats.maxEntries) · \(Int(s.prefixCacheStats.hitRatePct.rounded()))%" : "Disabled", valueColor: t.violet))
            )
    )

    let inner: QEl = col()
        .wFull()
        .maxW(1180)
        .p(20)
        .gap(14)
        .child(heroCard)
        .child(
            row().wFull().gap(14).itemsStart()
                .child(endpointsCard)
                .child(snippetCard)
        )
        .child(runtimeConfigCard)

    return col()
        .key("server-scroll")
        .wFull()
        .grow(1)
        .minH(0)
        .bg(t.canvas)
        .scrollY()
        .child(row().wFull().justifyCenter().child(inner))
        .scrollBar(k)
}

// MARK: - Root Control Center View

public func qwenControlCenterView(_ s: QwenUIState, _ cx: inout Cx<QwenUIState>) -> El<QwenUIState> {
    let dark = s.darkOverride ?? cx.getSystemDark()
    let (k, t) = makeStudioKit(dark: dark, accent: s.accentPreset)

    cx.captionColor(dark ? .white : .black)
    cx.titlebarHeight(48.0)
    let insets = cx.chromeInsets()

    let workspaceBody: QEl
    switch s.workspace {
    case .chat:
        workspaceBody = chatWorkspaceView(s, k, t)
    case .telemetry:
        workspaceBody = telemetryWorkspaceView(s, k, t)
    case .server:
        workspaceBody = apiServerWorkspaceView(s, k, t)
    }

    let stateDot: Color
    switch s.loadState {
    case .unloaded: stateDot = t.inkMuted
    case .downloading: stateDot = t.violet
    case .loading: stateDot = t.sky
    case .ready: stateDot = s.isGenerating ? t.accent : t.emerald
    case .failed: stateDot = t.rose
    }

    let statusBar: QEl = row()
        .key("qwen-statusbar")
        .wFull()
        .h(28)
        .px(14)
        .gap(12)
        .itemsCenter()
        .justifyBetween()
        .bg(t.chrome)
        .borderSides(top: 1, color: t.borderSubtle)
        .child(
            row().gap(8).itemsCenter().minW(0).shrink(1)
                .child(el().size(6.5, 6.5).pill().bg(stateDot))
                .child(text(s.statusBanner).font(StudioFont.micro).color(t.inkSecondary).singleLine().ellipsis())
        )
        .child(
            text("\(s.shortGpuName) · CUDA \(s.cudaDriver) · Ctrl+1/2/3 Views · Ctrl+N New · Ctrl+Enter Send")
                .font(StudioFont.monoSmall)
                .color(t.inkMuted)
                .noWrap()
        )

    return col()
        .key("qwen-control-center-root")
        .wFull()
        .hFull()
        .bg(t.canvas)
        .child(studioTitlebar(s, k, t, insets: insets))
        .child(workspaceBody)
        .child(statusBar)
}

// MARK: - Demo Scenes (Real Measured RTX Spark N1X Blackwell Numbers)

private func populateDemoState(
    _ st: inout QwenUIState,
    dark: Bool,
    workspace: StudioWorkspace = .chat,
    emptyChat: Bool = false
) {
    st.darkOverride = dark
    st.workspace = workspace
    st.accentPreset = .cobalt
    st.loadState = .ready
    st.apiServerRunning = true
    st.loadSeconds = 13.0
    st.gpuName = "NVIDIA RTX Spark N1X (6144-core Blackwell RTX GPU)"
    st.gpuComputeCap = "12.1"
    st.gpuSmCount = 48
    st.gpuL2MiB = 24.0
    st.gpuMemoryDesc = "256-bit LPDDR5X-9400"
    st.isUnifiedMemory = true
    st.theoreticalBandwidthGBs = 300.8
    st.cudaDriver = "13.5"
    st.packedExpertLayers = 35
    st.maxSeqLen = 16_384
    st.maxPrefillBatch = 512

    var tel = GpuTelemetry()
    tel.ok = true
    tel.gpuUtilPct = 92
    tel.memUtilPct = 84
    tel.tempC = 48
    tel.powerW = 42.0
    tel.powerLimitW = 65.0
    tel.smClockMhz = 2346
    tel.memClockMhz = 4700
    tel.vramUsedGiB = 25.92
    tel.vramTotalGiB = 62.50
    tel.vramFreeGiB = 36.58
    st.telemetry = tel

    var vb = VramBreakdown()
    vb.nvfp4ExpertsGiB = 16.46
    vb.bf16DenseGiB = 3.37
    vb.lmHeadGiB = 0.95
    vb.dflash2GiB = 0.74
    vb.kvAndStatesGiB = 0.24
    vb.scratchGiB = 0.21
    vb.decodeCacheGiB = 3.95
    vb.residentExpertLayers = 40
    vb.pinnedExpertLayers = 0
    st.vram = vb

    var m = GenerationMetrics()
    m.promptTokens = 3_129
    m.generatedTokens = 189
    m.prefillMs = 1_002.5
    m.ttftMs = 96.6
    m.decodeMs = 661.0
    m.dflashSteps = 25
    m.dflashAcceptedTokens = 191
    m.dflashDraftTotalMs = 102.5
    m.dflashVerifyTotalMs = 646.2
    m.usedDFlash2 = true
    m.cachedPromptTokens = 139
    m.prefixRestoreMs = 0.87
    st.lastMetrics = m
    st.lastDraftMs = 4.10
    st.lastVerifyMs = 25.85
    st.lastPeakRooflineTokPerSec = 514.8
    st.lastTraceLimitTokPerSec = 388.4
    st.arBaselineTokPerSec = 62.5

    var ng = NGramStats()
    ng.cacheCapacityMiB = 512
    ng.directSSDMode = false
    ng.totalLookups = 20_224
    ng.cacheHits = 15_916
    ng.ssdReads = 4_308
    ng.lastLookupMicros = 78.4
    ng.avgLookupMicros = 89.3
    st.ngramStats = ng

    var pc = PrefixCacheStats()
    pc.entryCount = 3
    pc.maxEntries = 6
    pc.hits = 14
    pc.misses = 4
    pc.totalCachedTokensReused = 4_812
    pc.pinnedBytesUsed = 218 * 1024 * 1024
    st.prefixCacheStats = pc

    st.throughputHistory = [
        62.5, 119.6, 159.1, 187.4, 212.0, 248.6, 281.4, 284.4,
        312.9, 341.0, 358.9, 362.8, 368.4, 361.2, 366.5, 368.4,
    ]

    if emptyChat {
        st.sessions = [
            ChatSession(id: 1, title: "New Conversation", turns: []),
            ChatSession(id: 2, title: "GSM8K Reasoning Trace", turns: [
                ChatTurn(
                    id: 90,
                    userPrompt: "Natalia sold clips to 48 friends…",
                    reasoning: "",
                    answer: "**72 clips**",
                    thinkingExpanded: false,
                    isStreaming: false,
                    generatedTokens: 158,
                    promptTokens: 87,
                    cachedPromptTokens: 0,
                    prefillTokPerSec: 1_283.0,
                    decodeTokPerSec: 187.4,
                    acceptanceLength: 5.52,
                    usedDFlash2: true,
                    ttftMs: 67.8
                )
            ]),
        ]
        st.activeSessionId = 1
        st.nextSessionId = 3
    } else {
        st.sessions = [
            ChatSession(
                id: 1,
                title: "GSM8K Clips & Swift SIMD",
                turns: [
                    ChatTurn(
                        id: 1,
                        userPrompt: "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?",
                        reasoning: "1. April sales = 48 clips.\n2. May sales = half of April = 48 / 2 = 24 clips.\n3. Total clips sold = 48 + 24 = 72 clips. Verification: 48 + 24 = 72.",
                        answer: """
                        **72 clips**

                        - **April:** 48 clips
                        - **May:** half as many as April → `48 ÷ 2 = 24` clips
                        - **Altogether:** `48 + 24 = 72` clips

                        ```swift
                        let april = 48
                        let may = april / 2
                        let total = april + may // 72
                        ```
                        """,
                        thinkingExpanded: true,
                        isStreaming: false,
                        generatedTokens: 158,
                        promptTokens: 87,
                        cachedPromptTokens: 139,
                        prefillTokPerSec: 3_121.2,
                        decodeTokPerSec: 284.4,
                        acceptanceLength: 7.64,
                        usedDFlash2: true,
                        ttftMs: 96.6
                    )
                ]
            ),
            ChatSession(
                id: 2,
                title: "Blackwell Prefill Kernels",
                turns: [
                    ChatTurn(
                        id: 2,
                        userPrompt: "Summarize the Tensor Core prefill speedups.",
                        reasoning: "",
                        answer: "QSA FlashAttention TC achieved 16.4× speedup.",
                        thinkingExpanded: false,
                        isStreaming: false,
                        generatedTokens: 192,
                        promptTokens: 3_129,
                        cachedPromptTokens: 0,
                        prefillTokPerSec: 3_121.2,
                        decodeTokPerSec: 124.0,
                        acceptanceLength: 3.96,
                        usedDFlash2: true,
                        ttftMs: 1_002.5
                    )
                ]
            ),
            ChatSession(
                id: 3,
                title: "Multi-Slot Batch B=8",
                turns: [
                    ChatTurn(
                        id: 3,
                        userPrompt: "Compare B=1 vs B=4 vs B=8 batch throughput.",
                        reasoning: "",
                        answer: "B=8 reaches 232.4 tok/s aggregate decode.",
                        thinkingExpanded: false,
                        isStreaming: false,
                        generatedTokens: 96,
                        promptTokens: 64,
                        cachedPromptTokens: 0,
                        prefillTokPerSec: 2_608.3,
                        decodeTokPerSec: 232.4,
                        acceptanceLength: 5.28,
                        usedDFlash2: true,
                        ttftMs: 61.6
                    )
                ]
            ),
        ]
        st.activeSessionId = 1
        st.nextSessionId = 4
        st.nextTurnId = 10
    }
    st.statusBanner = "Ready on RTX Spark N1X (13.0s) · 40/40 MoE VRAM · 25.92 GiB · Prefill 3,121 tok/s · DFlash2 284.4 tok/s"
}

// MARK: - App Entry Helper

public enum QwenControlCenterLauncher {
    @MainActor
    public static func launch(
        modelDir: String,
        dflashDir: String,
        maxSeqLen: Int = 16_384,
        autoLoad: Bool = false,
        autoDownload: Bool = true
    ) throws {
        let controller = QwenStudioController(
            modelDir: modelDir,
            dflashDir: dflashDir,
            maxSeqLen: maxSeqLen,
            autoDownload: autoDownload
        )
        var initialState = QwenUIState(modelDir: modelDir, dflashDir: dflashDir)
        initialState.maxSeqLen = maxSeqLen
        initialState.autoDownloadModels = autoDownload && QwenModelManager.autoDownloadEnabledByEnv
        initialState.controller = controller

        let app = App(
            title: "Qwen4 Studio — Blackwell Inference Control Center",
            size: Vec2(1440, 900),
            minSize: Vec2(1080, 680),
            state: initialState,
            view: qwenControlCenterView
        )
        .titlebar(Titlebar(height: 48))
        .onKey { st, ev, _ in
            if ev.mods.ctrl || ev.mods.logo {
                switch ev.key {
                case .enter:
                    let p = st.composer.text
                    dispatchPrompt(&st, promptText: p)
                    return true
                case .text("1"):
                    st.workspace = .chat
                    return true
                case .text("2"):
                    st.workspace = .telemetry
                    return true
                case .text("3"):
                    st.workspace = .server
                    return true
                case .text("n"), .text("N"):
                    createNewSession(&st)
                    return true
                case .text("b"), .text("B"):
                    if st.workspace == .chat { st.showSidebar.toggle() }
                    return true
                case .text("i"), .text("I"):
                    if st.workspace == .chat { st.showInspector.toggle() }
                    return true
                default:
                    break
                }
            }
            return false
        }
        .scene("studio-demo") { st, _ in
            populateDemoState(&st, dark: true, workspace: .chat, emptyChat: false)
        }
        .scene("studio-welcome") { st, _ in
            populateDemoState(&st, dark: true, workspace: .chat, emptyChat: true)
        }
        .scene("studio-telemetry") { st, _ in
            populateDemoState(&st, dark: true, workspace: .telemetry, emptyChat: false)
        }
        .scene("studio-server") { st, _ in
            populateDemoState(&st, dark: true, workspace: .server, emptyChat: false)
        }
        .scene("studio-light") { st, _ in
            populateDemoState(&st, dark: false, workspace: .chat, emptyChat: false)
        }
        .scene("studio-telemetry-light") { st, _ in
            populateDemoState(&st, dark: false, workspace: .telemetry, emptyChat: false)
        }

        let isHeadlessTooling = CommandLine.arguments.contains("--snap")
            || CommandLine.arguments.contains("--list-scenes")
            || CommandLine.arguments.contains("--tree")
        if !isHeadlessTooling {
            let handle = app.handle()
            controller.attach(handle: handle, autoLoad: autoLoad)
        }

        try app.run()
    }
}
