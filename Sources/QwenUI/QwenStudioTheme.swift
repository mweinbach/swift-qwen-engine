import Foundation
import Rune
import RuneKit
import RuneMotion

internal typealias QEl = El<QwenUIState>

// MARK: - Studio Design Tokens ("Obsidian Studio" Dark & "Porcelain Studio" Light)

internal struct StudioTokens {
    let dark: Bool
    let accent: Color
    let accentHover: Color
    let accentSoft: Color
    let accentBorder: Color
    let accentInk: Color

    let canvas: Color
    let chrome: Color
    let panel: Color
    let panelSubtle: Color
    let panelHover: Color
    let well: Color

    let borderSubtle: Color
    let borderHairline: Color
    let borderStrong: Color

    let inkPrimary: Color
    let inkSecondary: Color
    let inkMuted: Color

    let emerald: Color
    let sky: Color
    let violet: Color
    let amber: Color
    let rose: Color

    let cardShadows: [Shadow]
    let floatShadows: [Shadow]

    static func make(dark: Bool, accent preset: StudioAccent) -> StudioTokens {
        let accent = preset.color(dark: dark)
        let accentInk: Color = (preset == .amber && dark) ? Color.hex("#0b0d12")! : .white
        if dark {
            return StudioTokens(
                dark: true,
                accent: accent,
                accentHover: accent.alpha(0.88),
                accentSoft: accent.alpha(0.14),
                accentBorder: accent.alpha(0.36),
                accentInk: accentInk,
                canvas: Color.hex("#0a0c10")!,
                chrome: Color.hex("#0e1117")!,
                panel: Color.hex("#131720")!,
                panelSubtle: Color.hex("#10141c")!,
                panelHover: Color.hex("#1a202c")!,
                well: Color.hex("#0c0f15")!,
                borderSubtle: Color.white.alpha(0.06),
                borderHairline: Color.white.alpha(0.09),
                borderStrong: Color.white.alpha(0.16),
                inkPrimary: Color.hex("#f1f5f9")!,
                inkSecondary: Color.hex("#94a3b8")!,
                inkMuted: Color.hex("#64748b")!,
                emerald: Color.hex("#10b981")!,
                sky: Color.hex("#38bdf8")!,
                violet: Color.hex("#a78bfa")!,
                amber: Color.hex("#f59e0b")!,
                rose: Color.hex("#f43f5e")!,
                cardShadows: [
                    Shadow(x: 0, y: 1, blur: 2, color: Color.black.alpha(0.38)),
                    Shadow(x: 0, y: 8, blur: 24, color: Color.black.alpha(0.20)),
                ],
                floatShadows: [
                    Shadow(x: 0, y: 2, blur: 6, color: Color.black.alpha(0.45)),
                    Shadow(x: 0, y: 14, blur: 36, color: Color.black.alpha(0.32)),
                ]
            )
        } else {
            return StudioTokens(
                dark: false,
                accent: accent,
                accentHover: accent.alpha(0.90),
                accentSoft: accent.alpha(0.10),
                accentBorder: accent.alpha(0.28),
                accentInk: .white,
                canvas: Color.hex("#f5f7fa")!,
                chrome: Color.hex("#eef1f6")!,
                panel: Color.hex("#ffffff")!,
                panelSubtle: Color.hex("#f8fafc")!,
                panelHover: Color.hex("#f1f5f9")!,
                well: Color.hex("#f1f4f9")!,
                borderSubtle: Color.hex("#0f172a")!.alpha(0.06),
                borderHairline: Color.hex("#0f172a")!.alpha(0.10),
                borderStrong: Color.hex("#0f172a")!.alpha(0.18),
                inkPrimary: Color.hex("#0f172a")!,
                inkSecondary: Color.hex("#475569")!,
                inkMuted: Color.hex("#64748b")!,
                emerald: Color.hex("#059669")!,
                sky: Color.hex("#0284c7")!,
                violet: Color.hex("#7c3aed")!,
                amber: Color.hex("#d97706")!,
                rose: Color.hex("#e11d48")!,
                cardShadows: [
                    Shadow(x: 0, y: 1, blur: 2, color: Color.hex("#0f172a")!.alpha(0.06)),
                    Shadow(x: 0, y: 6, blur: 18, color: Color.hex("#0f172a")!.alpha(0.04)),
                ],
                floatShadows: [
                    Shadow(x: 0, y: 2, blur: 6, color: Color.hex("#0f172a")!.alpha(0.08)),
                    Shadow(x: 0, y: 12, blur: 30, color: Color.hex("#0f172a")!.alpha(0.07)),
                ]
            )
        }
    }
}

internal func makeStudioKit(dark: Bool, accent preset: StudioAccent) -> (Kit, StudioTokens) {
    let t = StudioTokens.make(dark: dark, accent: preset)
    var k = Kit.fromPalette(
        PaletteSeed(bg: t.canvas, fg: t.inkPrimary, accent: t.accent),
        focus: .accent
    )
    k.c.page = t.canvas
    k.c.bgBase = t.canvas
    k.c.bgDeep = t.chrome
    k.c.layer01 = t.chrome
    k.c.layer02 = t.panel
    k.c.layer03 = dark ? Color.hex("#252d3d")! : Color.hex("#cbd5e1")!
    k.c.surfaceRaised = t.panel
    k.c.surfaceWeak = t.well
    k.c.surfaceHover = t.panelHover
    k.c.borderMuted = t.borderSubtle
    k.c.borderBase = t.borderHairline
    k.c.borderStrong = t.borderStrong
    k.c.bgAccent = t.accent
    k.c.textAccent = t.accent
    k.c.submitFg = t.accentInk
    k.c.submitIcon = t.accentInk
    k.c.bgContrast = t.accent
    k.c.bgIconButtonContrast = t.accent
    k.c.textContrast = t.accentInk
    k.c.iconContrast = t.accentInk
    return (k, t)
}

// MARK: - Typography Helpers

internal enum StudioFont {
    static let title = TextStyle(size: 14, weight: 700, lineHeight: 18)
    static let hero = TextStyle(size: 22, weight: 700, lineHeight: 28, letterSpacing: -0.3)
    static let sectionTitle = TextStyle(size: 13, weight: 650, lineHeight: 17)
    static let eyebrow = TextStyle(size: 10.5, weight: 650, lineHeight: 13, letterSpacing: 0.6)
    static let body = TextStyle(size: 13.5, weight: 420, lineHeight: 21)
    static let ui = TextStyle(size: 12.5, weight: 500, lineHeight: 16)
    static let uiMedium = TextStyle(size: 12.5, weight: 600, lineHeight: 16)
    static let small = TextStyle(size: 11.5, weight: 450, lineHeight: 15)
    static let micro = TextStyle(size: 10.5, weight: 500, lineHeight: 13)
    static let mono = TextStyle(size: 11.5, weight: 550, lineHeight: 15).mono()
    static let monoSmall = TextStyle(size: 10.5, weight: 550, lineHeight: 14).mono()
    static let monoMetric = TextStyle(size: 21, weight: 700, lineHeight: 25).mono()
    static let monoStat = TextStyle(size: 13.5, weight: 700, lineHeight: 17).mono()
    static let codeBlock = TextStyle(size: 11.5, weight: 450, lineHeight: 18).mono()
}

// MARK: - Reusable Precision Surfaces & Controls

internal func studioCard(
    _ t: StudioTokens,
    key: String? = nil,
    padding: Float = 16,
    radius: Float = 12,
    borderColor: Color? = nil,
    _ content: QEl
) -> QEl {
    var box: QEl = col()
        .wFull()
        .p(padding)
        .rounded(radius)
        .bg(t.panel)
        .border(1, borderColor ?? t.borderHairline)
        .shadows(t.cardShadows)
        .child(content)
    if let key { box = box.key(key) }
    return box
}

internal func studioEyebrow(_ t: StudioTokens, _ label: String) -> QEl {
    text(label.uppercased())
        .font(StudioFont.eyebrow)
        .color(t.inkMuted)
        .singleLine()
}

internal func studioPillBadge(
    _ label: String,
    fg: Color,
    bg: Color,
    border: Color? = nil,
    dot: Color? = nil
) -> QEl {
    var r: QEl = row()
        .h(22)
        .px(8)
        .gap(5)
        .itemsCenter()
        .pill()
        .bg(bg)
    if let border {
        r = r.border(1, border)
    }
    if let dot {
        r = r.child(el().size(6, 6).pill().bg(dot))
    }
    return r.child(text(label).font(StudioFont.micro).color(fg).noWrap())
}

internal func studioPrimaryButton(
    _ t: StudioTokens,
    key: String,
    label: String,
    iconSvg: SVGIcon? = nil,
    fill: Color? = nil,
    fg: Color? = nil,
    height: Float = 32,
    px: Float = 12,
    disabled: Bool = false,
    onClick: @escaping (inout QwenUIState, inout Tx) -> Void
) -> QEl {
    let baseFill = fill ?? t.accent
    let ink = fg ?? t.accentInk
    var inner: QEl = row().gap(6).itemsCenter()
    if let iconSvg {
        inner = inner.child(icon(iconSvg, size: 13.5).color(ink).a11yHidden())
    }
    inner = inner.child(text(label).font(TextStyle(size: 12.5, weight: 650, lineHeight: 16)).color(ink).noWrap())

    let btn: QEl = row()
        .key(key)
        .role(.button)
        .label(label)
        .h(height)
        .px(px)
        .center()
        .rounded(8)
        .bg(baseFill)
        .border(1, Color.white.alpha(t.dark ? 0.14 : 0.10))
        .shadow(Shadow(x: 0, y: 1, blur: 3, color: baseFill.alpha(0.32)))
        .child(inner)
    if disabled {
        return btn.opacity(0.45).disabled()
    }
    return btn
        .hover(baseFill.alpha(0.86))
        .pressScale(0.97)
        .focusRing(t.accent, offset: 2)
        .onClick(onClick)
}

internal func studioSecondaryButton(
    _ t: StudioTokens,
    key: String,
    label: String,
    iconSvg: SVGIcon? = nil,
    iconColor: Color? = nil,
    active: Bool = false,
    height: Float = 30,
    px: Float = 10,
    onClick: @escaping (inout QwenUIState, inout Tx) -> Void
) -> QEl {
    let fill = active ? t.accentSoft : t.panel
    let bdr = active ? t.accentBorder : t.borderHairline
    let fg = active ? t.accent : t.inkPrimary
    let ic = iconColor ?? (active ? t.accent : t.inkSecondary)

    var inner: QEl = row().gap(6).itemsCenter()
    if let iconSvg {
        inner = inner.child(icon(iconSvg, size: 13.5).color(ic).a11yHidden())
    }
    inner = inner.child(text(label).font(StudioFont.ui).color(fg).noWrap())

    return row()
        .key(key)
        .role(.button)
        .label(label)
        .h(height)
        .px(px)
        .center()
        .rounded(8)
        .bg(fill)
        .border(1, bdr)
        .hover(active ? t.accentSoft : t.panelHover)
        .pressScale(0.97)
        .focusRing(t.accent, offset: 1)
        .onClick(onClick)
        .child(inner)
}

internal func studioGhostChip(
    _ t: StudioTokens,
    key: String,
    label: String,
    iconSvg: SVGIcon? = nil,
    tint: Color? = nil,
    active: Bool = false,
    onClick: @escaping (inout QwenUIState, inout Tx) -> Void
) -> QEl {
    let colTint = tint ?? t.accent
    let bg = active ? colTint.alpha(t.dark ? 0.16 : 0.12) : t.well
    let bdr = active ? colTint.alpha(0.38) : t.borderSubtle
    let fg = active ? colTint : t.inkSecondary

    var inner: QEl = row().gap(5).itemsCenter()
    if let iconSvg {
        inner = inner.child(icon(iconSvg, size: 12).color(fg).a11yHidden())
    }
    inner = inner.child(text(label).font(TextStyle(size: 11.5, weight: 600, lineHeight: 14)).color(fg).noWrap())

    return row()
        .key(key)
        .role(.button)
        .label(label)
        .h(26)
        .px(9)
        .center()
        .pill()
        .bg(bg)
        .border(1, bdr)
        .hover(active ? colTint.alpha(0.22) : t.panelHover)
        .pressScale(0.97)
        .focusRing(t.accent, offset: 1)
        .onClick(onClick)
        .child(inner)
}

internal func studioIconButton(
    _ t: StudioTokens,
    key: String,
    svg: SVGIcon,
    label: String,
    active: Bool = false,
    size: Float = 30,
    onClick: @escaping (inout QwenUIState, inout Tx) -> Void
) -> QEl {
    let bg = active ? t.accentSoft : Color.transparent
    let bdr = active ? t.accentBorder : t.borderSubtle
    let ic = active ? t.accent : t.inkSecondary
    return row()
        .key(key)
        .role(.button)
        .label(label)
        .help(label)
        .square(size)
        .center()
        .rounded(8)
        .bg(bg)
        .border(1, bdr)
        .hover(active ? t.accentSoft : t.panelHover)
        .pressScale(0.95)
        .focusRing(t.accent, offset: 1)
        .onClick(onClick)
        .child(icon(svg, size: 14.5).color(ic).a11yHidden())
}

internal func studioStatWell(_ t: StudioTokens, label: String, value: String, valueColor: Color? = nil) -> QEl {
    col()
        .grow(1)
        .minW(0)
        .px(9)
        .py(7)
        .rounded(8)
        .bg(t.well)
        .border(1, t.borderSubtle)
        .gap(2)
        .child(text(label).font(StudioFont.eyebrow).color(t.inkMuted).singleLine().ellipsis())
        .child(text(value).font(StudioFont.monoStat).color(valueColor ?? t.inkPrimary).singleLine().ellipsis())
}

internal func studioHairline(_ t: StudioTokens) -> QEl {
    el().wFull().h(1).bg(t.borderSubtle)
}
