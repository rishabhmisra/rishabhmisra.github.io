---
name: "Executive Editorial Authority (rishabhmisra.github.io)"
version: "1.0.0"
colorScheme: "light"
colors:
  canvas: "#FAF9F6"
  surface: "#FFFFFF"
  subtle: "#F3F1EC"
  subtleHover: "#EAE6DF"
  codeSurface: "#0F172A"
  inkPrimary: "#0F172A"
  inkProse: "#1E293B"
  inkSecondary: "#475569"
  inkTertiary: "#64748B"
  brandAccent: "#C2410C"
  brandAccentHover: "#9A3412"
  brandAccentSoft: "#FFF4ED"
  borderHairline: "rgba(15, 23, 42, 0.09)"
  borderSubtle: "rgba(15, 23, 42, 0.14)"
  borderStrong: "rgba(15, 23, 42, 0.28)"
typography:
  sans: "'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif"
  display: "'Oswald', 'Arial Narrow', 'Helvetica Neue', sans-serif"
  mono: "'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace"
  numericVariant: "tabular-nums"
  scale:
    display: "clamp(2.2rem, 1.65rem + 2.2vw, 3.35rem)"
    h1: "clamp(1.85rem, 1.45rem + 1.6vw, 2.6rem)"
    h2: "clamp(1.375rem, 1.15rem + 0.9vw, 1.8rem)"
    h3: "clamp(1.125rem, 1.04rem + 0.35vw, 1.3rem)"
    bodyLg: "clamp(1rem, 0.96rem + 0.2vw, 1.11rem)"
    body: "1rem"
    sm: "0.9375rem"
    xs: "0.8125rem"
layoutTokens:
  containerMax: "71rem"
  containerPaddingInline: "clamp(1rem, 3vw, 2rem)"
  proseMax: "71rem"
  breakpoints:
    mobile: "640px"
    tablet: "920px"
    navCollapse: "1020px"
shapes:
  xs: "4px"
  sm: "6px"
  md: "10px"
  lg: "14px"
  pill: "999px"
motion:
  easing: "cubic-bezier(0.22, 1, 0.36, 1)"
  viewTransitionDuration: "140ms"
  hoverDuration: "160ms"
---

# DESIGN.md - Rishabh Misra (`rishabhmisra.github.io`)

Machine- and human-readable design system specification (`styles.refero.design` / Google Stitch 8-section format) for **rishabhmisra.github.io**. Any AI coding agent modifying HTML, Liquid templates, CSS/SCSS, interactive labs, or Open Graph cards in this repository MUST read and obey these tokens and guardrails before writing code.

## 1. Overview

- **Aesthetic Direction:** *Executive Editorial Authority* - a tactile, print-inspired technical broadsheet built for Principal/Staff engineers, VPs of Engineering, founders, conference organizers, and academic researchers.
- **Core Philosophy:** Hierarchy comes from fluid typography, structured whitespace, and `1px` hairline divisions rather than gradients, glows, badges, or decorative SaaS chrome.

## 2. Colors

- **Warm Bone Canvas (`--bg-canvas: #FAF9F6`) & Pure White Surfaces (`--bg-surface: #FFFFFF`):** Cards, tables, and callouts sit cleanly on `#FFFFFF` against `#FAF9F6`, separated by `--border-subtle` (`rgba(15, 23, 42, 0.14)`).
- **Single Semantic Accent (`--brand-accent: #C2410C`):** Burnt terracotta is reserved strictly for interactive affordances (links, active tab indicators, button hover states, and subtle reading progress). Never introduce secondary rainbow accents, neon badges, or background gradients.
- **Technical Diagrams Inside Labs & Articles:** Embedded SVG schematics and `matplotlib` plots always use a pure `#FFFFFF` canvas with crisp `#000000` / `#111111` ink borders and arrows.

## 3. Typography

- **Primary Sans (`--font-sans: Inter`):** Used for all page headings (`h1`-`h6`), body prose, buttons, navigation links, tables, and form controls.
- **Condensed Display (`--font-display: Oswald`, weights `600` & `700` only):** Reserved strictly for the `.site-name` / `.footer-wordmark` identity lockup and large numeric KPI figures (`.stat-number`). Never use `Oswald` for long headings or body text.
- **Monospace (`--font-mono: JetBrains Mono`):** Reserved strictly for literal code blocks, CLI commands, BibTeX, and tensor/ID literals.
- **Readability & Zoom Safety:** Every fluid `clamp()` token keeps `max <= 2.5 * min` (WCAG 1.4.4 200% zoom). Apply `font-variant-numeric: tabular-nums` to all metrics, dates, read-times, and numeric table columns. Use `text-wrap: balance` on standalone headings (never inside bordered boxes where it leaves trailing voids) and `text-wrap: pretty` on long-form paragraphs.

## 4. Layout

- **Shared Page Container (`.container`, `max-inline-size: 71rem`):** Subpage heroes (`.hero-split.hero-page`), blog articles (`.post-article`, `.page-prose-shell`, `.post-comments-shell`), interactive labs, callouts, and card grids must all span the **full `71rem` container width** from left masthead edge to right masthead edge. Do not add narrow `44rem` or `62ch-68ch` width caps that pinch blog posts narrower than labs and regular pages; keep figure heights bounded (`object-fit: contain`) inside flush full-width `#FFFFFF` frames so wide `71rem` articles never balloon vertically.
- **Symmetric Card Grids (Zero Trailing Orphans):** Multi-card grids must fill balanced rows (`2x2`, `3x2`, `4-up`) using CSS `subgrid` for equalized headers/footers. Never leave awkward `3+2+1` or `3+1` orphan cards on desktop.
- **Mobile Viewport Proportion (`<= 640px`):** Keep headlines, credential tables, and action buttons compact so primary value propositions and CTAs remain visible above the fold on a `390x844` mobile screen without horizontal overflow.

## 5. Elevation & Depth

- **Cascade Layers:** All styles in `style.scss` live inside `@layer reset, tokens, base, layout, components, utilities;`. Never use `!important` outside `[hidden]` utilities.
- **Minimal Borders:** Prefer `1px solid var(--border-hairline)` dividers over drop shadows. Never nest bordered boxes inside bordered boxes, and never add colored left accent stripes to cards (only prose `blockquote` uses a neutral `2px` inline-start rule).

## 6. Shapes

- **`--radius-sm` (`6px`) & `--radius-md` (`10px`):** Primary radii for buttons, code blocks, figures, and editorial cards.
- **`--radius-pill` (`999px`):** Reserved for `.nav-cta`, mobile menu triggers, and interactive filter chips (`.topic-chip`, `.labs-filter-pill`, `.tdc-pills a`).

## 7. Components

- **Buttons:** At most **one** filled `.btn-solid` primary CTA per component/hero cluster; pair secondary actions with `.btn-outline` or inline arrow links (`→` internal, `↗` external).
- **Navigation & View Transitions:** `.wrapper-masthead` stays pinned via `view-transition-name: site-masthead` during `140ms` cross-document transitions. Long-form blog articles include a zero-JS `2px` compositor scroll progress hairline (`animation-timeline: scroll(root block)`).
- **Disclosures & Code Copy:** Use native non-exclusive `<details>` (never placing headings inside `<summary>`) for collapsible outlines, BibTeX drawers, and FAQs. Code blocks expose a keyboard- and hover-accessible `Copy` button with a sibling `role="status"` live region.
- **Open Graph Cards (`1200x630`):** Every primary route and interactive lab ships a bespoke `1200x630` PNG card in `images/og/` obeying `deslop-ui` and Princeton ZLab `figure-guide` - flat `#FFFFFF` (for diagrams/tables) or `#FAF9F6` (for editorial/book/portrait pages) with **zero** graph-paper grid washes, **zero** eyebrow dot-pills, **zero** `word · word` chains, **zero** 3-box KPI rows, **zero** nested card borders, and `>= 18-22px` labels inside monochrome `MAE` `booktabs` tables or `#000000`-ink ZLab schematics so thumbnails stay legible at `450px` social feed width.

## 8. Do's and Don'ts

- **DO** run `local-website-preview` (`http://localhost:4000/`) and visually inspect both desktop (`1280x800`) and mobile (`390x844`) in Chrome before committing any UI, template, or SCSS change.
- **DO** use standard ASCII hyphens (`-` for ranges, ` - ` for clause breaks) across all HTML, Markdown, SVG labels, and JSON-LD.
- **DON'T** emit Unicode em-dashes (`U+2014`), en-dashes (`U+2013`), HTML m-dash/n-dash entities, sparkle icons, decorative emojis, gradients, pulsing dots, or `ALL-CAPS` eyebrow clutter.
- **DON'T** move or delete Google Scholar-indexed root PDFs (`Sculpting_Data_for_ML.pdf`), and keep `AggregateRating` JSON-LD scoped strictly to `/collaborate/` and `/reviews/`.
