# GrainVision Studio — Design System

## Design Philosophy
**Scientific Editorial Minimalism.** Inspired by archival botanical catalogues, peer-reviewed agricultural journals, and laboratory inspection instruments. Hierarchy comes from typography, composition, generous rules, and authentic specimen photography — never gradients, glassmorphism, neon accents, glowing buttons, or decorative AI iconography.

## Approved Colour Tokens

| Token | Name | Light Mode | Dark Mode | Usage |
|---|---|---|---|---|
| Primary | Forest Green | `#193C30` | `#A9B69A` | Primary actions, active indicators, wordmark, chart primary series |
| Background | Parchment | `#F5F1E5` | `#111613` | Global page canvas |
| Secondary | Natural Sage | `#A9B69A` | `#8DA080` | Secondary chart series, muted fills |
| Accent | Harvest Gold | `#B49A68` | `#C9B07E` | Editorial accent rules, chart highlights, focus rings |
| Text | Charcoal | `#202822` | `#EDE8DC` | Primary reading text |
| Surface | Pure White | `#FFFFFF` | `#18201B` | Panels, tables, dialogs |

Dark appearance uses deliberately tuned charcoal and deep forest surfaces (`#111613`, `#18201B`, `#141C17`) rather than automatic colour inversion. The user's preference persists in `localStorage` under `grainvision-theme`.

## Typography (Self-Hosted via `@fontsource`)
- **Editorial headings:** `Fraunces` (400, 500, 600) — high-contrast optical serif
- **Interface & body:** `Manrope` (400, 500, 600, 700) — clean humanist sans
- **Scientific values & metadata:** `IBM Plex Mono` (400, 500, 600) with `tabular-nums`

## Anti-Generic Guardrails
- No horizontal sidebars or nested SaaS dashboard cards
- Exactly six top-level navigation destinations (`Home`, `Identify`, `Batch`, `Rice Atlas`, `Research`, `History`)
- Restraint in border radius (`2px–4px`) and elevation (`shadow-xs` / `shadow-sm`)
- Status indicators use crisp rectangular labels with muted high-contrast tones
- Respects `prefers-reduced-motion: reduce` and provides visible `focus-visible` outlines
