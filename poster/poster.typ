// CARLoS Poster — 48in x 48in (4ft x 4ft) for VAS @ IROS 2026
// Compile: typst compile poster.typ

#set page(
  width: 48in,
  height: 48in,
  margin: (x: 1.2in, y: 1.0in),
  fill: white,
)

#set text(font: "IBM Plex Sans", size: 28pt)
#set par(justify: true, leading: 0.7em)

// ── Color definitions ──
#let accent    = rgb("#2c3e50")
#let blue      = rgb("#3498db")
#let green     = rgb("#2ecc71")
#let red       = rgb("#e74c3c")
#let orange    = rgb("#e67e22")
#let purple    = rgb("#9b59b6")
#let lightgray = rgb("#f5f6fa")
#let midgray   = rgb("#bdc3c7")

// ── Helper: section header ──
#let section(title, color: accent) = {
  v(0.3in)
  block(width: 100%, inset: (x: 0.2in, y: 0.15in), fill: color.lighten(85%), radius: 8pt)[
    #text(size: 36pt, weight: "bold", fill: color)[#title]
  ]
  v(0.15in)
}

// ── Helper: key metric box ──
#let metric-box(value, label, color: accent) = {
  box(
    width: 100%,
    inset: 0.2in,
    radius: 10pt,
    fill: color.lighten(90%),
    stroke: 1pt + color.lighten(50%),
  )[
    #align(center)[
      #text(size: 52pt, weight: "bold", fill: color)[#value] \
      #text(size: 22pt, fill: color.darken(20%))[#label]
    ]
  ]
}

// ════════════════════════════════════════════════════════════════
//  TITLE BAR
// ════════════════════════════════════════════════════════════════

#block(width: 100%, inset: (x: 0.3in, y: 0.4in), fill: accent, radius: 12pt)[
  #text(size: 64pt, weight: "bold", fill: white)[
    Boundary-Aware Curriculum Learning for Autonomous Driving: \
    LLM-Guided Training That Shrinks Failure Without Forgetting
  ]
  #v(0.25in)
  // TODO: Replace with your actual names and affiliations
  #text(size: 32pt, fill: white.darken(10%))[
    Author One#super[1], Author Two#super[1], Author Three#super[2]
    #h(1fr)
    #text(size: 28pt)[VAS Workshop — IROS 2026]
  ]
  #v(0.1in)
  #text(size: 26pt, fill: white.darken(25%))[
    #super[1]Affiliation One
    #h(0.4in)
    #super[2]Affiliation Two
  ]
]

#v(0.3in)

// ════════════════════════════════════════════════════════════════
//  MAIN CONTENT — 3-column layout
// ════════════════════════════════════════════════════════════════

#grid(
  columns: (1fr, 1fr, 1fr),
  column-gutter: 0.5in,

  // ──────────── COLUMN 1 ────────────
  [
    #section("Motivation", color: blue)

    Training autonomous driving agents with reinforcement learning faces a
    fundamental tension: *pushing into harder scenarios risks catastrophic
    forgetting of previously mastered skills.*

    Curriculum learning addresses this by structuring training progression,
    but designing effective curricula requires understanding the agent's
    precise *capability boundary* — the surface in scenario space where
    the agent transitions from reliable success to failure.

    #v(0.15in)
    #block(inset: 0.25in, radius: 8pt, fill: blue.lighten(92%), stroke: 1pt + blue.lighten(60%))[
      #text(weight: "bold", fill: blue)[Key Question:] Can we use
      boundary analysis to design curricula that *provably contract
      the failure region* while *preserving the pass region*?
    ]

    #section("Approach", color: orange)

    We propose a closed-loop pipeline combining three components:

    #v(0.1in)
    *1. SEMBAS Boundary Scanning* — Evaluates the agent across a 3D
    scenario space (lane width, obstacle count, speed) using adaptive
    sampling + bisection to efficiently locate the pass/fail boundary
    surface.

    *2. LLM-Guided Curriculum Design* — Feeds boundary analysis to a
    large language model that designs targeted training curricula. Uses
    three strategy directives per iteration to generate diverse candidates:
    #v(0.08in)
    #grid(columns: (1fr, 1fr, 1fr), column-gutter: 0.15in,
      box(inset: 0.12in, radius: 6pt, fill: red.lighten(90%), stroke: 1pt + red.lighten(60%))[
        #text(size: 22pt, weight: "bold", fill: red)[Aggressive] \
        #text(size: 20pt)[Push hard into failure zone]
      ],
      box(inset: 0.12in, radius: 6pt, fill: blue.lighten(90%), stroke: 1pt + blue.lighten(60%))[
        #text(size: 22pt, weight: "bold", fill: blue)[Conservative] \
        #text(size: 20pt)[Consolidate near boundary]
      ],
      box(inset: 0.12in, radius: 6pt, fill: purple.lighten(90%), stroke: 1pt + purple.lighten(60%))[
        #text(size: 22pt, weight: "bold", fill: purple)[Exploratory] \
        #text(size: 20pt)[Test unusual combinations]
      ],
    )

    *3. Multi-Candidate Selection* — Screens all candidates with short
    training runs, then applies advance/conditional/eliminate rules:
    #v(0.08in)
    #table(
      columns: (auto, 1fr),
      stroke: none,
      row-gutter: 0.08in,
      [#text(weight: "bold", fill: green)[ADVANCE]], [Best candidate always proceeds to full training],
      [#text(weight: "bold", fill: orange)[CONDITIONAL]], [2nd place advances if within 2 mph of best],
      [#text(weight: "bold", fill: red)[ELIMINATE]], [Remaining candidates discarded],
    )

    #section("Pipeline Architecture", color: purple)
    #align(center)[
      #image("architecture.png", width: 100%)
    ]
    #v(0.1in)
    #text(size: 22pt, fill: luma(100))[
      Each iteration: 3 LLM calls #sym.arrow.r 3 screening runs (100K steps)
      #sym.arrow.r selection #sym.arrow.r full training for winner(s)
      #sym.arrow.r boundary re-scan #sym.arrow.r repeat until convergence.
    ]
  ],

  // ──────────── COLUMN 2 ────────────
  [
    #section("Scenario Space & SEMBAS", color: green)

    The CARLoS simulator provides a continuous 3D scenario space:

    #v(0.1in)
    #grid(columns: (1fr, 1fr, 1fr), column-gutter: 0.2in,
      metric-box("10-14 ft", "Lane Width", color: blue),
      metric-box("4-10", "Obstacles", color: orange),
      metric-box("10-75", "Speed (mph)", color: red),
    )
    #v(0.15in)

    The agent observes 13 dimensions (12 normalized sensor rays + speed)
    and controls steering and throttle/brake. SEMBAS uses Latin hypercube
    sampling, bisection search, and boundary walks to efficiently map the
    pass/fail boundary with ~220 queries.

    #section("Boundary Evolution", color: accent)
    #align(center)[
      #image("boundary_evolution.png", width: 100%)
    ]
    #v(0.08in)
    #text(size: 24pt)[
      *3D boundary surface across training stages.* Orange markers show
      the discovered boundary; green/red show pass/fail regions.
      The boundary pushes upward (higher speeds) across iterations while
      pass coverage at lower speeds is maintained.
    ]

    #section("Failure Contraction at Speed Slices", color: red)
    #align(center)[
      #image("boundary_heatmaps.png", width: 100%)
    ]
    #v(0.08in)
    #text(size: 24pt)[
      *Fixed-speed cross-sections* of the scenario space at 25, 35, and
      45 mph. Rows show increasing speed; columns show training
      progression. At each speed, the green (pass) region expands while
      red (fail) contracts — demonstrating targeted improvement without
      regression.
    ]
  ],

  // ──────────── COLUMN 3 ────────────
  [
    #section("Key Result: Constructive Improvement", color: green)

    #align(center)[
      #image("pass_preservation.png", width: 100%)
    ]
    #v(0.1in)
    #block(inset: 0.25in, radius: 8pt, fill: green.lighten(92%), stroke: 2pt + green.lighten(50%))[
      #text(size: 26pt, weight: "bold", fill: green.darken(20%))[
        Core Finding:
      ] #text(size: 26pt)[
        Low-speed pass counts remain stable across iterations (left),
        while high-speed failure counts decrease (right). Training is
        *monotonically constructive* — the failure region shrinks
        without the pass region regressing.
      ]
    ]

    #section("Quantitative Results", color: blue)

    #align(center)[
      #image("volume_metrics.png", width: 100%)
    ]

    #v(0.15in)
    #grid(columns: (1fr, 1fr), column-gutter: 0.3in,
      metric-box("48.7 mph", "Best Speed Ceiling", color: green),
      metric-box("50.4%", "Best Pass Rate", color: blue),
    )

    #v(0.2in)
    // Results summary table
    #block(inset: 0.2in, radius: 8pt, fill: lightgray)[
      #table(
        columns: (1fr, auto, auto, auto),
        stroke: 0.5pt + midgray,
        inset: 0.15in,
        align: (left, center, center, center),
        table.header(
          [*Model*], [*Speed Ceiling*], [*Pass Rate*], [*Boundary Pts*],
        ),
        [ExpG (Baseline)], [47.6 mph], [45.5%], [35],
        [ExpH (Curriculum)], [*48.7 mph*], [49.6%], [35],
        [ExpJ (Conservative)], [44.9 mph], [41.1%], [35],
        [ExpK (Framestack)], [48.3 mph], [*50.4%*], [35],
      )
    ]

    #section("Conclusions & Future Work", color: accent)

    - *Boundary-aware curriculum learning* via LLM-guided design
      produces targeted improvements that shrink failure regions
      without catastrophic forgetting.

    - *Multi-candidate selection* with screening prevents wasting
      full training budgets on poor curricula.

    - *SEMBAS boundary scanning* provides efficient, interpretable
      evaluation of agent capabilities in continuous scenario spaces.

    #v(0.15in)
    *Future work:*
    - Scale to higher-dimensional scenario spaces (weather, traffic density)
    - Formal guarantees on pass region preservation via constrained optimization
    - Transfer to real-world deployment with sim-to-real boundary mapping

    #v(0.3in)
    #block(inset: 0.2in, radius: 8pt, fill: accent.lighten(93%), stroke: 1pt + accent.lighten(60%))[
      #text(size: 24pt)[
        *Code & Data:* #text(fill: blue)[github.com/your-repo/carlos-pipeline] \
        *Contact:* #text(fill: blue)[your-email\@university.edu]
      ]
    ]
  ],
)
