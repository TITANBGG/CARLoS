// CARLoS Poster — 48in × 36in landscape for FY27 Fall Research Symposium 2026
// Compile: typst compile poster.typ

#set page(
  width: 48in,
  height: 36in,
  margin: 0in,
  fill: rgb("#e8ecf0"),
)

#set text(font: "IBM Plex Sans", size: 26pt)
#set par(justify: true, leading: 0.52em)

// ── ERAU Brand Colors ──
#let erau-blue    = rgb("#03539E")
#let erau-yellow  = rgb("#FFCB06")
#let erau-navy    = rgb("#1C2B57")
#let erau-light   = rgb("#01B2E3")

// ── Functional palette ──
#let green     = rgb("#27ae60")
#let red       = rgb("#c0392b")
#let lightgray = rgb("#f5f7fa")

// ── Section header — solid blue bar with white text ──
#let section(title) = {
  v(0.08in)
  block(width: 100%, inset: (x: 0.2in, y: 0.1in), radius: 4pt,
    fill: erau-blue)[
    #text(size: 30pt, weight: "bold", fill: white)[#title]
  ]
  v(0.05in)
}

// ── Metric box ──
#let metric-box(value, label, color: erau-blue) = {
  box(
    width: 100%,
    inset: (x: 0.08in, y: 0.08in),
    radius: 8pt,
    fill: color.lighten(92%),
    stroke: 1.5pt + color.lighten(50%),
  )[
    #align(center)[
      #text(size: 34pt, weight: "bold", fill: color)[#value] \
      #text(size: 16pt, fill: color.darken(15%))[#label]
    ]
  ]
}

// ════════════════════════════════════════════════════════════════
//  TITLE BAR — full bleed
// ════════════════════════════════════════════════════════════════

#block(width: 100%, inset: (x: 0.8in, top: 0.25in, bottom: 0.15in),
  fill: erau-blue, radius: 0pt)[
  #box(width: 100%, height: 3pt, fill: erau-yellow)
  #v(0.1in)

  #grid(columns: (4.5in, 1fr, 4.5in), column-gutter: 0.4in,
    align: (left + horizon, center + horizon, right + horizon),
    image("FICS-Logo.png", height: 3in),
    [
      #text(size: 56pt, weight: "bold", fill: white)[
        Scenario-Based Validation for Trustworthy Continual Learning
      ]
      #v(0.02in)
      #text(size: 40pt, fill: white.darken(5%))[
        Separating Learning from Forgetting in Reinforcement Learning Driving Agents
      ]
      #v(0.08in)
      #text(size: 28pt, fill: white)[
        Carmen DiMario, M. Ilhan Akbas, Ph.D.
      ]
      #v(0.04in)
      #text(size: 22pt, fill: white.darken(10%))[
        Embry-Riddle Aeronautical University, Daytona Beach, FL
      ]
      #v(0.03in)
      #text(size: 20pt, weight: "bold", fill: erau-yellow)[
        FY27 Fall Research Symposium 2026
      ]
    ],
    image("ERAUTitle.png", width: 100%),
  )

  #v(0.06in)
  #box(width: 100%, height: 3pt, fill: erau-yellow)
]

// ════════════════════════════════════════════════════════════════
//  MAIN CONTENT — 3 even columns
// ════════════════════════════════════════════════════════════════

#pad(x: 0.8in, top: 0.12in, bottom: 1.9in)[
  #grid(
    columns: (1fr, 1fr, 1fr),
    column-gutter: 0.4in,

    // ──────────── COLUMN 1 ────────────
    [
      #section("Motivation")

      Training autonomous driving agents with reinforcement
      learning faces a fundamental challenge: *pushing into
      harder scenarios risks catastrophic forgetting of
      previously mastered skills.* Curriculum learning can
      structure training progression, but requires understanding
      the agent's *capability boundary*, the surface in scenario
      space separating reliable success from failure.

      #v(0.03in)
      #block(width: 100%, inset: 0.15in, radius: 8pt, fill: white,
        stroke: 2pt + erau-blue.lighten(50%))[
        #text(weight: "bold", fill: erau-blue)[Key Question:] Can
        performance-boundary tracking serve as a *training
        diagnostic* that detects capability erosion before it
        becomes catastrophic?
      ]

      #section("Approach")

      A validation-driven pipeline combining boundary analysis
      with checkpoint diagnostics:

      #v(0.03in)
      *1. SEMBAS Boundary Scanning:* Maps the 3D pass/fail
      boundary via adaptive sampling and bisection search.

      *2. Boundary-Informed Curriculum:* Two-stage training
      (hard focus + broadening) targeting failure regions.

      *3. L2 Weight Anchoring:* Constrains policy drift via
      $cal(L)_"total" = cal(L)_"PPO" + lambda ||theta - theta_"base"||^2$

      *4. Checkpoint Analysis:* 36 checkpoints #sym.times 2 seeds
      to detect overfitting and guide selection.

      #section("Pipeline Architecture")

      #align(center)[
        #image("architecture.png", width: 100%)
      ]

      #section("Evaluation Grid")

      *1,050 deterministic scenarios* spanning 5 lane widths
      #sym.times 7 obstacle counts #sym.times 30 speed steps.
      Agent observes 13D state (12 sensor rays + speed) and
      outputs 2D actions (steer + throttle). Policy: PPO with
      128#sym.times#h(0pt)128 MLP, trained entirely on CPU.

      #section("L2 Weight Anchoring")

      #block(width: 100%, inset: 0.12in, radius: 6pt, fill: white,
        stroke: 1.5pt + luma(200))[
        #text(size: 24pt)[
          *AnchoredPPO:*
          $cal(L)_"total" = cal(L)_"PPO" + lambda ||theta - theta_"baseline"||^2$
          \ $lambda in {0.1, 0.5, 1.0, 5.0}$, *$lambda = 0.5$*
          prevents forgetting without blocking new learning.
        ]
      ]

      #section("Checkpoint Validation")

      Every 10K–50K training steps, the full 1,050-scenario
      grid is evaluated on both training and held-out layouts.
      This periodic validation detects train-val divergence
      as early as 70K steps, providing an *early warning*
      before catastrophic forgetting sets in.

      #section("Conclusions & Future Work")

      - *L2 weight anchoring* reduces outcome variance by
        *10#sym.times*, turning curriculum training from a
        gamble into a reliable method.

      - *Layout memorization* inflates performance by up to
        10.5pp, so held-out validation is essential.

      - *SEMBAS boundary scanning* maps the exact failure
        surface for principled curriculum design.

      - *Train-val divergence* detectable by 70K steps
        as an *early warning* signal.
    ],

    // ──────────── COLUMN 2 ────────────
    [
      #section("Key Finding: Layout Memorization")

      #align(center)[
        #image("train_val_gap.png", width: 82%)
      ]
      #v(0.03in)
      #text(size: 22pt)[
        Deterministic obstacle seeding causes the agent to memorize
        *specific layouts*, and the train–validation gap reaches
        *10.5pp*. Held-out validation seeds are essential.
      ]

      #section("CARLoS Simulator")

      #block(width: 100%, inset: 0.15in, radius: 8pt, fill: white,
        stroke: 1.5pt + erau-blue.lighten(50%))[
        #image("carlos_screenshot.png", width: 100%)
        #v(0.06in)
        #text(size: 22pt)[
          *Lightweight 2D simulator* with parameterized lane geometry,
          obstacle placement, and 12-ray sensors. 1,050 scenarios
          on a single CPU.
        ]
      ]

      #section("Capability Evolution")

      #align(center)[
        #image("capability_evolution.png", width: 75%)
      ]

    ],

    // ──────────── COLUMN 3 ────────────
    [
      #section("Speed Change Heatmaps")

      #align(center)[
        #image("heatmap_speed_change.png", width: 90%)
      ]
      #v(0.03in)
      #text(size: 23pt)[
        *Max passing speed* per lane/obstacle configuration,
        before and after anchored curriculum training.
        Gains concentrated at the failure boundary while
        preserving easy configs.
      ]

      #section("Replication: n=5 Independent Runs")

      #align(center)[
        #image("replication_variance.png", width: 80%)
      ]
      #v(0.03in)
      #text(size: 23pt)[
        Five independent runs with different seeds.
        *Anchored:* 26.9 ± 0.5%, tight clustering.
        *From-scratch:* 16.2 ± 4.8%, *10#sym.times more variance.*
      ]

      #section("Quantitative Summary")

      #v(0.03in)
      #grid(columns: (1fr, 1fr, 1fr), column-gutter: 0.08in, row-gutter: 0.08in,
        metric-box("26.9%", "Pass Rate (n=5)", color: green),
        metric-box("±0.5pp", "Anchored σ", color: erau-blue),
        metric-box("+52", "Δ Speed (mph)", color: green),
        metric-box("10×", "Var. Reduction", color: erau-navy),
        metric-box("16.2%", "From-Scratch", color: red),
        metric-box("±4.8pp", "Scratch σ", color: red),
      )

    ],
  )
]

// ════════════════════════════════════════════════════════════════
//  FOOTER — pinned to bottom
// ════════════════════════════════════════════════════════════════

#place(bottom + left,
  block(width: 100%, inset: (x: 0.8in, top: 0.2in, bottom: 0.3in),
    radius: 0pt, fill: erau-blue, stroke: none)[
    #box(width: 100%, height: 5pt, fill: erau-yellow)
    #v(0.08in)
    #grid(columns: (1fr, 1fr, 1fr, 1.3in), column-gutter: 0.3in,
      align: (left + horizon, center + horizon, right + horizon, right + horizon),
      text(size: 24pt, fill: white)[
        *Embry-Riddle Aeronautical University* \
        Department of Electrical Engineering and Computer Science \
        Daytona Beach, FL
      ],
      text(size: 24pt, fill: erau-yellow)[
        #align(center)[
          *FY27 Fall Research Symposium 2026* \
          Embry-Riddle Aeronautical University
        ]
      ],
      [
        #align(right)[
          #text(size: 26pt, weight: "bold", fill: erau-yellow)[Want to join our research group?]
          #v(0.04in)
          #text(size: 23pt, fill: white)[
            akbasm\@erau.edu \
            sites.google.com/site/miakbas \
            github.com/AkbasLab
          ]
        ]
      ],
      image("qrcode.png", width: 100%),
    )
  ]
)
