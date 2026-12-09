// CARLoS Poster — 48in × 48in (4ft × 4ft) for VAS @ IROS 2026
// Compile: typst compile poster.typ

#set page(
  width: 48in,
  height: 48in,
  margin: 0in,
  fill: rgb("#e8ecf0"),
)

#set text(font: "IBM Plex Sans", size: 28pt)
#set par(justify: true, leading: 0.58em)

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
  v(0.18in)
  block(width: 100%, inset: (x: 0.2in, y: 0.12in), radius: 4pt,
    fill: erau-blue)[
    #text(size: 32pt, weight: "bold", fill: white)[#title]
  ]
  v(0.08in)
}

// ── Metric box ──
#let metric-box(value, label, color: erau-blue) = {
  box(
    width: 100%,
    inset: (x: 0.15in, y: 0.2in),
    radius: 8pt,
    fill: color.lighten(92%),
    stroke: 1.5pt + color.lighten(50%),
  )[
    #align(center)[
      #text(size: 48pt, weight: "bold", fill: color)[#value] \
      #text(size: 22pt, fill: color.darken(15%))[#label]
    ]
  ]
}

// ════════════════════════════════════════════════════════════════
//  TITLE BAR — full bleed
// ════════════════════════════════════════════════════════════════

#block(width: 100%, inset: (x: 1.0in, top: 0.6in, bottom: 0.4in),
  fill: erau-blue, radius: 0pt)[
  #box(width: 100%, height: 4pt, fill: erau-yellow)
  #v(0.25in)

  #grid(columns: (1fr, auto), column-gutter: 0.4in,
    align: (left + horizon, right + horizon),
    [
      #text(size: 54pt, weight: "bold", fill: white)[
        Agentic Performance Boundary Discovery for Safety Assurance \
        of Reinforcement-Learning Autonomous Driving Policies
      ]
      #v(0.2in)
      #text(size: 34pt, fill: white)[
        Carmen DiMario, Mustafa Ilhan Akbas, Ph.D.
      ]
      #v(0.1in)
      #text(size: 28pt, fill: white.darken(10%))[
        Embry-Riddle Aeronautical University, Daytona Beach, FL
        #h(1fr)
        #text(weight: "bold", fill: erau-yellow)[
          VAS Workshop | IROS 2026 #sym.dot.c Pittsburgh, PA
        ]
      ]
    ],
    image("embry-riddle-aeronautical-university-seal-logo.png", width: 3.2in),
  )

  #v(0.15in)
  #box(width: 100%, height: 4pt, fill: erau-yellow)
]

// ════════════════════════════════════════════════════════════════
//  MAIN CONTENT — 3-column layout
// ════════════════════════════════════════════════════════════════

#pad(x: 1.0in, top: 0.2in)[
  #grid(
    columns: (1fr, 1fr, 1fr),
    column-gutter: 0.45in,

    // ──────────── COLUMN 1 ────────────
    [
      #section("Motivation")

      Training autonomous driving agents with reinforcement
      learning faces a fundamental challenge: *pushing into
      harder scenarios risks catastrophic forgetting of
      previously mastered skills.*

      Curriculum learning addresses this by structuring training
      progression, but designing effective curricula requires
      understanding the agent's precise *capability boundary*,
      the surface in scenario space separating reliable success
      from failure.

      #v(0.1in)
      #block(inset: 0.25in, radius: 8pt, fill: white,
        stroke: 2pt + erau-blue.lighten(50%))[
        #text(weight: "bold", fill: erau-blue)[Key Question:] Can we use
        automated boundary analysis to design curricula that *contract
        the failure region* while minimizing regression in the pass region?
      ]

      #section("Approach")

      We propose a closed-loop pipeline combining boundary analysis
      with agentic curriculum design:

      #v(0.08in)
      *1. SEMBAS Boundary Scanning:* Maps the 3D pass/fail
      boundary via adaptive sampling and bisection search.

      *2. Agentic Curriculum Design:* Three LLM agents classify
      boundary evidence, diagnose failures, and prescribe
      targeted retraining curricula.

      *3. Controlled Training:* Fixed reward functions and
      evaluation-matching obstacle layouts for clean gradient
      signal.

      *4. Iterative Validation:* Re-scans after each phase
      to measure boundary contraction and detect regressions.

      #section("Pipeline Architecture")
      #align(center)[
        #image("architecture.png", width: 100%)
      ]

      #section("Scenario Space")

      #v(0.06in)
      #grid(columns: (1fr, 1fr, 1fr), column-gutter: 0.12in,
        metric-box("10\u{2013}14 ft", "Lane Width", color: erau-blue),
        metric-box("4\u{2013}10", "Obstacles", color: erau-navy),
        metric-box("10\u{2013}75", "Speed (mph)", color: red),
      )
      #v(0.08in)

      Agent observes *13 dimensions* (12 sensor rays + speed).
      Evaluation: *1,050 deterministic scenarios* (5 lanes
      #sym.times 7 obstacles #sym.times 30 speeds).

      #section("Training Dynamics")

      #align(center)[
        #image("training_progression.png", width: 95%)
      ]
      #text(size: 23pt)[
        Peak at 50K steps (27.9%), then overfitting regression.
        Two-stage hard-then-broaden strategy recovers to 26.8%.
      ]
    ],

    // ──────────── COLUMN 2 ────────────
    [
      #section("Results: Capability Heatmaps")

      #align(center)[
        #image("grid_heatmap_comparison.png", width: 100%)
      ]
      #v(0.06in)
      #text(size: 24pt)[
        *Max passing speed per configuration* before and after
        curriculum training. Each cell shows the highest speed at
        which the agent completes the scenario. After training,
        previously zero-capability configs gain function (e.g.,
        11 ft / 7 obs: 0 #sym.arrow 36 mph).
      ]

      #section("Per-Configuration Improvement")
      #align(center)[
        #image("grid_delta_heatmap.png", width: 100%)
      ]
      #v(0.06in)
      #text(size: 24pt)[
        *Change in max passing speed* after curriculum training.
        Green = improvement; red = regression.
        Concentrated gains up to *+36 mph* while limiting
        regressions to #sym.lt.eq *6 mph*.
        Net: *+60 mph* across all 35 configurations.
      ]

      #v(0.1in)
      #block(inset: 0.2in, radius: 8pt, fill: green.lighten(92%),
        stroke: 2pt + green.lighten(40%))[
        #text(size: 24pt, weight: "bold", fill: green.darken(15%))[
          Targeted Improvement:
        ] #text(size: 24pt)[
          The hard-first-then-broaden curriculum concentrates
          gains at the failure boundary (narrow lanes, 7+
          obstacles) while preserving easy configs.
          20 of 35 unchanged.
        ]
      ]

      #section("Experiment Design")

      #text(size: 26pt)[
        The pipeline explored *two RL algorithms* (PPO, DQN),
        *five curriculum strategies*, and *over 20 million
        training steps* across multiple iterations:
      ]

      #v(0.12in)
      #block(inset: 0.2in, radius: 6pt, fill: white,
        stroke: 1pt + luma(210))[
        #text(size: 25pt)[
          *Training Configuration* \
          #v(0.05in)
          #grid(columns: (1fr, 1fr), column-gutter: 0.15in, row-gutter: 0.08in,
            [*Algorithm:* PPO (MlpPolicy)],
            [*Architecture:* 128 #sym.times 128 MLP],
            [*Observations:* 13D (12 rays + speed)],
            [*Actions:* 2D (steer + throttle)],
            [*Training steps:* 350K (2-stage)],
            [*Batch size:* n_steps = 2,048],
          )
          #v(0.1in)
          *Curriculum stages:* \
          Stage 1, *Hard Focus* (200K steps): narrow lanes
          (10--11 ft), high obstacles (8--10), speeds 20--55 mph \
          Stage 2, *Broaden* (150K steps): expand to mid-range
          lanes (10--13 ft), moderate obstacles (5--10),
          full speed range
        ]
      ]
    ],

    // ──────────── COLUMN 3 ────────────
    [
      #section("Pass Rate Across Speed Range")

      #align(center)[
        #image("grid_pass_by_speed.png", width: 100%)
      ]
      #v(0.04in)
      #text(size: 24pt)[
        *Green shading:* speeds where training improved pass rate.
        Largest gains at 10--22 mph; matches baseline through 35 mph.
      ]

      #section("Pass Preservation by Speed Bracket")

      #align(center)[
        #image("grid_pass_preservation.png", width: 100%)
      ]
      #v(0.06in)
      #text(size: 23pt)[
        Low-speed: 174 to 188 (+8%). Mid-speed: 73 to 82 (+12%).
        High-speed: minor regression from observation-space limits.
      ]

      #section("Quantitative Summary")

      #v(0.08in)
      #grid(columns: (1fr, 1fr), column-gutter: 0.12in, row-gutter: 0.12in,
        metric-box("+1.3%", "Pass Rate Gain", color: green),
        metric-box("+1.7", "Mean Speed (mph)", color: erau-blue),
        metric-box("7 / 35", "Configs Improved", color: green),
        metric-box("+60", "Net Speed (mph)", color: erau-blue),
      )

      #section("Ablation Finding")

      #block(inset: 0.2in, radius: 6pt, fill: white,
        stroke: 1.5pt + erau-blue.lighten(60%))[
        #text(size: 24pt)[
          Experiments with randomized obstacle layouts during
          training caused *catastrophic regression* (up to
          -574 mph net loss). Deterministic obstacle matching
          between training and evaluation is essential for
          stable learning.
        ]
      ]

      #section("Conclusions & Future Work")

      - *Boundary-aware curriculum design* yields net-positive
        improvement (+60 mph across 35 configs) by targeting
        training at the failure boundary.

      - *Obstacle layout matching* between training and evaluation
        is critical for avoiding catastrophic forgetting.

      - *Future work:* Augment observations with scenario
        parameters; multi-iteration pipeline with automatic
        curriculum refinement.
    ],
  )
]

// ════════════════════════════════════════════════════════════════
//  FOOTER — pinned to bottom
// ════════════════════════════════════════════════════════════════

#place(bottom + left,
  block(width: 100%, inset: (x: 1.0in, top: 0.35in, bottom: 0.4in),
    radius: 0pt, fill: erau-blue, stroke: none)[
    #box(width: 100%, height: 5pt, fill: erau-yellow)
    #v(0.2in)
    #grid(columns: (1fr, 1fr), column-gutter: 0.5in,
      text(size: 26pt, fill: white)[
        *Embry-Riddle Aeronautical University* \
        Department of Electrical Engineering and Computer Science \
        Daytona Beach, FL
      ],
      align(right,
        text(size: 26pt, fill: erau-yellow)[
          *VAS: AI and the Verification of Autonomous Systems* \
          IROS 2026 #sym.dot.c October 1, 2026 #sym.dot.c Pittsburgh, PA
        ]
      ),
    )
  ]
)
