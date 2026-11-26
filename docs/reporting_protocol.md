# Scientific reporting protocol

The binding source is
`/Users/vovvy/Project/thesis-kb/conventions/25-scientific-reporting.md`, read
with §20 result representation. It applies to written reports and presentation
slides, including Backup. `AGENTS.md` points report work to that source.

Review uses `~/.claude/agents/critic-report.md` and `.claude/report-review.md`.
The local `.claude/agents/critic-report.md` delegates to the shared policy.
Project-specific physics limitations stay in the manifest, not in the shared
critic. Do not copy this protocol into another project and maintain a fork.

## Titles and headings

Write titles and section headings as statements or descriptive phrases in
HGND scientific reports and presentations. On the cover, state the scope or
comparison. On a result slide, state the supported finding. On a method slide,
name the procedure and its role. Apply the same rule to Backup. Keep guiding
questions in the planning notes or presenter notes. During review, read the
visible headings in sequence and check that they form the scientific argument.

For terminology and reading flow, apply §25 R6a–R6b. The critic checks
disciplinary usage against the relevant literature and reads the final
artifact for terms that require decoding a project alias or looking up an
essential definition elsewhere.

The shared checklist covers standalone reasoning, graph/panel necessity,
explicit selections, truth/reconstruction scope, paired uncertainties,
conditional correction claims, main/Backup structure and final-size visual
review. Legends must not obscure evidence or labels. Use one external shared
legend for identical series when practical.

## Figure style across the paper and talk

Apply [Thesis KB F8](../../../../thesis-kb/conventions/20-result-representation.md#f8-общее-оформление-и-проверка)
to every figure in both deliverables, including appendices and Backup. Use
the shared [HGND plotting style](../../HGNDPaper/scripts/plot_style.py) for
project-generated plots. Reuse the semantic colors, markers and line styles
when a method or reference recurs. Use the print and slide sizes of the same
style. Retain the coordinate and signal encodings in detector event displays.

During review, inventory the figures that appear in the final artifacts.
Check recurring encodings side by side, then inspect axes, legends, panel
scales and text at final size. Check that restyling preserves the plotted
quantities, binning and uncertainty definitions.
