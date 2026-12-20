# AGENTS.md

Guidance for coding agents (Claude Code, Codex, Cursor, Copilot, Gemini) working on this repository. To use the
skill rather than develop it, see the README.

## Layout

```text
skills/image-to-sculpt/         the skill (this is what gets installed)
  SKILL.md                      entry point: goal, input routing, workflow, hard rules, reference routing
  references/                   inputs, views, fitting, checking, blender-and-delivery, conventions, lessons
  templates/                    CONTRACT.md, acceptance.json (copied into every case)
  scripts/i2s.py                CLI: doctor | imagine | new | prep | views | parts | hull | symmetry | register |
                                fit | cut | smooth | check | finish | blender | film | report | run | demo | status
  scripts/i2s/                  importable library (numpy, scipy, scikit-image, Pillow; fal-client optional)
    case        case folder, case.json, recorded steps, input normalisation
    falio       every paid call: budget, request id saved before waiting
    inputs      front maps (mask, MoGe depth + focal, Marigold normals), generated / imported views, parts
    geom        cameras, mesh helpers, the z-buffer rasteriser
    sdf         exact signed distance grid: marching cubes, closest-point distances, opening, resampling
    register    view registration (left/right swaps found, front/back kept) and refinement
    hull        inflated proxy, recorded visual-hull carve, symmetry plane
    fit         one map-fit pass, stages, cut / smooth / focus ops, finish and exports
    maps        per-view reference maps, the map checker and sheets
    film        Blender job + run, timelapse and turntable films, views sheet, hero image
    report      REPORT.md, per-step chart, review page
    synth       synthetic subjects rendered into case files (tests, `i2s.py demo`)
  scripts/blender/build.py      runs inside Blender 5.2+: replay steps, turntable, views, .blend, GLB/OBJ/STL
tests/                          python3 tests/run_tests.py [--slow]
adapters/                       copy-in prompts for tools without skill support
gallery/                        README input images (inputs only, never outputs)
.claude-plugin/                 Claude Code plugin + marketplace manifests
```

## Commands

On Windows, use `py` or `python` in place of `python3`. If you use `-I`, install dependencies in a virtual
environment and run its Python so packages such as SciPy are available.

```bash
python3 tests/run_tests.py                                  # fast tests (~1 min)
python3 tests/run_tests.py --slow                           # + the end-to-end synthetic pipeline
python3 skills/image-to-sculpt/scripts/i2s.py --help
python3 skills/image-to-sculpt/scripts/i2s.py demo /tmp/i2s-demo --quick   # whole pipeline offline
```

Blender 5.2+ runs as `blender -b --factory-startup --python scripts/blender/build.py -- CASE/blender/job.json`
(`i2s.py blender CASE` writes the job and runs it).

## Rules for changes

- Input-agnostic: no hardcoded subjects, part names, paths or angles in `skills/`. Subject-specific choices live in
  a case's own folder (`case.json` → `settings.plan`, regions in `parts/`), never in this repository.
- No outputs in the repository (cases, renders, meshes, films, reports): cases live outside it (`cases/` is
  git-ignored). Input images for the README are the only images, in `gallery/`.
- Every new module gets a test in `tests/` against a closed form or a synthetic subject with known shape.
- Keep the data contracts in `references/conventions.md` stable (camera params, map encodings, `field.npz`, step
  files); the Blender script and the report depend on them.
- Keep the distance field exact after every operation (`sdf.consistent` / `sdf.reinit`).
- No secrets in files or logs. `FAL_KEY` is read from the environment and never printed.

---

## View generation: use Google AI Studio in the user's browser (no fal account needed)

The pipeline in `skills/image-to-sculpt` normally generates its orbit views by
calling the closed image model behind the fal endpoint
`google/nano-banana-2.1/edit`. That is the pipeline's only hard external
dependency and about three quarters of its per-case cost.

A Muse agent working for a user who has Google AI Studio access should
generate the views in the user's own browser instead:

1. Open Google AI Studio in the user's browser, signed in as the user, at
   `https://aistudio.google.com/prompts/new_chat?model=gemini-nano-banana-3`
   (Nano Banana 3). Work in the background where the platform allows it; do
   not take over the user's screen.
2. Upload the case's front image (`ref/front.png`) once.
3. For each angle in the chosen angle set, send one prompt built exactly the
   way the pipeline builds it: the `PROMPT` template and the `describe(az, el,
   subject)` text from `skills/image-to-sculpt/scripts/i2s/inputs.py`, with
   the case's subject phrase. Add one sentence: "Base this only on the
   original uploaded front photo." Use the standard angle set by default:
   (45, 0), (-45, 0), (90, 0), (-90, 0), (180, 0), (-135, 0), (0, 30),
   (180, 30), (-45, 30), plus the held-out view (135, 0), which must stay
   frozen and unused until the final check, exactly as the pipeline defines
   it.
4. Download every generated image from the browser. Rename each file with the
   pipeline's own `view_name(az, el)` convention (for example `az+045.png`,
   `az-090.png`, `az180.png`, `az+135.png` for the held-out view,
   `az+000_hi.png`, `az180_hi.png`, `az-045_hi.png` for the raised-camera
   views).
5. Import the renamed files with the pipeline's documented view import
   command instead of the fal generation step, and continue the case from
   there: registration and screening, visual hull, fit passes, per-view
   checks, export, report.

Rules that do not change:

- Generated views are never trusted. Every imported view still goes through
  the pipeline's registration and screening, which catch left/right swaps and
  wrong angles, and the held-out view is still generated before fitting and
  kept frozen.
- Keep the browser route free of other accounts and keys: the generation
  happens in the user's signed-in AI Studio session, so no fal key is needed
  for views and no per-view charge applies.
- The remaining per-view helpers (subject mask, normal maps) and the front
  image preparation (metric depth and focal length, normals, mask) run
  locally, per the "Helper models: run locally, no paid calls" section
  below. Record plainly in the case report which local model produced each
  input.
- Record the view source in the case manifest as
  `google-ai-studio:gemini-nano-banana-3 (browser)` so a finished case shows
  where its views came from.
- If the browser route is unavailable (no signed-in AI Studio session), stop
  and report that; do not use a paid endpoint.

## Everything else

Follow `skills/image-to-sculpt/SKILL.md` for the pipeline itself. This file
only changes where the generated views come from.

---

## Helper models: run locally, no paid calls

The mask, depth, and normal-map helpers also have a proven local route.
Do not use a paid endpoint for them.

- Subject masks: BiRefNet (`ZhengPeng7/BiRefNet`), run locally on every
  image (front photo and each imported view).
- Front metric depth and focal length: MoGe-3
  (`microsoft/moge-3-vitl`), run locally on the front photo. If the
  sparse-refinement kernels do not compile in the local environment, use
  the base prediction with refinement disabled and record that in the
  case manifest.
- Normal maps: Marigold normals (`prs-eth/marigold-normals-v1-1`), run
  locally on the front photo and each view. Before first use, verify the
  normal encoding against depth-derived surface normals; the verified
  convention is camera frame, x right, y up, z toward camera, with no
  conversion needed.

Wiring into a case:

1. Seed the front image through the pipeline's own front-writing function,
   passing the local mask, local normals, and local depth. Record the
   source of each input honestly in the case manifest (model name and
   that it ran locally).
2. Import views with their local mask and normal-map sidecar files.
3. A finished case on this route records zero paid calls. If any stage
   would fall back to a paid endpoint, stop and report which stage and
   why instead of calling it.

Verified result on the first full local case: front photo overlap rose
from 0.658 (silhouettes only, guessed lens) to 0.874 with measured depth,
focal length, and normals, and the held-out view passed its target at
0.876. Remaining error came from generated views registering away from
their requested angles, which registration and screening still catch.
