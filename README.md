# FiQCI Resource Estimator

Simple web app to estimate how many QPU seconds a job takes based on a model.

## Quick Start

### Web Application

The web application is an Astro component package, `resource-estimator`. The FiQCI website installs it from
git and renders it inside its own page layout, so the estimator gets the site's header, footer, theme toggle
and styles. The UI is React, rendered by Astro and hydrated in the browser (`client:load`). There is no build
step: the site compiles the package's files.

#### Using it in the website

Install a release (the tags come from `CHANGELOG.rst`, see [Releasing](#releasing)):

```bash
npm install github:FiQCI/resource-estimator#0.6.0
```

Tailwind doesn't scan `node_modules`, so the site's `src/styles/global.css` must point it at the components,
next to the other `@import` lines (the path is relative to the CSS file):

```css
@source '../../node_modules/resource-estimator/src/components';
```

Then add the page:

```astro
---
import PageLayout from '../../layouts/PageLayout.astro'
import ResourceEstimator from 'resource-estimator'
---
<PageLayout title="QPU Resource Estimator" description="…">
  <ResourceEstimator />
</PageLayout>
```

The estimator has no page styles of its own and relies on the site for:

- the `@astrojs/react` integration, with React 19;
- Tailwind v4 with `@cscfi/csc-ui/css/tokens.css`, `@cscfi/csc-ui/css/tailwind-theme.css` and the
  `@tailwindcss/typography` plugin (the documentation dialog uses `prose`);
- dark mode from `data-theme="dark"` on `<html>`, with
  `@custom-variant dark (&:where([data-theme='dark'], [data-theme='dark'] *));`;
- a `fiqci-link` theme colour (`text-fiqci-link`) for links.

Estimation history and the job basket are kept in the browser's `localStorage` under
`fiqci_estimation_history` and `fiqci_estimation_basket`.

#### Developing

```bash
npm install
npm run dev     # a demo page that mimics the FiQCI site, with a theme toggle
npm run build   # builds the demo page into dist/
npm run lint
```

The demo page is `src/pages/index.astro`; `src/demo/global.css` copies the parts of the site's global CSS
that reach the estimator. Neither is part of the package.

```
src/ResourceEstimator.astro  the component: renders src/components/App.jsx
src/components/              the React UI; classes.js holds Tailwind classes used in several places
src/utils/                   the model, number formatting and local storage
src/docs/                    documentation.md and its figures; render.js turns them into HTML on the server
src/assets/                  device photos
```

Write Tailwind classes as complete literal strings (`'border-primary'`, not `'border-' + colour`): the site's
Tailwind finds them by scanning the source. Use the csc-ui colour tokens (`bg-surface`, `text-on-surface`,
`bg-primary` …) rather than fixed colours, so that dark mode works, and keep corners square like the rest of
the site.

#### Releasing

1. Add a `Version X.Y.Z` section at the top of `CHANGELOG.rst` and set the same version in `package.json`.
2. Merge to `main`. The *Create tag and release* workflow tags `X.Y.Z` and makes a GitHub release.
3. In the website, change the tag in `package.json` (`github:FiQCI/resource-estimator#X.Y.Z`) and run
   `npm install`.

### Data collection and model generation

To collect data and generate models, a python environment is required and the python code in this project to be installed.

```bash
# 1. Create and activate virtual environment (using uv)
uv venv --python 3.11
source .venv/bin/activate

# 2. Install package in editable mode with all dependencies
uv pip install -e .

# 3. Generate data from quantum hardware
resource-estimator-generate --server-url <IQM_URL> --output data_analysis/data/device.csv

# Optional: Use checkpoint for long-running data collection (auto-resumes if interrupted)
resource-estimator-generate --server-url <IQM_URL> --output data.csv --checkpoint data.checkpoint.csv

# 4. Build the model
resource-estimator-build --data data_analysis/data/device.csv --device helmi

# 5. Validate and visualize
resource-estimator-validate --data data_analysis/data/device.csv --device helmi --output plots/

# 6. Update frontend with new model parameters (copy JS output from step 4)
# 7. Release a new version (see Releasing above)
```

### Development

```bash
# Install package with all dependencies (including dev)
uv sync --group dev

# Run tests with coverage
uv run pytest tests/ -v --cov=src/resource_estimator --cov-report=term-missing

# Install pre-commit hooks for automatic checks
uv run pre-commit install
```

## Data Availability

Data used in the resource estimation can be found in [`data_analysis/data/`](./data_analysis/data/). It contains comma-separated value data of varying qubits, circuit depth, number of circuits in a batch, and shots with the real QPU seconds runtime calculated from [IQM Timestamps](https://docs.meetiqm.com/iqm-client/integration_guide.html#job-phases-and-related-timestamps) as `execution_end`-`execution_start`.

## Model Details

The resource estimator uses a polynomial ridge regression models using data from running on the hardware. Each device has its own model parameters stored in [`src/utils/ResourceEstimatorModel.js`](./src/utils/ResourceEstimatorModel.js).

**Model features:**
- Number of qubits
- Circuit depth
- Number of circuits (batches)
- Number of shots (k_shots = shots/1000)

## Updating the Model

When you need to update the model (e.g., after software or hardware changes):

1. **Generate fresh data** using `resource-estimator-generate` (with `--checkpoint` for reliability)
2. **Build new model** using `resource-estimator-build`
3. **Validate model** using `resource-estimator-validate`
4. **Update frontend** by copying the JavaScript output into `src/utils/ResourceEstimatorModel.js`
5. **Release** a new version and update the website, as in [Releasing](#releasing)


## Documentation

The user-facing documentation on the webpage can be changed by editing [`src/docs/documentation.md`](./src/docs/documentation.md). Put any figures it uses next to it in `src/docs/` and link them as `./name.png`.
