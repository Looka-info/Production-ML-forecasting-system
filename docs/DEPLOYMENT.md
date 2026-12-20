# DemandCast Deployment

DemandCast has two publishable surfaces. Both deploy from the main branch.

## 1. Public site (GitHub Pages)

The site in `docs/index.html` is the production front door. It runs the promoted
`Baseline_MovingAvg4` model in the browser from visitor input and reads every
metric live from this repository on main. There is no sample data.

`.github/workflows/pages.yml` deploys `docs/` to GitHub Pages on every push to
main that touches `docs/`. One-time setup in the repository: Settings, Pages,
Build and deployment, Source: GitHub Actions. After that, pushes publish
automatically and the site is served at
https://looka-info.github.io/Production-ML-forecasting-system/

## 2. Forecasting API (Docker)

The FastAPI service is the full production surface.

Local:

```bash
docker compose up --build
```

Then open http://localhost:8000/docs.

Hosted: `render.yaml` is a Render blueprint for the existing Dockerfile.
Create a new Blueprint on Render from this repository and it provisions the
`demandcast-api` web service. Any Docker host works the same way, since the
image is self-contained and runs as a non-root user.

## Honesty notes

- The promoted model is the 4-week moving average baseline. It beat the
  gradient boosting candidate on validation (WAPE 55.16% vs 88.30%), so it is
  the model that ships. See `models/current.json`.
- Quality status is ALERT: validation WAPE exceeds the 50% target and the
  dataset is historical (2009-2011). The site states this plainly instead of
  hiding it.
