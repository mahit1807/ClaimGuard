# Deployment and release workflow

This project is a private **local research demo** with public demo credentials. It is not safe to connect to a real payment API, place directly on the public Internet, or use for decisions on real customers.

## Windows
Extract the release. Install Python 3.12. Use START_CLAIMGUARD.bat or the README's commands. First launch installs dependencies. The initial image upload may download the public EfficientNet backbone. Keep the release directory intact. Frontend production assets are included.

## Docker (optional)

Install Docker Desktop or Docker Engine with Compose. From project root:

```bash
docker compose up --build
```

The Dockerfile compiles the frontend with Node 22, installs CPU PyTorch and Python dependencies, prefetches the public incumbent weights, and starts a single FastAPI worker under an unprivileged account. The Compose mapping is localhost-only. Open http://127.0.0.1:8000.

Stop: `docker compose down`. Reset the entire **demo** database: `docker compose down -v` (deletes the container's demo claim history). The packaged read-only seed is copied back on startup. In non-Docker use, stop the server and delete only outputs/portal/claimguard_web.sqlite plus its SQLite sidecar files if you want to reset. Back up anything needed before resetting.

Docker was not installed in the build/test environment; the files are unverified container configuration. Native Python and Chromium workflow were tested separately. Windows launcher was not run on Windows.

## Prepare GitHub
Create the repository in your own account. Start with a private repository; review benchmark terms, derived assets and authorship before any public release. Source plus the curated **synthetic** seed and model artifacts are tracked; raw data, environment files, node_modules and live DB are ignored. Do not add real evidence, user records, secrets, or raw benchmark images to Git.

```bash
git init
git add .
git commit -m "ClaimGuard AI: human-reviewed multimodal refund investigation"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/YOUR-REPOSITORY.git
git push -u origin main
```

A GitHub Actions workflow builds the frontend and executes the Python test suite with CPU PyTorch. It is included as configuration only; no online repository has been created and no Actions runner has executed it. A clone must rebuild the frontend; the release ZIP has a prebuilt frontend.

## Production path (future work)
- Obtain authorized, representative real claim records and independently validate the image/risk models.
- Replace demo auth with real identity management, strong access controls, HTTPS, rate limits, CSRF protection, secure secrets and audit logging.
- Store previews and hashes in access-controlled storage, enforce retention/deletion and privacy controls. Treat image uploads as untrusted.
- Move concurrent operational data to a production database, queue long-running model inference, scale isolated workers, monitor drift/latency and errors.
- Shadow-mode evaluation with human review; define an appeal procedure and calibrated decision costs. Never use unvalidated AI-image scores to deny a legitimate refund.
