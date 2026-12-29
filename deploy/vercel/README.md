# Build the hosted reader

Use Python 3.12, uv and Node 24. Run commands from the repository root. Follow the [local setup](../../README.md) with plain PDF ingestion, the default embedding model and the original 25 papers. Keep the server running on localhost port 8000 while staging. The staging script reads the local catalog and PDF files.

```sh
uv sync --locked
npm --prefix web ci
uv run --no-sync python deploy/vercel/stage.py
```

Stop the local server after staging. Generate the hosted index, model files and previews.

```sh
uv run --no-sync python deploy/vercel/build_semantics.py
uv run --no-sync python deploy/vercel/export_vectors.py
uv run --no-sync python deploy/vercel/stage_reranker.py
uv run --no-sync python deploy/vercel/covers.py
uv run --no-sync python deploy/vercel/render_pages.py
uv run --no-sync python deploy/vercel/check_reader.py
```

The reranker download is pinned by revision and SHA-256. Keep the generated files under the ignored `data/citefold` directory. Run the API checks from inside that directory with the root project's environment. These checks simulate provider responses.

```sh
cd data/citefold
uv run --project ../.. --no-sync python ../../deploy/vercel/check.py
cd ../..
```

For UI-only updates, run `uv run --no-sync python deploy/vercel/frontend.py` and repeat the API checks. This sets `VITE_HOSTED=true` and preserves the generated paper images. The regular web build targets the Python server and uses a different session protocol.

Only deploy the staged directory after checking the target project and paper redistribution permissions. The bundled snapshot works without a Blob token. Keep provider credentials and private environment files out of the build.
