"""Build only the hosted UI, preserving the staged PDF reader and paper assets."""

import os
import re
import shutil
import subprocess
from pathlib import Path


def check_hosted(public):
    html = (public / "index.html").read_text(encoding="utf8")
    entry = re.search(r'src="\./(assets/index-[\w-]+\.js)"', html)
    if not entry or "X-Citefold-Provider" not in (public / entry[1]).read_text(encoding="utf8"):
        raise RuntimeError("Missing hosted provider routing. Run deploy/vercel/frontend.py before deploying.")


def build_hosted():
    root = Path(__file__).resolve().parents[2]
    public = root / "data/citefold/public"
    subprocess.run(  # noqa: S603 - fixed project build arguments, no user input
        [shutil.which("npm.cmd") or "npm", "run", "build", "--", "--outDir", str(public), "--no-emptyOutDir"],
        cwd=root / "web",
        env={**os.environ, "VITE_HOSTED": "true"},
        check=True,
    )
    check_hosted(public)


if __name__ == "__main__":
    build_hosted()
