import json
import re
import shutil
import urllib.request
from pathlib import Path

import pypdfium2 as pdf

base = Path("data/citefold")
data = base / "data"
data.mkdir(parents=True, exist_ok=True)
papers = json.load(urllib.request.urlopen("http://127.0.0.1:8000/v1/papers"))
assert len(papers) == 25
texts = {}
for p in papers:
    key = p["paper_id"]
    assert re.fullmatch(r"\d{4}\.\d{5}", key)
    f = Path("data/pdf") / (key + ".pdf")
    shutil.copyfile(f, data / f.name)
    with pdf.PdfDocument(f) as doc:
        texts[key] = [re.sub(r"\s+", " ", doc[i].get_textpage().get_text_bounded()) for i in range(len(doc))]
(data / "search.json").write_text(json.dumps([papers, texts]), encoding="utf8")
(base / "pages.py").write_text(
    Path("src/rpa/pages.py")
    .read_text(encoding="utf8")
    .replace("from docling.utils.locks import pypdfium2_lock", "from threading import Lock\npypdfium2_lock = Lock() "),
    encoding="utf8",
)
for name in ("requirements.txt", "vercel.json"):
    shutil.copyfile(Path(__file__).with_name(name), base / name)
(base / "api").mkdir(exist_ok=True)
shutil.copyfile(Path(__file__).with_name("index.py"), base / "api/index.py")
(base / ".vercelignore").write_text(".env*\n.git*\n__pycache__\n")

shutil.copyfile("src/rpa/passages.py", base / "passages.py")
shutil.copyfile(Path(__file__).with_name("ranking.py"), base / "ranking.py")

(base / "sources").mkdir(exist_ok=True)
(base / "sources/__init__.py").touch()
for module in ("arxiv.py", "models.py", "support.py"):
    shutil.copyfile(Path("src/rpa") / module, base / "sources" / module)

shutil.copyfile(Path(__file__).with_name("dense.py"), base / "dense.py")

shutil.copyfile(Path(__file__).with_name("contextual.py"), base / "contextual.py")

if __name__ == "__main__":
    from frontend import build_hosted

    build_hosted()
