"""Local, request-scoped question embeddings. Coordinates are hints, never quoted text."""

import hashlib
import json
import re
from collections import defaultdict


class Dense:
    def __init__(self, root):
        import numpy as np
        import onnxruntime as ort
        from tokenizers import Tokenizer

        digest, self.locations = json.loads((root / "chunks.json").read_bytes())
        if digest != hashlib.sha256((root / "search.json").read_bytes()).hexdigest():
            raise ValueError("Wrong vector snapshot")
        self.vec = np.load(root / "chunks.npy", allow_pickle=False)
        if any(len(row) != 4 for row in self.locations):
            raise ValueError("Rebuild the passage index with section metadata")
        if self.vec.shape != (len(self.locations), 384):
            raise ValueError("Incorrect embedding dimensions")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(root / "encoder.onnx"), sess_options=options, providers=["CPUExecutionProvider"]
        )
        self.tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))

    def query(self, q):
        import numpy as np

        encoded = self.tokenizer.encode(q).ids
        if len(encoded) > 384:
            encoded = [*encoded[:383], encoded[-1]]
        ids = np.array([encoded], dtype=np.int64)
        feed = dict(input_ids=ids, attention_mask=np.ones_like(ids), token_type_ids=np.zeros_like(ids))
        vector = self.session.run(None, feed)[0][0, 0]
        return vector / np.linalg.norm(vector)

    def rank(self, q, scope):
        # Section priors use the type of evidence requested, never a paper ID.
        intents = [
            (r"\bmetrics?|scoring|measured|criteria", r"metrics?|criteria|scoring"),
            (r"how well|effect|impact|useful|removing|ablat", r"ablation|sensitivity"),
            (
                r"random|sampled|configuration|settings?|parameters?|implementation",
                r"experimental setup|implementation|hyperparameter",
            ),
            (r"format|what form|structure|represent|component", r"representation|architecture|structure"),
            (
                r"mechanism|how .*(?:link|retriev|process|extract)|algorithm",
                r"methodology|algorithm|mechanism|retrieval",
            ),
            (r"other than|generaliz|tried|transfer|extend", r"transfer|extension|beyond|generaliz|additional"),
            (r"compare|alternative|other systems|against", r"baseline|comparison"),
            (r"illustrate|example|show a case", r"case study|example|qualitative|analysis"),
            (r"limitations?|challenges?|drawbacks?", r"limitation|challenge|discussion"),
        ]
        headings = [re.compile(section, re.I) for cue, section in intents if re.search(cue, q, re.I)]
        import numpy as np

        scores = np.einsum("ij,j->i", self.vec, self.query(q))
        if headings:
            for i, (key, _, _, title) in enumerate(self.locations):
                if scope and key not in scope:
                    continue
                if any(p.search(title.split(" > ")[-1]) for p in headings):
                    scores[i] += 0.105
        groups = defaultdict(list)
        for i in np.argsort(-scores):
            key, n, pos, _ = self.locations[i]
            if scope and key not in scope:
                continue
            rows = groups[key if scope else None]
            if len(rows) < 14:
                rows.append((key, n, pos, float(scores[i])))
        return groups
