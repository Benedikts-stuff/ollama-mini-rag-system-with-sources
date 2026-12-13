import ast
import sys
import unittest

from tests.helpers import REPO_ROOT

# Import name -> distribution name where they differ beyond "_" vs "-".
DIST_NAMES = {"dotenv": "python-dotenv"}
LOCAL_MODULES = {"app", "rag_engine", "vector_store"}


def third_party_imports():
    names = set()
    for path in ("app.py", "rag_engine.py", "vector_store.py"):
        tree = ast.parse((REPO_ROOT / path).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                names.add(node.module.split(".")[0])
    stdlib = set(getattr(sys, "stdlib_module_names", ())) | {"__future__"}
    return {n for n in names if n not in stdlib and n not in LOCAL_MODULES}


def requirement_names():
    text = (REPO_ROOT / "requirements.txt").read_bytes().decode("utf-8")  # must be plain UTF-8
    names = set()
    for line in text.splitlines():
        line = line.split("#")[0].strip()
        if line:
            for sep in ("[", ">", "<", "=", "~", "!", ";", " "):
                line = line.split(sep)[0]
            names.add(line.lower())
    return names


class RequirementsTest(unittest.TestCase):
    @unittest.skipUnless(hasattr(sys, "stdlib_module_names"), "needs Python 3.10+")
    def test_every_imported_package_is_listed(self):
        required = requirement_names()
        for module in sorted(third_party_imports()):
            dist = DIST_NAMES.get(module, module.replace("_", "-"))
            self.assertIn(dist, required, f"{module} is imported but {dist} is not in requirements.txt")

    def test_runtime_backends_are_listed(self):
        # Imported indirectly: PDF parsing, sentence-transformers embeddings, Chroma client.
        self.assertTrue({"pypdf", "sentence-transformers", "chromadb"} <= requirement_names())


if __name__ == "__main__":
    unittest.main()
