import os
import re
import subprocess
import sys
import unittest

from tests.helpers import REPO_ROOT


class TelemetryTest(unittest.TestCase):
    def test_chroma_telemetry_is_off_by_default(self):
        env = {k: v for k, v in os.environ.items() if k.upper() != "ANONYMIZED_TELEMETRY"}
        code = "import vector_store, chromadb.config; print(chromadb.config.Settings().anonymized_telemetry)"
        out = subprocess.run(
            [sys.executable, "-c", code], cwd=REPO_ROOT, env=env, capture_output=True, text=True, check=True
        )
        self.assertEqual(out.stdout.strip().splitlines()[-1], "False")

    def test_streamlit_usage_stats_are_off(self):
        config = (REPO_ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8")
        self.assertRegex(config, re.compile(r"^\[browser\]\s*$", re.M))
        self.assertRegex(config, re.compile(r"^gatherUsageStats\s*=\s*false\s*$", re.M))


if __name__ == "__main__":
    unittest.main()
