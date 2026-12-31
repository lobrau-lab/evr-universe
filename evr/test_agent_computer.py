import json
import tempfile
import unittest
from pathlib import Path

from evr.agent_computer import (
    AgentComputerSpec,
    build_lifecycle_commands,
    detect_runtimes,
    init_agent_computer,
)


class TestAgentComputer(unittest.TestCase):
    def test_detect_runtimes_structure(self):
        rt = detect_runtimes()
        self.assertIn("preferred_runtime", rt)
        self.assertIn("installed", rt)
        self.assertIn("paths", rt)

    def test_init_creates_dockerfile_spec_and_workspace(self):
        with tempfile.TemporaryDirectory() as td:
            sd = Path(td) / "agent-computer"
            res = init_agent_computer(sd)
            self.assertTrue(res["initialized"])
            self.assertTrue(Path(res["dockerfile"]).is_file())
            self.assertTrue(Path(res["spec_file"]).is_file())
            self.assertTrue(Path(res["workspace_dir"]).is_dir())

            spec_data = json.loads(Path(res["spec_file"]).read_text(encoding="utf-8"))
            self.assertEqual(spec_data["network_mode"], "none")
            self.assertEqual(spec_data["memory_gb"], 4)

    def test_lifecycle_commands_enforce_isolation_and_caps(self):
        spec = AgentComputerSpec(cpus=4, memory_gb=4, network_mode="none")
        cmds = build_lifecycle_commands("podman", Path("/tmp/ac"), spec)
        start = cmds["start"]
        self.assertIn("--cap-drop", start)
        self.assertIn("ALL", start)
        self.assertIn("no-new-privileges:true", start)
        self.assertIn("none", start)
        self.assertIn("4g", start)


if __name__ == "__main__":
    unittest.main()
