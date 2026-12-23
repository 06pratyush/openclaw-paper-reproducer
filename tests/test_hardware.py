import json
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest import mock

from repro import gpu, probe, profiles, triage
from repro.ollama import Ollama, OllamaError, read_ahead

ROW = "0, GPU-a, NVIDIA GeForce RTX 4060 Laptop GPU, 8188, 7956, 617.14, 8.9\n"
DEMOS = Path(__file__).parent.parent / "demos"


def card(total, free=None, uuid="GPU-a", cap=8.9):
    return gpu.Gpu(0, uuid, "test card", total, total if free is None else free, "600", cap)


class FakeOllama:
    """`sizes` maps (model, context) to the MiB it needs; `vram` is what the card has."""

    def __init__(self, sizes, vram, loaded=()):
        self.sizes, self.vram, self.current = sizes, vram, list(loaded)

    def installed(self):
        return sorted({model for model, _ in self.sizes})

    def loaded(self):
        return self.current

    def load(self, model, num_ctx):
        size = self.sizes[model, num_ctx]
        entry = {"name": model, "size": size * 2**20, "size_vram": min(size, self.vram) * 2**20}
        self.current = [entry]
        return entry

    def unload_all(self):
        names = [m["name"] for m in self.current]
        self.current = []
        return names


class Detect(unittest.TestCase):
    def test_reads_a_card(self):
        found = gpu.parse_query(ROW)
        self.assertEqual((found[0].total_mib, found[0].free_mib, found[0].compute_cap), (8188, 7956, 8.9))

    def test_skips_cards_without_their_own_memory_and_bad_lines(self):
        self.assertEqual(gpu.parse_query("0, GPU-a, GB10, [N/A], [N/A], 600, 12.0\nNo devices were found\n"), [])

    def test_reads_both_cuda_header_styles(self):
        self.assertEqual(gpu.parse_cuda_version("| CUDA Version: 12.4 |"), 12.4)
        self.assertEqual(gpu.parse_cuda_version("KMD Version: 617.14   CUDA UMD Version: 13.4 |"), 13.4)
        self.assertIsNone(gpu.parse_cuda_version("nothing"))

    def test_picks_the_largest_card(self):
        self.assertEqual(gpu.pick([card(8188, uuid="a"), card(24564, 100, "b")]).uuid, "b")
        self.assertIsNone(gpu.pick([]))

    def test_wheels_match_chip_and_driver(self):
        cases = {(13.4, 8.9): "cu128", (12.8, 12.0): "cu128", (12.4, 8.9): "cu126", (13.4, 6.1): "cu126",
                 (11.8, 8.6): "cu118", (11.4, 8.6): "cpu", (None, None): "cpu"}
        for (cuda, cap), index in cases.items():
            self.assertEqual(gpu.torch_index(cuda, cap), index, (cuda, cap))

    def test_waits_until_the_driver_frees_memory(self):
        reads = iter([[card(8188, 900)], [card(8188, 4000)], [card(8188, 7900)]])
        got = gpu.wait_for_free("GPU-a", 7000, read=lambda: next(reads), sleep=lambda s: None)
        self.assertEqual(got.free_mib, 7900)

    def test_gives_up_when_memory_stays_in_use(self):
        ticks = iter(range(100))
        with self.assertRaisesRegex(RuntimeError, "need 7000 MiB"):
            gpu.wait_for_free("GPU-a", 7000, 5, read=lambda: [card(8188, 900)], sleep=lambda s: None, clock=lambda: next(ticks))


class Profiles(unittest.TestCase):
    def test_the_model_is_unloaded_when_its_old_conversations_fill_the_memory(self):
        for free, held, unloads in ((6000, 3000, False), (1800, 900, False), (1800, 3000, True), (None, 3000, False)):
            client = mock.Mock()
            client.unload_all.return_value = ["qwen3.5:4b"]
            with mock.patch.object(profiles, "ram_free_mb", lambda free=free: free), mock.patch.object(profiles, "held_mb", lambda name, held=held: held):
                self.assertEqual(profiles.spare_ram(client), unloads)
            self.assertEqual(client.unload_all.called, unloads)

    def test_memory_is_read_from_the_system(self):
        with tempfile.TemporaryDirectory() as folder:
            for number, name, kb in ((1, "llama-server", 3072000), (2, "llama-server", 1024000), (3, "node", 999999)):
                (Path(folder) / str(number)).mkdir()
                (Path(folder) / str(number) / "comm").write_text(name + "\n")
                (Path(folder) / str(number) / "status").write_text(f"VmRSS:\t9 kB\nRssAnon:\t  {kb} kB\n")
            (Path(folder) / "meminfo").write_text("MemFree: 5 kB\nMemAvailable:    2048000 kB\n")
            self.assertEqual((profiles.held_mb("llama-server", folder), profiles.ram_free_mb(f"{folder}/meminfo")), (4000, 2000))
        self.assertIsNone(profiles.ram_free_mb("/no/such/file"))

    def test_every_common_card_from_6_gb_up_has_a_model(self):
        for total in (6141, 8188, 10240, 12282, 16376, 24564, 32607, 49140):
            self.assertTrue(profiles.candidates(total), total)
        self.assertEqual(profiles.candidates(4096), [])

    def test_larger_cards_never_get_a_smaller_first_choice(self):
        ranks = [profiles.LADDER.index(profiles.candidates(t)[0]) for t in (6141, 8188, 12282, 16376, 24564, 32607)]
        self.assertEqual(ranks, sorted(ranks, reverse=True))

    def test_context_never_drops_below_what_openclaw_accepts(self):
        self.assertTrue(all(c.num_ctx >= 16384 for c in profiles.LADDER))

    def test_steps_down_when_a_model_spills_into_system_memory(self):
        client = FakeOllama({("qwen3.5:9b", 32768): 13000, ("qwen3.5:9b", 16384): 9000, ("qwen3.5:4b", 32768): 5000}, 12000)
        choice, _ = profiles.fit(12282, client)
        self.assertEqual((choice.model, choice.num_ctx), ("qwen3.5:9b", 16384))

    def test_reports_what_it_tried_when_nothing_fits(self):
        with self.assertRaisesRegex(OllamaError, "9b at 16384: 90% on the GPU; qwen3.5:4b: not installed"):
            profiles.fit(10240, FakeOllama({("qwen3.5:9b", 16384): 10000}, 9000))

    def test_8_gb_card_unloads_the_model_before_an_experiment(self):
        client = FakeOllama({}, 0, [{"name": "m", "size_vram": 6500 * 2**20}])
        _, unloaded = profiles.make_room(card(8188, 3724), 4000, client, wait=lambda uuid, need: card(8188))
        self.assertEqual(unloaded, ["m"])

    def test_reads_a_whole_file_ahead_and_ignores_what_it_cannot_read(self):
        with tempfile.TemporaryDirectory() as folder:
            for size in (0, 5, 3 * 2**20 + 7):
                file = Path(folder) / "model"
                file.write_bytes(b"x" * size)
                self.assertEqual(read_ahead(str(file)), size)
        client = Ollama("http://127.0.0.1:9")
        client.unloaded = ["m"]
        client.prepare_return()
        self.assertEqual(client.unloaded, [])

    def test_warns_about_other_programs_but_not_about_our_own_model(self):
        ours = [{"name": "m", "size_vram": 3900 * 2**20}]
        self.assertEqual(profiles.busy(card(8188, 3000), FakeOllama({}, 0, ours)), "")
        self.assertIn("5188 MiB", profiles.busy(card(8188, 3000), FakeOllama({}, 0, [])))
        self.assertEqual(profiles.busy(None, FakeOllama({}, 0, [])), "")

    def test_large_card_keeps_the_model_loaded(self):
        client = FakeOllama({}, 0, [{"name": "m", "size_vram": 6500 * 2**20}])
        _, unloaded = profiles.make_room(card(24564, 16000), 4000, client, wait=lambda uuid, need: card(24564))
        self.assertEqual(unloaded, [])


class Triage(unittest.TestCase):
    def decide(self, name, gpu_card, step=True, ram=None):
        needs = json.loads((DEMOS / f"{name}.json").read_text(encoding="utf-8"))["needs"]
        return triage.decide(needs, gpu_card, 100_000, step, ram)

    def test_four_demos_run_on_8_gb(self):
        for name in ("sgc", "whisper", "resnet20", "pygcn"):
            got = self.decide(name, card(8188), step=False)
            self.assertEqual((got.status, got.device), ("run", "cuda"), name)

    def test_large_demo_depends_on_the_card(self):
        self.assertEqual(self.decide("slicegpt-6b7", card(8188)).status, "not_attempted")
        self.assertEqual(self.decide("slicegpt-6b7", card(24564)).status, "ask")
        self.assertEqual(self.decide("slicegpt-6b7", card(24564), step=False).status, "not_attempted")

    def test_system_memory_counts_too(self):
        self.assertIn("system memory", self.decide("slicegpt-6b7", card(24564), ram=15700).reasons[0])

    def test_a_nearly_full_disk_stops_even_a_small_paper(self):
        got = triage.decide({"vram_mib": 1000}, card(8188), 1900, False)
        self.assertEqual((got.status, len(got.reasons)), ("not_attempted", 1))
        self.assertIn("free disk", got.reasons[0])

    def test_wsl_counts_the_windows_drive(self):
        sizes = {"/home/me": 800, "/mnt/c": 2}
        with mock.patch.object(probe.shutil, "disk_usage", lambda p: mock.Mock(free=sizes[p.as_posix()] * 2**30)), \
                mock.patch.object(probe.Path, "exists", lambda p: p.as_posix() in sizes):
            for system, expected in (("6.6.87-microsoft-standard-WSL2", 2), ("6.8.0-generic", 800)):
                with mock.patch.object(probe.platform, "release", lambda system=system: system):
                    self.assertEqual(probe.disk_free_mb(Path("/home/me")), expected * 1024)

    def test_no_gpu_asks_only_when_the_repo_has_a_cpu_path(self):
        self.assertEqual(self.decide("sgc", None).status, "ask")
        self.assertEqual(self.decide("resnet20", None).status, "not_attempted")

    def test_gated_or_multi_gpu_repos_are_not_attempted(self):
        got = triage.decide({"gated": True, "gpus": 4}, card(24564), 100_000, True)
        self.assertEqual((got.status, len(got.reasons)), ("not_attempted", 2))


class Needs(unittest.TestCase):
    """What a newcomer is told before anything is installed."""

    def docker(self, code=0, said="", there=True):
        with mock.patch.object(probe.shutil, "which", lambda name: there and f"/usr/bin/{name}"):
            return probe.gpu_in_docker(lambda *a, **k: mock.Mock(returncode=code, stderr=said, stdout=""))

    def test_a_container_that_sees_the_gpu_needs_nothing(self):
        self.assertEqual(self.docker(said="Unable to find image 'python:3.11-slim' locally\n3.11-slim: Pulling from library/python"), "")

    def test_each_problem_with_docker_has_its_own_advice(self):
        cases = {
            "docker: permission denied while trying to connect to the Docker daemon socket at unix:///var/run/docker.sock": "usermod",
            "docker: Cannot connect to the Docker daemon at unix:///var/run/docker.sock. Is the docker daemon running?": "systemctl start docker",
            # The same two, as Docker 29 says them.
            "permission denied while trying to connect to the docker API at unix:///var/run/docker.sock": "usermod",
            "failed to connect to the docker API at unix:///var/run/docker.sock; check if the path is correct and if the daemon is running": "systemctl start docker",
            'docker: Error response from daemon: could not select device driver "" with capabilities: [[gpu]]': "container toolkit",
            'docker: Error response from daemon: Get "https://registry-1.docker.io/v2/": dial tcp: lookup registry-1.docker.io: no such host': "could not download",
        }
        for said, advice in cases.items():
            self.assertIn(advice, self.docker(125, said + "\n\nRun 'docker run --help' for more information"))
        self.assertIn("not installed", self.docker(there=False))

    def needs(self, root="/home/me/project", found=None, free_gb=100, ollama=None):
        with mock.patch.object(probe.gpu, "detect", lambda: [found or card(8188)] if found != "none" else []), \
                mock.patch.object(probe.platform, "release", lambda: "6.6.87-microsoft-standard-WSL2"), \
                mock.patch.object(probe, "disk_free_mb", lambda home: free_gb * 1024):
            return [f"{name}: {missing}" for name, missing in probe.needs(Path(root), ollama or FakeOllama({}, 0), lambda: "") if missing]

    def test_says_only_what_is_missing(self):
        with mock.patch.object(probe.shutil, "which", lambda name: name):
            self.assertEqual(self.needs(), [])
            self.assertIn("No NVIDIA GPU", self.needs(found="none")[0])
            self.assertIn("at least 6 GB", self.needs(found=card(4096))[0])
            self.assertIn("Disk: 9 GB free", self.needs(free_gb=9)[0])
            self.assertIn("ollama serve", self.needs(ollama=Ollama("http://127.0.0.1:9"))[0])

    @unittest.skipIf(Path("/").drive or Path("/").as_posix() != str(Path("/")), "paths look different on Windows")
    def test_a_folder_on_a_windows_drive_is_refused(self):
        with mock.patch.object(probe.shutil, "which", lambda name: name):
            self.assertIn("Linux home folder", self.needs(root="/mnt/c/Users/me/project")[0])


class Download(unittest.TestCase):
    def pull(self, *steps):
        """Pull from a stand-in for Ollama's server that answers with these steps."""
        class Server(BaseHTTPRequestHandler):
            def do_POST(self):
                self.send_response(200)
                self.end_headers()
                self.wfile.write("".join(json.dumps(step) + "\n" for step in steps).encode())

            def log_message(self, *args):
                pass
        server, shown = HTTPServer(("127.0.0.1", 0), Server), []
        threading.Thread(target=server.handle_request, daemon=True).start()
        try:
            Ollama(f"http://127.0.0.1:{server.server_port}").pull("m:4b", shown.append)
        finally:
            server.server_close()
        return shown

    def test_says_how_far_it_is_without_a_line_for_every_step(self):
        big = [{"status": "pulling a", "total": 4 * 10**9, "completed": part * 10**8} for part in range(41)]
        shown = self.pull({"status": "pulling manifest"}, *big, {"status": "pulling b", "total": 900, "completed": 900}, {"status": "success"})
        self.assertEqual((len(shown), shown[5]), (11, "downloading m:4b: 50% of 4.0 GB"))

    def test_a_download_that_fails_or_stops_is_an_error(self):
        with self.assertRaisesRegex(OllamaError, "file does not exist"):
            self.pull({"status": "pulling manifest"}, {"error": "pull model manifest: file does not exist"})
        with self.assertRaisesRegex(OllamaError, "stopped before its end"):
            self.pull({"status": "pulling a", "total": 4 * 10**9, "completed": 10**9})


if __name__ == "__main__":
    unittest.main()
