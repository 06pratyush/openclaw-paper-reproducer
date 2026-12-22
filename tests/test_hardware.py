import json
import tempfile
import unittest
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


if __name__ == "__main__":
    unittest.main()
