"""JHPCE score-only job and its match check: cluster/jhpce/score_plan.py (sizes, lists, sbatch files, time estimate),
score_array.sh (one array task, with the scorer stubbed: no scib, R or JHPCE needed) and compare_scores.py (exact
comparison of two score sets). Standard library only; unittest classes, so both
    python -m pytest -q tests/jhpce/test_score_check.py      and      python -m unittest tests.jhpce.test_score_check
run it."""
import contextlib
import csv
import hashlib
import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
JH = os.path.join(ROOT, "cluster", "jhpce")


def load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(JH, name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run(fn, *args):
    """(exit code, stdout) of a script's main(); a SystemExit(2) from die() or the parser is code 2."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
        try:
            code = fn(*args)
        except SystemExit as e:
            code = e.code if isinstance(e.code, int) else 1
    return code or 0, out.getvalue()


def write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)
    return path


def read(path):
    with open(path) as f:
        return f.read()


def sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


class ScorePlan(unittest.TestCase):
    MANIFEST = ("# paper manifest\n"
                "tag\texperiment\ttask\tcounts\tarm\tlam\tn_critic\tcond\tseed\tn_latent\n"
                "A1_sim1_mmd_l3_c0_s100_x\tA1\tsim1\tscib\tmmd\t3\t0\t0\t100\t10\n"
                "A1_sim1_none_l0_c1_s100_y\tA1\tsim1\tscib\tnone\t0\t0\t1\t100\t10\n"
                "A1_atac_small_pooled_l10_c1_s101_z\tA1\tatac_small\tscib\tpooled\t10\t5\t1\t101\t10\n"
                "A1_atac_small_peaks_mmd_l10_c1_s100_p\tA1\tatac_small_peaks\tscib\tmmd\t10\t0\t1\t100\t10\n")

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = self._tmp.name
        self.addCleanup(self._tmp.cleanup)
        self.man = write(f"{self.tmp}/m.tsv", self.MANIFEST)
        self.tags = ["A1_sim1_mmd_l3_c0_s100_x", "A1_sim1_none_l0_c1_s100_y", "A1_atac_small_pooled_l10_c1_s101_z"]
        for t in self.tags:
            write(f"{self.tmp}/lat/{t}.npz", "latent " + t)
        for t in ("sim1", "atac_small"):
            write(f"{self.tmp}/pre/{t}__scib.h5ad", t)

    def args(self, tags_text, extra=()):
        write(f"{self.tmp}/tags.tsv", tags_text)
        return ["--manifest", self.man, "--tags", f"{self.tmp}/tags.tsv", "--latents-dir", f"{self.tmp}/lat",
                "--prepped-dir", f"{self.tmp}/pre", "--out-dir", f"{self.tmp}/out", *extra]

    def test_lists_sbatch_files_and_estimate(self):  # test-reason: hand-computed known-answer time and RAM estimate with the built-in SIZES, and the plain score_array.sh sbatch
        sp = load("score_plan")
        want = sha(f"{self.tmp}/lat/{self.tags[0]}.npz")
        code, out = run(sp.main, self.args(f"# c\ntag\tsha256\n{self.tags[0]}\t{want}\tx\n{self.tags[1]}\n{self.tags[2]}\n",
                                           ["--run", "r2", "--cpus", "10"]))
        self.assertEqual(code, 0)
        head = subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
        lines = read(f"{self.tmp}/out/list_sim1.tsv").splitlines()
        tag, npz, pre, meta = lines[0].split("\t")
        self.assertEqual((len(lines), tag, npz, pre), (2, self.tags[0], f"{self.tmp}/lat/{tag}.npz", f"{self.tmp}/pre/sim1__scib.h5ad"))
        self.assertEqual(json.loads(meta), dict(latent_sha256=want, experiment="A1", task="sim1", arm="mmd", lam="3",
                                                cond="0", seed="100", n_latent="10"))
        sb = read(f"{self.tmp}/out/score_sim1.sbatch")
        for needle in ("--partition=shared", "--array=1-2%", "--cpus-per-task=1", "--mem=8G", "--time=00:30:00",
                       f"exec bash {ROOT}/cluster/jhpce/score_array.sh {head} {self.tmp}/out/list_sim1.tsv {self.tmp}/out/r2"):
            self.assertIn(needle, sb)
        self.assertIn("--array=1-1%", read(f"{self.tmp}/out/score_atac_small.sbatch"))
        self.assertIn("compute wall at 10 CPUs", out)
        # known answer: 5 datasets x 378 latents on 400 CPUs (hand-computed from docs/scoring_time.csv, the user's 3,000 s
        # at immune_hum_mou's 97,861 cells and configs/dataset_registry.json)
        code, out = run(sp.main, ["--assume", "immune_hum_mou=378", "atac_large=378", "lung=378", "sim2=378", "pancreas=378"])
        idle, loaded = (ln for ln in out.splitlines() if ln.startswith(("idle", "loaded")))
        self.assertIn("1890 latents, 426 CPU-hours, compute wall at 400 CPUs 1.07 h", idle)
        self.assertIn("1890 latents, 807 CPU-hours, compute wall at 400 CPUs 2.02 h", loaded)
        self.assertLessEqual(sum(int(ln.split()[5]) for ln in out.splitlines()[1:6]), 400)
        self.assertIn("RAM: 26.5 GB per running task on average (CPU-time weighted); every array at its throttle holds "
                      "10576 GB at once", out)

    def test_fixed_seed_plan_for_peak_tasks_with_measured_sizes(self):
        """The count-refit setting: --sizes file, an ATAC peak task, scorer repo + preload library, one node feature, n_latent in META."""
        sp = load("score_plan")
        peak = "A1_atac_small_peaks_mmd_l10_c1_s100_p"
        write(f"{self.tmp}/lat/{peak}.npz", "latent peak")
        write(f"{self.tmp}/pre/atac_small_peaks__scib.h5ad", "peaks")
        scorer = f"{self.tmp}/scorer"
        subprocess.run(["git", "init", "-q", scorer], check=True)
        subprocess.run(["git", "-C", scorer, "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false",
                        "commit", "-q", "--allow-empty", "-m", "x"], check=True)
        want = subprocess.run(["git", "-C", scorer, "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
        sizes = write(f"{self.tmp}/sizes.json", json.dumps({"_note": "x", "atac_small_peaks": [5, "01:00:00"], "sim1": [12, "00:40:00"]}))
        code, out = run(sp.main, self.args(f"{peak}\n{self.tags[0]}\n", ["--sizes", sizes, "--scorer-repo", scorer,
                                           "--fixed-seed-lib", "/x/fixed_random_device.so", "--constraint", "znver2", "--cpus", "3"]))
        self.assertEqual(code, 0)
        sb = read(f"{self.tmp}/out/score_atac_small_peaks.sbatch")
        for needle in ("--mem=5G", "--time=01:00:00", "--constraint=znver2", "--array=1-1%", "export SCORER_REPO=" + scorer,
                       "export FIXED_SEED_LIB=/x/fixed_random_device.so",
                       f"exec bash {ROOT}/cluster/jhpce/score_array_fixed_seed.sh {want} {self.tmp}/out/list_atac_small_peaks.tsv "):
            self.assertIn(needle, sb)
        sb1 = read(f"{self.tmp}/out/score_sim1.sbatch")
        self.assertTrue("--mem=12G" in sb1 and "--constraint=znver2" in sb1)
        meta = json.loads(read(f"{self.tmp}/out/list_atac_small_peaks.tsv").split("\t")[3])
        self.assertEqual((meta["task"], meta["n_latent"]), ("atac_small_peaks", "10"))
        self.assertEqual(run(sp.main, ["--assume", "atac_small_peaks=2", "--sizes", sizes])[0], 0)     # cells of atac_small
        self.assertEqual(run(sp.main, self.args(f"{peak}\n", ["--scorer-repo", scorer]))[0], 2)       # library missing
        old = self.args(f"{self.tags[0]}\n")                                  # a manifest without n_latent: META without it
        old[1] = write(f"{self.tmp}/m2.tsv", "tag\texperiment\ttask\tcounts\tarm\tlam\tn_critic\tcond\tseed\n"
                       f"{self.tags[0]}\tA1\tsim1\tscib\tmmd\t3\t0\t0\t100\n")
        self.assertEqual(run(sp.main, old)[0], 0)
        self.assertNotIn("n_latent", json.loads(read(f"{self.tmp}/out/list_sim1.tsv").split("\t")[3]))

    def test_refusals(self):
        sp = load("score_plan")
        os.remove(f"{self.tmp}/lat/{self.tags[2]}.npz")
        for name, text in [("wrong sha", f"{self.tags[0]}\t{'0' * 64}\n"), ("missing latent", f"{self.tags[2]}\n"),
                           ("not in manifest", "A1_nope\n"), ("twice", f"{self.tags[0]}\n{self.tags[0]}\n"),
                           ("no tags", "tag\n")]:
            with self.subTest(name):
                self.assertNotEqual(run(sp.main, self.args(text))[0], 0)
        self.assertEqual(run(sp.main, ["--manifest", self.man])[0], 2)          # arguments missing
        self.assertFalse(os.path.exists(f"{self.tmp}/out/list_sim1.tsv"))        # nothing is written on a refusal


STUB_SCORER = r'''
import json, os, subprocess, sys
mode = os.environ.get("STUB_MODE", "ok")
with open(os.environ["OUT_CSV"] + ".calls", "a") as f:
    f.write(json.dumps({k: v for k, v in os.environ.items()}) + "\n")
if mode == "fail":
    sys.exit(3)
here = os.path.dirname(os.path.abspath(__file__))
git = subprocess.run(["git", "-C", here, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
meta = json.loads(os.environ["META"])
tag = "other" if mode == "wrongtag" else os.environ["TAG"]
with open(os.environ["OUT_CSV"], "w") as f:
    f.write("tag,latent_sha256,kBET,scorer_git_sha,scorer_dirty\n%s,%s,0.1,%s,0\n" % (tag, meta["latent_sha256"], git))
'''


class ScoreArrayTask(unittest.TestCase):
    def tree(self):
        """A throwaway git clone-like tree: the real env.sh and score_array.sh, a stub scorer, a verified fake env."""
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp, True)
        repo = f"{tmp}/repo"
        for f in ("env.sh", "score_array.sh"):
            os.makedirs(f"{repo}/cluster/jhpce", exist_ok=True)
            shutil.copy(os.path.join(JH, f), f"{repo}/cluster/jhpce/{f}")
        write(f"{repo}/scripts/score_scib_native.py", STUB_SCORER)
        git = ["git", "-C", repo, "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"]
        subprocess.run(git[:3] + ["init", "-q"], check=True)
        subprocess.run(git + ["add", "-A"], check=True)
        subprocess.run(git + ["commit", "-qm", "x"], check=True)
        sha1 = subprocess.run(git + ["rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
        os.makedirs(f"{tmp}/envs/wcd-score/bin")
        os.symlink(sys.executable, f"{tmp}/envs/wcd-score/bin/python")
        write(f"{tmp}/envs/wcd-score/.verified", "ok")
        npz, pre = write(f"{tmp}/lat/a.npz", "latent a"), write(f"{tmp}/pre/sim1__scib.h5ad", "prepped")
        meta = json.dumps(dict(latent_sha256=sha(npz), experiment="A1", task="sim1", arm="mmd", lam="3", cond="0", seed="100"))
        write(f"{tmp}/list.tsv", f"a\t{npz}\t{pre}\t{meta}\n")
        env = {k: v for k, v in os.environ.items() if not k.startswith(("SLURM_", "NUMBA_CPU", "STUB_"))}
        env.update(WCD_SCRATCH=f"{tmp}/scratch", WCD_ENVS=f"{tmp}/envs", SLURM_ARRAY_TASK_ID="1", HOME=os.path.expanduser("~"))
        return dict(tmp=tmp, repo=repo, sha=sha1, env=env, out=f"{tmp}/out", list=f"{tmp}/list.tsv", npz=npz, meta=meta)

    def go(self, t, **over):
        env = dict(t["env"], **{k: v for k, v in over.items() if k.isupper()})
        for k in [k for k, v in over.items() if k.isupper() and v is None]:
            env.pop(k)
        args = [over.get("expected", t["sha"]), t["list"], t["out"]]
        r = subprocess.run(["bash", f"{t['repo']}/cluster/jhpce/score_array.sh", *args], env=env, capture_output=True, text=True)
        return r.returncode

    def test_happy_path_uses_the_workstation_settings_and_skips_valid_files(self):  # test-reason: runs the shell script score_array.sh, which Python line coverage cannot see
        t = self.tree()
        self.assertEqual(self.go(t), 0)
        with open(f"{t['out']}/scores/a.csv") as f:
            row = list(csv.DictReader(f))[0]
        self.assertEqual((row["tag"], row["latent_sha256"], row["scorer_git_sha"]), ("a", sha(t["npz"]), t["sha"]))
        calls = read(f"{t['out']}/scores/a.csv.calls").splitlines()
        env = json.loads(calls[0])
        for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS", "KBET_SEED"):
            self.assertEqual(env[k], "1" if k.endswith("THREADS") else "0")
        self.assertEqual((env["CUDA_VISIBLE_DEVICES"], env["MKL_THREADING_LAYER"], env["KMP_AFFINITY"], env["META"], env["TAG"]),
                         ("", "SEQUENTIAL", "disabled", t["meta"], "a"))
        self.assertTrue(env["R_HOME"].endswith("envs/wcd-score/lib/R") and env["R_LIBS"].endswith("envs/Rlib_kbet"))
        self.assertNotIn("NUMBA_CPU_NAME", env)
        self.assertEqual(self.go(t), 0)                                     # valid file: skipped, scorer not run again
        self.assertEqual(len(read(f"{t['out']}/scores/a.csv.calls").splitlines()), 1)

    def test_refusals_leave_no_score_file(self):  # test-reason: the eleven refusal exit codes of the shell script score_array.sh
        def edit(t, f, text):
            write(f"{t['repo']}/{f}", text)
        cases = [("wrong commit", dict(expected="0" * 40), 3),
                 ("dirty checkout", dict(pre=lambda t: edit(t, "scripts/score_scib_native.py", STUB_SCORER + "#")), 3),
                 ("not an array task", dict(SLURM_ARRAY_TASK_ID=None), 9),
                 ("env not verified", dict(pre=lambda t: os.remove(f"{t['tmp']}/envs/wcd-score/.verified")), 9),
                 ("job path under HOME", dict(HOME="TMP"), 9),
                 ("no such list line", dict(SLURM_ARRAY_TASK_ID="2"), 8),
                 ("bad tag", dict(pre=lambda t: write(t["list"], f"a/b\t{t['npz']}\t{t['tmp']}/pre/sim1__scib.h5ad\t{t['meta']}\n")), 8),
                 ("latent missing", dict(pre=lambda t: os.remove(t["npz"])), 8),
                 ("latent changed", dict(pre=lambda t: write(t["npz"], "other bytes")), 8),
                 ("meta without sha", dict(pre=lambda t: write(t["list"], f"a\t{t['npz']}\t{t['tmp']}/pre/sim1__scib.h5ad\t{{}}\n")), 8),
                 ("scorer fails", dict(STUB_MODE="fail"), 10), ("scorer writes another tag", dict(STUB_MODE="wrongtag"), 10)]
        for name, over, want in cases:
            with self.subTest(name):
                t = self.tree()
                if "pre" in over:
                    over.pop("pre")(t)
                if over.get("HOME") == "TMP":
                    over["HOME"] = t["tmp"]
                self.assertEqual(self.go(t, **over), want)
                self.assertFalse(os.path.exists(f"{t['out']}/scores/a.csv"))


if __name__ == "__main__":
    unittest.main()
