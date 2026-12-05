import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS_MD = ROOT / "baseline_results.md"
TRACKS = [1, 2, 3, 4]
METHODS = ["majority", "tfidf_concat_lr", "tfidf_pair_lr"]
SEED = 42


def run_all_tracks() -> None:
    for track in TRACKS:
        cmd = [
            sys.executable,
            "-m",
            "baselines.run_baselines",
            "--track",
            str(track),
            "--seed",
            str(SEED),
        ]
        print(f"Running: {' '.join(cmd)}")
        subprocess.run(cmd, cwd=ROOT, check=True)


def collect_metrics() -> dict[tuple[int, str], dict[str, str]]:
    metrics: dict[tuple[int, str], dict[str, str]] = {}
    for json_path in ROOT.rglob("*.json"):
        if any(part in {".git", "dicoNLI", ".venv"} for part in json_path.parts):
            continue
        try:
            data = json.loads(json_path.read_text(encoding="utf-8"))
        except Exception:
            continue

        if not isinstance(data, dict) or "weighted_f1" not in data or "classification" not in data:
            continue

        stem = json_path.stem.lower()
        for track in TRACKS:
            if f"track{track}" not in stem:
                continue
            for method in METHODS:
                if method in stem:
                    cls = data["classification"]
                    metrics[(track, method)] = {
                        "wf1": f"{data['weighted_f1']:.4f}",
                        "soft": f"{data['soft_cons']:.4f}",
                        "hard": f"{data['hard_cons']:.4f}",
                        "mf1": f"{cls['macro_f1']:.4f}",
                        "acc": f"{cls['accuracy']:.4f}",
                    }
    return metrics


def write_markdown(metrics: dict[tuple[int, str], dict[str, str]]) -> None:
    lines = [
        "# Baseline Results",
        "",
        "| Track | Method | Seed | Dev Weighted F1 | Dev Soft Cons | Dev Hard Cons | Dev Macro F1 | Dev Accuracy |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for track in TRACKS:
        for method in METHODS:
            m = metrics.get((track, method))
            if m:
                row = f"| {track} | `{method}` | {SEED} | {m['wf1']} | {m['soft']} | {m['hard']} | {m['mf1']} | {m['acc']} |"
            else:
                row = f"| {track} | `{method}` | {SEED} | TODO | TODO | TODO | TODO | TODO |"
            lines.append(row)

    RESULTS_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Updated {RESULTS_MD}")


if __name__ == "__main__":
    run_all_tracks()
    found = collect_metrics()
    write_markdown(found)