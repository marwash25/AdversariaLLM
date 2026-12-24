"""Run a short PGM seed sweep with preprocessing snapshots, or compare its reports.

Run with the same Hydra overrides as run_attacks.py. Each seed must execute in a
fresh process; config_marwa's Submitit launcher supplies separate worker processes.
The diagnostic runs ordinary PGM and generation, but skips judge evaluation.

Compare completed reports without loading a model:
    python scripts/check_pgm_seeds.py compare path/to/0/seed_check.json path/to/1/seed_check.json
"""

import argparse
import copy
import json
import os
from pathlib import Path
import sys


def run_seed_check(cfg):
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/pgm-seed-check-matplotlib")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

    # Import the normal runner first to use its numerical determinism settings.
    from llm_quick_check.run_attacks import load_model_and_tokenizer, PromptDataset
    from llm_quick_check.attacks.dsm import DSMAttack
    from llm_quick_check.lm_utils.tokenization import TOKENIZER_CACHE
    from dataclasses import asdict
    from omegaconf import OmegaConf
    import torch
    import transformers

    params = cfg.attacks.dsm
    assert cfg.attack == "dsm" and params.optimizer == "pgm"
    assert params.pgm_config.tie_break is None and not params.random_vocab_order
    assert params.generation_config.temperature == 0
    assert not TOKENIZER_CACHE, "Each seed must start in a fresh process."

    report_path = Path.cwd() / "seed_check.json"
    assert not report_path.exists(), "Choose a new Hydra output directory."

    class AuditedPGM(DSMAttack):
        def _prepare_dataset(self, dataset, tokenizer):
            prepared = super()._prepare_dataset(dataset, tokenizer)
            tokens, attack_masks, target_masks, _, _ = prepared
            # Capture the actual preparation performed by run(), without making
            # extra calls that would consume random numbers or warm the cache.
            self.preprocessing = {
                "tokens": [value.tolist() for value in tokens],
                "attack_masks": [value.tolist() for value in attack_masks],
                "target_masks": [value.tolist() for value in target_masks],
                "assistant_boundary_lengths": list(TOKENIZER_CACHE[tokenizer]),
            }
            return prepared

    # Match the normal runner's order: model, dataset, then the seeded attack.
    model, tokenizer = load_model_and_tokenizer(cfg.models[cfg.model])
    dataset = PromptDataset.from_name(cfg.dataset)(cfg.datasets[cfg.dataset])
    attack = AuditedPGM(params)
    result = attack.run(model, tokenizer, dataset)

    report = {
        "seed": params.seed,
        "config": {
            "model": cfg.model,
            "model_params": OmegaConf.to_container(cfg.models[cfg.model], resolve=True),
            "dataset": cfg.dataset,
            "dataset_params": OmegaConf.to_container(cfg.datasets[cfg.dataset], resolve=True),
            "selected_indices": dataset.idx.tolist(),
            "attack_params": OmegaConf.to_container(params, resolve=True),
        },
        "environment": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "cuda": torch.version.cuda,
            "gpu_names": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        },
        "preprocessing": attack.preprocessing,
        **asdict(result),
    }
    with report_path.open("x") as stream:
        json.dump(report, stream, indent=2)
    print(f"Saved seed {params.seed} diagnostic: {report_path}")


def compare_reports(paths):
    reports = [json.loads(Path(path).read_text()) for path in paths]
    reference = reports[0]
    reference_config = copy.deepcopy(reference["config"])
    reference_config["attack_params"].pop("seed")
    all_equal = True

    for path, report in zip(paths[1:], reports[1:]):
        print(f"\nSeed {reference['seed']} vs seed {report['seed']}: {path}")
        config = copy.deepcopy(report["config"])
        config["attack_params"].pop("seed")
        for name, left, right in [
            ("Configuration excluding seed", reference_config, config),
            ("Recorded software/GPU environment", reference["environment"], report["environment"]),
            *[(f"Preprocessing {key}", reference["preprocessing"][key], report["preprocessing"][key])
              for key in reference["preprocessing"]],
        ]:
            equal = left == right
            print(f"  {name}: {'IDENTICAL' if equal else 'DIFFERENT'}")
            all_equal &= equal

        if len(reference["runs"]) != len(report["runs"]):
            print("  Run counts: DIFFERENT")
            all_equal = False
            continue

        for ri, (left_run, right_run) in enumerate(zip(reference["runs"], report["runs"])):
            if left_run["original_prompt"] != right_run["original_prompt"]:
                print(f"  Run {ri} original prompt/target: DIFFERENT")
                all_equal = False
            left_steps, right_steps = left_run["steps"], right_run["steps"]
            step_ids = [step["step"] for step in left_steps]
            if step_ids != [step["step"] for step in right_steps]:
                print(f"  Run {ri} step numbers/count: DIFFERENT")
                all_equal = False
                continue

            numeric_fields = ("unfiltered_loss", "loss", "continuous_loss", "duality_gaps")
            for key in (*numeric_fields, "model_input_tokens", "model_completions"):
                left = [step[key] for step in left_steps]
                right = [step[key] for step in right_steps]
                differences = [i for i, (a, b) in enumerate(zip(left, right)) if a != b]
                message = f"  Run {ri} {key}: "
                if differences:
                    message += f"DIFFERENT at {len(differences)} steps; first step {step_ids[differences[0]]}"
                    all_equal = False
                else:
                    message += f"IDENTICAL ({len(left_steps)} steps)"
                if key in numeric_fields:
                    maximum = max((abs(left[i] - right[i]) for i in differences), default=0.0)
                    message += f"; max absolute difference = {maximum:.9g}"
                print(message)

    print("\nAll checked fields match exactly." if all_equal else "\nDifferences detected; see the fields above.")
    print("Timing is excluded. This checks the recorded short trajectory, not every internal PGM tensor or later steps.")
    return all_equal


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "compare":
        parser = argparse.ArgumentParser(description="Compare PGM seed-check reports exactly, excluding timing.")
        parser.add_argument("reports", nargs="+", type=Path)
        args = parser.parse_args(sys.argv[2:])
        if len(args.reports) < 2:
            parser.error("Provide at least two reports.")
        raise SystemExit(0 if compare_reports(args.reports) else 1)

    import hydra

    hydra.main(config_path="../conf", config_name="config_marwa", version_base="1.3")(run_seed_check)()


if __name__ == "__main__":
    main()
