"""Unified CLI entrypoint (`python -m memt_qwen4` / `memt-qwen4`) for Qwen4-35B-A3B MemT-1.0.

Pure Python 3.12 stdlib at import time (zero eager ML imports). All subcommands emit
clean structured diagnostics and exit non-zero without raw tracebacks on validation or I/O errors.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any


def _emit_json(payload: Any) -> None:
    print(json.dumps(payload, indent=2, ensure_ascii=False))


def _fail(message: str, code: int = 1) -> int:
    print(f"ERROR: {message}", file=sys.stderr)
    return code


def _cmd_validate_config(args: argparse.Namespace) -> int:
    from memt_qwen4.config import ConfigValidationError, MemTQwen4Config

    cfg_path = Path(args.config)
    if not cfg_path.is_file():
        return _fail(f"Config file not found: {cfg_path}", code=2)
    try:
        cfg = MemTQwen4Config.from_json_file(cfg_path)
        warnings = cfg.validate(strict=args.strict)
    except (ConfigValidationError, ValueError, OSError, json.JSONDecodeError) as exc:
        return _fail(f"Config validation failed: {exc}", code=1)

    _emit_json(
        {
            "valid": True,
            "config_path": str(cfg_path),
            "model_type": cfg.model_type,
            "backbone_model_type": cfg.backbone.model_type,
            "strict": bool(args.strict),
            "memory_param_count": cfg.memory_param_count(),
            "state_bytes_fp32": cfg.state_bytes_fp32(),
            "state_mib": cfg.state_bytes_fp32() / (1024.0 * 1024.0),
            "warnings": warnings,
        }
    )
    return 0


def _cmd_plan_resources(args: argparse.Namespace) -> int:
    from memt_qwen4.config import ConfigValidationError, MemTQwen4Config, plan_colab_resources

    cfg_path = Path(args.config)
    if not cfg_path.is_file():
        return _fail(f"Config file not found: {cfg_path}", code=2)
    try:
        cfg = MemTQwen4Config.from_json_file(cfg_path)
        plan = plan_colab_resources(
            cfg,
            gpu_sku=args.gpu,
            mode=args.mode,
            seq_len=args.seq_len,
        )
    except (ConfigValidationError, ValueError, OSError, json.JSONDecodeError) as exc:
        return _fail(f"Resource planning failed: {exc}", code=1)

    payload = plan.to_dict()
    payload["memory_param_count"] = cfg.memory_param_count()
    payload["state_bytes_fp32"] = cfg.state_bytes_fp32()
    payload["state_mib"] = cfg.state_bytes_fp32() / (1024.0 * 1024.0)
    if args.json:
        _emit_json(payload)
    else:
        print(
            f"GPU={plan.gpu_sku} mode={plan.mode} feasible={plan.feasible} "
            f"vram={plan.estimated_vram_gb:.2f}GB ram={plan.peak_host_ram_gb:.2f}GB "
            f"disk={plan.estimated_disk_gb:.2f}GB "
            f"trainable_params={payload['memory_param_count']} state_mib={payload['state_mib']:.2f}"
        )
        for warn in plan.warnings:
            print(f"WARNING: {warn}")
    return 0


def _cmd_prepare_data(args: argparse.Namespace) -> int:
    from memt_qwen4.data.synthetic_datasets import (
        generate_synthetic_memory_dataset,
        save_dataset_jsonl,
    )

    cats = (
        [c.strip() for c in args.categories.split(",") if c.strip()]
        if args.categories
        else None
    )
    try:
        samples = generate_synthetic_memory_dataset(
            num_samples=args.num_samples,
            seed=args.seed,
            categories=cats,
        )
        out_path = save_dataset_jsonl(samples, args.output)
    except (ValueError, OSError) as exc:
        return _fail(f"Data preparation failed: {exc}", code=1)

    _emit_json(
        {
            "ok": True,
            "output": str(out_path),
            "num_samples": len(samples),
            "seed": args.seed,
            "categories": sorted({s.category for s in samples}),
        }
    )
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    from memt_qwen4.config import ConfigValidationError, MemTQwen4Config
    from memt_qwen4.training.trainer import MemTTrainer

    cfg_path = Path(args.config)
    if not cfg_path.is_file():
        return _fail(f"Config file not found: {cfg_path}", code=2)
    try:
        cfg = MemTQwen4Config.from_json_file(cfg_path)
        trainer = MemTTrainer(
            cfg,
            stage=args.stage,
            output_dir=args.output_dir,
            gpu_sku=args.gpu,
            data_path=args.data,
            resume_from=args.resume_from,
            max_steps=args.max_steps,
        )
        if args.dry_run:
            report = trainer.dry_run()
            _emit_json(report.to_dict())
            return 0
        # Live training requires PyTorch + loaded model & tokenized batches.
        import importlib

        try:
            importlib.import_module("torch")
        except ImportError:
            return _fail(
                "PyTorch is not installed in this environment; run with --dry-run on CPU "
                "or execute live training on Google Colab GPU via Method 2A.",
                code=1,
            )
        return _fail(
            "Live training requires a Colab GPU backbone & tokenized batch stream "
            "(use notebooks/02_train_memt_qwen4.ipynb or MemTTrainer.train() directly).",
            code=1,
        )
    except (ConfigValidationError, FileNotFoundError, ValueError, OSError, json.JSONDecodeError) as exc:
        return _fail(f"Training failed: {exc}", code=1)


def _cmd_eval(args: argparse.Namespace) -> int:
    from memt_qwen4.config import ConfigValidationError, MemTQwen4Config
    from memt_qwen4.eval.runner import run_evaluation

    cfg_path = Path(args.config)
    if not cfg_path.is_file():
        return _fail(f"Config file not found: {cfg_path}", code=2)
    try:
        cfg = MemTQwen4Config.from_json_file(cfg_path)
        report = run_evaluation(
            cfg,
            dry_run=bool(args.dry_run),
            adapter_path=args.adapter,
            output_path=args.output,
            gpu_sku=args.gpu,
            extra_synthetic_samples=args.num_samples,
            seed=args.seed,
        )
    except (ConfigValidationError, FileNotFoundError, ValueError, OSError, json.JSONDecodeError) as exc:
        return _fail(f"Evaluation failed: {exc}", code=1)

    _emit_json(report)
    return 0


def _cmd_inspect_snapshot(args: argparse.Namespace) -> int:
    from memt_qwen4.snapshot import SnapshotError, inspect_memory_snapshot, load_memory_snapshot

    snap_path = Path(args.path)
    if not snap_path.is_file():
        return _fail(f"Snapshot file not found: {snap_path}", code=2)
    try:
        if args.expected_identity is not None:
            tensors, meta = load_memory_snapshot(
                snap_path, expected_identity=args.expected_identity
            )
            info: dict[str, Any] = {
                "valid": True,
                "path": str(snap_path),
                "format": meta.get("format"),
                "identity": meta.get("identity"),
                "codec": meta.get("codec"),
                "num_layers": len(tensors),
                "layers": {
                    str(layer_idx): {"shape": list(shape), "bytes": len(raw)}
                    for layer_idx, (shape, raw) in sorted(tensors.items())
                },
                "total_state_bytes": sum(len(raw) for _, raw in tensors.values()),
            }
        else:
            info = inspect_memory_snapshot(snap_path)
            info["valid"] = True
    except (SnapshotError, FileNotFoundError, ValueError, OSError) as exc:
        return _fail(f"Snapshot inspection failed: {exc}", code=1)

    _emit_json(info)
    return 0


def _cmd_analyze_benchmark(args: argparse.Namespace) -> int:
    from memt_qwen4.colab.benchmark import BenchmarkValidationError, analyze_benchmark_file

    in_path = Path(args.input)
    if not in_path.is_file():
        return _fail(f"Benchmark input file not found: {in_path}", code=2)
    try:
        result = analyze_benchmark_file(in_path, args.output)
    except (BenchmarkValidationError, FileNotFoundError, ValueError, OSError, json.JSONDecodeError) as exc:
        return _fail(f"Benchmark analysis failed: {exc}", code=1)

    _emit_json(result)
    return 0


def _cmd_build_notebooks(args: argparse.Namespace) -> int:
    from memt_qwen4.colab.notebook_builder import (
        NotebookValidationError,
        build_all_notebooks,
        validate_notebook,
    )

    try:
        built = build_all_notebooks(
            args.output_dir,
            repo_url=args.repo_url,
            drive_folder_id=args.drive_folder_id,
            colab_notebooks_folder_id=args.colab_notebooks_folder_id,
            verify=bool(args.verify),
        )
        validations: dict[str, Any] = {}
        if args.verify:
            for name, nb_path in built.items():
                validations[name] = validate_notebook(nb_path, raise_on_error=True).to_dict()
    except (NotebookValidationError, ValueError, OSError) as exc:
        return _fail(f"Notebook build failed: {exc}", code=1)

    _emit_json(
        {
            "ok": True,
            "output_dir": str(Path(args.output_dir).resolve()),
            "verified": bool(args.verify),
            "notebooks": {k: str(v) for k, v in built.items()},
            "validations": validations,
        }
    )
    return 0


def _cmd_sync_drive(args: argparse.Namespace) -> int:
    from memt_qwen4.colab.drive_sync import (
        DriveSyncError,
        DriveValidationError,
        run_drive_sync_action,
    )

    try:
        res = run_drive_sync_action(
            action=args.action,
            folder_id=args.folder_id,
            notebooks_folder_id=args.notebooks_folder_id,
            local_dir=args.local_dir,
            local_path=args.local_path,
            remote_subdir=args.remote_subdir,
            file_id=args.file_id,
            overwrite=bool(args.overwrite),
            update_existing=not bool(args.no_update_existing),
            allow_heavy_local_pull=bool(args.allow_heavy_local_pull),
            dry_run=bool(args.dry_run),
            gdrive_bin=args.gdrive_bin,
        )
    except (DriveValidationError, DriveSyncError, ValueError, OSError) as exc:
        return _fail(f"Drive sync failed: {exc}", code=1)

    _emit_json(res)
    return 0 if res.get("ok", False) else 1


def build_parser() -> argparse.ArgumentParser:
    from memt_qwen4.colab.drive_sync import (
        DEFAULT_COLAB_NOTEBOOKS_FOLDER_ID,
        DEFAULT_DRIVE_PROJECT_FOLDER_ID,
    )
    from memt_qwen4.colab.notebook_builder import DEFAULT_REPO_URL

    parser = argparse.ArgumentParser(
        prog="memt-qwen4",
        description="Clean-room MIT MemT-1.0 parametric memory CLI for Qwen/Qwen4-35B-A3B.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_val = sub.add_parser("validate-config", help="Validate a MemTQwen4Config JSON file.")
    p_val.add_argument("--config", required=True, help="Path to config JSON file.")
    p_val.add_argument("--strict", action="store_true", help="Treat warnings as validation errors.")
    p_val.set_defaults(func=_cmd_validate_config)

    p_plan = sub.add_parser("plan-resources", help="Plan Colab GPU VRAM/RAM/disk budgets.")
    p_plan.add_argument("--config", required=True, help="Path to config JSON file.")
    p_plan.add_argument("--gpu", required=True, help="Colab GPU SKU (T4, L4, A100_40GB, A100_80GB, G4_96GB, H100_80GB).")
    p_plan.add_argument("--mode", default="train", help="Workload mode: train or infer.")
    p_plan.add_argument("--seq-len", type=int, default=2048, help="Sequence chunk length.")
    p_plan.add_argument("--json", action="store_true", help="Emit structured JSON output.")
    p_plan.set_defaults(func=_cmd_plan_resources)

    p_data = sub.add_parser("prepare-data", help="Generate deterministic 5-category synthetic memory JSONL.")
    p_data.add_argument("--output", required=True, help="Output JSONL path.")
    p_data.add_argument("--num-samples", type=int, default=50, help="Number of samples to generate.")
    p_data.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    p_data.add_argument("--categories", default=None, help="Optional comma-separated category filter.")
    p_data.set_defaults(func=_cmd_prepare_data)

    p_tr = sub.add_parser("train", help="Run Stage 1 CPT or Stage 2 Top-64 KL training (or --dry-run on CPU).")
    p_tr.add_argument("--config", required=True, help="Path to config JSON file.")
    p_tr.add_argument("--stage", required=True, help="Training stage: cpt or distill.")
    p_tr.add_argument("--dry-run", action="store_true", help="Validate config, schedule, and resource plan on CPU.")
    p_tr.add_argument("--data", default=None, help="Optional training data path.")
    p_tr.add_argument("--output-dir", default="outputs/memt_qwen4", help="Output checkpoint directory.")
    p_tr.add_argument("--resume-from", default=None, help="Optional adapter checkpoint file or directory.")
    p_tr.add_argument("--gpu", default="G4_96GB", help="Target Colab GPU SKU for resource planning.")
    p_tr.add_argument("--max-steps", type=int, default=None, help="Optional max step cap.")
    p_tr.set_defaults(func=_cmd_train)

    p_ev = sub.add_parser("eval", help="Run memory benchmark suite & 40 MiB efficiency profiler.")
    p_ev.add_argument("--config", required=True, help="Path to config JSON file.")
    p_ev.add_argument("--dry-run", action="store_true", help="Run CPU-safe dry-run evaluation & profiling.")
    p_ev.add_argument("--adapter", default=None, help="Optional path to memt_block.safetensors adapter.")
    p_ev.add_argument("--output", default=None, help="Optional JSON report output path.")
    p_ev.add_argument("--gpu", default="G4_96GB", help="Target Colab GPU SKU for VRAM profile.")
    p_ev.add_argument("--num-samples", type=int, default=5, help="Additional synthetic samples beyond smoke suite.")
    p_ev.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    p_ev.set_defaults(func=_cmd_eval)

    p_snap = sub.add_parser("inspect-snapshot", help="Inspect and verify a memt-memory-v1 .safetensors snapshot.")
    p_snap.add_argument("--path", required=True, help="Path to .safetensors snapshot file.")
    p_snap.add_argument("--expected-identity", default=None, help="Optional expected SHA-256 snapshot identity.")
    p_snap.set_defaults(func=_cmd_inspect_snapshot)

    p_bm = sub.add_parser("analyze-benchmark", help="Analyze Colab transfer benchmark JSON into a storage-split plan.")
    p_bm.add_argument("--input", required=True, help="Path to benchmark_results.json.")
    p_bm.add_argument("--output", default=None, help="Optional output path for storage plan JSON.")
    p_bm.set_defaults(func=_cmd_analyze_benchmark)

    p_nb = sub.add_parser("build-notebooks", help="Generate and verify all 4 turnkey Colab .ipynb notebooks.")
    p_nb.add_argument("--output-dir", required=True, help="Directory to write generated notebooks.")
    p_nb.add_argument("--verify", action="store_true", help="Strictly AST/compile/safety validate generated notebooks.")
    p_nb.add_argument("--repo-url", default=DEFAULT_REPO_URL, help="GitHub repository URL embedded in notebooks.")
    p_nb.add_argument("--drive-folder-id", default=DEFAULT_DRIVE_PROJECT_FOLDER_ID, help="Drive project folder ID.")
    p_nb.add_argument(
        "--colab-notebooks-folder-id",
        default=DEFAULT_COLAB_NOTEBOOKS_FOLDER_ID,
        help="Drive Colab Notebooks folder ID.",
    )
    p_nb.set_defaults(func=_cmd_build_notebooks)

    p_drv = sub.add_parser("sync-drive", help="Inspect or sync project assets and notebooks with Google Drive.")
    p_drv.add_argument(
        "--action",
        required=True,
        choices=("status", "ensure-layout", "push", "pull", "push-notebooks"),
        help="Drive synchronization action.",
    )
    p_drv.add_argument("--folder-id", default=DEFAULT_DRIVE_PROJECT_FOLDER_ID, help="Drive project folder ID.")
    p_drv.add_argument(
        "--notebooks-folder-id",
        default=DEFAULT_COLAB_NOTEBOOKS_FOLDER_ID,
        help="Drive Colab Notebooks folder ID.",
    )
    p_drv.add_argument("--local-dir", default=None, help="Local directory for push/pull/push-notebooks.")
    p_drv.add_argument("--local-path", default=None, help="Local file path for push/pull.")
    p_drv.add_argument("--remote-subdir", default=None, help="Canonical remote subdirectory under QWEN--MemT-1.0/.")
    p_drv.add_argument("--file-id", default=None, help="Remote Drive file ID for pull.")
    p_drv.add_argument("--overwrite", action="store_true", help="Allow overwriting local file on pull.")
    p_drv.add_argument("--no-update-existing", action="store_true", help="Do not update existing Drive files in-place.")
    p_drv.add_argument("--allow-heavy-local-pull", action="store_true", help="Explicitly override local zero-bloat guard.")
    p_drv.add_argument("--dry-run", action="store_true", help="Emit planned gdrive commands without mutating Drive.")
    p_drv.add_argument("--gdrive-bin", default="gdrive", help="Path to gdrive CLI executable.")
    p_drv.set_defaults(func=_cmd_sync_drive)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    func = args.func
    return int(func(args))


if __name__ == "__main__":
    raise SystemExit(main())
