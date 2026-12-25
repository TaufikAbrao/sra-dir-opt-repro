from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import torch

from sra_optimization.config import load_config
from sra_optimization.constraints import bounds, retract
from sra_optimization.experiments.evaluation import evaluate_six_methods, objective_factory
from sra_optimization.geometry import element_material_coordinates
from sra_optimization.models import DirectionEncoder, DUSPSA
from sra_optimization.training import train_atomic_replicate
from sra_optimization.types import ModelKind, ModelLayout


def _unit_directions(count: int, *, generator: torch.Generator, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    directions = torch.randn((count, 3), generator=generator, device=device, dtype=dtype)
    return directions / directions.norm(dim=-1, keepdim=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one real confirmatory update and report peak CUDA memory.")
    parser.add_argument("--config", type=Path, default=Path("configs/confirmatory.json"))
    args = parser.parse_args()
    cfg = load_config(args.config)
    cfg.validate(campaign=True)
    if cfg.raw["device"] != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("confirmatory CUDA memory check requires an available CUDA GPU")

    torch.use_deterministic_algorithms(True)
    device, dtype = cfg.device, cfg.dtype
    array = cfg.raw["array"]
    optimizer = cfg.raw["optimizer"]
    training = cfg.raw["training"]
    microbatch_size = int(training.get("microbatch_size", cfg.raw["splits"]["train"]))
    generator = torch.Generator(device=device).manual_seed(int(cfg.raw["root_seed"]))
    train_directions = _unit_directions(microbatch_size, generator=generator, device=device, dtype=dtype)
    validation_directions = _unit_directions(microbatch_size, generator=generator, device=device, dtype=dtype)
    material = element_material_coordinates(array["elements_per_tentacle"], device=device, dtype=dtype)
    results: list[dict[str, object]] = []

    for kind in (ModelKind.TWO_SMM, ModelKind.SWMM):
        layout = ModelLayout(kind, array["tentacles"], array["segments"])
        lower, upper = bounds(layout, device=device, dtype=dtype)
        encoder = DirectionEncoder(
            layout.parameter_count,
            training["hidden"],
            training["depth"],
            lower,
            upper,
            generator=generator,
        ).to(device=device, dtype=dtype)
        fixed = torch.randint(
            0,
            2,
            (optimizer["steps"], layout.parameter_count),
            generator=generator,
            device=device,
            dtype=torch.int64,
        ).to(dtype).mul(2).sub(1)
        model = DUSPSA(
            encoder,
            layout.parameter_count,
            optimizer["steps"],
            fixed,
            eta=optimizer["eta"],
            c=optimizer["c"],
            beta=optimizer["beta"],
        ).to(device=device, dtype=dtype)
        objective_for = lambda directions, layout=layout: objective_factory(
            layout,
            material,
            array["quadrature_points"],
            directions,
            chunk_size=max(1, array["tentacles"]),
        )
        torch.cuda.reset_peak_memory_stats(device)
        trained = train_atomic_replicate(
            model,
            train_directions,
            validation_directions,
            objective_for,
            lambda params, layout=layout: retract(params, layout),
            epochs=1,
            learning_rate=training["learning_rate"],
            microbatch_size=microbatch_size,
        )
        torch.cuda.synchronize(device)
        training_peak_allocated = torch.cuda.max_memory_allocated(device) / 1024**3
        training_peak_reserved = torch.cuda.max_memory_reserved(device) / 1024**3
        evaluation_batch_size = int(training.get("evaluation_batch_size", microbatch_size))
        evaluation_directions = _unit_directions(evaluation_batch_size, generator=generator, device=device, dtype=dtype)
        starts = lower + (upper - lower) * torch.rand(
            (evaluation_batch_size, optimizer["multi_starts"], layout.parameter_count),
            generator=generator,
            device=device,
            dtype=dtype,
        )
        starts = retract(starts, layout)
        single = torch.randint(0, 2, (optimizer["steps"], layout.parameter_count), generator=generator, device=device, dtype=torch.int64).to(dtype).mul(2).sub(1)
        per_start_steps = ((1 + 3 * optimizer["steps"]) // optimizer["multi_starts"] - 1) // 3
        multi = torch.randint(0, 2, (per_start_steps, layout.parameter_count), generator=generator, device=device, dtype=torch.int64).to(dtype).mul(2).sub(1)
        polish = torch.randint(0, 2, (optimizer["polish_steps"], layout.parameter_count), generator=generator, device=device, dtype=torch.int64).to(dtype).mul(2).sub(1)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        with torch.no_grad():
            bundle = evaluate_six_methods(
                layout,
                trained.model,
                evaluation_directions,
                material,
                starts,
                single,
                multi,
                polish,
                quadrature_points=array["quadrature_points"],
                steps=optimizer["steps"],
                multi_starts=optimizer["multi_starts"],
                polish_steps=optimizer["polish_steps"],
                eta=optimizer["eta"],
                c=optimizer["c"],
                beta=optimizer["beta"],
                pattern_n_mu=cfg.raw["patterns"]["n_mu"],
                pattern_n_phi=cfg.raw["patterns"]["n_phi"],
                exclusion_degrees=cfg.raw["patterns"]["exclusion_degrees"],
            )
        torch.cuda.synchronize(device)
        results.append(
            {
                "model": kind.value,
                "status": "passed",
                "microbatch_size": microbatch_size,
                "training_peak_allocated_gib": training_peak_allocated,
                "training_peak_reserved_gib": training_peak_reserved,
                "evaluation_batch_size": evaluation_batch_size,
                "evaluation_peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 1024**3,
                "evaluation_peak_reserved_gib": torch.cuda.max_memory_reserved(device) / 1024**3,
            }
        )
        del bundle, trained
        del model, encoder
        torch.cuda.empty_cache()

    print(json.dumps({"status": "passed", "gpu": torch.cuda.get_device_name(device), "models": results}, indent=2))


if __name__ == "__main__":
    main()
