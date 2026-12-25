from __future__ import annotations


EVIDENCE_REGISTRY = {
    "E0": ("mathematical_validation", "mandatory_prerequisite", ["oracle", "feasibility", "precision"]),
    "E1": ("nominal_2x6", "mandatory_headline", ["evaluation", "parameters", "positions"]),
    "E2": ("budget_anytime", "mandatory_headline", ["traces", "evaluation_counts"]),
    "E3": ("deformation_fairness", "mandatory", ["native", "resource_matched", "motion_modes", "segments"]),
    "E4": ("learned_ablation", "mandatory", ["encoder", "unfolding", "polish", "gradient_hooks"]),
    "E5": ("generalization", "mandatory", ["training_seeds", "direction_shift", "boundaries"]),
    "E6": ("robustness", "mandatory", ["position_noise", "actuation_noise", "dose_response"]),
    "E7": ("constraint_pareto", "mandatory", ["slope", "effort", "actuation_cost"]),
    "E8": ("scaling", "mandatory", ["array_size", "topology", "segment_count"]),
    "E9": ("radiation_patterns", "mandatory", ["full_sphere", "cuts", "metrics"]),
    "E10": ("performance", "mandatory", ["latency", "throughput", "memory", "amortization"]),
    "E11": ("sum_rate_transfer", "conditional", ["geometry_dependent_channel", "paired_snr"]),
    "E12": ("training_scaling", "mandatory_secondary", ["directions", "reference_quality", "capacity", "depth", "compute"]),
    "E13": ("landscape", "conditional", ["restarts", "clusters", "transfer"]),
    "E14": ("model_mismatch", "recommended_or_limitation", ["element_pattern", "coupling", "coordinate_mismatch"]),
}


def validate_registry() -> None:
    expected = {f"E{i}" for i in range(15)}
    if set(EVIDENCE_REGISTRY) != expected:
        raise ValueError("evidence registry must contain exactly E0-E14")
    for key, (name, status, paths) in EVIDENCE_REGISTRY.items():
        if not name or not status or not paths or len(paths) != len(set(paths)):
            raise ValueError(f"invalid registry entry {key}")

