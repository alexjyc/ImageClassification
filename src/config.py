from dataclasses import asdict, dataclass
from pathlib import Path

import yaml


PROFILES = ("mock", "research-child", "research-parent", "competition-dev", "competition")
DEFAULT_FEATURE_BATCH_SIZE = 16


@dataclass(frozen=True)
class Checkpoints:
    supervised_vit: str
    clip_model: str
    clip_pretrained: str


@dataclass(frozen=True)
class RunConfig:
    profile: str
    data_root: Path | None
    output_root: Path
    device: str
    checkpoints: Checkpoints | None
    prompt_template: str
    split_seed: int
    head_seed: int
    mask_seeds: tuple[int, ...]
    coverage: float
    score: str
    scope: str
    feature_batch_size: int = DEFAULT_FEATURE_BATCH_SIZE

    def __post_init__(self) -> None:
        if self.profile not in PROFILES:
            raise ValueError(f"Unknown profile: {self.profile!r}")
        if isinstance(self.coverage, bool) or self.coverage not in (0.25, 0.5, 1.0):
            raise ValueError(f"Unsupported coverage: {self.coverage!r}")
        if self.device not in ("cpu", "cuda", "mps"):
            raise ValueError(f"Unsupported device: {self.device!r}")
        if self.profile == "mock" and self.device != "cpu":
            raise ValueError("The mock profile requires the cpu device")
        if self.profile != "mock" and (self.data_root is None or self.checkpoints is None):
            raise ValueError("Course profiles require data_root and checkpoints")
        if self.score not in ("msp", "energy"):
            raise ValueError(f"Unsupported score: {self.score!r}")
        if self.scope not in ("global", "within-parent"):
            raise ValueError(f"Unsupported scope: {self.scope!r}")
        if not self.mask_seeds or any(type(seed) is not int for seed in self.mask_seeds):
            raise ValueError("mask_seeds must be a nonempty sequence of integers")
        if type(self.feature_batch_size) is not int or self.feature_batch_size < 1:
            raise ValueError("feature_batch_size must be a positive integer")

    def effective_mask_seed(self, seed: int | None = None) -> int | None:
        """Use a seed-independent key at full coverage."""
        if self.coverage == 1.0:
            return None
        return self.mask_seeds[0] if seed is None else seed

    def write_resolved(self, run_dir: str | Path) -> Path:
        """Save the active settings alongside the run outputs."""
        settings = asdict(self)
        settings["output_root"] = str(self.output_root)
        if self.data_root is not None:
            settings["data_root"] = str(self.data_root)
        path = Path(run_dir) / "resolved_config.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(settings, sort_keys=False), encoding="utf-8")
        return path


def load_config(path: str | Path, *, profile: str | None = None) -> RunConfig:
    """Load a YAML preset, resolving paths relative to its directory."""
    path = Path(path).resolve()
    settings = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(settings, dict):
        raise ValueError(f"Expected a configuration mapping in {path}")
    if profile is not None:
        settings["profile"] = profile
    settings["output_root"] = (path.parent / settings["output_root"]).resolve()
    if settings["data_root"] is not None:
        settings["data_root"] = (path.parent / settings["data_root"]).resolve()
    if settings["checkpoints"] is not None:
        settings["checkpoints"] = Checkpoints(**settings["checkpoints"])
    settings["mask_seeds"] = tuple(settings["mask_seeds"])
    return RunConfig(**settings)
