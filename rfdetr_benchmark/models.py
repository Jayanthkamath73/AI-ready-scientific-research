"""The RF-DETR variants this project evaluates."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelSpec:
    name: str
    class_name: str  # class to load from the rfdetr package
    params_m: float
    size: str
    latency_ms: float  # published by the authors (T4, TensorRT FP16), not measured here


MODELS = {
    "nano": ModelSpec("RF-DETR-Nano", "RFDETRNano", 30.5, "N", 2.3),
    "small": ModelSpec("RF-DETR-Small", "RFDETRSmall", 32.1, "S", 3.5),
    "medium": ModelSpec("RF-DETR-Medium", "RFDETRMedium", 33.7, "M", 4.4),
    "large": ModelSpec("RF-DETR-Large", "RFDETRLarge", 33.9, "L", 6.8),
}
BY_NAME = {spec.name: spec for spec in MODELS.values()}


def load_model(spec: ModelSpec):
    """Load a variant with its pretrained COCO weights (downloaded on first use)."""
    import rfdetr  # imported here so the rest of the package works without a GPU setup

    return getattr(rfdetr, spec.class_name)()
