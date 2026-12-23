"""vLLM general-plugin entry point, loaded in the engine and worker processes."""

import inspect
from functools import wraps
from importlib.metadata import version

from .config import read_budget

_registered_budget: float | None = None


def _check_budget() -> float:
    budget = read_budget()
    if _registered_budget is not None and budget != _registered_budget:
        raise RuntimeError(
            f"RAPID_DELTA was registered as {_registered_budget}, not {budget}; "
            "start a new Python process to change the budget"
        )
    return budget


def register() -> None:
    global _registered_budget
    budget = _check_budget()
    if _registered_budget is not None:
        return
    if version("vllm") != "0.35.0":
        raise RuntimeError("RAPID requires the pinned vLLM 0.35.0. Run uv sync.")

    from vllm import ModelRegistry
    from vllm.config import VllmConfig
    from vllm.logger import init_logger
    from vllm.v1.worker.gpu.spec_decode import rejection_sampler

    from .cosyvoice.runtime import ARCHITECTURE
    from .integrations import verifier

    if inspect.signature(rejection_sampler.rejection_sample) != inspect.signature(
        verifier.rejection_sample
    ):
        raise RuntimeError("RAPID found an incompatible vLLM rejection sampler")

    original_validate = VllmConfig._validate_model_runner

    @wraps(original_validate)
    def validate(config):
        _check_budget()
        spec = config.speculative_config
        if spec is not None:
            if spec.rejection_sample_method != "standard":
                raise ValueError("RAPID requires standard verification")
            if config.model_config.get_vocab_size() > 8192:
                raise ValueError("RAPID fused Triton requires a vocabulary <= 8192")
            spec.draft_sample_method = "probabilistic"
        return original_validate(config)

    ModelRegistry.register_model(
        ARCHITECTURE, "rapid.cosyvoice.model:RapidCosyVoice3ForCausalLM"
    )
    verifier.BUDGET = budget
    VllmConfig._validate_model_runner = validate
    rejection_sampler.rejection_sample = verifier.rejection_sample
    _registered_budget = budget
    init_logger("vllm.rapid").info("RAPID enabled, delta=%s", budget)
