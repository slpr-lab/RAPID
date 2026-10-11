"""vLLM general-plugin entry point, loaded in the engine and worker processes."""

import inspect
import os
import sys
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
    if os.environ.get("VLLM_USE_V2_MODEL_RUNNER", "1") != "1":
        raise RuntimeError("RAPID requires MRV2; remove VLLM_USE_V2_MODEL_RUNNER=0")
    os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "1"
    budget = _check_budget()
    if _registered_budget is not None:
        return
    if version("vllm") != "0.24.0":
        raise RuntimeError("RAPID requires the pinned vLLM 0.24.0; run uv sync")

    from vllm.config import VllmConfig
    from vllm.logger import init_logger
    from vllm.v1.worker.gpu import spec_decode
    from vllm.v1.worker.gpu.spec_decode import rejection_sampler as sampler_module
    from vllm.v1.worker.gpu.spec_decode import rejection_sampler_utils as utils

    from .cosyvoice.runtime import install as install_cosyvoice
    from .integrations import verifier
    from .integrations.drafter import PlainDraftModelSpeculator

    if inspect.signature(utils.rejection_sample) != inspect.signature(
        verifier.rejection_sample
    ):
        raise RuntimeError("RAPID found a modified/incompatible MRV2 sampler signature")

    original_features = VllmConfig._get_v2_model_runner_unsupported_features
    original_init = spec_decode.init_speculator
    original_sampler = sampler_module.RejectionSampler

    def supported_features(config):
        # vLLM can skip plugin registration when creating another engine.
        _check_budget()
        unsupported = original_features(config)
        if "RapidCosyVoice3ForCausalLM" in config.model_config.architectures:
            unsupported = [item for item in unsupported if item != "prompt embeds"]
        spec = config.speculative_config
        if spec is not None:
            if spec.rejection_sample_method != "standard":
                raise ValueError("RAPID requires standard, not synthetic, verification")
            # RAPID always needs the actual proposal distribution, never one-hot Q.
            spec.draft_sample_method = "probabilistic"
            # The fused projection reduces a whole vocabulary in one Triton
            # program. This is a kernel resource limit, not a RAPID requirement.
            if config.model_config.get_vocab_size() > 8192:
                raise ValueError("RAPID fused Triton requires a vocabulary <= 8192")
            if spec.method == "draft_model":
                unsupported = [
                    item
                    for item in unsupported
                    if item != "speculative method 'draft_model'"
                ]
        return unsupported

    def init_speculator(config, device):
        if not config.use_v2_model_runner:
            raise RuntimeError("RAPID cannot run with Model Runner V1")
        if config.speculative_config.method == "draft_model":
            return PlainDraftModelSpeculator(config, device)
        return original_init(config, device)

    class RapidRejectionSampler(original_sampler):
        def __init__(self, sampler, spec_config, device):
            if device.type != "cuda":
                raise ValueError("RAPID requires an NVIDIA CUDA device")
            if spec_config.draft_sample_method != "probabilistic":
                raise ValueError("RAPID requires probabilistic draft sampling")
            if spec_config.rejection_sample_method != "standard":
                raise ValueError("RAPID does not support synthetic acceptance")
            super().__init__(sampler, spec_config, device)

    verifier.BUDGET = budget
    VllmConfig._get_v2_model_runner_unsupported_features = supported_features
    spec_decode.init_speculator = init_speculator
    sampler_module.RejectionSampler = RapidRejectionSampler
    sampler_module.rejection_sample = verifier.rejection_sample
    utils.rejection_sample = verifier.rejection_sample
    # A worker may import these symbols before loading general plugins.
    runner = sys.modules.get("vllm.v1.worker.gpu.model_runner")
    if runner is not None:
        runner.init_speculator = init_speculator
        runner.RejectionSampler = RapidRejectionSampler
    install_cosyvoice()
    _registered_budget = budget
    init_logger("vllm.rapid").info(
        "RAPID enabled: MRV2, fused Triton, Newton=3, settling=3, "
        "scalar=off, final checks=on, delta=%s",
        budget,
    )
