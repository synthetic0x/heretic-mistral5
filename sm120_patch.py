import pathlib
import sys

VLLM_DIR = pathlib.Path("/content/Mistral5-NemoChonk-Preview")

PATCHES = [
    (
        VLLM_DIR / "vllm/models/mistral/mistral_large5/nvidia/mxfp4_routed_experts.py",
        "if current_platform.is_device_capability(90):",
        "if current_platform.is_device_capability(90) or current_platform.is_device_capability_family(120):",
    ),
    (
        VLLM_DIR / "vllm/models/mistral/mistral_large5/nvidia/moe.py",
        "and current_platform.is_device_capability(90)",
        "and (current_platform.is_device_capability(90) or current_platform.is_device_capability_family(120))",
    ),
    (
        VLLM_DIR / "vllm/models/mistral/mistral_large5/nvidia/sparse_mqa.py",
        "return capability.major in (9, 10)",
        "return capability.major in (9, 10, 12)",
    ),
    (
        VLLM_DIR / "vllm/model_executor/models/config.py",
        "and current_platform.is_device_capability_family(100)\n            and (mm_config := model_config.multimodal_config) is not None",
        "and (current_platform.is_device_capability_family(100) or current_platform.is_device_capability_family(120))\n            and (mm_config := model_config.multimodal_config) is not None",
    ),
]

for fpath, old_s, new_s in PATCHES:
    txt = fpath.read_text(encoding="utf-8")
    if new_s in txt:
        print(f"[SM120 disk] already applied: {fpath.name}")
    else:
        assert old_s in txt, f"[SM120 disk] expected pattern not found in {fpath}"
        fpath.write_text(txt.replace(old_s, new_s, 1), encoding="utf-8")
        print(f"[SM120 disk] patched: {fpath.name}")

if "vllm" in sys.modules:
    import vllm.models.mistral.mistral_large5.nvidia.mxfp4_routed_experts as _mx
    import vllm.models.mistral.mistral_large5.nvidia.moe as _moe
    import vllm.models.mistral.mistral_large5.nvidia.sparse_mqa as _sm
    from vllm.platforms.interface import DeviceCapability

    def _sm120_get_quant_method(self, layer, prefix):
        if isinstance(layer, _mx.RoutedExperts) and not self.is_layer_excluded(prefix):
            if (
                _mx.current_platform.is_device_capability(90)
                or _mx.current_platform.is_device_capability_family(120)
            ):
                if self.packed_routed_experts:
                    return _mx.Mxfp4MoEMethod(moe=layer.moe_config)
                return _mx.MistralHopperOnlineMxfp4MoEMethod(moe=layer.moe_config)
            return _mx.MistralMxfp4Mxfp8BF16MoEMethod(
                moe=layer.moe_config, packed=self.packed_routed_experts
            )
        return super(_mx.MistralModelOptMxfp4Mxfp8RoutedExpertsConfig, self).get_quant_method(
            layer, prefix
        )

    def _sm120_moe_get_quant_method(self, prefix, quant_config, moe_config):
        if (
            quant_config is not None
            and moe_config.moe_backend == "auto"
            and _moe.current_platform.is_cuda()
            and (
                _moe.current_platform.is_device_capability(90)
                or _moe.current_platform.is_device_capability_family(120)
            )
        ):
            moe_config.moe_backend = "humming"
        if (
            quant_config is not None
            or not _moe.current_platform.is_cuda()
            or _moe.current_platform.is_device_capability_family(100)
        ):
            return super(_moe.ClampedReLU2RoutedExperts, self)._get_quant_method(
                prefix, quant_config, moe_config
            )
        return _moe.ClampedReLU2UnquantizedFusedMoEMethod(moe_config)

    _mx.MistralModelOptMxfp4Mxfp8RoutedExpertsConfig.get_quant_method = _sm120_get_quant_method
    _moe.ClampedReLU2RoutedExperts._get_quant_method = _sm120_moe_get_quant_method
    _sm.MistralSparseMQABackend.supports_compute_capability = classmethod(
        lambda cls, capability: capability.major in (9, 10, 12)
    )
    assert _sm.MistralSparseMQABackend.supports_compute_capability(DeviceCapability(12, 0)) is True
    print("[SM120 live] In-memory classes patched too!")
else:
    print("Applied SM120 patches.")
