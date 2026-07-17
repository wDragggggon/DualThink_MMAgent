"""MS-Swift SFT entry point for Qwen3.5 without optional SP kernels.

MS-Swift 4.3.1 patches Qwen3.5 linear attention for sequence-parallel and
padding-free training. With Transformers 5.12, that patch can route a normal
batch-size-one DDP input through the optional FLA path even when both features
are disabled. This entry point leaves the native Transformers implementation
in place for the ordinary padded DDP configuration used by this project.
"""

from swift.model.models import qwen


def _native_qwen35_linear_attention() -> None:
    return None


qwen._patch_qwen3_5_linear_attention_sequence_parallel = _native_qwen35_linear_attention

from swift.pipelines import sft_main  # noqa: E402


if __name__ == "__main__":
    sft_main()
