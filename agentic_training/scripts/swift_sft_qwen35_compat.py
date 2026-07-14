"""Run ms-swift SFT without its Qwen3.5 sequence-parallel patch.

ms-swift 4.3.1 routes Qwen3.5 through the optional flash-linear-attention
kernel whenever ``cu_seq_lens_q`` is present, even when its value is ``None``.
This launcher keeps the original Transformers fallback for ordinary DDP
training where packing, padding-free mode, and sequence parallelism are off.
"""

from swift.model.models import qwen


def _disable_unneeded_sequence_parallel_patch() -> None:
    qwen._patch_qwen3_5_linear_attention_sequence_parallel = lambda: None


def main() -> None:
    _disable_unneeded_sequence_parallel_patch()

    from swift.pipelines import sft_main

    sft_main()


if __name__ == "__main__":
    main()

