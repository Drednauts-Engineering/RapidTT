# The work of others in this repository

What is not in this list was written for RapidTT, is Copyright 2026 Drednauts ([NOTICE](NOTICE)) and is under the Apache License 2.0 ([LICENSE](LICENSE)). What is in it stays under its own license, whose text is in
[licenses](licenses). Weights of models are not in the repository, and neither are TT-NN, the simulator and the Python packages that the tools download: each has
its own terms.

## Copied

| Files | Whose | License | What it is |
|---|---|---|---|
| `rapidtt/formats/dsv41_encoding.py`, `tests/fixtures/encoding/` | DeepSeek, Copyright (c) 2023 | MIT, `licenses/DeepSeek-MIT.txt` | `encoding.py` of DeepSeek-V4.1-Flash-1214 and its test data, unchanged |
| `config/models/deepseek-v4.1-flash-1214.json` | the same | the same | `config.json` of the release, formatted anew |
| `config/models/qwen4-35b-a3b.json`, `config/models/qwen4-35b-a3b/processor.json` | Copyright 2026 Alibaba Cloud | Apache-2.0, `licenses/Apache-2.0.txt` | `config.json` and `preprocessor_config.json` of Qwen4-35B-A3B, unchanged |
| `config/models/muse-glimmer-1.5.json`, `config/models/muse-glimmer-1.5/` | Meta | Apache-2.0 | `config.json` and `processor_config.json` of Muse-Glimmer-1.5-30B, and `config.json` of Muse-Glimmer-1.5-30B-assistant, unchanged |
| `config/models/mistral-5-nano.json`, `config/models/mistral-5-flash.json` | 2026 - Mistral | Mistral 5 Ecosystem Open-Weight License, `licenses/Mistral-5-Open-Weight.md` | `params.json` of the two releases, unchanged. **This is not a free license**: it counts the configuration as a part of the model, and asks companies that sell the use of models, or are very large, for a contract |
| `tests/fixtures/texts/code.txt.xz` | Copyright (c) 2001-2023 Python Software Foundation, and those who are named in the text | PSF-2.0, `licenses/Python-PSF-2.0.txt` | 37 files of the standard library of Python 3, asyncio to http, put behind one another, each below a line with its name. The end of the last one is cut off |

## Parts of TT-Metal in the kernels

TT-Metal is Copyright 2026 Tenstorrent USA, Inc., Apache-2.0 (`licenses/Apache-2.0.txt`). The kernels call its functions and include its headers, which come with TT-NN and
are not here. In some kernels instructions are copied from version 0.84.0, and changed: loops unrolled, other registers, other rows of DST, other lengths.

| Files | From | |
|---|---|---|
| `native/places.cpp` | `simple_trace_allocator.hpp`: (c) 2026 Tenstorrent USA, Inc. | the layout of the structures that its functions are given, for they take the place of two functions of TT-Metal |
| `rapidtt/kernels/v41_attention_heads_compute.cpp`, `rapidtt/kernels/v41_expert_router_compute.cpp`, `rapidtt/kernels/v41_chunk_heads_window_compute.cpp`, `rapidtt/kernels/v41_chunk_heads_slab_compute.cpp`, `rapidtt/kernels/nn_delta_step_compute.cpp`, `rapidtt/kernels/nn_patch_attend.cpp`, `rapidtt/kernels/nn_fast_powers.hpp` | `ckernel_sfpu_exp.h`: (c) 2026 Tenstorrent USA, Inc., (c) 2026 Jason Davies | the exponential function of the SFPU. Each file says where |
| `rapidtt/kernels/v41_draft_router_compute.cpp`, `rapidtt/kernels/v41_record_values_compute.cpp`, `rapidtt/kernels/v41_index_query_compute.cpp`, `rapidtt/kernels/v41_index_top_compute.cpp`, `rapidtt/kernels/v41_expert_short_pack.hpp`, `rapidtt/kernels/v41_chunk_expert_unpack.hpp`, `rapidtt/kernels/hifi2.hpp`, `rapidtt/kernels/v41_chunk_index_score_fused.hpp`, `rapidtt/kernels/nn_attn_long_compute.cpp`, `rapidtt/kernels/nn_chunk_compute.cpp`, `rapidtt/kernels/nn_experts_math.hpp`, `rapidtt/kernels/nn_fpu.hpp`, `rapidtt/kernels/nn_lookup_search.hpp`, `rapidtt/kernels/nn_lookup_weigh.hpp`, `rapidtt/kernels/nn_mxfp4.hpp`, `rapidtt/kernels/nn_patch.hpp`, `rapidtt/kernels/nn_product.hpp`, `rapidtt/kernels/v41_chunk_index_products_compute.cpp`, `rapidtt/kernels/v41_packet_sfpu.hpp`, `rapidtt/kernels/v41_chunk_expert_products_compute.cpp`, `rapidtt/kernels/v41_chunk_heads_window_compute.cpp`, `rapidtt/kernels/v41_chunk_heads_slab_compute.cpp` | TT-LLK (`llk_unpack_AB_matmul.h`, `llk_math_matmul.h`, `llk_pack.h`, `llk_unpack_A.h` and others): (c) 2025 Tenstorrent AI ULC | sequences of up to some dozen instructions that set up the unpackers, the FPU and the packers |

## Written after the work of others

No code of theirs is here but single lines. What a model computes, the words in which it wants a conversation, and how it wants its images are theirs all the same.

| Files | After |
|---|---|
| `rapidtt/formats/qwen4.py` | `encoding_qwen4.py` and `tokenization_qwen4.py` of the release (Apache-2.0, Alibaba Cloud), with their fixed texts and the pattern of the tokenizer |
| `rapidtt/formats/glimmer.py` | `chat_template.jinja` of the release (Apache-2.0, Meta), with its fixed texts |
| `rapidtt/formats/mistral5.py` | mistral-common 2.0.0rc1 (Apache-2.0, Mistral AI) |
| `rapidtt/images.py`, `rapidtt/image_input.py` | the processors of Transformers (Apache-2.0, the HuggingFace Team), of mistral-common, and of the release of DeepSeek V4.1 (MIT) |
| `tests/reference/glimmer.py`, `tests/reference/qwen4.py`, `tests/qwen4_reference.py`, `tests/vision_reference.py` | the models in Transformers (Apache-2.0, the HuggingFace Team) |
| `tests/reference/glimmer_dflash.py`, `tests/reference/mistral5.py` | vLLM (Apache-2.0, contributors to the vLLM project), its version for Mistral 5, and llama.cpp (MIT, the ggml authors) |

## Texts in the public domain

| File | |
|---|---|
| `tests/fixtures/texts/english.txt.xz` | Charles Darwin, On the Origin of Species, 1859, from eBook 1228 of Project Gutenberg, without what the project has written |
| `tests/fixtures/texts/japanese.txt.xz` | 夏目漱石「吾輩は猫である」。[青空文庫](https://www.aozora.gr.jp/cards/000148/card789.html)のファイルから、ルビと注記を除いた。底本：「夏目漱石全集1」ちくま文庫、筑摩書房、1987年。入力：柴田卓治。校正：渡部峰子、おのしげひこ、田尻幹二、高橋真也、しず、瀬戸さえ子 |

## Data

`config/calibration_1214.npz` says which experts DeepSeek V4.1 uses for texts of these data sets, and for some that were written for this. Not the texts, but the numbers of the
experts are in it. MIT: SWE-bench/SWE-smith-trajectories, ise-uiuc/Magicoder-OSS-Instruct-75K. Apache-2.0: Team-ACE/ToolACE, interstellarninja/hermes_reasoning_tool_use,
open-r1/OpenR1-Math-220k, Congliu/Chinese-DeepSeek-R1-Distill-data-110k, llm-jp/oasst2-33k-ja, CohereLabs/aya_dataset, emozilla/pg19.
