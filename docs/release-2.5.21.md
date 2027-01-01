# Wizza Engine v2.5.21

## What's new

- Updated Muse prefill and decoding, plus adaptive expert caching for NemoChonk.
- Fixed Qwen4 startup with older model packs.
- Smoother transitions and clearer engine status in Wizza Desktop.

## Local benchmark

Seven English tasks on an RTX 4070 SUPER 12 GB and Ryzen 9 7900 running Windows.

| Model | Context | Pooled decode | Pooled prefill | Finished within limit |
| --- | ---: | ---: | ---: | ---: |
| Muse Glimmer 1.5 IQ2_S | 256K | 112.78 tok/s | 513.98 tok/s | 1/7 |
| NemoChonk Nano UD-IQ2_XXS | 128K | 89.38 tok/s | 996.99 tok/s | 6/7 |

Muse used direct answers. NemoChonk used low reasoning and counted thinking tokens. Coding and Reasoning used the second attempt after the first returned no visible answer. Each rate pools the last attempt per task. These runs measure speed. [Per-task results](../benchmarks/muse-nemo-20270102.json)
