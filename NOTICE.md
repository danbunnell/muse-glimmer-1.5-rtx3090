# Notice, Independence Disclaimer, and Upstream Licenses

## Independence Disclaimer

This repository (`muse-glimmer-1.5-rtx3090`) is an **independent, unofficial
personal project**. It is **not** an official release from Meta Platforms, Inc.
or Meta Superintelligence Labs, and is not affiliated with, endorsed by, or
sponsored by Meta. All configurations, benchmark results, scripts, and opinions
here are personal community experiments conducted on consumer hardware using
publicly released open weights and open-source software.

## Repository License

Original scripts, configuration templates, documentation, and patches authored in
this repository are licensed under the **Apache License, Version 2.0**
([LICENSE](./LICENSE)). This repository does not add any additional restrictions
beyond those of the upstream projects and model releases it references.

## Upstream Projects and Model Weights

This repository does not redistribute model weights or third-party binaries.
Users download weights and software directly from their upstream sources and are
responsible for complying with each upstream license and usage policy:

| Component | Upstream Source | License / Policy |
|---|---|---|
| Base model (`Muse-Glimmer-1.5-30B`) | [meta-models/Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) | Apache-2.0 + Meta [USAGE_POLICY.md](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/main/USAGE_POLICY.md) |
| Official GGUF / QAD weights | [meta-models/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF) | Apache-2.0 + Meta Usage Policy |
| EXL3 4.0 bpw target weights | [Honkware/Muse-Glimmer-1.5-30B-exl3-4.0bpw](https://huggingface.co/Honkware/Muse-Glimmer-1.5-30B-exl3-4.0bpw) | Apache-2.0 |
| EXL3 4.0 bpw calibrated DFlash-2 draft weights | [aktor-lab/Muse-Glimmer-1.5-30B-assistant-EXL3-4.0bpw-mixed](https://huggingface.co/aktor-lab/Muse-Glimmer-1.5-30B-assistant-EXL3-4.0bpw-mixed) | Apache-2.0 |
| Optional EXL3 4.0 bpw / 3.0 bpw target weights | [aktor-lab/Muse-Glimmer-1.5-30B-EXL3-4.0bpw](https://huggingface.co/aktor-lab/Muse-Glimmer-1.5-30B-EXL3-4.0bpw), [aktor-lab/Muse-Glimmer-1.5-30B-EXL3-3.0bpw](https://huggingface.co/aktor-lab/Muse-Glimmer-1.5-30B-EXL3-3.0bpw) | Apache-2.0 |
| ExLlamaV3 inference engine | [turboderp-org/exllamav3](https://github.com/turboderp-org/exllamav3) | MIT |
| TabbyAPI OpenAI server | [theroyallab/tabbyAPI](https://github.com/theroyallab/tabbyAPI) | MIT |
| `llama.cpp` inference engine (runner-up) | [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) | MIT |
| Sybil benchmark & registry harness | [sybil-solutions/local-ai-registry](https://github.com/sybil-solutions/local-ai-registry) | MIT |

Any patch files in [`patches/`](./patches/) targeting `llama.cpp` or `ExLlamaV3`
are also available under the MIT license for full compatibility with upstream.
