# Strata Muse Glimmer 1.5 Faster — RDNA4 Windows research fork

**Unofficial V17b community build + cache-anchor preview** based on Strata v0.2.42 (`64056e7d70b1a39ab2a69bb5bb33896e881a7bfd`). Optimized for AMD Radeon RX 9070 XT (16 GB, gfx1201); original Strata license and credits retained. Research by **Dr. Thiago Costa Lucena**, implementation AI-assisted by **Gemini Neon**, packaging assisted by ChatGPT.

## Cache-anchor preview (December 25, 2026)

The updated RAM conversation cache retains up to eight snapshots in separate 4,096-token bands, with the same 8 GiB byte budget and physical-memory admission guard. A rollback can restore an older intact sliding-window KV checkpoint if its token prefix matches. This does not guarantee hits for arbitrary history edits or contexts too large for the cache budget.

The active V11 backport passed a real RX 9070 XT test: rewind from 24,576 to 17,300 prompt tokens restored 16,384 tokens (94.71%); 1.44 s reported warm vs 13.85 s cold, with identical eight greedy output tokens. The pure CPU policy test replayed the observed long-context checkpoint lengths and retained 166,531 of 167,483 possible tokens (99.43% conditional on exact prefix match). See [cache-anchor validation](rdna4/evidence/cache-anchor-validation.json) and [CPU test](rdna4/cache-anchor-policy-test.cpp). The V17b port passed compilation and binary checks but has not yet undergone its own GPU parity test. This is a preview; [the prior GPU-tested V17b snapshot](https://github.com/ugthiago/Strata-Muse1.5-Faster/releases/tag/v17b-rdna4-preview) remains available.

## Quick start (Windows x64)

Requirements: RX 9070 XT, contemporary AMD graphics driver, ROCm 10.2 SDK for Windows (matching runtime), Python 3.12 x64, ~20 GB free disk per model plus drafter (SSD recommended), 64 GB system RAM recommended. Close other inference engines and GPU-heavy apps. No weights are redistributed. This is research software, not an official Strata release; other cards, operating systems, concurrent slots, vision and full 1M-token prompts have not been qualified.

1. Download this fork's source ZIP (Code > Download ZIP), or clone it. The [matching prebuilt engine ZIP](rdna4/prebuilt/strata-glimmer-v17b-cache-anchors-windows-gfx1201.zip) is included in the repository. Verify the [SHA-256 checksum](rdna4/prebuilt/SHA256SUMS.txt), then extract the archive into the checkout so `build-rdna4/strata-glimmer.exe` exists. Alternatively build from source below. Install ROCm from [AMD's official Windows documentation](https://rocm.docs.amd.com/projects/install-on-windows/en/latest/).
2. In PowerShell from the checkout, create an isolated environment: `py -3.12 -m venv .venv` and ` .\.venv\Scripts\python.exe -m pip install -r terminal\requirements.txt`.
3. Quick extract: `Expand-Archive rdna4\prebuilt\strata-glimmer-v17b-cache-anchors-windows-gfx1201.zip -DestinationPath . -Force` in a fresh checkout (the archive includes identical upstream license and notices). Set `$sdk = 'C:\path\to\ROCm\sdk'` to your actual SDK path.
4. Download and start (model + original DFlash-2 drafter, checksum verified on download):

```powershell
.\.venv\Scripts\python.exe rdna4\launch.py --rocm $sdk --quant IQ3_XXS --download --ctx 262144
```

Use `--quant IQ2_S` for the fastest measured profile, or `IQ3_S` for a larger quantization that was considerably slower on 16 GB. Existing compatible GGUFs can be reused with `--models 'D:\models'`; `--verify` verifies existing files. `--check-only` checks without loading the GPU. `--cache-mib 0` disables the optional conversation RAM cache. Initial context defaults to 256K, not 1M; increase deliberately only after confirming available VRAM. `--ctx 1048576` configures the experimental elastic 1M limit, not a guarantee of fitting or achieving the published speeds at that length.

The server binds only to localhost; use http://127.0.0.1:8095/v1 with Hermes or any OpenAI-compatible client, model `Muse-IQ3_XXS` (or corresponding quant). Use temperature 0, xhigh reasoning, one request at a time. Ctrl+C shuts down the server. If you hit driver reset, OOM, or corrupted output, stop and revert to upstream; do not raise watchdog limits.

## Build from source

Open **Developer PowerShell for VS 2022** (MSVC tools and Windows SDK), install CMake 4.4.4 and Ninja, and set the ROCm SDK path. Use forward slashes for CMake paths.

```powershell
$sdk = 'C:/path/to/ROCm/sdk'
cmake -S engine/src/glimmer -B build-rdna4 -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF -DSTRATA_ENABLE_SYCL=OFF -DSTRATA_BUILD_TESTS=OFF -DSTRATA_GLIMMER_AVX2=OFF "-DCMAKE_CXX_COMPILER=$sdk/lib/llvm/bin/clang++.exe" "-DCMAKE_HIP_COMPILER=$sdk/lib/llvm/bin/clang++.exe" "-DCMAKE_HIP_COMPILER_ROCM_ROOT=$sdk" "-DCMAKE_PREFIX_PATH=$sdk" -DCMAKE_HIP_ARCHITECTURES=gfx1201 "-DCMAKE_HIP_FLAGS=--rocm-path=$sdk --rocm-device-lib-path=$sdk/lib/llvm/amdgcn/bitcode"
cmake --build build-rdna4 --target strata-glimmer --parallel 2
py tools/check_no_ggml.py --sources
py tools/check_no_ggml.py build-rdna4/strata-glimmer.exe
py tools/check_no_mmq.py build-rdna4/strata-glimmer.exe
```

The upstream `START-HERE.bat` may install the **official** engine rather than this customized one. Use the dedicated launcher. See [upstream README](UPSTREAM-README.md) and [AMD HIP documentation](docs/AMD_HIP.md) for general help.

## Measured research results

Two real Hermes prose tasks, RX 9070 XT 16 GB, i5-12400F, 64 GB RAM. These are recorded local decode rates, **not** a standardized Golden-36 evaluation or a matched ABBA comparison and not guarantees of throughput.

| GSQ-RCO quant | Prose task 1 | Prose task 2 | Mean |
| --- | ---: | ---: | ---: |
| IQ2_S | 93.35 | 91.05 | 92.20 tok/s |
| IQ3_XXS | 81.6 | 88.4 | 85.0 tok/s |
| IQ3_S | 53.7 | 58.3 | 56.0 tok/s |

The integrated snapshot includes lazy elastic KV mapping, optional 8 GiB conversation RAM cache, fused mixed-quant FFN gate/up/SwiGLU/Q8 and QKVG, RDNA4 WMMA attention/quant paths, original DFlash-2 with fused draft operations, and tree-based greedy verification/compaction. It changes execution, **not the original drafter weights**. Quantization, context, driver, thermal limits, VRAM pressure and prompt mix affect performance. Longest verified context in this development sequence was around 49.5K tokens; 1M was configured only. The original V17b binary was extracted and its SHA-256, version, and header-only tokenizer export verified; the cache-anchor preview was compiled and its binary checks passed; the launcher passed file/config checks for all three quantizations without loading the GPU. Full independent quality/parity, source-to-binary reproducibility and clean-machine inference/installer testing are pending.

See [profiles](rdna4/profiles), [sanitized evidence](rdna4/evidence), [workloads](rdna4/workloads.json), and the [upstream review issue](https://github.com/Niko1221/Strata/issues/11630). The separate [lazy KV draft PR](https://github.com/Niko1221/Strata/pull/11629) is intentionally much smaller. This fork's integrated research snapshot is not a merge-ready upstream PR.

## Attribution and licensing

Original Strata by Niko1221 and contributors, MIT ([LICENSE](LICENSE)). Preserve upstream notices. Model and original drafter are downloaded separately from ISTA-DASLab's [model repository](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF) and subject to their own terms. AMD runtime not redistributed here. No private conversations, raw token traces or model weights included.




