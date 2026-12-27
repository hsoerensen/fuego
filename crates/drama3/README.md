# Drama 3 (`fuego-drama3`)

An experimental native engine for the Fish Audio Drama 3 speech model: text and voice clips in, audio codes and sound out. We use it for testing and evaluation. Where comments say "the reference", they mean the implementation we compare it with: SGLang-Omni with the published weights.

**Known and open:** the last frames of some takes differ from SGLang-Omni's, and the cause is not known yet. One known difference is the order of norm and rounding. A fault is repaired: for some weights cuBLASLt 13.1.1 rounds several times within one product when it writes BF16 and a part of the prompt has 16 to 96 rows. Such products are now rounded once (`src/once.rs`). Earlier takes and measurements can have this fault, if a part of their prompt had such a length. It is not shown that it causes the difference. No quality score has passed, and any statement about speed is provisional.

It is opt-in. A plain `cargo build` of Fuego compiles nothing of it, and no other crate depends on it.

Run it with nothing else on the GPU, no Fuego server either: separate programs cannot agree on the shared memory of a Spark. The weights alone take about 40 GB of it.

`SOURCES.md` lists what the code was made from and the licenses.

Maintainer: GitHub user [hsoerensen](https://github.com/hsoerensen).

## Weights

Weights are not included. They have their own license, the Fish Audio Community License; read it before you download or use them. The license of this repository applies to the code only. The converted codec file below stays under the Fish Audio license: whoever passes it on must include the license text and its notice.

- Model directory: `config.json`, `tokenizer.json`, `model.safetensors.index.json` and the 15 safetensors files of [`fishaudio/drama-3`](https://huggingface.co/fishaudio/drama-3) at revision `9718202c34c295af2c12a665b715f2669797a2c3`.
- Codec directory: written once from `codec.pth` of the same revision. The converter needs `torch` and `safetensors`, and gives the same bytes each time:

```bash
python3 crates/drama3/scripts/drama3_codec_to_safetensors.py codec.pth CODEC_DIR
```

The program uses local files only and never downloads any. `src/files.rs` lists name, size and SHA-256 of each. Before it loads any weights, it reads the files once and refuses a missing, cut short or changed one, and any weights file that is not in the list, with the file name, what was expected and the revision. The codec file is checked the same way. Do not change these directories while a program starts: the weights are opened again after the check. Another revision of the model needs a new list and a new comparison with the reference.

`fuego-bundle`, the loader for several models, could replace this check later. For this model it would have to take:

- many weight files, and tensors that are changed in memory before they go to the GPU;
- a `tokenizer.json` of 21 MB, handed to the program as checked: a bundle holds at most 1 MiB of configuration;
- links to the files, as the Hugging Face cache makes them: a bundle refuses links, this check follows them and hashes the content;
- a second set of weights that is not published in this form: `codec.pth` is converted first, so its list names the hash of the result and of the source.

## Build and test

On a DGX Spark with CUDA, from the repository root:

```bash
cargo build --release --locked -p fuego-drama3
cargo test --locked -p fuego-drama3
cargo test --locked -p fuego-drama3 -- --ignored   # tests that need the GPU
```

Plain `cargo test`, and so CI, leaves out the tests that need the GPU. A change to this crate needs the `--ignored` run in its proof. With another cuBLASLt than 13.1.1 `the_library_rounds_between_at_known_shapes_only` fails and names the version: the engine still rounds once, but prompts may get other bytes. These tests cover the sampler, the rounding of prompt products and parts of the codec; no test here checks the calculation of the model, or the codec as a whole.

Without CUDA, for Rust types and pure logic only:

```bash
FUEGO_SKIP_CUDA=1 RUSTFLAGS="-C link-arg=-Wl,--unresolved-symbols=ignore-all" cargo test --locked -p fuego-drama3
```

## Commands

Every command takes `--model-dir DIR --request INPUT --out OUTPUT`.

| Command | From | To |
|---|---|---|
| `drama3-encode` | voice clip (WAV), codec directory | codes for a reference |
| `drama3` | request (JSON), model directory | codes |
| `drama3-wav` | codes, codec directory | WAV, and `OUTPUT.json` beside it |

```bash
target/release/fuego-drama3 drama3-encode --model-dir CODEC_DIR --request voice.wav --out voice.json
target/release/fuego-drama3 drama3 --model-dir MODEL_DIR --request request.json --out line.json
target/release/fuego-drama3 drama3-wav --model-dir CODEC_DIR --request line.json --out line.wav
```

A request, with paths relative to its own file:

```json
{
  "text": "<|speaker:0|> Good evening.",
  "references": [{"text": "<|speaker:0|> The words of the clip.", "codes": "voice.json"}],
  "seed": 7
}
```

`codes` names a file from `drama3-encode` or `drama3`. `drama3-encode` computes in float32. SGLang-Omni computes in BF16 when it serves, so most rows of its codes for the same clip differ. Optional fields: `temperature`, `top_p`, `top_k`, `greedy`, `max_new_frames`. `earlier_takes`, written like `references`, holds lines spoken before this one, oldest first: the model hears the text and the codes of each as earlier turns of the conversation, then speaks `text`. `--max-seq` sets the context of `drama3` (default 16384).

The file `drama3` writes records the request, the prompt rows the engine used, the settings and the result: frames, codes, and `finish_reason`, which is `stop` when the model chose the end token and `length` at the frame limit. It also names the version and commit of the program, the model revision its files were checked against, and the hash of every codes file it read. `made` is `redone` when `earlier_takes` holds one of exactly the same text, otherwise `alone`. The model may draw a code from 1024 to 4095 for the nine codebooks that have 1024 entries. As in the reference, the model hears that code and the codec takes the last entry; the record keeps the code as it was drawn, and `limited_codes` counts such codes if there are any. The record does not identify the program file or the clips; hash those yourself to compare takes. `drama3-wav` reads such a file, or any with the ten lists under `codes`; put the plain lists of `drama3-encode` under that name to hear them. It records the hashes of the codes, the codec and the WAV. A frame limit above 2048, or one that does not fit the context, is refused. Commands that write one output remove an earlier one at that path before they load anything, so a run that fails later leaves none behind. `drama3` and `drama3-prompt` read the request first, because it names other inputs, and leave everything as it is if they cannot. An output path that is also an input, a file of the model or the codec included, is refused.

`drama3-prompt`, `drama3-parity`, `drama3-bench`, `drama3-codec-check`, `drama3-stream-check` and `drama3-encode-check` are for development; `src/commands.rs` describes their inputs.
