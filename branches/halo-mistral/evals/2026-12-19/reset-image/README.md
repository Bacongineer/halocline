# Reset after an image

The engine identified the red square. Its next text reply matched all 48 tokens from a fresh engine.
Both processes used 124 expert slots per layer. Neither reused prompt tokens.
`records.txt` contains the native results and the SHA256 of each set of `T` lines, including newlines.

The image prompt uses the default `Mistral5Template` and Tekken encoding with special tokens.
The user sends the image before the text: “What is the main color of this image? Answer with one word.”
The script replaces the image marker with six rows of six pads and one separator each.
The last separator ends the image. The encoder produced 36 finite vectors of dimension 3072.
The final IDs `35,12799,2` decode to `[/THINK]Red</s>`.

The text prompt omits the first three IDs from `data/bench/conv.ids`.
The saved replay also checks the final answer instead of accepting a color inside the reasoning section.
The first allocation stopped before the image request because available RAM fell below 52 GiB.
The results here use two new processes in a separate allocation with the same admission limit.

## Reset time

`time_reset.py` builds a separate instrumented executable. It uses the Release compile and link commands from Ninja.
Only the copy of `model.cpp` changes. The clock starts on entry to `reset_state`.
It stops after the stream synchronization and the updates to both bounds, before the diagnostic print.
Request time includes that print. It starts before the native request write and ends when the client reads `DONE`.

Each process runs A, B, C, B, A, B with 16 output tokens per request.
A uses `struct.ids`. B uses the text prompt above. C omits the first four IDs from `prose.ids`.
Each reply matched the first 16 tokens from the corresponding [text replay](../reset-text/).
The six hashes in arm 0 also apply to the other arms.

`RESET_ROWS_US` lists target rows, drafter rows and elapsed microseconds. `request_ms` gives the full client time in milliseconds.
The first reset in each process had empty bounds. The other resets took 60.254 to 64.251 microseconds.
The first request in arm 0 took 10688 ms. The larger capacity had 121 expert slots per layer instead of 124.
These are observations on one implementation. They do not isolate the cost of context capacity or establish a speedup.

## Reproduction

Use an isolated card. Start in the source root. Set `CHECKPOINT` to the four original model shards' directory.
Set `PACK` to the text pack and `VISION` to a new path. Use new output directories.

```sh
E=branches/halo-mistral/evals/2026-12-19/reset-image
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 -DHALO_MODELS=mistral5 -DBUILD_TESTING=ON
ninja -C build bin/halocline
python3 tools/convert/mistral5.py --checkpoint "$CHECKPOINT" --out "$VISION" --vision
python3 tools/convert/mistral5.py --checkpoint "$CHECKPOINT" --verify "$VISION"
python3 "$E/imagecheck.py" build/bin/halocline "$VISION" image-results
python3 "$E/time_reset.py" build timer
python3 "$E/time_reset.py" run timer "$PACK" timing-results
```

## Correction to the timing checks (2026-12-20)

The original timer compared arms with each other. It could miss the same wrong reply in every arm.
`time_reset.py` now checks each reply against the ordered hashes in [arm 0](records.txt#L26-L38).
To compare prefixes with the [text replay](../reset-text/), use the first 16 `T` lines of each reply, including newlines.
The full hashes of the longer A and B replies cannot establish prefix equality.

Each reset after the first must cover the previous prompt, not the incoming prompt.
The target bound must cover every prompt row. The drafter bound must cover at least all but the last row.
The last row can lack its next token during prefill. Neither bound may exceed the context capacity.
