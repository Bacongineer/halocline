"""Supply the unpack-clocks directory and a new build directory."""
from pathlib import Path
import sys

src, out = map(Path, sys.argv[1:])
out.mkdir()
(out / 'unpack-standalone').symlink_to((src.parent / 'unpack-standalone').resolve(), target_is_directory=True)
recipe = out / 'recipe'
recipe.mkdir()
(recipe / 'profile.py').write_bytes((src / 'profile.py').read_bytes())
text = (src / 'clock.inc').read_text()
for marker in ('check(cudaDeviceSynchronize());', 'Snapshot b(device);'):
    assert text.count(marker) == 1
    text = text.replace(marker, marker + '\n        std::this_thread::sleep_for(std::chrono::milliseconds(3));')
(recipe / 'clock.inc').write_text(text)
