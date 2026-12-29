"""Check how CTest reports five GPU tests when no device is visible."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
from xml.etree import ElementTree


def main(build, output):
    names = {f'mistral5_{test}_test' for test in (
        'restore_overlap', 'bf16x', 'device_moe_gpu', 'native_prompt_group', 'colmajor_down')}
    output.mkdir()
    cmd = ['ctest', '--test-dir', build, '-L', 'gpu', '--no-tests=error', '-j', '1',
           '-R', '^(' + '|'.join(sorted(names)) + ')$', '--output-junit', output / 'tests.xml']
    result = subprocess.run(cmd, env={**os.environ, 'CUDA_VISIBLE_DEVICES': '-1'},
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=60)
    (output / 'ctest.log').write_text(result.stdout)
    shutil.copyfile(build / 'Testing/Temporary/LastTest.log', output / 'last.log')
    cases = ElementTree.parse(output / 'tests.xml').findall('.//testcase')
    if sorted(c.get('name') for c in cases) != sorted(names):
        raise ValueError('CTest selected the wrong tests.')
    if any(c.find('skipped') is None for c in cases):
        raise ValueError('CTest must report every no-device exit as skipped.')
    result.check_returncode()
    print('PASS: all five cases reported a skip')


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())
