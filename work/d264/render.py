#!/usr/bin/env python3
"""Render a standalone Cargo integration test to stdout. Never edit source.

The unmodified old d221c test module is inserted first, then the additive D264
module. Old failing tests remain byte-identical inside mod d221.
"""
from hashlib import sha256
from pathlib import Path
import sys

pins = {
    'H': ('f4f334933201e6c261fdf951282232e2d1381b189e49fce6bee4462a5baaa334',
          '6cd7099d7885cbf0008ecb118cc724d6edc07966b398ea183f890783d1d0ce41'),
    'D172': ('16d6e046c59719b4835617698ad621ce3114712e430bfe25133d52c3c516ef36',
             '60cfd712312fcf38829a9f6cb94fe7edcef40008b0e9ee572ef66090dae977a1'),
    'D221': ('831f58e25e9612c4dff4bcae15e4bff2d10d5734ad03df550a954dea6b3d7294',
             'b5dea15be721f156a42c3bd76173f591bc125c3558448c10c9d690e3b337bab2'),
}
if len(sys.argv) != 5:
    sys.exit('usage: render.py ARM SOURCE_DIR OLD_D221_TEST_RS D264_TEST_RS')
_, arm, source, old_test_path, d264_test_path = sys.argv
ffi, scheduler = [(Path(source) / 'src' / f'{m}.rs').read_bytes() for m in ('ffi', 'scheduler')]
if (sha256(ffi).hexdigest(), sha256(scheduler).hexdigest()) != pins[arm]:
    sys.exit('Expected exact H, D172 or D221 sources')

# The only worker substitutions are reads of the monotonic clock.
head, worker = ffi.decode().split('impl EngineWorker {')
worker, tail = worker.split('\nimpl FfiBackend {', 1)
expected = {'H': 7, 'D172': 10, 'D221': 11}[arm]
if worker.count('Instant::now') != expected or worker.count('started.elapsed()') != 1:
    sys.exit('unexpected worker clock sites')
worker = worker.replace('Instant::now', 'crate::a155_now').replace(
    'started.elapsed()', 'crate::a155_now().duration_since(started)')
old_test = Path(old_test_path).read_text()
d264_test = Path(d264_test_path).read_text()
marker = 'mod tests {\n    use super::*;'
if tail.count(marker) != 1:
    sys.exit('missing ffi test module')
tail = tail.replace(marker, marker + '\n' + old_test + '\n' + d264_test, 1)

print('//! Generated offline test. Run only the named worker test.')
print('const D172: bool = ' + str(arm == 'D172').lower() + ';')
print('const D221: bool = ' + str(arm == 'D221').lower() + ';')
print('''
use std::time::{Duration, Instant};
thread_local! {
    static CLOCK: std::cell::Cell<Option<(Instant, u64)>> = const { std::cell::Cell::new(None) };
}
fn a155_now() -> Instant {
    CLOCK.with(|c| match c.get() {
        Some((epoch, us)) => epoch + Duration::from_micros(us),
        None => Instant::now(),
    })
}
''')
for name in 'http keys metrics prefix session speculation template tokenizer trace_sink wire'.split():
    print(f'#[path = "../src/{name}.rs"] pub mod {name};')
print('pub mod scheduler {\n' + scheduler.decode() + '\n}')
print('pub mod ffi {\n' + head + 'impl EngineWorker {' + worker + '\nimpl FfiBackend {' + tail + '\n}')
