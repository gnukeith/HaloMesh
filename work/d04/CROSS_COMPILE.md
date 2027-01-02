# D04 offline cross-compile instructions

Everything here runs on a development CPU. No device, no network, no large build,
no package install. Paths are relative to `work/d04/` unless stated.

## 0. Inputs

- read-only reference tree: `/tmp/hm-delivery-study.CoKUaGGX/review/reference-v8/kernels`
- the patch: `out/d04.patch` (8 files, +307/-38, sha256 `4fa5ded7763078fb2da671032a20e319af14b329ca18fdda1cd93c942d9ae7bb`)
- the generator that produced it: `proto/mkpatch.py` plus `proto/engram_operand.hpp`

## 1. Get a patched tree

Either regenerate the private scratch copy and the diff:

```sh
python3 -I -B proto/mkpatch.py      # writes proto/v8/ and out/d04.patch
```

or apply the patch to a copy of your own:

```sh
cp -a /tmp/hm-delivery-study.CoKUaGGX/review/reference-v8/kernels /tmp/v8-d04
cd /tmp/v8-d04 && git apply -p1 <path-to>/out/d04.patch
```

Both were checked: regeneration is deterministic (a clean-room wipe reproduced
byte-identical `out/d04.patch`, `out/diff.log` and `out/manifest.txt`), and
`git apply --check -p1` plus `patch -p1 --dry-run` both returned 0 against a fresh
copy of the reference tree.

## 2. Front-end checks that were run here (no code generation)

All five returned the expected status; the log is `out/syntax.log`
(sha256 `ae06ad3d79bc9f6e05be0850ba5ce846627886e71916b3b70aa18b1ab16720ff`).

```sh
K=proto/v8
hipcc --offload-arch=gfx1151 -std=c++20 -O3 -DNDEBUG -Wall -Wextra \
  -fPIC -fvisibility=hidden -I $K/include -DHM_TARGET_ARCH=gfx1151 \
  -DHM_TARGET_WGPS=20 -DHM_TIER1_EAGER_FUSIONS=0 -fsyntax-only $K/hip/linear.hip

hipcc --offload-arch=gfx1151 -std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror \
  -Wno-unused-command-line-argument -fPIC -fvisibility=hidden -fno-fast-math \
  -ffp-contract=off -DHM_TIER1_EAGER_FUSIONS=0 -I $K/runtime/include -I $K/include \
  -I $K/transport/include -fsyntax-only $K/runtime/src/runtime_ops.hip

for f in forward workspace prefix; do
  clang++ -std=c++20 -fsyntax-only -Wall -Wextra -Werror -fno-fast-math \
    -ffp-contract=off -D__HIP_PLATFORM_AMD__ -DHM_TIER1_EAGER_FUSIONS=0 \
    -I $K/runtime/include -I $K/include -I $K/transport/include -I $K/runtime/src \
    $K/runtime/src/$f.cpp
done
```

The flag split is the project's own: `hip/*.hip` is built without `-fno-fast-math`
and without `-ffp-contract=off` (`kernels/CMakeLists.txt:31`), while
`runtime/src/runtime_ops.hip` is built with both and with `-Werror`
(`runtime/CMakeLists.txt:63-66`). Neither conversion site contains a multiply-add,
so contraction has nothing to contract there.

## 3. Proof that these checks reach the device front end

A `-fsyntax-only` run that silently stops after the host job would prove nothing
about device code, so that was tested rather than assumed. Appending a
device-only syntax error to the patched translation unit:

```sh
printf '%s\n' '#if defined(__HIP_DEVICE_COMPILE__)' \
  '__device__ int d04_probe_injected(int x) { return x + ; }' '#endif' >> $K/hip/linear.hip
hipcc --offload-arch=gfx1151 -std=c++20 -O3 -DNDEBUG -fPIC -fvisibility=hidden \
  -I $K/include -DHM_TARGET_ARCH=gfx1151 -DHM_TARGET_WGPS=20 \
  -fsyntax-only $K/hip/linear.hip      # must fail
```

It failed at the injected line with `1 error generated when compiling for gfx1151`,
so the gfx1151 device front end does parse the patched `linear.hip`. The probe copy
was removed afterwards; nothing in the patch depends on it.

What this does not prove: register pressure, occupancy, instruction selection,
LDS layout and launch behaviour. Those need object code.

## 4. What the coordinator still has to run (not run here)

The brief for D04 allows no large compile and no device, so the patch has only been
through the front end. Before any performance claim:

1. Build the two device translation units to object code with the project's own
   flags, on the dev machine, cross-targeting the cluster GPU architecture:

   ```sh
   hipcc --offload-arch=gfx1151 -std=c++20 -O3 -DNDEBUG -fPIC -fvisibility=hidden \
     -I include -DHM_TARGET_ARCH=gfx1151 -DHM_TARGET_WGPS=20 \
     -DHM_TIER1_EAGER_FUSIONS=0 -c hip/linear.hip -o linear.o
   hipcc --offload-arch=gfx1151 -std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror \
     -Wno-unused-command-line-argument -fPIC -fvisibility=hidden -fno-fast-math \
     -ffp-contract=off -DHM_TIER1_EAGER_FUSIONS=0 -I runtime/include -I include \
     -I transport/include -c runtime/src/runtime_ops.hip -o runtime_ops.o
   ```

   or build the normal CMake targets against the patched tree, which is the better
   check because it also links the host side.
2. Disassemble the two objects and count what the operand path costs in instructions,
   for example with `llvm-objdump -d --mcpu=gfx1151`, comparing the stock and patched
   `gemv` / `small_gemm` / `gemm` and `k_dequant_engram` bodies.
3. Only then, on isolated hardware and after the mandatory pre-deploy review gate,
   run the paired control/candidate protocol in `REPORT.md` section 10.

## 5. Cleanup

`proto/v8/`, `out/diff`, `out/*.inc` and `out/manifest.log` are regenerable and were
cleared from this worktree. `out/d04.patch`, `out/diff.log`, `out/manifest.txt` and
`out/syntax.log` are the kept evidence.
