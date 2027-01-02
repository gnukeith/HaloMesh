# One resident XDNA2 program

This opt-in build replaces all standalone audio units on a device. It
requires a budget of two columns. Keep the existing separate packages
for independent testing. Never add their contexts to this plan.

On the dev PC set `AIE_BUILD_CPU` to one available logical CPU and run
`./build.sh /absolute/path/to/new-directory` in this directory. The
pinned rootless offline image must already be present. Publish the entire
generated package together, authenticated by its manifest hash. XRT
assigns fresh wrapper metadata, so compare PDI and switch hashes across
builds and ship one build's xclbin with its own manifest.

## Why the column bound holds

One xclbin contains one AIE partition, one PDI and one DPU kernel.
The partition spans two device-relative columns. The four matrix workers
use (0,2) through (0,5) and the packet worker uses (1,2). The packet
column has its own shim DMA and no connections to column zero. Every
matrix transaction programs all four workers' K counts, tails and bias
flags before input, then waits for output on column zero. Every packet
transaction touches only column one and waits for its own reply.

This bounds the requested allocation to two columns when the runtime owns
one context on the device and loads no other programs there. No time
sharing, fixed physical start column or driver overcommit is assumed.
The build verifies the partition width, argument metadata, linked code
bytes inside the PDI, all 102 raw transactions, and both host arithmetic
oracles. Actual driver allocation, other users of the device, on-device
parity, latency and power are outside this offline proof.

## Stock loader contract

* Validate `resident.json`, all hashes, `units == 1`, `cols == 2`, and the
  single kernel HM_AUDIO, instance HMAUDIO, DPU ID 0x904. Register the
  xclbin once and create one hardware context and kernel. Reject a name
  mismatch even if the loader accepts any sole kernel as a hint match.
* In the existing raw-switch loader the switch file is inspected at load.
  The actual instruction BO is supplied per run. Raw instructions give
  no ELF partition-size metadata, so its reported zero cannot certify
  capacity. Use the verified xclbin partition width. Shared access mode
  alone gives no bound on the total width of different contexts.
* Assign the same nonzero unit to slots 0 through 8 and check
  `resident::one_unit`. All aliases use the resident kernel identity.
  The standalone kernel IDs in the included layout and packet headers
  belong only to standalone mode. The runtime needs an explicit resident
  mode to avoid creating separate units or rejecting the new identity.
* Use the six existing GEMM arguments. Opcode is uint64 value 3. Sync
  each verified raw little-endian instruction BO to device once, using
  cacheable memory at argument 1 and uint32 word count at argument 2.
  Data arguments 3, 4 and 5 are host-only in their kernel groups.
  Serialize runs across slots. Sync required inputs to device before
  launch, wait for success, sync outputs back and validate before reuse.
  On error discard the output and fault the unit. Abort and drain pending
  work before releasing runs, BOs and then the one unit. Erasing the
  unit alone does not retire independent BO and run references.

## Select a command

Use a verified entry in `resident.shapes`. The key is
`{enc|dec|bias}_m{M}_k{K}_n{N}`. Validate `resident::Matrix::accepts`
and check the complete logical request against its own sequence bounds.

| Slots | Operation | Padded M |
|---|---|---|
| 0 through 5 | Encoder | 16, 32, 64, 112, 208, 448 respectively |
| 6 | Decoder including a single token | 16 |
| 7 | Packet operations | One command |
| 8 | Biased projection or packed spatial window | Any encoder M |

All matrix paths use the one-column bias layout, including the decoder.
Use logical K and padded N. Copy active rows to A and original W[n,k] to
B at the element offsets in `resident_abi.hpp`. Each 4096-weight tile
has a 64-element suffix, increasing packed B size by 1/64 compared with
the same padded weight dimensions. Zero unused space. Only slot 8 fills
the last suffix for each 64-channel panel with bias. Its switch sets the
third RTP word to one. All other matrix switches clear it and skip the
bias operation. Never reuse incompatible standalone packed BOs. Crop
to active rows and logical channels, including 14965 of 15104 for CTC.
The decoder's padded M of 16 increases work for short requests.

Slot 7 uses the unchanged packet layout in the rowops directory, including
the immutable tables. Select only `resident.rowops.switches` for this PDI.
The standalone packet switch points at a different column. Respect the
worker loop limits of 2,147,483,647 packets and 2,147,483,647 output tiles
per matrix worker before a drained reload. Matrix work consumes
(M / 16) times (N / 64) iterations on each worker per invocation.
