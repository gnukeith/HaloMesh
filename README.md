# HaloMesh experimental archive

Captured January 2, 2027. This catalog preserves independent revisions, including unfinished work, alternatives and rejected experiments. A link opens the files at that revision.

## Start here

- [Active control plane](https://github.com/gnukeith/HaloMesh/tree/d840eef3a6861e4a569b83c79585983e96c66c1c) with the image and replay row budget tests.
- [Local main](https://github.com/gnukeith/HaloMesh/tree/86b83ac1eaa5d98325d8ff235c90012c535ca6a4) and [Wave 4 combined runtime](https://github.com/gnukeith/HaloMesh/tree/20010bf519fabbc3cd975e08dc93f1b9422e3d9e).
- [Runtime, fan control and vocabulary research](https://github.com/gnukeith/HaloMesh/tree/29b5774a3c61ee967e8d7cf801d2252a0c70fb64) from the saved working tree.
- [578 research folders](https://github.com/gnukeith/HaloMesh/tree/c7043563b438b1d47481bb556096d747b052f844) with code, patches, test harnesses and reports.

## Using a snapshot

Fetch the archive and open a revision in a new directory. Replace the example commit with any link ID below.

~~~sh
git fetch origin experiments/archive-20270102
git worktree add --detach ../halomesh-snapshot 20010bf519
~~~

The catalog uses Git parents to retain separate histories. The links represent source snapshots, not a release or an integrated build. Publication copies generalize local identifiers, paths and test credentials. Some reports omit personal workflow notes. Original hashes in historical notes can differ. Private run records, model weights, installed dependencies and build products are excluded.

## Branch history

| Revision | Files at commit |
| --- | --- |
| 10wh-label-purge | [d15242c16f](https://github.com/gnukeith/HaloMesh/tree/d15242c16f96cfa1148ac9fab98c2a50321e6077) |
| 10wh-label-stats | [91ead20be1](https://github.com/gnukeith/HaloMesh/tree/91ead20be17a9b820ec94ee4469e749ef17a12bc) |
| 10wh-sampler-runtime | [d8ef93de38](https://github.com/gnukeith/HaloMesh/tree/d8ef93de38aac8fa5db33d3677c3fabe701ca87e) |
| Armor context budget | [87d70e1548](https://github.com/gnukeith/HaloMesh/tree/87d70e1548db5e0b9a759a46787b6f14bf00a92d) |
| Completion receipt baseline | [84a6be4354](https://github.com/gnukeith/HaloMesh/tree/84a6be4354c67e8744c8bb960462f8ab77d0e3a6) |
| Control plane and native tokenizer | [b57436c522](https://github.com/gnukeith/HaloMesh/tree/b57436c52299ba973a1c7a84e73e5d15824e40fd) |
| DSpine2 B8 | [f7e2d28095](https://github.com/gnukeith/HaloMesh/tree/f7e2d280951d992e78974cc67b21fa4917229dc9) |
| Earlier fairness proof | [ce01e85318](https://github.com/gnukeith/HaloMesh/tree/ce01e8531897524efe64e7c718af069ebc0f03dd) |
| GPU row experiments | [72f0d4a83d](https://github.com/gnukeith/HaloMesh/tree/72f0d4a83d1a62b828cb3cee872ec7224f673f6e) |
| GitHub main at capture | [1dd2978100](https://github.com/gnukeith/HaloMesh/tree/1dd2978100bcfb28c68bd7bead00af401b6a3b7d) |
| Local main at capture | [86b83ac1ea](https://github.com/gnukeith/HaloMesh/tree/86b83ac1eaa5d98325d8ff235c90012c535ca6a4) |
| Scheduling and state reserve | [cd39e9c626](https://github.com/gnukeith/HaloMesh/tree/cd39e9c626b8e644d05a74e08bbe289a11eff1a3) |
| V18 baseline | [b2a42a32e2](https://github.com/gnukeith/HaloMesh/tree/b2a42a32e23fd34396b44a356f75febcdd81e48d) |
| V18.5 selection and recovery | [007fa86d54](https://github.com/gnukeith/HaloMesh/tree/007fa86d54ba7da76b9fd72e488c5b1f373ec7cd) |
| armor-prep-parallel-speedup-review | [696f2c1f44](https://github.com/gnukeith/HaloMesh/tree/696f2c1f44e52ffc4dc7b11e2ec8ccfb3859d2af) |
| bf16-huffman-scale-codec-review | [457d2346cf](https://github.com/gnukeith/HaloMesh/tree/457d2346cf52cc5f04395f16e0c0d0e39873c74c) |
| feat/clean-start | [d840eef3a6](https://github.com/gnukeith/HaloMesh/tree/d840eef3a6861e4a569b83c79585983e96c66c1c) |
| fix-stats-cache-counters | [78c992e31e](https://github.com/gnukeith/HaloMesh/tree/78c992e31e6fdb11841d5fd4767417be4150a329) |
| fix-upload-cancellation-retention | [2137c25202](https://github.com/gnukeith/HaloMesh/tree/2137c2520281dc1ab187d6e4559ee69ee2b35f50) |
| fix/audit-bugs-and-slop | [5d246f224c](https://github.com/gnukeith/HaloMesh/tree/5d246f224c7a63d8fbd598be54cc1f219735a737) |
| format-aware-suffix-split-fix | [72daa58ea3](https://github.com/gnukeith/HaloMesh/tree/72daa58ea395fce205f6ee645ea3e1b4c445e110) |
| g4-upload-runtime-wins | [e8185f743a](https://github.com/gnukeith/HaloMesh/tree/e8185f743af7f0a1bfdaebc73f8a0a8c0e039478) |
| halo13/track-b-concurrency | [bf7c5973fa](https://github.com/gnukeith/HaloMesh/tree/bf7c5973fac25463a67ec86806b07f6deca396e6) |
| halo18/track-b-wave2a | [df6284775c](https://github.com/gnukeith/HaloMesh/tree/df6284775ccee0fd4152dccaebb03baee2d413c3) |
| halo19/moe-traffic-reduction | [e9bed4b526](https://github.com/gnukeith/HaloMesh/tree/e9bed4b52629e3a18e1893bf40aab1b344cfc46c) |
| halo23/track-c-wave2b-on-halo18 | [4db514f154](https://github.com/gnukeith/HaloMesh/tree/4db514f154261e38255c3ae317d70f4d10ce56ad) |
| halo28/wide-dedup | [7138ce22a5](https://github.com/gnukeith/HaloMesh/tree/7138ce22a590a8089483eaff64f2066f803bad74) |
| halo37/pkt-13-control-plane | [b9d8a94cc5](https://github.com/gnukeith/HaloMesh/tree/b9d8a94cc5c905c0b4eb6c25331861661f3d5d93) |
| halo37/track-g-control-plane-integration | [58a8d3c801](https://github.com/gnukeith/HaloMesh/tree/58a8d3c801417cad079ca7ae3898f279d4211841) |
| halo38/patch-a | [f6d30e816f](https://github.com/gnukeith/HaloMesh/tree/f6d30e816f7f240dd1f57aa90bc47e2b133955ec) |
| halo38/patch-b | [0b1e53bd54](https://github.com/gnukeith/HaloMesh/tree/0b1e53bd54f902ead475c8a95ef55465a850377b) |
| halo38/wave4-combined | [20010bf519](https://github.com/gnukeith/HaloMesh/tree/20010bf519fabbc3cd975e08dc93f1b9422e3d9e) |
| halo46/wide-dedup-runner | [91e0672519](https://github.com/gnukeith/HaloMesh/tree/91e0672519215dd02d04c51f4b5c1dbaf15d72a4) |
| halo54/cpp-prefill-integration | [e0971abc75](https://github.com/gnukeith/HaloMesh/tree/e0971abc75641c0bad273dd2eeb81a13432f2e26) |
| halo63/pkt-19-control-plane | [a6526f0850](https://github.com/gnukeith/HaloMesh/tree/a6526f0850720a14dc7ac2ec45740832a59b041b) |
| harness-image-input-rejection | [dd6d74d0af](https://github.com/gnukeith/HaloMesh/tree/dd6d74d0af13f8f8f218da41af40733c3c31bf8b) |
| http-json-disconnect-fix | [c77aad6d70](https://github.com/gnukeith/HaloMesh/tree/c77aad6d70aded58c107899d1af5371449e5d117) |
| live-prefix-queue-win | [2440c58e05](https://github.com/gnukeith/HaloMesh/tree/2440c58e0549b2bea4ef22ded950090e8ba9f3ba) |
| live-prefix-queue-win-1 | [58c0215f08](https://github.com/gnukeith/HaloMesh/tree/58c0215f087873533aa0bb0488a1bb726ee04a67) |
| m1-layer-fusion-kernels | [9e9cfd18c9](https://github.com/gnukeith/HaloMesh/tree/9e9cfd18c9332283d4a6f417de1f0cda1d87526f) |
| native-tokenizer-10x-experiment | [aa2c4dd37c](https://github.com/gnukeith/HaloMesh/tree/aa2c4dd37c9f399ccdd7e003d0b2c680c4f5ce0c) |
| ocr-bit-exact-latency | [34a3433cb1](https://github.com/gnukeith/HaloMesh/tree/34a3433cb1fbb81bc2ed15ecbf5160bd38ca9acb) |
| optimize-admin-key-list | [62d29467f9](https://github.com/gnukeith/HaloMesh/tree/62d29467f9438c67dcd5d0d73a24cd2c03cba928) |
| optimize-admin-key-list-encoding | [0169fd8930](https://github.com/gnukeith/HaloMesh/tree/0169fd8930d259e22f05065275732f179853ee8e) |
| optimize-g4-label-reorder | [09a60c2001](https://github.com/gnukeith/HaloMesh/tree/09a60c2001e6a511e49d405842b6c3b063babf6e) |
| optimize-output-parser-1 | [b713544be6](https://github.com/gnukeith/HaloMesh/tree/b713544be6d85cf183b88eadd4f7b5eb43558697) |
| optimize-suffix-lookup | [e6ffd92bac](https://github.com/gnukeith/HaloMesh/tree/e6ffd92bac7eae108ae9ba1ec0ae1ebbcabf3f7a) |
| optimize-suffix-lookup-1 | [26eeabbb7a](https://github.com/gnukeith/HaloMesh/tree/26eeabbb7ae81d6ec613f1730b04248201570272) |
| rdma-lossless-collectives | [1f7d980351](https://github.com/gnukeith/HaloMesh/tree/1f7d9803515737c8650d403350229c0bbac93233) |
| reduce-quota-pressure | [893a373ff2](https://github.com/gnukeith/HaloMesh/tree/893a373ff2cba06ec4de127c16135161ded55d31) |
| refine-parser-regression | [f4ffb7a36b](https://github.com/gnukeith/HaloMesh/tree/f4ffb7a36b479921278934a42f66673c287ab6e2) |
| scheduler-admission-optimization | [a1ba1655d9](https://github.com/gnukeith/HaloMesh/tree/a1ba1655d94ff8f418d18b11ffd2c6e38ca38928) |
| sharded-gpu-spec-sampling | [fc701100a0](https://github.com/gnukeith/HaloMesh/tree/fc701100a050042eeac4941a424f3e18af4a9cbd) |
| template-render-optimization | [cfa976a6ec](https://github.com/gnukeith/HaloMesh/tree/cfa976a6ec53611317ac2271731a6e39b3ba44de) |
| token-floor-drafts-proof | [3ecd941a60](https://github.com/gnukeith/HaloMesh/tree/3ecd941a60ccb1304ae00097bdb98015d3515ae5) |
| wave12/lossless-breakthrough | [987906361c](https://github.com/gnukeith/HaloMesh/tree/987906361c0093345e7bc5d8bbc5ade995843c91) |
| wave2-ctl-fairness-armor | [0bb7f28e77](https://github.com/gnukeith/HaloMesh/tree/0bb7f28e774d64ec15ab319b172cb9b1078a3f6d) |
| wave2-runtime-integration | [371f08e83a](https://github.com/gnukeith/HaloMesh/tree/371f08e83ac7f5084e07452ddc3261e7c070b17f) |
| xdna2-audio-release-hardening | [a7fce663b5](https://github.com/gnukeith/HaloMesh/tree/a7fce663b5b9e8992846e8e4f416d81648296745) |

## Working snapshots

Identical snapshots share a link. The source for each prototype reflects its own state at capture.

| Experiment | Files at commit |
| --- | --- |
| armor-c2-consent-preflight | [7f806bc554](https://github.com/gnukeith/HaloMesh/tree/7f806bc55439ff9e3a5fc197a9c7cae3720c7855) |
| attention-width-parity-fix | [6a2f0ab6c4](https://github.com/gnukeith/HaloMesh/tree/6a2f0ab6c4ee9dc334159cb2b633f9d9381a8d39) |
| audio stream feed test | [e3d46338d2](https://github.com/gnukeith/HaloMesh/tree/e3d46338d23db2b8de96522cd9f36ee54ec3f49c) |
| audio-contract-regression-tests | [263178b5eb](https://github.com/gnukeith/HaloMesh/tree/263178b5eb09306430e104a489169f6f0f7fc11c) |
| audio-npu-stream-routing | [758bd9edf7](https://github.com/gnukeith/HaloMesh/tree/758bd9edf766c3e9d30ee36b5d09f3b92696d4de) |
| audit-eval8-patch-interactions | [c42d65911e](https://github.com/gnukeith/HaloMesh/tree/c42d65911e22727d4b82cf68b6f50a0444ab4d63) |
| audit-runtime-teardown-lifetime | [d6b1d66873](https://github.com/gnukeith/HaloMesh/tree/d6b1d668732f91bafd016d9e97d319f1d96b27de) |
| audit-transfer-exactness | [d540d3de23](https://github.com/gnukeith/HaloMesh/tree/d540d3de230915496d8990e835c2706c2c3c934c) |
| bf16-runtime-dispatch-sampling | [1eeb906d18](https://github.com/gnukeith/HaloMesh/tree/1eeb906d18942da99113300693f870c848c8e2ae) |
| bounded-telemetry-transport | [ede282e335](https://github.com/gnukeith/HaloMesh/tree/ede282e33538d362c104199103e8c80862cac50f) |
| control-plane-scheduling | [030c30f5ec](https://github.com/gnukeith/HaloMesh/tree/030c30f5ecfb59eb94559b7b5e5fbeaa2ee94df5) |
| cpu-bf16-oracle-sharding | [21ec4fe5b1](https://github.com/gnukeith/HaloMesh/tree/21ec4fe5b14491231afb64d25439f0d8d181ca6c) |
| cpu-ocr-crop-batching | [9698d3b32f](https://github.com/gnukeith/HaloMesh/tree/9698d3b32fe0a42d0c955709659ab8a8bf86167a) |
| defensive-inference-fixes | [6f2208eff1](https://github.com/gnukeith/HaloMesh/tree/6f2208eff144aeea6a1675ea08a19c5916416eec) |
| dense-u2-camping | [e0ba78e1f2](https://github.com/gnukeith/HaloMesh/tree/e0ba78e1f28fcb61a609d4adb16acd035807231f) |
| deterministic-sharded-sampling-tests | [10110db25c](https://github.com/gnukeith/HaloMesh/tree/10110db25c2e4aa460d62688d3b434ec619f4dc8) |
| engram-avx512-codec | [3ac95244b1](https://github.com/gnukeith/HaloMesh/tree/3ac95244b1578e0c92a0f573252b5c394abef209) |
| engram-wkv-replication | [1b4fc0ce06](https://github.com/gnukeith/HaloMesh/tree/1b4fc0ce064a1c505176694ae05d61816a9a7421) |
| feat/clean-start | [d840eef3a6](https://github.com/gnukeith/HaloMesh/tree/d840eef3a6861e4a569b83c79585983e96c66c1c) |
| fix-consent-token-budget-guards | [92e531c616](https://github.com/gnukeith/HaloMesh/tree/92e531c616576c304e46fb701532a2fa9138c673) |
| fix-grouped-moe-edge-parity | [3ada5c973c](https://github.com/gnukeith/HaloMesh/tree/3ada5c973c635a0cbf12bce21fe132c59b80f22a) |
| fix-stepmask-row-validation | [4574f993c0](https://github.com/gnukeith/HaloMesh/tree/4574f993c0bde83b77d43689f6103f9868d180c0) |
| fix/prefill-row-capacity | [e51b228792](https://github.com/gnukeith/HaloMesh/tree/e51b228792ce62a486432822d69e4d2682a6e569) |
| fix/vision-reuse-b8 | [99eed2831c](https://github.com/gnukeith/HaloMesh/tree/99eed2831cb61f86113a960b111ee55d69bc500b) |
| halo-flash-a1-model-capture | [9e2398579c](https://github.com/gnukeith/HaloMesh/tree/9e2398579c13bcfc5425f33eae12fb219461e218) |
| halo-w3a/dist-index-kernels | [52c9fb41c8](https://github.com/gnukeith/HaloMesh/tree/52c9fb41c80f03780379849e65ca0f0b601c5033) |
| halo22-prefill-overlap-engram | [680fad06cb](https://github.com/gnukeith/HaloMesh/tree/680fad06cb507881b22173656fdcc300b2e178ea) |
| halo23/track-c-wave2b | [08c133cf73](https://github.com/gnukeith/HaloMesh/tree/08c133cf739fb655c0dc3d6a0299f769b8b980ef) |
| halo23/track-c-wave2b-on-halo18 | [7a24082c82](https://github.com/gnukeith/HaloMesh/tree/7a24082c82f7e9862fd78184e6008f441d10f376) |
| halo34/rdma-wire-rate | [53cdce088c](https://github.com/gnukeith/HaloMesh/tree/53cdce088ccc0eae52a537eba80fdaef10af9403) |
| halo45/moe-a36-tile-reuse | [af6c927f98](https://github.com/gnukeith/HaloMesh/tree/af6c927f9889a11c5544734be2f1670abecf7628) |
| halo49/mla-bank-direct-feed | [63cdf3e76c](https://github.com/gnukeith/HaloMesh/tree/63cdf3e76c1a950912bc08e43a96d6e0e007c0b4) |
| haloflash-independent-qa | [39dd07159b](https://github.com/gnukeith/HaloMesh/tree/39dd07159b7932dbb38ad816fb08da302019c7a4) |
| haloflash-python-qa | [6e3ff4e8bf](https://github.com/gnukeith/HaloMesh/tree/6e3ff4e8bf5c414acf50d00b18e1781874bc2004) |
| hardening | [f98966282e](https://github.com/gnukeith/HaloMesh/tree/f98966282e9591cfb53d2f8a44883e60f2cd299b) |
| hip-grouped-moe-exact-optimizations | [f798b843f0](https://github.com/gnukeith/HaloMesh/tree/f798b843f0990e137781ad6a7b6afd3a3ee6caa8) |
| hmz3-v2-exact-sampling | [9be79fe27c](https://github.com/gnukeith/HaloMesh/tree/9be79fe27ccc8f0671d7eb89e22d1d774d43e00f) |
| hsa-aql-tier1-fusions | [523a58ca1f](https://github.com/gnukeith/HaloMesh/tree/523a58ca1f3e5133cd84da5e7eb4c609e4163153) |
| implement-aql-dispatch-path | [babefabb6b](https://github.com/gnukeith/HaloMesh/tree/babefabb6b0ed1e7f155220ea4a816c4948c514b) |
| integrate-ocr-layout-recognizer | [84a9d8cf5f](https://github.com/gnukeith/HaloMesh/tree/84a9d8cf5f9003f3650b1f27a86a5875aed703d0) |
| kernel and runtime working snapshot | [33a43c2bcc](https://github.com/gnukeith/HaloMesh/tree/33a43c2bcc68d97c54fb1ccde4be42ed79ab8163) |
| mistral | [6907ae702f](https://github.com/gnukeith/HaloMesh/tree/6907ae702fc0f36f8615cc59efaea6a51765d21b) |
| moe-dcut-owner-fairness | [a1df89f852](https://github.com/gnukeith/HaloMesh/tree/a1df89f85212046e6380c76727a3cc234d329572) |
| nano-admit | [73c11f5b47](https://github.com/gnukeith/HaloMesh/tree/73c11f5b474135edbccbbc4bc96b2427ff50042e) |
| nano-armor | [ac518fe9d3](https://github.com/gnukeith/HaloMesh/tree/ac518fe9d3ead4cfdc3b2a4ab0d4aab7a673244a) |
| nano-arrivals | [7cd165cd85](https://github.com/gnukeith/HaloMesh/tree/7cd165cd85649928d0ab6fc64f10ef8eb2ea92d9) |
| nano-attn | [6bef61cb51](https://github.com/gnukeith/HaloMesh/tree/6bef61cb51e5d041f37a0b61aefcc5edfd9c15fa) |
| nano-batch | [d5b1d8ac9b](https://github.com/gnukeith/HaloMesh/tree/d5b1d8ac9bd387534c4598bf77e8f4350af12d17) |
| nano-combined | [7a339e7a14](https://github.com/gnukeith/HaloMesh/tree/7a339e7a142b54e1c137333b558fc10a4357e780) |
| nano-combined, nano-coding | [5d5cb509bf](https://github.com/gnukeith/HaloMesh/tree/5d5cb509bfaab06988346d9c654030ad6d7b520f) |
| nano-commitstep | [fa3bdbee36](https://github.com/gnukeith/HaloMesh/tree/fa3bdbee363c55e88233ff815f26a059dc69a390) |
| nano-dense | [19fe2c5435](https://github.com/gnukeith/HaloMesh/tree/19fe2c5435280cdccd186b580aa4f8e791c13b5d) |
| nano-dispatch | [c8ca26adc5](https://github.com/gnukeith/HaloMesh/tree/c8ca26adc519c3fa9b20c55c6e77da6e97f76563) |
| nano-dot | [a6fecdf7c6](https://github.com/gnukeith/HaloMesh/tree/a6fecdf7c6e9659354d8813a008a51b997f83d93) |
| nano-early | [d62750e5c5](https://github.com/gnukeith/HaloMesh/tree/d62750e5c562f836013ca7d7c75860b930969d03) |
| nano-elapsed | [272245ddda](https://github.com/gnukeith/HaloMesh/tree/272245dddad6cb97d4721d0ecfbae1dbbd86cc10) |
| nano-experts | [ea44618da5](https://github.com/gnukeith/HaloMesh/tree/ea44618da59ad31b8ea6e786d1be2109ff151bbf) |
| nano-experts, nano-gather, nano-unit, nano-up | [227febd55f](https://github.com/gnukeith/HaloMesh/tree/227febd55fe4fc1836fbabafb8337ff2ffc3748c) |
| nano-fast-core | [fd241e0499](https://github.com/gnukeith/HaloMesh/tree/fd241e0499fab355818c5edef820d4073df176df) |
| nano-fast-df | [c092928780](https://github.com/gnukeith/HaloMesh/tree/c0929287802da21f273523908ca08b1302e12a49) |
| nano-fast-mtp | [89e7479934](https://github.com/gnukeith/HaloMesh/tree/89e74799341e1ec499f9c3ad4b2cfe99b4c495e1) |
| nano-fast-two, nano-local-group-20270101 | [b59bdbb3fe](https://github.com/gnukeith/HaloMesh/tree/b59bdbb3fec9c3f39e6d32374b231d779c0bc912) |
| nano-finite | [fdc08f97b8](https://github.com/gnukeith/HaloMesh/tree/fdc08f97b8897d7c6ed797ddafd7feb01f198c03) |
| nano-gate | [581ef9e3cd](https://github.com/gnukeith/HaloMesh/tree/581ef9e3cd96468e710f940e600a5688053746f9) |
| nano-gguf-native | [2091fde1fe](https://github.com/gnukeith/HaloMesh/tree/2091fde1fee353cb56f83100dcc0b1c845857a9b) |
| nano-grid | [351dbad5e2](https://github.com/gnukeith/HaloMesh/tree/351dbad5e21cc2f1e47adb31858ab30208d64e1d) |
| nano-head | [6ca880131d](https://github.com/gnukeith/HaloMesh/tree/6ca880131db2b2ebc569268995fea5fae17316fa) |
| nano-limits | [909f2e2bb0](https://github.com/gnukeith/HaloMesh/tree/909f2e2bb006c2fd50bbbc8c63103917e17e10b9) |
| nano-local-admission-20270101 | [4a414968f8](https://github.com/gnukeith/HaloMesh/tree/4a414968f84b19894f77c908de365a3eb5f77f22) |
| nano-local-expert-20270101 | [c8b70b0b2e](https://github.com/gnukeith/HaloMesh/tree/c8b70b0b2e8cf24627b57a87884d2739ec21f691) |
| nano-local-projections-20270101 | [af3456c960](https://github.com/gnukeith/HaloMesh/tree/af3456c960d2cec6feb83ad8325c78b88a483da9) |
| nano-local-rows-20270101 | [16c5af1374](https://github.com/gnukeith/HaloMesh/tree/16c5af13741991cd4258995136c396be46c415db) |
| nano-local-single-20270101 | [8f4c446ddb](https://github.com/gnukeith/HaloMesh/tree/8f4c446ddb624e52156b5a4c0960da6aab70184f) |
| nano-local-verify-20270101 | [382e10647c](https://github.com/gnukeith/HaloMesh/tree/382e10647c649f63c2865aaeaf5edb59268a2478) |
| nano-long | [581248ba49](https://github.com/gnukeith/HaloMesh/tree/581248ba49e17284b3b32c2f679ef1d3b1fa4e51) |
| nano-owners | [1bff64750d](https://github.com/gnukeith/HaloMesh/tree/1bff64750de78e8ee23893b2e387f3cfb09b214d) |
| nano-owners, nano-retain | [2e07c9994d](https://github.com/gnukeith/HaloMesh/tree/2e07c9994d3f4e2a51f8bc0757f659c4948f7625) |
| nano-packed | [71850459d8](https://github.com/gnukeith/HaloMesh/tree/71850459d8da6264d9ff67268878e225faa78a46) |
| nano-pick | [975bbe390a](https://github.com/gnukeith/HaloMesh/tree/975bbe390a96356a3d31182377a12ba2d77e2acc) |
| nano-prompt | [a3607d0dc7](https://github.com/gnukeith/HaloMesh/tree/a3607d0dc70793a83d2eeff5551671e2bbe3048d) |
| nano-q8 | [879a8c7e54](https://github.com/gnukeith/HaloMesh/tree/879a8c7e5488fd87e23d34a44f90cb193c8de006) |
| nano-route, nano-route-check | [21100e0f07](https://github.com/gnukeith/HaloMesh/tree/21100e0f0713cced7d1d61c1740ece2453839b64) |
| nano-sampled | [535fbc6845](https://github.com/gnukeith/HaloMesh/tree/535fbc6845cde59bdd3ed818da3443bef0197023) |
| nano-schedule | [4dd3f92015](https://github.com/gnukeith/HaloMesh/tree/4dd3f92015ac910c2d98ee2e8d3d7504f3d7f35e) |
| nano-spacing | [a581dfcb0e](https://github.com/gnukeith/HaloMesh/tree/a581dfcb0e6c386a340d00ebcef9263d1d827ee4) |
| nano-spec | [3be88cfc93](https://github.com/gnukeith/HaloMesh/tree/3be88cfc93a66c0df92ebab480e5899bc0e7b0f3) |
| nano-speed | [d84ecd4b66](https://github.com/gnukeith/HaloMesh/tree/d84ecd4b66272e75e2e67dde0445e4e5a5746ee6) |
| nano-sprint, nano-index, nano-load, nano-multicode, nano-sparse, nano-link, nano-stream | [eeb43dd0b4](https://github.com/gnukeith/HaloMesh/tree/eeb43dd0b423ccdb03a43bd1d7882fdfbed33a4f) |
| nano-src | [1945cba37c](https://github.com/gnukeith/HaloMesh/tree/1945cba37c043d77098ea10a5f1f279fa5375630) |
| nano-src | [8fa8f447fd](https://github.com/gnukeith/HaloMesh/tree/8fa8f447fd80f59b7e170ec2824f7eb5a753d655) |
| nano-stream | [536ccf16a5](https://github.com/gnukeith/HaloMesh/tree/536ccf16a56a45b45141c34f8ed7c013f5e7816d) |
| nano-stream-gate | [d35f363570](https://github.com/gnukeith/HaloMesh/tree/d35f363570c91e7b8ca3a4d3025851d54d7ca770) |
| nano-terminal | [0a801f034f](https://github.com/gnukeith/HaloMesh/tree/0a801f034f8b3f323ffff6ef246f0c1863cc8c9b) |
| nano-tile | [803ca71067](https://github.com/gnukeith/HaloMesh/tree/803ca71067a7b8d03fc1157f496bdebb6d6ac579) |
| nano-verify-batch | [f4555e3531](https://github.com/gnukeith/HaloMesh/tree/f4555e35314e8a92b9e9a13b47608b9e758f635b) |
| nano-wide | [15d62d1148](https://github.com/gnukeith/HaloMesh/tree/15d62d1148ec336af6190a0dd636c6e9e520a232) |
| nano-work | [ddba732c58](https://github.com/gnukeith/HaloMesh/tree/ddba732c58d41fe23b1d2c71faa7b4d06297d436) |
| native-cpu-layoutv4 | [674d0f735c](https://github.com/gnukeith/HaloMesh/tree/674d0f735cba144fcd0c77655ed5c40f523671ce) |
| native-cpu-ocr-route | [509dc75a1a](https://github.com/gnukeith/HaloMesh/tree/509dc75a1a0f5715bc7593976e73917d9ca9d64a) |
| native-rust-prefill-validation | [5b030119bc](https://github.com/gnukeith/HaloMesh/tree/5b030119bc6b6ba26942e15f3c57c94e36ebb0ad) |
| native-stt-graph-parity | [78756be787](https://github.com/gnukeith/HaloMesh/tree/78756be787e4669b27b5813950fa75ded1588444) |
| ocr-batch-parity | [7ea1abe6bb](https://github.com/gnukeith/HaloMesh/tree/7ea1abe6bb5437976e709d19974cadc7ccce9689) |
| optimize-ocr-cpu-kernel | [7f84d9a0a1](https://github.com/gnukeith/HaloMesh/tree/7f84d9a0a10837e080282d5365d303f6c60dc733) |
| p7-forward-parity | [fb78f99698](https://github.com/gnukeith/HaloMesh/tree/fb78f9969860630a7e2e1daf451ffc07c8f9e753) |
| paddleocr-vl-native-cpu | [92bc42db9d](https://github.com/gnukeith/HaloMesh/tree/92bc42db9d2fb4c3a20cc615bf629f13f05b9759) |
| perf/dfly2-fast | [12944e9813](https://github.com/gnukeith/HaloMesh/tree/12944e98131b300903facdb4085f6a4d43095610) |
| perf/dspine-b8-correction | [81714d2af7](https://github.com/gnukeith/HaloMesh/tree/81714d2af7142a86a5034bbc2cb0aa76eb600a73) |
| perf/suffix-window-b8 | [7271604e81](https://github.com/gnukeith/HaloMesh/tree/7271604e81a89cbc93fa0371f5e478504e786f76) |
| pod6-cpu-kernels-tp3 | [1b7a2bf4c1](https://github.com/gnukeith/HaloMesh/tree/1b7a2bf4c102ae14fb18d816fc12123968f6e22a) |
| ppdoclayout-f32-reference, ocr-native-golden-tests | [192b7909a2](https://github.com/gnukeith/HaloMesh/tree/192b7909a2cbaf5b6f66b5aaf6c97810d9af0206) |
| research/archive-delivery-audit | [e3a254cb29](https://github.com/gnukeith/HaloMesh/tree/e3a254cb29fab86f76a30e024b2ee39970b89cac) |
| research/evaluation-8 | [4f64d87541](https://github.com/gnukeith/HaloMesh/tree/4f64d87541ebdd19ab6d398638eb1030a14f1bf7) |
| review-aql-launch-path | [8a40d78872](https://github.com/gnukeith/HaloMesh/tree/8a40d78872b773871d80e72f830fe72d29735404) |
| review-audio-vision-revocation | [91a87caa02](https://github.com/gnukeith/HaloMesh/tree/91a87caa0285b771e8bc60b4e911b8ee8c1cf124) |
| review-crop-batching-correctness | [05d9232e54](https://github.com/gnukeith/HaloMesh/tree/05d9232e54030e3bdf091841c19c0943e3232da3) |
| review-layout-f32-proof | [3a1114916d](https://github.com/gnukeith/HaloMesh/tree/3a1114916db6388f2a666d14e56b1b3f4c3fc80d) |
| review-p6-independent-verification | [3af273db74](https://github.com/gnukeith/HaloMesh/tree/3af273db7464070e9f2ead427bc0dae9463fc365) |
| review-p7-parity | [711cdb4890](https://github.com/gnukeith/HaloMesh/tree/711cdb4890504f1e14c0bb5f7ea1c429a3cb276d) |
| review-prefill-parity-corners, audit-ocr-candidate, review-kernel-runtime-patches, wave17-independent-qa, verify-ocr-roofline | [68c1914bf6](https://github.com/gnukeith/HaloMesh/tree/68c1914bf6fa3892d8add66c9a9348f6f56289d5) |
| review-sse-revocation-cancel | [711791620f](https://github.com/gnukeith/HaloMesh/tree/711791620f1c888ffde3ea2f6ebaf0889b8b75f5) |
| review-wave17-sampling-codec | [1801f9fbf7](https://github.com/gnukeith/HaloMesh/tree/1801f9fbf7b40ee9b605fb59eb26395a98f45feb) |
| rocm-aql-deterministic-tests | [242f012264](https://github.com/gnukeith/HaloMesh/tree/242f012264a0b670efe8ff0150fe215c4aa68484) |
| runtime, fan control and vocabulary tools | [29b5774a3c](https://github.com/gnukeith/HaloMesh/tree/29b5774a3c61ee967e8d7cf801d2252a0c70fb64) |
| runtime-integration, research/evaluation-9 | [a83fc538b6](https://github.com/gnukeith/HaloMesh/tree/a83fc538b63f29b5a553fd48ab20a63faeec0e2d) |
| sharded-sampling-hmz-port | [c9ca3860bc](https://github.com/gnukeith/HaloMesh/tree/c9ca3860bc34ec69ebe3f6bc585d3704db0682fb) |
| shared prefill test | [c7898f7f05](https://github.com/gnukeith/HaloMesh/tree/c7898f7f057ec7be55b808fd626b6aac31e62858) |
| streaming audio prototype 1 | [39c4626b10](https://github.com/gnukeith/HaloMesh/tree/39c4626b10df5903c1b3b4e3487d9201acd5ec26) |
| streaming audio prototype 10 | [ad20a0cb56](https://github.com/gnukeith/HaloMesh/tree/ad20a0cb5604f03dc1bca76d61b950ca5d130137) |
| streaming audio prototype 11 | [1fc792d93c](https://github.com/gnukeith/HaloMesh/tree/1fc792d93c3f059a07883e733f5a73b61de5e0b2) |
| streaming audio prototype 2 | [fdb0b88b63](https://github.com/gnukeith/HaloMesh/tree/fdb0b88b63323181469042f17ce2c447ed2f8802) |
| streaming audio prototype 3 | [545dd0d5a1](https://github.com/gnukeith/HaloMesh/tree/545dd0d5a16f7e5f282b4395eb95afdfad6f5474) |
| streaming audio prototype 4 | [ffbe759f32](https://github.com/gnukeith/HaloMesh/tree/ffbe759f32d6ccc8ad6bd1fee9571fcecb838a68) |
| streaming audio prototype 5 | [8b5f6f1224](https://github.com/gnukeith/HaloMesh/tree/8b5f6f12241d9eac1e7c2097ef44100d7cfbf27f) |
| streaming audio prototype 6 | [b3b500c612](https://github.com/gnukeith/HaloMesh/tree/b3b500c612b6903d7ed8bfd14d96aee57b203952) |
| streaming audio prototype 9 | [48c46a2526](https://github.com/gnukeith/HaloMesh/tree/48c46a25263e277e206e2fb4e8d843147a419a20) |
| verify-greedy-width-equivalence | [c55c8c2cf1](https://github.com/gnukeith/HaloMesh/tree/c55c8c2cf1515e0e69fdba81fb94c66f95def1fd) |
| vision-bf16-dispatch-attn | [e621b03b39](https://github.com/gnukeith/HaloMesh/tree/e621b03b3918982be3446561abe6ba00539ad62e) |
| vision-exact-reclamation | [eda0c21fff](https://github.com/gnukeith/HaloMesh/tree/eda0c21fff006d443d09b02e65a9201315966ff9) |
| vision-slice-yield-scrub | [b5ae00e9d9](https://github.com/gnukeith/HaloMesh/tree/b5ae00e9d9bb7997ff1a63297d5037c7534bf3b0) |
| wave17-oracle-budget-audit | [27b58324e6](https://github.com/gnukeith/HaloMesh/tree/27b58324e632a81f26d29210fe820e1a3d308d8e) |
| wire-native-ocr-routes | [f3c9fbd1f6](https://github.com/gnukeith/HaloMesh/tree/f3c9fbd1f67b8025a1ebafcec7e1b9d3dd25bd12) |
| xdna-deepseek-wiring | [7c0f309aef](https://github.com/gnukeith/HaloMesh/tree/7c0f309aef7f5b43f63286bfbe2d533f6e617ae2) |
| xdna2-aie2p-gemm-dma, xdna2-npu-audio-backend | [cdb3269632](https://github.com/gnukeith/HaloMesh/tree/cdb32696327dd093a17d01fd4392b7c206858d22) |
| xdna2-bf16-audio-gemm | [4c1546c21a](https://github.com/gnukeith/HaloMesh/tree/4c1546c21a0358d4c36672282509bc9148a7fdef) |
| xdna2-xrt-host-runtime | [5d8c68b0f6](https://github.com/gnukeith/HaloMesh/tree/5d8c68b0f602cc3fb1126a18e9af2582d241ba21) |
