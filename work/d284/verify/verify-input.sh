set -euo pipefail
cd "$Y"; printf '%s\n' 'a52b7fdd24c1ecadf0aaec499d22e0f3a5d6f1506e8d46633e5fa1af31651a17  manifest.sha256' '1e60300649ac8ec1f445ba2e8c7e57db80c01cb083722910a0bcaf0cb61f0167  candidate.patch' | sha256sum -c -; sha256sum -c --quiet manifest.sha256; echo "Manifest OK"
sha256sum manifest.sha256 candidate.patch
diff -qr base candidate || test $? -eq 1
sha256sum candidate/runtime/{src/dspine2.cpp,src/runtime_internal.hpp,tests/test_runtime.cpp}
