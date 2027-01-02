set -euo pipefail
bash build.sh "$1" "$2"
for what in negative tests diff protocol staging scrub; do
    rc=0
    /usr/bin/time -f "$what RSS=%M KiB" ./run "$what" > "$what.out" 2>&1 || rc=$?
    cat "$what.out"
    if [[ $what == negative ]]; then
        test "$rc" = 1
        grep -qF 'CHECK failed: got.same(ref,r*out,out)' "$what.out"
    else
        test "$rc" = 0
    fi
done
