#!/usr/bin/env bash
# From the checkout root, inside an isolated GPU allocation: bash steps.sh BUILD PACK NEW_DIRECTORY
set -euo pipefail
build=$1 pack=$2 dest=$3
here=$(dirname "$0")
mkdir "$dest"
sha256sum "$build/bin/halocline" "$build/mistral5_draft_restore_test"
"$build/mistral5_draft_restore_test" "$pack" >"$dest/session.txt" 2>&1
cat "$dest/session.txt"
ids=$(<data/bench/struct.ids)
for ctx in 8192 170; do
    for width in 0 1 2 3 4; do
        if ((ctx == 170 && width > 0 && width < 4)); then continue; fi
        stem=$dest/$ctx-$width
        extra=()
        if ((width)); then extra=(--draft-window "$width" --draft-log "$stem.log"); fi
        coproc ENGINE { exec "$build/bin/halocline" --model "$pack" --serve --max-context "$ctx" \
            --expert-cache 500 --spec 4 "${extra[@]}" 2>"$stem.err"; }
        pid=$ENGINE_PID
        while IFS= read -r line; do
            echo "$line"
            case $line in
                READY\ *) printf 'GEN 64 temperature=0 %s\n' "$ids" >&"${ENGINE[1]}" ;;
                DONE\ *|ERR*) printf 'QUIT\n' >&"${ENGINE[1]}" ;;
            esac
        done <&"${ENGINE[0]}" >"$stem.out"
        wait "$pid"
        grep 'slots per layer' "$stem.err"
        grep '^DONE 64 98 ' "$stem.out"
        if ((width)); then
            python3 "$here/check.py" "$dest/$ctx-0.out" "$stem.out" "$stem.log" "$width"
        fi
    done
done
