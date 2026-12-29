set -eu
# Arguments: base root, candidate root, absolute pack path, fresh output directory.
mkdir "$4"
for arm in A1 B1 B2 A2; do
    case $arm in A*) root=$1 ;; B*) root=$2 ;; esac
    dir=$4/$arm
    mkdir "$dir"
    taskset -c 2-7,10-15 "$root/build/bin/halocline-bench" --engine "$root/build/bin/halocline" \
        --model "$3" -t conv -p 16384 -r 1 --seed 7 --logs "$dir" --fixtures "$root/data/bench" -o json -- \
        --gpu 0 --kv int8 --max-context 32768 --spec 8 >"$dir/bench.json" 2>"$dir/stderr.txt"
done
