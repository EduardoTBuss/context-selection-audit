#!/usr/bin/env bash
# Launch the LLM evaluation for one model or for every runnable model.
#
# Each model writes to its OWN output directory, so the checkpoints never mix:
# resuming is keyed to a directory, and two models sharing one would either
# refuse to resume or, worse, attribute one model's answers to the other.
#
# This wrapper adds NO experimental decision. It loops, it isolates outputs, it
# logs, and it reports which models ran. Everything that can change a number
# lives in run_llm_eval.py and in the declared catalogue.
#
#   ./scripts/run_all.sh --model qwen05b --dataset hotpotqa --max-calls 100
#   ./scripts/run_all.sh --all --dataset hotpotqa --max-calls 5000 --dry-run
#
# --dry-run is passed straight through: it answers "what will this cost" while
# spending zero generations.

set -euo pipefail

MODEL=""
ALL=0
DATASET="hotpotqa"
MAX_CALLS=""
OUT_ROOT="artifacts/llm_eval"
EXTRA=()

usage() {
    cat <<'USAGE'
Usage: run_all.sh (--model ALIAS | --all) --max-calls N [options]

  --model ALIAS     one model from the declared catalogue
  --all             every model whose revision is RESOLVED (pending ones are
                    skipped loudly: "ran all models" has to mean something)
  --max-calls N     REQUIRED generation cap, per model. No default on purpose:
                    a run with no declared ceiling is how a smoke test becomes
                    a bill.
  --dataset NAME    default: hotpotqa
  --out-root DIR    default: artifacts/llm_eval
  --list            print the catalogue and exit
  --help            this text

Anything else is forwarded verbatim to run_llm_eval.py, so --dry-run,
--selector, --split, --limit, --budgets, --batch-size and --closed-book all
work here.
USAGE
}

# Git Bash on Windows receives CRLF from python's print, and an alias carrying a
# trailing CR becomes an unknown alias downstream. This cost one failed run
# before it was caught, so the strip happens once, here, for every value read
# from a python helper.
strip_cr() { printf '%s' "${1%$'\r'}"; }

while [[ $# -gt 0 ]]; do
    case "$1" in
        --model)     MODEL="$2"; shift 2 ;;
        --all)       ALL=1; shift ;;
        --dataset)   DATASET="$2"; shift 2 ;;
        --max-calls) MAX_CALLS="$2"; shift 2 ;;
        --out-root)  OUT_ROOT="$2"; shift 2 ;;
        --list)      python -c "import json; from fuzzy_context.llm import catalog; [print(json.dumps(e.describe())) for e in catalog.CATALOG.values()]"; exit 0 ;;
        --help|-h)   usage; exit 0 ;;
        *)           EXTRA+=("$1"); shift ;;
    esac
done

if [[ -z "$MAX_CALLS" ]]; then
    echo "error: --max-calls is required (see --help)" >&2
    exit 2
fi
if [[ -z "$MODEL" && "$ALL" -eq 0 ]]; then
    echo "error: give --model ALIAS or --all (see --help)" >&2
    exit 2
fi
if [[ -n "$MODEL" && "$ALL" -eq 1 ]]; then
    echo "error: --model and --all are mutually exclusive" >&2
    exit 2
fi

MODELS=()
if [[ "$ALL" -eq 1 ]]; then
    while IFS= read -r line; do
        line="$(strip_cr "$line")"
        if [[ -n "$line" ]]; then
            MODELS+=("$line")
        fi
    done < <(python -c "from fuzzy_context.llm import catalog; print(chr(10).join(catalog.runnable_aliases()))")

    # Pending entries are NAMED, not hidden. A silent skip would let "--all"
    # quietly mean "all one of the four".
    PENDING="$(strip_cr "$(python -c "from fuzzy_context.llm import catalog; print(' '.join(catalog.pending_aliases()))")")"
    if [[ -n "$PENDING" ]]; then
        echo "note: skipping models with an unresolved revision: $PENDING" >&2
        echo "      resolve the sha in src/fuzzy_context/llm/catalog.py to enable them" >&2
    fi
else
    MODELS=("$MODEL")
fi

if [[ "${#MODELS[@]}" -eq 0 ]]; then
    echo "error: no runnable model; every catalogue entry is pending" >&2
    exit 2
fi

mkdir -p "$OUT_ROOT/logs"
OK=()
FAILED=()

for alias in "${MODELS[@]}"; do
    out="$OUT_ROOT/${DATASET}_${alias}"
    log="$OUT_ROOT/logs/${DATASET}_${alias}.log"
    echo "=== $alias -> $out"
    # A bare `set -e` would abort the loop on the first failure, which is wrong
    # here: a summary naming which models survived is worth more than stopping
    # at the first one. The script still exits non-zero if anything failed.
    if python scripts/run_llm_eval.py \
            --model "$alias" \
            --max-calls "$MAX_CALLS" \
            --out "$out" \
            "${EXTRA[@]+"${EXTRA[@]}"}" 2>&1 | tee "$log"; then
        OK+=("$alias")
    else
        FAILED+=("$alias")
        echo "--- $alias FAILED; see $log" >&2
    fi
done

echo
echo "=== summary"
echo "ran     : ${OK[*]:-none}"
echo "failed  : ${FAILED[*]:-none}"
echo "outputs : $OUT_ROOT"
echo "NOTE: this produced DATA, not a scientific result."

[[ "${#FAILED[@]}" -eq 0 ]]
