#!/bin/bash
# run_server.sh: start ds4_server.py the way an OpenAI-style launcher (or llama-server's command line) starts a model:
#   run_server.sh --model V4-00001-of-N.gguf --alias A --host H --port P [-c 64k|128k]
# PY: a Python with jinja2. DS4_CHUNK: a prompt's chunks (16384). DS4_MTP: the draft head's file (tools/mtp_to_gguf.cpp), DS4_SPEC: its drafts a
# window (1); DS4_LOOKUP: drafts a window from the conversation itself (3; 0: none). DS4_HEAT: how often the cards missed each expert, learned
# while the server runs, for the experts' places in RAM at the next start (empty: none); serve/heat.bin is where it starts from
D=$(cd "$(dirname "$0")/.." && pwd)
H=${DS4_HEAT-${XDG_CACHE_HOME:-${HOME:-/tmp}/.cache}/ds4/heat.bin}
[ -n "$H" ] && [ ! -f "$H" ] && mkdir -p "$(dirname "$H")" && cp "$D/serve/heat.bin" "$H"
export DS4_HEAT=$H
exec "${PY:-python3}" "$D/serve/ds4_server.py" "$@" --engine "${DS4_BIN:-$D/ds4}" --tok "${DS4_TOK:-$D/serve/ds4_tok}"
