#!/usr/bin/env bash
# run-recipe.sh RECIPE LABEL: start one recipe (fresh container), wait until a chat completion works, run cmpbench,
# save logs, stop and remove the container. Recipes: knapcio stock tony sxuff rnijhara mia mia-exact alssndr0 kindling kbit225 fe-fp8 fe-exact maxrio (build-mia: image only)
# Third-party repos are cloned at the pinned commits (recipes/*.md) into $BENCH_ROOT/src/<name>; the knapcio recipe into
# $BENCH_ROOT/src/knapcio. Ports bind to 127.0.0.1 only. MODEL_DIR / DRAFT_DIR: the official weights and the DFlash2 drafter.
set -uo pipefail
B=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
R=$1; L=$2; C=${BENCH_ROOT:-$HOME/spark-bench}; O=$C/results/$L; S=$C/src; mkdir -p "$O" "$S" "$C/cache"
M=${MODEL_DIR:-$HOME/models/Inkling-2-Mini}; D=${DRAFT_DIR:-$HOME/models/Inkling-2-Mini-DFlash2}
if [[ $R == build-mia ]]; then   # build Mia's TensorFold image on this box (no server), as its prepare.sh does
  (cd $S/mia && env HOST=127.0.0.1 MODEL_DIR=$M DRAFTER_DIR=$D MODEL_FETCH=0 DRAFTER_FETCH=0 ./scripts/prepare.sh) > "$O/prepare.log" 2>&1
  echo "build rc $? $(docker image inspect tensorfold-inkling2:c4-dc2ca8a --format '{{.Id}}' 2>&1)" >> "$O/prepare.log"; echo DONE > "$O/startup.txt"; exit 0; fi
others=$(docker ps --format '{{.Names}}')
[[ -z $others ]] || { echo "containers running: $others -> abort" | tee "$O/ABORT"; exit 1; }
avail=$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo)
(( avail >= 100 )) || { echo "MemAvailable $avail GiB < 100 -> abort" | tee "$O/ABORT"; exit 1; }
gpu=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)
(( gpu == 0 )) || { echo "GPU busy -> abort" | tee "$O/ABORT"; exit 1; }
{ echo "recipe $R label $L host $(hostname) start $(date -Is)"; echo "pre MemAvailable ${avail} GiB";
  nvidia-smi --query-gpu=utilization.gpu,clocks.sm,clocks.max.sm,temperature.gpu --format=csv,noheader; } > "$O/startup.txt"
STEPS_DEFAULT="sbf think dt lc needle guard quality"; [[ $L == *-q ]] && STEPS_DEFAULT="quality"; [[ $L == *-qx ]] && STEPS_DEFAULT="quality xh"; [[ $L == *-xh ]] && STEPS_DEFAULT="xh"   # *-q quality only, *-qx quality + cross-harness, *-xh cross-harness
case $R in
  knapcio) URL=http://127.0.0.1:8000; MODEL=inkling-2-mini; CT=inkling-2-mini; MAXK=262; ENG=sglang
         up() { (cd $S/knapcio && scripts/launch.sh up); }; down() { (cd $S/knapcio && scripts/launch.sh down); } ;;
  stock) URL=http://127.0.0.1:8000; MODEL=inkling-2-mini; CT=sglang-cookbook; MAXK=1024; ENG=sglang
         # SGLang cookbook cell, dgx-spark + DSpark (docs/src/snippets/configs/thinkingmachines/inkling-2-mini.jsx), exact flags;
         # local weights read-only, served name inkling-2-mini, host 127.0.0.1 (cookbook: 0.0.0.0), --enable-metrics added
         up() { mkdir -p $C/cache/stock; set -x; docker run -d --name sglang-cookbook --restart no --gpus all --ipc host --network host \
             --shm-size 16g -v "$M:/model:ro" -v $C/cache/stock:/root/.cache -e HF_HUB_OFFLINE=1 -e MAX_JOBS=4 \
             -e SGLANG_OPT_INKLING2_VERIFY_REL_BIAS_KERNEL=1 -e SGLANG_OPT_DSV41_DSPARK_MID_FOLD=1 \
             -e SGLANG_OPT_DSV41_DSPARK_PREPARE_INPUTS_ONCE=1 -e SGLANG_OPT_DSV41_DSPARK_SKIP_PREFILLED_INPUTS=1 \
             lmsysorg/sglang@sha256:efac853b46811ccb760545b7b29e7119bdf907537ccf6e863fac3011fe8b98de \
             python3 -m sglang.launch_server --model-path /model --served-model-name inkling-2-mini --tp 1 --ep 1 \
             --attention-backend fa4 --dtype bfloat16 --page-size 128 --mem-fraction-static 0.45 --grammar-backend xgrammar \
             --enable-multimodal --reasoning-parser inkling --tool-call-parser inkling2 \
             --speculative-algorithm DSPARK --speculative-num-draft-tokens 8 --enable-metrics --host 127.0.0.1 --port 8000; set +x; }
         down() { docker stop -t 30 sglang-cookbook; docker rm -f sglang-cookbook; } ;;
  tony)  URL=http://127.0.0.1:18120; MODEL=inkling-2-mini; CT=inkling2mini; MAXK=262; ENG=vllm
         T=$S/tony; VL=/usr/local/lib/python3.14/dist-packages/vllm
         up() { [[ -f $T/dflash2/qwen3_dflash2.py ]] || (cd $T && ./prepare_dflash2.sh) || return 1
           # = launch_dflash2.sh with its defaults, minus the optional sudo drop_caches, port bound to loopback
           set -x; docker run -d --name inkling2mini --gpus all --ipc=host --restart no -p 127.0.0.1:18120:8000 \
             -v "$M:/models/Inkling-2-Mini:ro" -v "$D:/models/dflash2:ro" \
             -v "$T/dflash2/qwen3_dflash.py:$VL/model_executor/models/qwen3_dflash.py:ro" \
             -v "$T/dflash2/qwen3_dflash2.py:$VL/model_executor/models/qwen3_dflash2.py:ro" \
             -v "$T/dflash2/dflash2_speculator.py:$VL/v1/worker/gpu/spec_decode/dflash2/speculator.py:ro" \
             -v "$T/dflash2/eagle3_utils.py:$VL/v1/worker/gpu/spec_decode/eagle/eagle3_utils.py:ro" \
             vllm/vllm-openai@sha256:c2dc759f5984f69c1e2418c6af7c26eb756f5ed2a8934c768ae1253645d1449e /models/Inkling-2-Mini \
             --served-model-name inkling-2-mini-nvfp4 inkling-2-mini --tensor-parallel-size 1 --max-model-len 262144 \
             --gpu-memory-utilization 0.80 --reasoning-parser inkling --enable-auto-tool-choice --tool-call-parser inkling \
             --speculative-config '{"method":"dflash","model":"/models/dflash2","num_speculative_tokens":7}'; set +x; }
         down() { docker stop -t 30 inkling2mini; docker rm -f inkling2mini; } ;;
  sxuff) URL=http://127.0.0.1:8020; MODEL=thinkingmachines/Inkling-2-Mini; CT=inkling2-mini-gb10; MAXK=262; ENG=vllm
         up() { mkdir -p $C/cache/sxuff; (cd $S/sxuff && MODEL_DIR=$M CACHE_DIR=$C/cache/sxuff nohup scripts/serve.sh q8 > $O/serve-fg.log 2>&1 &) ; sleep 5; }
         down() { docker stop -t 30 inkling2-mini-gb10; docker rm -f inkling2-mini-gb10 2>/dev/null; } ;;
  rnijhara) URL=http://127.0.0.1:8000; MODEL=inkling-2-mini; CT=inkling2-mini-sglang; MAXK=1024; ENG=sglang
         P=$S/rnijhara/patches; SG=/sgl-workspace/sglang/python/sglang
         up() { mkdir -p $C/cache/rnijhara-flashinfer
           # = docker-compose.yml with .env.example defaults (MEM_FRACTION 0.75, CONTEXT_LENGTH 1048576, 127.0.0.1:8000);
           # model mounted read-only from the local dir instead of the whole ~/.cache/huggingface; restart no
           set -x; docker run -d --name inkling2-mini-sglang --restart no --network host --ipc host --cpuset-cpus 5-9,15-19 \
             --shm-size 16g --ulimit memlock=-1 --ulimit stack=67108864 --gpus all \
             -v "$M:/model:ro" -v $C/cache/rnijhara-flashinfer:/root/.cache/flashinfer \
             -v $P/inkling2_mtp.py:$SG/srt/models/inkling2_mtp.py:ro \
             -v $P/inkling2_grouped_sm120.py:$SG/kernels/ops/gemm/inkling2_grouped_sm120.py:ro \
             -v $P/inkling2_route.py:$SG/kernels/ops/moe/inkling2_route.py:ro \
             -v $P/inkling2_moe_kernel.py:$SG/kernels/ops/moe/inkling2_moe.py:ro \
             -v $P/inkling2_moe.py:$SG/srt/models/inkling_common/inkling2_moe.py:ro \
             -e HF_HUB_OFFLINE=1 -e MAX_JOBS=4 -e SGLANG_OPT_INKLING2_VERIFY_REL_BIAS_KERNEL=1 -e SGLANG_OPT_DSV41_DSPARK_MID_FOLD=1 \
             -e SGLANG_OPT_DSV41_DSPARK_PREPARE_INPUTS_ONCE=1 -e SGLANG_OPT_DSV41_DSPARK_SKIP_PREFILLED_INPUTS=1 \
             -e SGLANG_DSPARK_FUSED_ACCEPT_TAIL=1 -e SGLANG_OPT_DSV41_DSPARK_POST_FOLD=1 -e SGLANG_OPT_DSV41_BLOCKWISE_REJECTION=1 \
             -e SGLANG_OPT_DSV41_SAMPLING_ACCEPT_GRAPH=1 -e SGLANG_OPT_SMALL_FIELD_COPY_VECTORIZED=1 \
             -e SGLANG_OPT_SPEC_DECODE_HEADROOM_PAGES=8 -e SGLANG_INKLING2_NVFP4_DRAFT=1 \
             lmsysorg/sglang@sha256:efac853b46811ccb760545b7b29e7119bdf907537ccf6e863fac3011fe8b98de \
             python3 -m sglang.launch_server --model-path /model --served-model-name inkling-2-mini --tp 1 --ep 1 \
             --attention-backend fa4 --dtype bfloat16 --page-size 128 --speculative-algorithm DSPARK \
             --speculative-dspark-block-size 3 --speculative-num-draft-tokens 4 --mem-fraction-static 0.75 \
             --context-length 1048576 --grammar-backend xgrammar --enable-multimodal --reasoning-parser inkling \
             --tool-call-parser inkling2 --host 127.0.0.1 --port 8000; set +x; }
         down() { docker stop -t 30 inkling2-mini-sglang; docker rm -f inkling2-mini-sglang; } ;;
  mia|mia-exact) URL=http://127.0.0.1:8888; MODEL=Inkling-2-Mini; CT=inkling2-mini-tf; MAXK=262; ENG=tensorfold
         export THINK_C=8 DT_CONC=1,8   # c8 offered load; updated exact mode serves 4 slots and queues the rest
         MENV=(HOST=127.0.0.1 MODEL_DIR=$M DRAFTER_DIR=$D MODEL_FETCH=0 DRAFTER_FETCH=0)
         [[ $R == mia-exact ]] && MENV+=(KV_DTYPE=bf16 PARALLEL=4 TF_INKLING2_ATTN_FP8=0 TF_INKLING2_PREFILL_TC=0 TF_INKLING2_ATTN_FP8_TC=0)
         up() { (cd $S/mia && env "${MENV[@]}" ./start.sh); }
         down() { (cd $S/mia && env "${MENV[@]}" ./stop.sh); } ;;
  alssndr0) URL=http://127.0.0.1:8000; MODEL=thinkingmachines/Inkling-2-Mini; CT=inkling; MAXK=262; ENG=vllm
         up() { mkdir -p $C/cache/alssndr0; (cd $S/alssndr0 && MODEL_DIR=$M CACHE_DIR=$C/cache/alssndr0 BIND=127.0.0.1 ./serve.sh fastest); }
         down() { (cd $S/alssndr0 && ./serve.sh stop); } ;;
  kindling) URL=http://127.0.0.1:8100; MODEL=inkling-2-mini; CT=inkling-2-mini-1x-spark; MAXK=144; ENG=gr8
         export THINK_C=8 DT_CONC=1,8   # SESSIONS=8 (engine maximum)
         KM=$C/models/inkling-2-mini-exlr8-k2-k3-k4
         up() { [[ $(cat $KM/.revision 2>/dev/null) == 3037e66b3f01003ddf2c62b7e1d9469c59104609 ]] || { echo "EXLR8 pack not verified"; return 1; }
           # = compose.yaml + .env.example defaults (bit325, CAP 147456 x 8 sessions, MTP 7), HOST 127.0.0.1 instead of
           # 0.0.0.0, restart no instead of on-failure
           set -x; docker run -d --name inkling-2-mini-1x-spark --restart no --network host --pid host --gpus all \
             --ulimit memlock=-1 --ulimit core=0 --cap-drop ALL --cap-add IPC_LOCK --security-opt no-new-privileges:true \
             --read-only --tmpfs /tmp:size=2g,mode=1777 --oom-score-adj 1000 --init \
             -e MODEL_DIR=/models/inkling-2-mini-exlr8-k2-k3-k4 -e WORK_DIR=/tmp/ink2-gr8 -e ENGINE_ROOT=/opt/gr8 \
             -e PY=/usr/bin/python3 -e CAP=147456 -e SESSIONS=8 -e VARIANT=bit325 -e MTP=7 -e PREFILL=4096 -e PORT=8100 \
             -e CHUNK=8 -e HOST=127.0.0.1 -e REASONING_EFFORT=none -e GR8_INK2_DF2_Q8=0 -e GR8_INK2_PF_MX8_MOE=2 \
             -e GR8_INK2_MX8_DENSE=2 -e GR8_INK2_MX8_LM_HEAD=0 \
             -v $S/kindling/serve.sh:/recipe/serve.sh:ro -v $KM:/models/inkling-2-mini-exlr8-k2-k3-k4:ro \
             --entrypoint /bin/bash \
             ghcr.io/kindlingai/gr8@sha256:63465222330e8b938da2a5b6543912e2ddcd0fbb280b932eb5e7485df16b991c /recipe/serve.sh; set +x; }
         down() { docker stop -t 30 inkling-2-mini-1x-spark; docker rm -f inkling-2-mini-1x-spark; } ;;
  maxrio) URL=http://127.0.0.1:8080; MODEL=inkling-2-mini; CT=inkling-exl3-tf; MAXK=1024; ENG=tensorfold
         export THINK_C=8 DT_CONC=1,8   # parallel = 8 (configs/dgx-spark.toml)
         E=$C/engines/maxrio; MM=$C/models/maxrio-exl3-4.0bpw; MD=$C/models/maxrio-dflash2-fp8; MS=$C/cache/maxrio
         up() { [[ $(cat $MM/.revision) == 68e1b126e3c88f358079f6a11873114a5dd35ce3 && $(cat $MD/.revision) == ccf7a049caa6823c321bfc7f45753b078a1fd553 ]] || { echo "weights not verified"; return 1; }
           (cd $MM && sha256sum --check --strict --quiet SHA256SUMS) || { echo "model SHA256SUMS mismatch"; return 1; }
           (cd $MD && sha256sum --check --strict --quiet SHA256SUMS) || { echo "drafter SHA256SUMS mismatch"; return 1; }
           (cd $E && grep aarch64 SHA256SUMS.release | sha256sum -c -) || return 1
           [[ -x $E/tensorfold-1.3.4-linux-aarch64/bin/tensorfold-native ]] || (cd $E && tar xzf tensorfold-1.3.4-linux-aarch64.tar.gz) || return 1
           mkdir -p $MS; tot=$(awk '/^MemTotal:/ {print int($2/1024)}' /proc/meminfo); fr=$(awk '/^MemAvailable:/ {print int($2/1024)}' /proc/meminfo)
           # = start.sh's dgx-spark path (planner admission, then serve with the recipe TOML), but inside a throwaway
           # container: prebuilt binary + model + drafter read-only, one scratch dir, no home, non-root, read-only rootfs,
           # all caps dropped, bridge network published on 127.0.0.1 only.
           set -x; docker run -d --name inkling-exl3-tf --restart no --gpus all --user "$(id -u):$(id -g)" \
             --cap-drop ALL --security-opt no-new-privileges:true --read-only --tmpfs /tmp:size=2g,mode=1777 --shm-size 1g \
             -p 127.0.0.1:8080:8080 -e HOME=/scratch -e XDG_CACHE_HOME=/scratch -e CUDA_CACHE_PATH=/scratch/nv \
             -v $E/tensorfold-1.3.4-linux-aarch64:/engine:ro -v $MM:/model:ro -v $MD:/drafter:ro \
             -v $S/maxrio:/recipe:ro -v $MS:/scratch \
             nvcr.io/nvidia/pytorch@sha256:2140e699b3beaf7f96a0081fd9c9406bc3832b435cdb60dfa2d261f7d2f34a1c \
             bash -c "set -e; sel=\$(python3 -I /recipe/tools/recipes.py --startup 1048576 /engine/bin/tensorfold-native plan /model \
               --device-mib $tot --compute-capability 121 --parallel 8 --kv-cache fp8 --json --unified --drafter /drafter \
               --free-mib $fr); echo \"planner: \$sel\"; read -r verdict pool <<< \"\$sel\"; \
               exec /engine/bin/tensorfold-native serve /model --no-update-check --config /recipe/configs/dgx-spark.toml \
               --context \$verdict --parallel 8 --kv-cache fp8 --host 0.0.0.0 --port 8080 --name inkling-2-mini --drafter /drafter"
           set +x; }
         down() { docker stop -t 30 inkling-exl3-tf; docker rm -f inkling-exl3-tf; } ;;
  fe-fp8|fe-exact) URL=http://127.0.0.1:8834; MODEL=inkling-2-mini; CT=frankengine-tp1; MAXK=262; ENG=frankengine
         FEI=nvidia/cuda@sha256:7d2f6a8c2071d911524f95061a0db363e24d27aa51ec831fcccf9e76eb72bc92
         FEENV=(); [[ $R == fe-exact ]] && FEENV=(-e DENSE_FP8=0 -e KV_FP8=0 -e HEAD_NVFP4=0 -e DENSE_PICO12=1 -e CERT_HEAD=1)
         up() { mkdir -p $C/cache/fe-state; docker run -d --name frankengine-tp1 --restart no --gpus all --network host --ipc host \
  --ulimit memlock=-1 -v $S/frankengine:/fe:ro -v $M:/models/Inkling-2-Mini:ro \
  -v $D:/models/Inkling-2-Mini-DFlash2:ro -v $C/cache/fe-state:/state \
  -e BUILD_DIR=/fe/engine/native/build-121a -e HEAD_MODEL_DIR=/models/Inkling-2-Mini -e DFLASH2_DIR=/models/Inkling-2-Mini-DFlash2 \
  -e STATE_DIR=/state -e LOG_DIR=/state/logs -e HOST=127.0.0.1 -e PORT=8834 "${FEENV[@]}" --entrypoint bash $FEI /fe/scripts/serve_tp1.sh; }
         down() { docker stop -t 30 frankengine-tp1; docker rm -f frankengine-tp1; } ;;
  kbit225) URL=http://127.0.0.1:8100; MODEL=inkling-2-mini; CT=inkling-2-mini-1x-spark; MAXK=144; ENG=gr8
         export THINK_C=8 DT_CONC=1,8
         KM=$C/models/inkling-2-mini-exlr8-k2-k3-k4
         up() { docker run -d --name inkling-2-mini-1x-spark --restart no --network host --pid host --gpus all \
  --ulimit memlock=-1 --ulimit core=0 --cap-drop ALL --cap-add IPC_LOCK --security-opt no-new-privileges:true \
  --read-only --tmpfs /tmp:size=2g,mode=1777 --oom-score-adj 1000 --init \
  -e MODEL_DIR=/models/inkling-2-mini-exlr8-k2-k3-k4 -e WORK_DIR=/tmp/ink2-gr8 -e ENGINE_ROOT=/opt/gr8 -e PY=/usr/bin/python3 \
  -e CAP=147456 -e SESSIONS=8 -e VARIANT=bit225 -e MTP=7 -e PREFILL=4096 -e PORT=8100 -e CHUNK=8 -e HOST=127.0.0.1 \
  -e REASONING_EFFORT=none -e GR8_INK2_DF2_Q8=0 -e GR8_INK2_PF_MX8_MOE=2 -e GR8_INK2_MX8_DENSE=1 -e GR8_INK2_MX8_LM_HEAD=1 \
  -e GR8_S2_ADAPT=1 -e GR8_INK2_S2_COST=14.0,2.5,2.0,0.4,0.0,0.0 \
  -v $S/kbit225/inkling-2-mini/dgx-spark/1x/exlr8-gr8/serve.sh:/recipe/serve.sh:ro -v $KM:/models/inkling-2-mini-exlr8-k2-k3-k4:ro \
  --entrypoint /bin/bash ghcr.io/kindlingai/gr8@sha256:63465222330e8b938da2a5b6543912e2ddcd0fbb280b932eb5e7485df16b991c /recipe/serve.sh; }
         down() { docker stop -t 30 inkling-2-mini-1x-spark; docker rm -f inkling-2-mini-1x-spark; } ;;
  *) echo "unknown recipe $R"; exit 2 ;;
esac
T0=$(date +%s)
up > "$O/launch.log" 2>&1
bash $B/waitready.sh "$URL" "$MODEL" "$CT" "$T0" "$O/startup.txt"; rc=$?
if (( rc == 0 )); then
  docker inspect "$CT" --format 'image {{.Image}} {{.Config.Image}}' >> "$O/startup.txt"
  curl -s "$URL/v1/models" > "$O/models.json"
  ENGINE_NAME=$ENG STEPS=${STEPS:-$STEPS_DEFAULT} bash $B/cmpbench.sh "$L" "$URL" "$MODEL" "$CT" "$MAXK" > "$O/cmpbench.log" 2>&1
fi
docker logs "$CT" > "$O/server.log" 2>&1
down >> "$O/launch.log" 2>&1
docker rm -f "$CT" >/dev/null 2>&1
echo "end $(date -Is) post-containers: [$(docker ps -a --format '{{.Names}}' | tr '\n' ' ')] MemAvailable $(awk '/MemAvailable/ {printf "%.1f", $2/1048576}' /proc/meminfo) GiB" >> "$O/startup.txt"
echo DONE >> "$O/startup.txt"
