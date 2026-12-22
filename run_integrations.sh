#!/usr/bin/env bash
# Runs the portable, loopback-only lab and stops only its own processes.
set -euo pipefail
cd "$(dirname "$0")"
python_bin="$PWD/.venv/bin/python"
state="$PWD/.local"
search_home="$state/opensearch-2.19.4"
graph_home="$state/neo4j-community-5.26.21"
rie="$state/aws-lambda-rie"
if [[ -x "$search_home/jdk/bin/java" ]]; then
    java_home="$search_home/jdk"
else
    java_home="$state/jdk-21.0.13.1+2-jre"
fi
java_home="${FLEET_JAVA_HOME:-$java_home}"
for dependency in "$python_bin" "$search_home/bin/opensearch" "$graph_home/bin/neo4j" "$rie" "$java_home/bin/java"; do
    if [[ ! -x "$dependency" ]]; then
        printf 'Missing local lab dependency %s\n' "$dependency" >&2
        exit 1
    fi
done
mkdir -p "$state/logs" "$state/search-data" "$state/graph-conf"
cat > "$state/graph-conf/neo4j.conf" <<'CONFIG'
server.default_listen_address=127.0.0.1
server.bolt.listen_address=:17687
server.http.enabled=false
dbms.security.auth_enabled=false
dbms.usage_report.enabled=false
server.memory.heap.initial_size=256m
server.memory.heap.max_size=512m
server.memory.pagecache.size=192m
CONFIG

export AWS_ACCESS_KEY_ID=local-benchmark AWS_SECRET_ACCESS_KEY=local-benchmark
export AWS_DEFAULT_REGION=us-east-1 AWS_EC2_METADATA_DISABLED=true AWS_SESSION_TOKEN=
export FLEET_S3_ENDPOINT=http://127.0.0.1:19091
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 AWS_LAMBDA_FUNCTION_TIMEOUT=20
pids=()
start() {
    log_name="$1"
    shift
    "$@" > "$state/logs/$log_name.log" 2>&1 &
    pids+=("$!")
}
cleanup() {
    if (( ${#pids[@]} )); then
        kill "${pids[@]}" 2>/dev/null || true
        wait "${pids[@]}" 2>/dev/null || true
    fi
}
trap cleanup EXIT
for port in 19090 19091 19092 19200 19300 17687; do
    if ! "$python_bin" -c 'import socket,sys; s=socket.socket(); s.bind(("127.0.0.1", int(sys.argv[1])))' "$port"; then
        echo "Local lab port $port is already occupied" >&2
        exit 1
    fi
done
start moto "$PWD/.venv/bin/moto_server" -H 127.0.0.1 -p 19091
start lambda "$rie" --runtime-interface-emulator-address 127.0.0.1:19090 --runtime-api-address 127.0.0.1:19092 "$python_bin" -m awslambdaric lambda_handler.handle
start search env OPENSEARCH_JAVA_HOME="$java_home" OPENSEARCH_JAVA_OPTS="-Xms512m -Xmx512m" "$search_home/bin/opensearch" \
    -Enetwork.host=127.0.0.1 -Ehttp.port=19200 -Etransport.port=19300 -Ediscovery.type=single-node \
    -Epath.data="$state/search-data"
start graph env NEO4J_CONF="$state/graph-conf" JAVA_HOME="$java_home" "$graph_home/bin/neo4j" console

ready=false
for _ in $(seq 1 110); do
    if curl -fsS "$FLEET_S3_ENDPOINT" >/dev/null 2>&1 \
        && curl -fsS 'http://127.0.0.1:19200/_cluster/health?wait_for_status=yellow&timeout=1s' >/dev/null 2>&1 \
        && "$python_bin" -c 'import socket; socket.create_connection(("127.0.0.1",17687),timeout=1).close()' >/dev/null 2>&1; then
        ready=true
        break
    fi
    for pid in "${pids[@]}"; do
        if ! kill -0 "$pid" 2>/dev/null; then
            echo "A local dependency exited. See .local/logs." >&2
            exit 1
        fi
    done
    sleep 1
done
if [[ "$ready" != true ]]; then
    echo "Local dependencies did not become ready. See .local/logs." >&2
    exit 1
fi
"$python_bin" integrations.py "$@"
