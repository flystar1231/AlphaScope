#!/usr/bin/env bash

if [[ -n "${WAN_TORCHRUN_PORT_UTILS_SOURCED:-}" ]]; then
  return 0
fi
WAN_TORCHRUN_PORT_UTILS_SOURCED=1

wan_validate_port() {
  local port="${1:-}"
  [[ "$port" =~ ^[0-9]+$ ]] && (( port >= 1024 && port <= 65535 ))
}

wan_validate_port_search_limit() {
  local value="${1:-}"
  [[ "$value" =~ ^[0-9]+$ ]]
}

wan_port_is_in_use() {
  local port="${1:?port is required}"
  local output

  if command -v ss >/dev/null 2>&1; then
    if output="$(ss -ltnp 2>/dev/null)"; then
      :
    elif output="$(ss -ltn 2>/dev/null)"; then
      :
    else
      output=""
    fi

    if [[ -n "$output" ]]; then
      awk -v target=":${port}" '
        NR > 1 && $4 ~ (target "$") { found = 1; exit }
        END { exit(found ? 0 : 1) }
      ' <<< "$output"
      return $?
    fi
  fi

  if command -v netstat >/dev/null 2>&1; then
    output="$(netstat -ltn 2>/dev/null)" || output=""

    if [[ -n "$output" ]]; then
      awk -v target=":${port}" '
      NR > 2 && $4 ~ (target "$") { found = 1; exit }
      END { exit(found ? 0 : 1) }
      ' <<< "$output"
      return $?
    fi
  fi

  echo "Unable to inspect listening ports because neither ss nor netstat is available." >&2
  return 2
}

wan_resolve_master_port() {
  local default_port="${1:?default port is required}"
  local search_limit="${MASTER_PORT_SEARCH_LIMIT:-50}"
  local candidate
  local status
  local upper_bound

  if ! wan_validate_port "$default_port"; then
    echo "DEFAULT_MASTER_PORT must be an integer between 1024 and 65535: $default_port" >&2
    return 1
  fi

  if ! wan_validate_port_search_limit "$search_limit"; then
    echo "MASTER_PORT_SEARCH_LIMIT must be a non-negative integer: $search_limit" >&2
    return 1
  fi

  if [[ -n "${MASTER_PORT:-}" ]]; then
    if ! wan_validate_port "$MASTER_PORT"; then
      echo "MASTER_PORT must be an integer between 1024 and 65535: $MASTER_PORT" >&2
      return 1
    fi

    wan_port_is_in_use "$MASTER_PORT"
    status=$?
    if (( status == 0 )); then
      echo "Requested MASTER_PORT=$MASTER_PORT is already in use. Choose another port or unset MASTER_PORT to enable auto-selection." >&2
      return 1
    fi
    if (( status == 2 )); then
      return 1
    fi

    printf '%s\n' "$MASTER_PORT"
    return 0
  fi

  upper_bound=$((default_port + search_limit))
  if (( upper_bound > 65535 )); then
    upper_bound=65535
  fi

  for ((candidate = default_port; candidate <= upper_bound; candidate++)); do
    wan_port_is_in_use "$candidate"
    status=$?
    if (( status == 1 )); then
      printf '%s\n' "$candidate"
      return 0
    fi
    if (( status == 2 )); then
      return 1
    fi
  done

  echo "Failed to find a free MASTER_PORT in [$default_port, $upper_bound]. Set MASTER_PORT explicitly or increase MASTER_PORT_SEARCH_LIMIT." >&2
  return 1
}

wan_log_master_port_choice() {
  local default_port="${1:?default port is required}"
  local selected_port="${2:?selected port is required}"

  if [[ -n "${MASTER_PORT:-}" ]]; then
    echo "Using requested MASTER_PORT: $selected_port"
  elif [[ "$selected_port" == "$default_port" ]]; then
    echo "Using default MASTER_PORT: $selected_port"
  else
    echo "Default MASTER_PORT $default_port is busy, auto-selected: $selected_port"
  fi
}
