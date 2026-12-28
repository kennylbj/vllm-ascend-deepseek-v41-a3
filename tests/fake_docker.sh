#!/usr/bin/env bash
set -eu
echo "$*" >> "$MOCK_DIR/docker.log"
image=sha256:154016730f23aa39fc0e3957ce84dec51dd81160620305e0ee17df3d277b6561
case "$1" in
  image) echo "linux/arm64 ${MOCK_IMAGE:-$image}" ;;
  container|inspect)
    if [ "$1" = container ] && [ "$2" = ls ]; then
      [ "${MOCK_LIST_FAIL:-0}" = 0 ] || exit 1
      for name in "$DSV41_CONTAINER" "$DSV41_CONTAINER-mmc-meta" "$DSV41_CONTAINER-mmc-provider"; do
        if [ -f "$MOCK_DIR/$name" ]; then echo "$name"; fi
      done
      exit 0
    fi
    if [ "$1" = container ]; then shift; fi
    if [ "${MOCK_INSPECT_FAIL:-}" = "$4" ]; then exit 1; fi
    state="$MOCK_DIR/$4"
    [ -f "$state" ] || exit 1
    case "$3" in
      '{{.Id}}') echo "$4" ;;
      '{{.Image}}') echo "$image" ;;
      '{{.State.Status}}')
        if [ -f "$state.stopped" ]; then
          if [ "${MOCK_RECHECK_FAIL:-0}" = 1 ]; then exit 1; fi
          echo exited
        else
          echo "${MOCK_STATE:-running}"
        fi ;;
      *StartedAt*) echo "$4 ${MOCK_START:-1}" ;;
      *owner*)
        if [ "${MOCK_OWNER_FAIL:-}" = "$4" ]; then exit 1; fi
        grep 'owner=' "$state" | cut -d= -f2- ;;
      *mounts*) grep 'mounts=' "$state" | cut -d= -f2- ;;
      *config*) grep 'config=' "$state" | cut -d= -f2- ;;
      *) exit 1 ;;
    esac ;;
  run)
    args=("$@")
    while [ "$1" != "--name" ]; do shift; done
    printf '%s\n' "${args[@]}" > "$MOCK_DIR/$2"
    echo "$2" ;;
  stop) if [ "${MOCK_STOP_STUCK:-0}" != 1 ]; then touch "$MOCK_DIR/${!#}.stopped"; fi ;;
  start) rm -f "$MOCK_DIR/${!#}.stopped" ;;
  rm) rm -f "$MOCK_DIR/${!#}" "$MOCK_DIR/${!#}.stopped" ;;
  logs) echo "DSV41 provider initialized" ;;
  exec)
    if [ "${MOCK_EXEC:-0}" = 1 ]; then shift; printf '%s\n' "$@"; fi ;;
esac
