#!/usr/bin/env bash
set -eu
echo "$*" >> "$MOCK_DIR/docker.log"
image=sha256:154016730f23aa39fc0e3957ce84dec51dd81160620305e0ee17df3d277b6561
case "$1" in
  image) echo "linux/arm64 ${MOCK_IMAGE:-$image}" ;;
  container|inspect)
    if [ "$1" = container ]; then shift; fi
    state="$MOCK_DIR/$4"
    [ -f "$state" ] || exit 1
    case "$3" in
      '{{.Id}}') echo "$4" ;;
      '{{.Image}}') echo "$image" ;;
      '{{.State.Status}}') echo "${MOCK_STATE:-running}" ;;
      *StartedAt*) echo "$4 ${MOCK_START:-1}" ;;
      *owner*) grep 'owner=' "$state" | cut -d= -f2- ;;
      *mounts*) grep 'mounts=' "$state" | cut -d= -f2- ;;
      *config*) grep 'config=' "$state" | cut -d= -f2- ;;
      *) exit 1 ;;
    esac ;;
  run)
    args=("$@")
    while [ "$1" != "--name" ]; do shift; done
    printf '%s\n' "${args[@]}" > "$MOCK_DIR/$2"
    echo "$2" ;;
  rm) rm -f "$MOCK_DIR/${!#}" ;;
  logs) echo "DSV41 provider initialized" ;;
  exec)
    if [ "${MOCK_EXEC:-0}" = 1 ]; then shift; printf '%s\n' "$@"; fi ;;
esac
