#!/usr/bin/env bash
# Sets up or updates the Lichess bot. Runs on the server, from the unpacked bundle.
#
#   sudo ./install.sh            install, or update to the files in this folder
#   sudo ./install.sh go-live    turn the account into a bot (permanent) and start
#
# To make the bundle, on the development PC:
#   cargo build --release --target x86_64-unknown-linux-musl
#   tar czf target/eloquent-bot.tar.gz -C target/x86_64-unknown-linux-musl/release \
#       eloquent -C "$PWD/deploy" eloquent.net install.sh config.yml eloquent-bot.service
# eloquent.net is the network the bot plays with, a copy of the best one in data/.
set -euo pipefail

LICHESS_BOT_COMMIT=7992cf74482974c86be6873cb18326286cc77cea
APP=/opt/eloquent
ENV_FILE=/etc/eloquent-bot.env
SERVICE=eloquent-bot

die() { echo "error: $*" >&2; exit 1; }

[[ $EUID -eq 0 ]] || die "run this with sudo"
cd "$(dirname "$(readlink -f "$0")")"

go_live() {
    [[ -f $ENV_FILE && -x $APP/venv/bin/python ]] || die "run sudo ./install.sh first"
    # Python reads the token from the file so it never shows up in the process list.
    "$APP/venv/bin/python" - "$ENV_FILE" 3<&0 <<'PY'
import os, sys, requests
token = open(sys.argv[1]).read().strip().partition("=")[2]
api = requests.Session()
api.headers["Authorization"] = f"Bearer {token}"
reply = api.get("https://lichess.org/api/account", timeout=30)
if reply.status_code != 200:
    sys.exit(f"error: Lichess rejected the token (HTTP {reply.status_code})")
account = reply.json()
name, games = account["username"], account.get("count", {}).get("all", 0)
if account.get("title") == "BOT":
    print(f"{name} is already a bot.")
    sys.exit()
if games:
    sys.exit(f"error: {name} has played {games} games. Only an unused account can become a bot.")
print(f"This turns the Lichess account {name} into a bot account. It cannot be undone.")
print(f"Type {name} to confirm: ", end="", flush=True)
if os.fdopen(3).readline().strip() != name:
    sys.exit("Cancelled. Nothing was changed.")
reply = api.post("https://lichess.org/api/bot/account/upgrade", timeout=30)
if reply.status_code != 200:
    sys.exit(f"error: upgrade failed (HTTP {reply.status_code}): {reply.text}")
print(f"{name} is now a bot.")
PY
    systemctl enable --now "$SERVICE"
    echo "Started. Watch it with: journalctl -u $SERVICE -f"
}

install_bot() {
    for f in eloquent eloquent.net config.yml eloquent-bot.service; do
        [[ -f $f ]] || die "$f is missing from this folder"
    done
    command -v git >/dev/null || die "git is not installed"
    python3 -c 'import sys; sys.exit(sys.version_info < (3, 11))' || die "lichess-bot needs Python 3.11 or newer"
    python3 -c 'import ensurepip, venv' 2>/dev/null || die "Python's venv module is missing (Debian/Ubuntu: apt install python3-venv)"
    # The engine answers a bad network with "info string <why>" and would then play
    # on with its hand-written evaluation, so look for that too.
    local answer
    answer=$(printf 'setoption name EvalFile value eloquent.net\ngo depth 5\n' | ./eloquent) || true
    grep -q "^bestmove" <<<"$answer" || die "the engine does not run on this machine"
    ! grep "^info string" <<<"$answer" || die "the engine cannot use eloquent.net"

    id eloquent &>/dev/null || useradd --system --no-create-home --shell /usr/sbin/nologin eloquent
    mkdir -p "$APP"
    [[ -d $APP/lichess-bot ]] || git clone -q https://github.com/lichess-bot-devs/lichess-bot.git "$APP/lichess-bot"
    git -C "$APP/lichess-bot" cat-file -e "$LICHESS_BOT_COMMIT" 2>/dev/null || git -C "$APP/lichess-bot" fetch -q
    git -C "$APP/lichess-bot" checkout -q "$LICHESS_BOT_COMMIT"
    [[ -x $APP/venv/bin/pip ]] || python3 -m venv "$APP/venv"
    "$APP/venv/bin/pip" install -q -r "$APP/lichess-bot/requirements.txt"

    # install replaces a file rather than writing into it, so this is safe
    # while the old engine is running.
    install -m 755 eloquent "$APP/eloquent"
    install -m 644 eloquent.net "$APP/eloquent.net"
    install -m 644 config.yml "$APP/config.yml"
    install -m 644 eloquent-bot.service "/etc/systemd/system/$SERVICE.service"

    if [[ ! -f $ENV_FILE ]]; then
        read -rsp "Paste the Lichess token (it will not be shown): " token
        echo
        [[ $token =~ ^[A-Za-z0-9_]+$ ]] || die "that does not look like a token"
        (umask 077; echo "LICHESS_BOT_TOKEN=$token" > "$ENV_FILE")
    fi

    systemctl daemon-reload
    if systemctl is-enabled -q "$SERVICE" 2>/dev/null; then
        systemctl restart "$SERVICE"
        echo "Updated and restarted."
    else
        echo "Installed. When the account is ready: sudo ./install.sh go-live"
    fi
}

case "${1:-}" in
    "") install_bot ;;
    go-live) go_live ;;
    *) die "usage: sudo ./install.sh [go-live]" ;;
esac
