#!/usr/bin/env bash
set -euo pipefail
sudo rm -rf /usr/share/dotnet /usr/local/lib/android /opt/ghc /usr/local/.ghcup /usr/share/swift \
  /opt/hostedtoolcache /usr/local/share/powershell /usr/local/share/boost /usr/lib/jvm
sudo docker image prune -af >/dev/null
sudo fallocate -l 16G /swapfile-build
sudo chmod 600 /swapfile-build
sudo mkswap /swapfile-build >/dev/null
sudo swapon /swapfile-build
df -h /
free -h
