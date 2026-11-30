#!/usr/bin/env bash
set -euo pipefail

REPO_URL="https://github.com/Erafaza/DDMR-ROS2.git"
INSTALL_DIR="${HOME}/ros2_ws/DDMR-ROS2"

# 1. Verify ROS 2 Humble is installed
if [[ ! -f /opt/ros/humble/setup.bash ]]; then
  echo "[DDMR-ROS2] ERROR: ROS 2 Humble not found at /opt/ros/humble/setup.bash."
  echo "Install ROS 2 Humble on Ubuntu 22.04 first: https://docs.ros.org/en/humble/Installation.html"
  exit 1
fi

# 2. Check NVIDIA GPU and X11 session
if [[ ! -e /dev/nvidia0 ]] && ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "[DDMR-ROS2] WARNING: NVIDIA GPU/driver not detected; falling back to default OpenGL."
fi
if [[ "${XDG_SESSION_TYPE:-unknown}" == "wayland" ]]; then
  echo "[DDMR-ROS2] WARNING: Wayland detected. Switch to Ubuntu on Xorg (X11) for RViz2 mouse swap."
fi

# 3. Install missing Ubuntu / ROS 2 packages
REQUIRED_PKGS=(
  git
  curl
  ros-humble-ros-gz-sim
  ros-humble-ros-gz-bridge
  ros-humble-ros-gz-image
  ros-humble-robot-state-publisher
  ros-humble-rviz2
  ros-humble-tf2-ros
  python3-opencv
  python3-numpy
  python3-pyqt5
  xinput
  xdotool
  x11-utils
)

MISSING_PKGS=()
for pkg in "${REQUIRED_PKGS[@]}"; do
  if ! dpkg -s "${pkg}" >/dev/null 2>&1; then
    MISSING_PKGS+=("${pkg}")
  fi
done

if (( ${#MISSING_PKGS[@]} > 0 )); then
  echo "[DDMR-ROS2] Installing missing packages: ${MISSING_PKGS[*]}"
  sudo apt-get update </dev/tty
  sudo apt-get install -y "${MISSING_PKGS[@]}" </dev/tty
else
  echo "[DDMR-ROS2] All dependencies already installed."
fi

# 4. Clone or update the repository
mkdir -p "$(dirname "${INSTALL_DIR}")"
if [[ -d "${INSTALL_DIR}/.git" ]]; then
  echo "[DDMR-ROS2] Updating existing repo in ${INSTALL_DIR}..."
  git -C "${INSTALL_DIR}" pull --ff-only
else
  echo "[DDMR-ROS2] Cloning ${REPO_URL} -> ${INSTALL_DIR}..."
  git clone "${REPO_URL}" "${INSTALL_DIR}"
fi

# 5. Source ROS 2 Humble and launch (temporarily disable nounset for ROS setup script)
set +u
source /opt/ros/humble/setup.bash
set -u

cd "${INSTALL_DIR}"
echo "[DDMR-ROS2] Launching simulation..."
exec python3 main.py "$@"