#!/usr/bin/env bash
# Optional Linux host tuning for Radiance on RDNA2 (requires sudo).
# NOTE: 'revert' resets settings to standard Linux defaults (balance_performance,
# GPU DPM auto, vm.swappiness=60) rather than saving/restoring custom prior values.
set -euo pipefail

MODE="${1:-apply}"
TARGET_USER="${SUDO_USER:-$USER}"

# Find the amdgpu sysfs device directory dynamically
GPU_DEV=""
for d in /sys/class/drm/card*/device; do
  if [[ -f "$d/power_dpm_force_performance_level" && -f "$d/pp_power_profile_mode" ]]; then
    GPU_DEV="$d"
    break
  fi
done

if [[ "$MODE" == "revert" ]]; then
  echo "=== Reverting OS tweaks ==="
  for f in /sys/devices/system/cpu/cpu*/cpufreq/energy_performance_preference; do
    [[ -w "$f" ]] && echo balance_performance > "$f"
  done
  if [[ -n "$GPU_DEV" ]]; then
    echo auto > "$GPU_DEV/power_dpm_force_performance_level"
  fi
  sysctl -w vm.swappiness=60 >/dev/null
  rm -f /etc/sysctl.d/99-radiance-swap.conf /etc/security/limits.d/99-radiance.conf
  echo "Reverted to defaults."
  exit 0
fi

echo "=== Applying Radiance RDNA2 OS tweaks (user: $TARGET_USER) ==="

# 1. Persistent memlock unlimited (takes effect on new login/shell)
printf "%s soft memlock unlimited\n%s hard memlock unlimited\n" "$TARGET_USER" "$TARGET_USER" > /etc/security/limits.d/99-radiance.conf
echo "[1/4] memlock: unlimited written to /etc/security/limits.d/99-radiance.conf"

# 2. CPU Energy Performance Preference -> performance
for f in /sys/devices/system/cpu/cpu*/cpufreq/energy_performance_preference; do
  [[ -f "$f" ]] && echo performance > "$f"
done
echo "[2/4] CPU EPP: $(cat /sys/devices/system/cpu/cpu0/cpufreq/energy_performance_preference 2>/dev/null || echo unknown)"

# 3. AMD RDNA2 -> COMPUTE power profile (5)
if [[ -n "$GPU_DEV" ]]; then
  echo manual > "$GPU_DEV/power_dpm_force_performance_level"
  echo 5 > "$GPU_DEV/pp_power_profile_mode"
  echo "[3/4] GPU DPM ($GPU_DEV): $(cat "$GPU_DEV/power_dpm_force_performance_level"), active profile: $(grep '\*' "$GPU_DEV/pp_power_profile_mode" | head -n 1 | xargs)"
else
  echo "[3/4] GPU DPM: no amdgpu sysfs card found (skipped)"
fi

# 4. Lower swappiness (10)
sysctl -w vm.swappiness=10 >/dev/null
echo "vm.swappiness=10" > /etc/sysctl.d/99-radiance-swap.conf
echo "[4/4] vm.swappiness: $(cat /proc/sys/vm/swappiness)"

echo "Done! (Run 'sudo $0 revert' to reset to standard Linux defaults.)"
