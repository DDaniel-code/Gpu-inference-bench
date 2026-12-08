#!/bin/bash
# What can a normal user (no root) read about the hardware of the node a job runs on?
# Only looks, changes nothing, and never fails the job: every command has a time limit and its
# exit code is written down. The answers decide what a later "GPU health" part of observability/
# can be built on.
#
#   bash cluster/slurm/probe_hardware.sh OUTPUT_DIR
#
# Writes OUTPUT_DIR/hardware.txt (the summary) and OUTPUT_DIR/nvidia-smi-q.txt (the full report).
# Both name serial numbers and device ids of the node: keep them out of a public repository.
set -u
OUT=${1:?output directory}
mkdir -p "$OUT"
LIMIT=""
command -v timeout >/dev/null 2>&1 && LIMIT="timeout 20"

# show TITLE COMMAND...: the first lines of the output and the exit code
show() {
  local title=$1; shift
  echo "-- $title"
  $LIMIT "$@" 2>&1 | head -40
  echo "   exit code ${PIPESTATUS[0]}"
}
# can FILE be read, without printing it (for serial numbers and the like)
readable() {
  if [ ! -e "$1" ]; then echo "   $1: not there"
  elif head -c 1 "$1" >/dev/null 2>&1; then echo "   $1: readable"
  else echo "   $1: not readable"; fi
}
# FILE and its content on one line, or why not
value() {
  if [ ! -e "$1" ]; then echo "   $1: not there"
  elif head -c 1 "$1" >/dev/null 2>&1; then echo "   $1: $(head -c 300 "$1" 2>/dev/null | tr '\n' ' ')"
  else echo "   $1: not readable"; fi
}

{
echo "== hardware as seen without root, $(date -u +%FT%TZ), user id $(id -u)"

echo; echo "== GPU, from nvidia-smi"
if command -v nvidia-smi >/dev/null 2>&1; then
  $LIMIT nvidia-smi -q > "$OUT/nvidia-smi-q.txt" 2>&1
  echo "-- nvidia-smi -q: exit code $?, $(wc -l < "$OUT/nvidia-smi-q.txt" | tr -d ' ') lines in nvidia-smi-q.txt"
  # one field per call, so that a field this driver does not know costs only itself
  for field in name driver_version vbios_version inforom.img inforom.ecc inforom.pwr \
               pcie.link.gen.current pcie.link.gen.max pcie.link.gen.gpucurrent pcie.link.gen.gpumax pcie.link.gen.hostmax \
               pcie.link.width.current pcie.link.width.max \
               temperature.gpu temperature.memory fan.speed \
               power.draw power.limit enforced.power.limit power.default_limit power.min_limit power.max_limit power.management \
               clocks_throttle_reasons.active clocks_throttle_reasons.hw_slowdown clocks_throttle_reasons.sw_thermal_slowdown \
               ecc.mode.current ecc.errors.corrected.volatile.total ecc.errors.uncorrected.volatile.total \
               ecc.errors.corrected.aggregate.total ecc.errors.uncorrected.aggregate.total \
               retired_pages.single_bit_ecc.count retired_pages.double_bit.count retired_pages.pending; do
    answer=$($LIMIT nvidia-smi --query-gpu="$field" --format=csv,noheader 2>&1 | head -1)
    echo "   $field: $answer"
  done
  show "rows of memory replaced after errors" nvidia-smi --query-remapped-rows=remapped_rows.correctable,remapped_rows.uncorrectable,remapped_rows.pending,remapped_rows.failure --format=csv
  # 00000000:C1:00.0 from nvidia-smi is 0000:c1:00.0 in /sys; anything else (an error text) is no bus id
  BUS=$($LIMIT nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader 2>/dev/null | head -1 | tr 'A-F' 'a-f' |
        grep -E '^[0-9a-f]{4,8}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-9a-f]$' | sed -E 's/^0000([0-9a-f]{4}:)/\1/')
else
  echo "nvidia-smi: not on the PATH"
  BUS=""
fi

echo; echo "== GPU, from the kernel's files"
value /proc/driver/nvidia/version
for f in /proc/driver/nvidia/gpus/*/information; do [ -e "$f" ] && show "$f" cat "$f"; done
if [ -n "$BUS" ] && [ -d "/sys/bus/pci/devices/$BUS" ]; then
  D=/sys/bus/pci/devices/$BUS
  for f in current_link_speed current_link_width max_link_speed max_link_width numa_node \
           aer_dev_correctable aer_dev_nonfatal aer_dev_fatal; do value "$D/$f"; done
  show "lspci -vv for the card (link status needs root on many systems)" sh -c "lspci -vv -s '$BUS' | grep -E 'LnkCap|LnkSta|access denied|Capabilities: <' "
else
  echo "   no PCI directory for the card (bus id '${BUS}')"
fi

echo; echo "== the board and its firmware, from /sys/class/dmi/id"
for f in sys_vendor product_name board_vendor board_name bios_vendor bios_version bios_date bios_release; do value "/sys/class/dmi/id/$f"; done
for f in product_serial product_uuid board_serial chassis_serial; do readable "/sys/class/dmi/id/$f"; done

echo; echo "== the kernel's log"
value /proc/sys/kernel/dmesg_restrict
if command -v dmesg >/dev/null 2>&1; then
  lines=$($LIMIT dmesg 2>&1 | wc -l | tr -d ' ')
  $LIMIT dmesg >/dev/null 2>&1; echo "-- dmesg: exit code $?, $lines lines"
  echo "   lines that name the NVIDIA driver or an Xid error: $($LIMIT dmesg 2>/dev/null | grep -c -E 'NVRM|Xid')"
  show "the last such lines" sh -c "dmesg 2>&1 | grep -E 'NVRM|Xid' | tail -5"
else
  echo "dmesg: not on the PATH"
fi
show "journalctl -k (the same log, kept by the system)" sh -c "journalctl -k -n 3 --no-pager 2>&1 | tail -3"

echo; echo "== other sources"
for tool in dcgmi ipmitool sensors lspci dmidecode nvidia-settings; do
  if command -v $tool >/dev/null 2>&1; then echo "   $tool: on the PATH"; else echo "   $tool: not on the PATH"; fi
done
show "main memory errors counted by the kernel (EDAC)" sh -c "cat /sys/devices/system/edac/mc/mc*/ce_count /sys/devices/system/edac/mc/mc*/ue_count 2>&1 | head -8"
show "temperature sensors the kernel shows" sh -c "cat /sys/class/hwmon/hwmon*/name 2>&1 | sort | uniq -c"
show "processor" sh -c "grep -m1 'model name' /proc/cpuinfo; nproc"
} > "$OUT/hardware.txt" 2>&1
echo "hardware probe: $(wc -l < "$OUT/hardware.txt" | tr -d ' ') lines in $OUT/hardware.txt"
exit 0
