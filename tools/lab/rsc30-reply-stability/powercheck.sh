#!/bin/bash
# powercheck.sh: each card's cap vs default and voltage offset (amd-smi + sysfs, read only). Exit 1 unless all stock.
amd-smi static -l 2>/dev/null | grep -E 'GPU:|SOCKET_POWER_LIMIT: [0-9]'
bad=0
for d in /sys/class/drm/card[0-9]/device; do
  cap=$(cat $d/hwmon/hwmon*/power1_cap); def=$(cat $d/hwmon/hwmon*/power1_cap_default)
  off=$(grep -A1 OD_VDDGFX_OFFSET $d/pp_od_clk_voltage 2>/dev/null | tail -1 | tr -d ' ')
  echo "$(grep PCI_SLOT_NAME $d/uevent) cap=$cap default=$def offset=$off"
  [ "$cap" = "$def" ] && [ "${off:-0mV}" = "0mV" ] || bad=1
done
[ $bad = 0 ] && echo "POWER STOCK" || echo "POWER NOT STOCK"
exit $bad
