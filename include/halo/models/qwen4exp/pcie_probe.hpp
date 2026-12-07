// include/halo/models/qwen4exp/pcie_probe.hpp - the rules the startup PCIe probe decides by.  The probe itself is in
// models/qwen4exp/load/helpers.cpp; these are here so a cpu-label test can hold the decisions without a device.
#pragma once

#include <algorithm>
#include <cstdio>

namespace halo::models::qwen4exp {

// The PCIe share of the missed experts for a link measured at `gbps`: `base` (the share for a x16 link) from 20 GB/s
// up, and below that in proportion to the bandwidth, so the time the link spends on its share stays about what the
// x16 share costs.  Continuous, so a reading near either edge does not move the share by a large part of its range.
inline double pcie_frac_for_gbps(double gbps, double base) {
    return gbps <= 0.0 ? base : base * std::min(1.0, gbps / 20.0);
}

// A sysfs `current_link_speed` or `max_link_speed` line as a GT/s number: "16.0 GT/s PCIe" -> 16.0, junk -> -1.
inline double pcie_link_speed_gt(const char* line) {
    double gt = -1.0;
    return line != nullptr && std::sscanf(line, "%lf", &gt) == 1 ? gt : -1.0;
}

// Whether the link runs as fast as the device says it can.  A quiet link parks a generation or two down - the card
// this engine runs on reports 2.5 GT/s and copies at 3.4 GB/s after minutes of quiet, 16.0 GT/s and 26.8 GB/s once
// it has been driven - so the probe keeps copying until this answers true and takes the figure from the bursts that
// ran there.  A link that cannot reach its device maximum (a x8 card in a narrower slot) answers false however long
// the probe drives: its best burst stays the narrower slot's real figure, which is the reduced share it should get.
// An unreadable sysfs answers false for the same reason, so it can never end the drive early.
inline bool pcie_link_at_maximum(double cur_gt, int cur_width, double max_gt, int max_width) {
    return cur_gt > 0.0 && max_gt > 0.0 && cur_gt >= max_gt && cur_width >= max_width;
}

}  // namespace halo::models::qwen4exp
