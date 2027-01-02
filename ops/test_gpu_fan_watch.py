#!/usr/bin/env python3
"""Unit tests for ops/gpu-fan-watch.sh using isolated fake sysfs and mock fw-ectool."""

import os
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT = REPO_ROOT / "ops" / "gpu-fan-watch.sh"


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


class FakeNodeEnv:
    def __init__(self, tmp: Path) -> None:
        self.root = tmp
        self.sysfs = tmp / "sys"
        self.fw_log = tmp / "fw.log"
        self.fw_bin = tmp / "fake-fw-ectool"
        self.card = self.sysfs / "class" / "drm" / "card1" / "device"
        self.profile = self.sysfs / "firmware" / "acpi" / "platform_profile"
        self.choices = self.sysfs / "firmware" / "acpi" / "platform_profile_choices"

        write_text(self.card / "vendor", "0x1002\n")
        write_text(self.card / "pp_dpm_sclk", "0: 2900Mhz\n1: 1100Mhz\n2: 2900Mhz *\n")
        write_text(self.card / "power_dpm_force_performance_level", "high\n")
        write_text(self.card / "gpu_busy_percent", "0\n")
        write_text(self.card / "hwmon" / "hwmon6" / "temp1_input", "48000\n")

        write_text(self.sysfs / "class" / "hwmon" / "hwmon7" / "name", "k10temp\n")
        write_text(self.sysfs / "class" / "hwmon" / "hwmon7" / "temp1_input", "50000\n")

        write_text(self.sysfs / "class" / "hwmon" / "hwmon9" / "name", "cros_ec\n")
        write_text(self.sysfs / "class" / "hwmon" / "hwmon9" / "temp1_label", "mainboard_power@4d\n")
        write_text(self.sysfs / "class" / "hwmon" / "hwmon9" / "temp1_input", "46000\n")
        write_text(self.sysfs / "class" / "hwmon" / "hwmon9" / "temp4_label", "cpu@4c\n")
        write_text(self.sysfs / "class" / "hwmon" / "hwmon9" / "temp4_input", "49000\n")

        write_text(self.sysfs / "class" / "hwmon" / "hwmon10" / "name", "ice\n")
        write_text(self.sysfs / "class" / "hwmon" / "hwmon10" / "temp1_input", "55000\n")

        write_text(self.sysfs / "class" / "hwmon" / "hwmon2" / "name", "nvme\n")
        write_text(self.sysfs / "class" / "hwmon" / "hwmon2" / "temp1_label", "Composite\n")
        write_text(self.sysfs / "class" / "hwmon" / "hwmon2" / "temp1_input", "44000\n")
        write_text(self.sysfs / "class" / "hwmon" / "hwmon2" / "temp2_label", "Sensor 1\n")
        write_text(self.sysfs / "class" / "hwmon" / "hwmon2" / "temp2_input", "99000\n")

        write_text(self.profile, "balanced\n")
        write_text(self.choices, "low-power balanced performance\n")

        for cpu in range(6):
            cdir = self.sysfs / "devices" / "system" / "cpu" / f"cpu{cpu}"
            write_text(cdir / "cpufreq" / "scaling_governor", "performance\n")
            write_text(cdir / "cpufreq" / "energy_performance_preference", "performance\n")
            write_text(cdir / "cpuidle" / "state1" / "latency", "1\n")
            write_text(cdir / "power" / "pm_qos_resume_latency_us", "1\n")

        self.set_fw_script(fail=False)

    def set_fw_script(self, fail: bool = False) -> None:
        body = (
            "#!/usr/bin/env bash\n"
            f'printf "%s\\n" "$*" >> "{self.fw_log}"\n'
            + ("exit 1\n" if fail else "exit 0\n")
        )
        self.fw_bin.write_text(body, encoding="utf-8")
        self.fw_bin.chmod(self.fw_bin.stat().st_mode | stat.S_IXUSR)

    def run(self, extra_args: list[str], env_extra: dict[str, str] | None = None) -> subprocess.CompletedProcess:
        env = os.environ.copy()
        env["HALOMESH_SYSFS_ROOT"] = str(self.sysfs)
        env["HALOMESH_FW_ECTOOL"] = str(self.fw_bin)
        if env_extra:
            env.update(env_extra)
        return subprocess.run(
            ["bash", str(SCRIPT), *extra_args],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )

    def fw_calls(self) -> list[str]:
        if not self.fw_log.exists():
            return []
        return [line.strip() for line in self.fw_log.read_text(encoding="utf-8").splitlines() if line.strip()]


class TestGpuFanWatch(unittest.TestCase):
    def test_idle_sets_floor_fan_low_power_dpm_auto_and_unlocks_cstates(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env = FakeNodeEnv(Path(td))
            res = env.run([
                "--once", "--set-profile", "--manage-idle-power",
                "--idle-fan-duty", "25", "--hot-cpus", "1,2",
            ])
            self.assertEqual(res.returncode, 0, res.stderr)
            calls = env.fw_calls()
            # Applied 25% idle floor, then cleanup restored autofanctrl on exit.
            self.assertEqual(calls, ["fanduty 25", "autofanctrl"])
            self.assertIn("power mode -> idle", res.stdout)
            self.assertIn("fan tier 0 -> duty=25%", res.stdout)
            # Cleanup restores balanced + dpm=auto + active cpu power.
            self.assertEqual(env.profile.read_text().strip(), "balanced")
            self.assertEqual((env.card / "power_dpm_force_performance_level").read_text().strip(), "auto")

    def test_idle_nvme_non_composite_sensor_ignored(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env = FakeNodeEnv(Path(td))
            # Sensor 1 is 99 C in FakeNodeEnv, Composite is 44 C; must stay tier 0 (25%).
            res = env.run(["--once", "--idle-fan-duty", "25"])
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("board=55C", res.stdout)
            self.assertEqual(env.fw_calls(), ["fanduty 25", "autofanctrl"])

    def test_active_stepped_fan_curve_tiers_and_balanced_profile(self) -> None:
        cases = [
            (25, 60000, 50000, "fanduty 40"),
            (80, 72000, 55000, "fanduty 55"),
            (80, 78000, 55000, "fanduty 70"),
            (80, 84000, 55000, "fanduty 85"),
            (80, 89000, 55000, "fanduty 100"),
        ]
        for busy, apu_mc, ice_mc, expected in cases:
            with self.subTest(busy=busy, apu_mc=apu_mc):
                with tempfile.TemporaryDirectory() as td:
                    env = FakeNodeEnv(Path(td))
                    write_text(env.card / "gpu_busy_percent", f"{busy}\n")
                    write_text(env.card / "hwmon" / "hwmon6" / "temp1_input", f"{apu_mc}\n")
                    write_text(env.sysfs / "class" / "hwmon" / "hwmon10" / "temp1_input", f"{ice_mc}\n")
                    res = env.run(["--once", "--set-profile", "--manage-idle-power", "--hot-cpus", "1,2"])
                    self.assertEqual(res.returncode, 0, res.stderr)
                    self.assertEqual(env.fw_calls()[0], expected)
                    # Hot CPUs capped to 2 us, non-hot CPUs unlocked to n/a.
                    self.assertEqual((env.sysfs / "devices/system/cpu/cpu1/power/pm_qos_resume_latency_us").read_text().strip(), "2")
                    self.assertEqual((env.sysfs / "devices/system/cpu/cpu0/power/pm_qos_resume_latency_us").read_text().strip(), "n/a")
                    self.assertEqual((env.sysfs / "devices/system/cpu/cpu1/cpufreq/scaling_governor").read_text().strip(), "powersave")
                    self.assertEqual((env.sysfs / "devices/system/cpu/cpu1/cpufreq/energy_performance_preference").read_text().strip(), "balance_performance")

    def test_board_e810_crit_forces_100_even_when_apu_cool(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env = FakeNodeEnv(Path(td))
            write_text(env.card / "gpu_busy_percent", "0\n")
            write_text(env.sysfs / "class" / "hwmon" / "hwmon10" / "temp1_input", "83000\n")
            res = env.run(["--once", "--set-profile"])
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertEqual(env.fw_calls(), ["fanduty 100", "autofanctrl"])

    def test_thermal_cap_backs_off_balanced_to_low_power(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env = FakeNodeEnv(Path(td))
            write_text(env.card / "gpu_busy_percent", "95\n")
            write_text(env.card / "hwmon" / "hwmon6" / "temp1_input", "87000\n")
            res = env.run(["--once", "--set-profile", "--active-profile", "balanced", "--thermal-cap-c", "86"])
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("backing platform_profile to low-power", res.stdout)

    def test_idle_delay_holds_active_before_deep_idle(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env = FakeNodeEnv(Path(td))
            write_text(env.card / "gpu_busy_percent", "0\n")
            # With idle-delay-sec=5 and 3 ticks at interval=0 (each tick counts as 1s),
            # deep idle must NOT trigger yet.
            res = env.run(
                ["--interval", "0", "--idle-delay-sec", "5", "--set-profile", "--manage-idle-power"],
                env_extra={"HALOMESH_MAX_TICKS": "3"},
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertNotIn("power mode -> idle", res.stdout)

            # With 5 ticks, deep idle MUST trigger.
            res2 = env.run(
                ["--interval", "0", "--idle-delay-sec", "5", "--set-profile", "--manage-idle-power"],
                env_extra={"HALOMESH_MAX_TICKS": "5"},
            )
            self.assertEqual(res2.returncode, 0, res2.stderr)
            self.assertIn("power mode -> idle", res2.stdout)

    def test_fanduty_failure_reverts_to_autofanctrl_safely(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env = FakeNodeEnv(Path(td))
            env.set_fw_script(fail=True)
            res = env.run(["--once", "--set-profile"])
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertEqual(env.fw_calls(), ["fanduty 25", "autofanctrl"])
            self.assertIn("reverted to autofanctrl", res.stdout)

    def test_warm_idle_drops_power_mode_while_keeping_fan_cooling(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env = FakeNodeEnv(Path(td))
            write_text(env.card / "gpu_busy_percent", "0\n")
            write_text(env.card / "hwmon" / "hwmon6" / "temp1_input", "72000\n")
            res = env.run(["--once", "--set-profile", "--manage-idle-power"])
            self.assertEqual(res.returncode, 0, res.stderr)
            # Even while warm (72 C), idle GPU drops power mode to idle while fan stays at 55%.
            self.assertIn("power mode -> idle", res.stdout)
            self.assertEqual(env.fw_calls(), ["fanduty 55", "autofanctrl"])

    def test_hysteresis_holds_tier_until_cooled_below_band(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env = FakeNodeEnv(Path(td))
            temp_file = env.card / "hwmon" / "hwmon6" / "temp1_input"
            # Mock fw-ectool advances temperature across ticks: 78 C -> 73 C -> 70 C.
            step_file = env.root / "step.txt"
            step_file.write_text("0\n", encoding="utf-8")
            write_text(env.card / "gpu_busy_percent", "80\n")
            write_text(temp_file, "78000\n")
            # Drive multi-tick hysteresis using an inline bash harness sourcing functions via
            # real script execution with a mutating fake fw-ectool on first call.
            env.fw_bin.write_text(
                "#!/usr/bin/env bash\n"
                f'printf "%s\\n" "$*" >> "{env.fw_log}"\n'
                f'if [[ "$*" == "fanduty 70" ]]; then printf "73000\\n" > "{temp_file}"; fi\n'
                "exit 0\n",
                encoding="utf-8",
            )
            env.fw_bin.chmod(env.fw_bin.stat().st_mode | stat.S_IXUSR)
            res = env.run(["--interval", "0", "--hysteresis-c", "6"], env_extra={"HALOMESH_MAX_TICKS": "3"})
            self.assertEqual(res.returncode, 0, res.stderr)
            # Tick 1 at 78 C -> fanduty 70 (which sets 73 C); ticks 2 & 3 at 73 C (> 76-6=70) must HOLD 70%.
            self.assertEqual(env.fw_calls(), ["fanduty 70", "autofanctrl"])

    def test_invalid_arguments_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env = FakeNodeEnv(Path(td))
            for bad in [
                ["--idle-fan-duty", "5"],
                ["--idle-fan-duty", "90"],
                ["--active-profile", "turbo"],
                ["--board-crit-c", "60"],
            ]:
                res = env.run(bad)
                self.assertEqual(res.returncode, 2, f"expected rc=2 for {bad}, got {res.returncode}")


if __name__ == "__main__":
    unittest.main()
