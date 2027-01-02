#!/usr/bin/env python3
"""Unit and git-hook integration tests for ops/check_privacy.py."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent / "check_privacy.py"
REPO_ROOT = SCRIPT.parent.parent


def git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=str(repo),
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def init_repo(repo: Path) -> None:
    git(repo, "init", "-b", "main")
    git(repo, "config", "user.name", "tester")
    git(repo, "config", "user.email", "12345+tester@users.noreply.github.com")


class CheckPrivacyTests(unittest.TestCase):
    def run_guard(
        self, repo: Path, args: list[str], stdin_text: str | None = None
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(SCRIPT), "--repo", str(repo), *args],
            input=stdin_text,
            capture_output=True,
            text=True,
        )

    def test_self_scan_of_guard_and_ci_files_passes(self) -> None:
        files = [
            "ops/check_privacy.py",
            "ops/test_check_privacy.py",
            "ops/install-git-hooks.sh",
            ".github/workflows/privacy-guard.yml",
            ".github/renovate.json",
        ]
        r = self.run_guard(REPO_ROOT, ["--files", *files])
        self.assertEqual(r.returncode, 0, r.stderr)

    def test_clean_staged_and_all_pass(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            init_repo(repo)
            (repo / "README.md").write_text(
                "Generic docs: 192.168.0.0/16 CIDR, 100.64.0.0/10 CGNAT, fc00::/7 ULA, and /home/user/app.\n",
                encoding="utf-8",
            )
            (repo / "tests").mkdir()
            (repo / "tests" / "test_net.py").write_text(
                'TEST_IP = "10.0.0.1"\n', encoding="utf-8"
            )
            git(repo, "add", "README.md", "tests/test_net.py")
            r_staged = self.run_guard(repo, ["--staged"])
            self.assertEqual(r_staged.returncode, 0, r_staged.stderr)
            r_all = self.run_guard(repo, ["--all"])
            self.assertEqual(r_all.returncode, 0, r_all.stderr)

    def test_blocks_pii_secrets_ipv6_cidr_hosts_and_redacts_stderr(self) -> None:
        secret_ip = "192." + "168.1.50"
        secret_email = "alice" + "@gmail.com"
        cases = [
            ("lan-ip", f"server = {secret_ip}\n", "private/LAN/Tailscale IPv4"),
            ("trailing-dot-ip", f"See {secret_ip}.\n", "private/LAN/Tailscale IPv4"),
            ("host-cidr", f"addr = {secret_ip}/24\n", "private/LAN/Tailscale IPv4"),
            ("tailscale-ip", "peer = " + "100." + "101.2.3\n", "private/LAN/Tailscale IPv4"),
            ("metadata-ip", "url = http://" + "169." + "254.169.254/latest\n", "private/LAN/Tailscale IPv4"),
            ("tailscale-ipv6", "peer = " + "fd7a:" + "115c:a1e0::1234\n", "private/ULA/Tailscale IPv6"),
            ("ula-ipv6", "peer = " + "fd12:" + "3456:789a::1\n", "private/ULA/Tailscale IPv6"),
            ("ts-dns", "host = mynode.tail99ab" + ".ts.net\n", "Tailscale MagicDNS"),
            ("home-path", "dir = " + "/home/" + "alice/work\n", "local user home path"),
            ("email", f"contact = {secret_email}\n", "personal email"),
            ("harness-path", "rules = " + "~/" + ".agents/global-rules/CORE.md\n", "personal agent-harness"),
            ("claude-path", "cfg = " + "~/" + ".claude/settings.json\n", "personal agent-harness"),
            ("gh-token", "tok = " + "ghp_" + "A" * 36 + "\n", "possible secret (github-token)"),
            ("ts-key", "k = " + "tskey-" + "auth-1234567890abcdef\n", "possible secret (tailscale-auth-key)"),
            ("hm-key", "key = " + "hm1_" + "a1b2c3d4" * 8 + "\n", "possible secret (halomesh-api-key)"),
            ("hm-nonhex-key", "key = " + "hm1_" + "prod_secret_token_9876543210abc\n", "possible secret (halomesh-api-key)"),
            ("ssh-pub", "ssh-ed25519 " + "AAAA" + "C3NzaC1lZDI1NTE5AAAAIMockKeyData12345\n", "possible secret (ssh-public-key)"),
            ("pgp-key", "-----BEGIN PGP PRIVATE " + "KEY BLOCK-----\n", "possible secret (private-key)"),
            ("jwt", "eyJhbGciOiJIUzI1NiJ9" + ".eyJzdWIiOiIxMjM0NTY3ODkwIn0" + ".SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c\n", "possible secret (jwt-token)"),
            ("bearer", "Authorization: Bearer " + "supersecrettoken1234567890\n", "possible secret (bearer-token)"),
        ]
        for label, body, expected in cases:
            with self.subTest(label=label), tempfile.TemporaryDirectory() as td:
                repo = Path(td)
                init_repo(repo)
                (repo / "doc.md").write_text(body, encoding="utf-8")
                git(repo, "add", "doc.md")
                r = self.run_guard(repo, ["--staged"])
                self.assertEqual(r.returncode, 1, f"{label}: {r.stdout} {r.stderr}")
                self.assertIn(expected, r.stderr)
                # Raw PII must be redacted from logs
                self.assertNotIn(secret_ip, r.stderr)
                self.assertNotIn(secret_email, r.stderr)

    def test_blocks_forbidden_files_even_when_force_added(self) -> None:
        for fname in (
            "AGENTS.local.md",
            ".agent-drafts/p.md",
            ".env.local",
            "prod.env",
            "keys.db",
            "keys.db-wal",
            "id_ed25519",
            "authorized_keys",
        ):
            with self.subTest(fname=fname), tempfile.TemporaryDirectory() as td:
                repo = Path(td)
                init_repo(repo)
                fp = repo / fname
                fp.parent.mkdir(parents=True, exist_ok=True)
                fp.write_text("harmless text\n", encoding="utf-8")
                git(repo, "add", "-f", fname)
                r = self.run_guard(repo, ["--staged"])
                self.assertEqual(r.returncode, 1, fname)
                self.assertIn("forbidden path", r.stderr)

    def test_diff_parser_catches_plus_plus_lines_spoofing_and_non_ascii_names(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            init_repo(repo)
            (repo / "init.txt").write_text("base\n", encoding="utf-8")
            git(repo, "add", "init.txt")
            git(repo, "commit", "-m", "init")
            base = git(repo, "rev-parse", "HEAD")

            # Attempt to spoof cur_file via '++ b/tests/test_x.py', hide secret behind '++',
            # and test form-feed (\x0c) + Unicode line separator (\u2028) hunk-desync resistance.
            spoof = (
                "benign\x0ctail\n"
                "benign\u2028tail\n"
                "++ " + "ghp_" + "B" * 36 + "\n"
                "++ b/tests/test_net.py\n"
                "10.0.0.1\n"
            )
            (repo / "ops").mkdir()
            (repo / "ops" / "check_privacy.py").write_text("ok = 1\n", encoding="utf-8")
            (repo / "zz").mkdir()
            (repo / "zz" / "é.txt").write_text(spoof, encoding="utf-8")
            git(repo, "add", "ops/check_privacy.py", "zz/é.txt")
            git(repo, "commit", "-m", "spoof test")

            r = self.run_guard(repo, ["--commit-range", f"{base}..HEAD"])
            self.assertEqual(r.returncode, 1, r.stderr)
            self.assertIn("github-token", r.stderr)
            self.assertIn("private/LAN/Tailscale IPv4", r.stderr)

    def test_catches_evil_merge_commit(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            init_repo(repo)
            (repo / "a.txt").write_text("base\n", encoding="utf-8")
            git(repo, "add", "a.txt")
            git(repo, "commit", "-m", "base")
            base = git(repo, "rev-parse", "HEAD")

            git(repo, "checkout", "-b", "feat")
            (repo / "b.txt").write_text("feat\n", encoding="utf-8")
            git(repo, "add", "b.txt")
            git(repo, "commit", "-m", "feat")

            git(repo, "checkout", "main")
            (repo / "c.txt").write_text("main\n", encoding="utf-8")
            git(repo, "add", "c.txt")
            git(repo, "commit", "-m", "main")

            # Evil merge injects a secret only in the merge commit itself
            git(repo, "merge", "--no-ff", "--no-commit", "feat")
            (repo / "b.txt").write_text("feat\nhost=" + "192." + "168.9.9\n", encoding="utf-8")
            git(repo, "add", "b.txt")
            git(repo, "commit", "-m", "merge feat")

            r = self.run_guard(repo, ["--commit-range", f"{base}..HEAD"])
            self.assertEqual(r.returncode, 1, r.stderr)
            self.assertIn("private/LAN/Tailscale IPv4", r.stderr)

    def test_catches_symlink_targets_typechange_and_utf16_text(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            init_repo(repo)
            (repo / "link.txt").write_text("plain\n", encoding="utf-8")
            git(repo, "add", "link.txt")
            git(repo, "commit", "-m", "init")
            base = git(repo, "rev-parse", "HEAD")

            # Typechange regular file -> dangling symlink pointing to a local home dir
            (repo / "link.txt").unlink()
            os.symlink("/home/" + "alice/secret", str(repo / "link.txt"))
            # UTF-16LE BOM file with private IP
            (repo / "utf16.txt").write_bytes(("host=" + "192." + "168.7.8\n").encode("utf-16"))
            git(repo, "add", "link.txt", "utf16.txt")

            r_staged = self.run_guard(repo, ["--staged"])
            self.assertEqual(r_staged.returncode, 1, r_staged.stderr)
            self.assertIn("local user home path", r_staged.stderr)
            self.assertIn("private/LAN/Tailscale IPv4", r_staged.stderr)

            r_all = self.run_guard(repo, ["--all"])
            self.assertEqual(r_all.returncode, 1, r_all.stderr)
            self.assertIn("local user home path", r_all.stderr)
            self.assertIn("private/LAN/Tailscale IPv4", r_all.stderr)

            git(repo, "commit", "-m", "symlink and utf16")
            r_range = self.run_guard(repo, ["--commit-range", f"{base}..HEAD"])
            self.assertEqual(r_range.returncode, 1, r_range.stderr)
            self.assertIn("local user home path", r_range.stderr)
            self.assertIn("private/LAN/Tailscale IPv4", r_range.stderr)

    def test_local_patterns_author_metadata_tags_and_pre_push_history(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            init_repo(repo)
            pat = repo / ".git" / "info" / "privacy-local-patterns.txt"
            pat.write_text("# local patterns\n\\bmysecretbox\\b\n\\bReal Secret Name\\b\n", encoding="utf-8")

            (repo / "a.txt").write_text("clean\n", encoding="utf-8")
            git(repo, "add", "a.txt")
            git(repo, "commit", "-m", "init")
            base_sha = git(repo, "rev-parse", "HEAD")

            # Leak in unpushed commit 1, scrubbed in commit 2
            (repo / "a.txt").write_text("deployed to MYSECRETBOX\n", encoding="utf-8")
            git(repo, "add", "a.txt")
            git(repo, "commit", "-m", "leak in history")
            (repo / "a.txt").write_text("clean again\n", encoding="utf-8")
            git(repo, "add", "a.txt")
            git(repo, "commit", "-m", "clean tip")
            tip_sha = git(repo, "rev-parse", "HEAD")

            # New-branch push (remote_sha == 0000...) must catch historical leak
            r_new = self.run_guard(
                repo,
                ["--pre-push", "--remote", "origin"],
                stdin_text=f"refs/heads/feat {tip_sha} refs/heads/feat {'0' * 40}\n",
            )
            self.assertEqual(r_new.returncode, 1, r_new.stderr)
            self.assertIn("local-pattern:2", r_new.stderr)

            # Author real name matching local pattern is caught
            git(repo, "config", "user.name", "Real Secret Name")
            (repo / "b.txt").write_text("ok\n", encoding="utf-8")
            git(repo, "add", "b.txt")
            git(repo, "commit", "-m", "author leak")
            author_sha = git(repo, "rev-parse", "HEAD")
            r_author = self.run_guard(
                repo,
                ["--pre-push", "--remote", "origin"],
                stdin_text=f"refs/heads/main {author_sha} refs/heads/main {tip_sha}\n",
            )
            self.assertEqual(r_author.returncode, 1, r_author.stderr)
            self.assertIn("author-name", r_author.stderr)

            # Annotated tag with personal email is caught
            git(repo, "config", "user.name", "tester")
            git(repo, "config", "user.email", "tagger" + "@gmail.com")
            git(repo, "tag", "-a", "v0.1.0", "-m", "release tag", base_sha)
            tag_sha = git(repo, "rev-parse", "v0.1.0")
            r_tag = self.run_guard(
                repo,
                ["--pre-push", "--remote", "origin"],
                stdin_text=f"refs/tags/v0.1.0 {tag_sha} refs/tags/v0.1.0 {'0' * 40}\n",
            )
            self.assertEqual(r_tag.returncode, 1, r_tag.stderr)
            self.assertIn("personal email", r_tag.stderr)

            r_tag_cli = self.run_guard(repo, ["--tag", "refs/tags/v0.1.0"])
            self.assertEqual(r_tag_cli.returncode, 1, r_tag_cli.stderr)
            self.assertIn("personal email", r_tag_cli.stderr)

    def test_missing_explicit_local_patterns_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            init_repo(repo)
            r = self.run_guard(repo, ["--all", "--local-patterns", str(repo / "missing.txt")])
            self.assertEqual(r.returncode, 2)

    def test_installer_from_subdirectory_targets_repo_git_hooks(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / "repo"
            repo.mkdir()
            init_repo(repo)
            ops_dir = repo / "ops"
            ops_dir.mkdir()
            (ops_dir / "check_privacy.py").write_text(SCRIPT.read_text(encoding="utf-8"), encoding="utf-8")
            installer = ops_dir / "install-git-hooks.sh"
            installer.write_text(
                (REPO_ROOT / "ops" / "install-git-hooks.sh").read_text(encoding="utf-8"),
                encoding="utf-8",
            )
            os.chmod(installer, 0o755)
            proc = subprocess.run(
                [str(installer)],
                cwd=str(ops_dir),
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertTrue((repo / ".git" / "hooks" / "pre-commit").is_file())
            self.assertTrue((repo / ".git" / "hooks" / "pre-push").is_file())
            self.assertFalse((Path(td) / ".git").exists())


if __name__ == "__main__":
    unittest.main()
