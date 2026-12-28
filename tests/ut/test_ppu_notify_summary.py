# SPDX-License-Identifier: Apache-2.0
"""CPU-only checks for the signed Markdown notification protocol."""

import io
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import MagicMock, patch
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlsplit

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/ci"))
import ppu_notify_summary as notify


class NotifySummaryTest(unittest.TestCase):
    def setUp(self):
        env = patch.dict(
            "os.environ",
            {
                "GITHUB_REPOSITORY": "example/framework",
                "GITHUB_REF_NAME": "main",
                "GITHUB_EVENT_NAME": "schedule",
                "GITHUB_RUN_ID": "123",
                "GITHUB_RUN_ATTEMPT": "2",
                "NOTIFY_REF": "main",
            },
            clear=True,
        )
        env.start()
        self.addCleanup(env.stop)

    def test_all_green_has_aligned_columns_and_no_mentions(self):
        report = {
            "elapsed_s": 3701,
            "results": [
                {
                    "model": "atlas",
                    "status": "pass",
                    "score": 0.9682,
                    "golden_score": 0.9682,
                    "job_elapsed_s": 3480,
                },
                {"model": "longer-model", "status": "pass", "job_elapsed_s": 24},
            ],
        }
        for version in ("main", "v0.34.0"):
            with self.subTest(version=version):
                payload = notify.make_payload(
                    report, "{invalid", "mon", version=version
                )
                title = f"[vllm-sail | {version}] PPU Nightly 晨报"
                message = payload["markdown"]["text"]
                self.assertEqual(title, payload["markdown"]["title"])
                self.assertTrue(message.startswith(f"### {title}\n\n"))
                self.assertIn("通过 **2/2** · 失败 **0** · 总耗时 1h 01m 41s", message)
                self.assertNotIn("at", payload)
                self.assertNotIn("🔴", message)
                header, atlas, longer = message.split("```text\n")[1].splitlines()[:3]
                self.assertEqual(header.index("GSM8K"), atlas.index("96.82% (96.82%)"))
                self.assertEqual(header.index("GSM8K"), longer.index("—"))
                self.assertEqual(header.index("Time"), atlas.index("58m"))
                self.assertEqual(header.index("Time"), longer.index("24s"))

    def test_partial_failure_routes_only_to_duty_and_failed_model_owner(self):
        report = {
            "results": [
                {"model": "atlas", "status": "pass"},
                {
                    "model": "borealis",
                    "status": "fail",
                    "phase": "gsm8k_score vs golden",
                    "score": 0.90,
                    "golden_score": 0.95,
                    "first_failing_sha": "b" * 40,
                    "job_id": 456,
                    "job_elapsed_s": 3480,
                },
            ]
        }
        roster = {
            "weekdays": {"tue": [{"user_id": "duty"}], "mon": [{"user_id": "other"}]},
            "models": {
                "atlas": [{"user_id": "green-owner"}],
                "borealis": [{"user_id": "duty"}, {"mobile": "+10000000000"}],
            },
        }
        payload = notify.make_payload(report, json.dumps(roster), "tue")
        self.assertEqual(
            {"atMobiles": ["+10000000000"], "atUserIds": ["duty"], "isAtAll": False},
            payload["at"],
        )
        message = payload["markdown"]["text"]
        self.assertLess(
            message.index("🔴 失败用例 (1)"), message.index("🟢 通过用例 (1)")
        )
        self.assertIn("\n\n#### 🔴 失败用例 (1)\n\n- `borealis`", message)
        self.assertIn("\n\n#### 🟢 通过用例 (1)\n\n```text", message)
        for word in (
            "@duty",
            "@+10000000000",
            "90.00% vs 95.00%",
            "b" * 40,
            "10:30",
            "耗时 58m",
            "[直达 Job](https://github.com/example/framework/actions/runs/123/job/456)",
        ):
            self.assertIn(word, message)
        self.assertNotIn("green-owner", message)
        self.assertNotIn("@other", message)

    def test_untrusted_fields_are_not_rendered(self):
        report = {
            "results": [
                {
                    "model": "atlas",
                    "status": "fail",
                    "phase": "PRIVATE-DIAGNOSTIC",
                    "score": "PRIVATE-SCORE",
                    "golden_score": 0.9,
                    "log": "PRIVATE-LOG",
                    "job_id": "456)/PRIVATE-JOB-URL",
                    "job_elapsed_s": "PRIVATE-TIME",
                    "first_failing_sha": "PRIVATE-SHA",
                }
            ]
        }
        with patch.dict(
            "os.environ",
            {
                "NOTIFY_REF": "PRIVATE-REF",
                "NOTIFY_VERSION": "PRIVATE-VERSION",
            },
        ):
            payload = notify.make_payload(report, "", "fri", version="PRIVATE-VERSION")
        self.assertIn("unknown · 耗时 —", payload["markdown"]["text"])
        self.assertIn(
            "[整轮 Run](https://github.com/example/framework/actions/runs/123)",
            payload["markdown"]["text"],
        )
        self.assertNotIn("直达 Job", payload["markdown"]["text"])
        self.assertNotIn("PRIVATE", str(payload))

    def test_workflow_limits_dispatch_notifications_to_full_bot_runs(self):
        workflow = (
            Path(__file__).resolve().parents[2]
            / ".github/workflows/ppu-accuracy-nightly.yaml"
        )
        workflow_doc = yaml.safe_load(workflow.read_text())
        notify_input = workflow_doc[True]["workflow_dispatch"]["inputs"]["notify"]
        self.assertEqual("boolean", notify_input["type"])
        self.assertIs(False, notify_input["default"])
        self.assertIn("Ignored", notify_input["description"])
        jobs = workflow_doc["jobs"]
        self.assertEqual(
            "${{ steps.select.outputs.full_run }}",
            jobs["select"]["outputs"]["full_run"],
        )
        self.assertNotIn("-f notify=", jobs["dispatch-release"]["steps"][0]["run"])
        job = jobs["notify-summary"]
        condition = " ".join(job["if"].split())
        self.assertTrue(condition.startswith("always() && !cancelled() &&"))
        self.assertNotIn("inputs.notify", condition)
        self.assertIn("github.actor_id == '339566145'", condition)
        self.assertIn("github.triggering_actor == github.actor", condition)
        self.assertIn("github.event_name == 'workflow_dispatch' &&", condition)
        self.assertNotIn("schedule", condition)
        self.assertIn("needs.select.result == 'success' &&", condition)
        self.assertIn("needs.select.outputs.full_run == 'true'", condition)

    def test_hmac_signature_encodes_query_and_replaces_stale_signature(self):
        url = "https://example.test/hooks?key=alpha%2Bbeta&timestamp=old&sign=old"
        signed = notify.signed_url(url, "test-key", 1700000000000)
        self.assertEqual(
            {
                "key": ["alpha+beta"],
                "timestamp": ["1700000000000"],
                "sign": ["gPUhZFrGg8v77EqnloqIsaCjIZxY7xIrF2azCaF/3zU="],
            },
            parse_qs(urlsplit(signed).query),
        )
        self.assertIn("%3D", signed)
        self.assertEqual(url, notify.signed_url(url, "", 1700000000000))

    def test_no_webhook_skips_silently_before_reading_artifacts(self):
        result = subprocess.run(
            [sys.executable, str(Path(notify.__file__)), "--report", "absent.json"],
            capture_output=True,
            check=True,
        )
        self.assertEqual((b"", b""), (result.stdout, result.stderr))

    def test_timeout_http_5xx_and_webhook_rejection_are_warn_only(self):
        url = "https://example.test/hooks?key=fixture-key"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.json"
            path.write_text('{"results":[{"model":"atlas","status":"pass"}]}')
            for error in (
                TimeoutError("fixture-key"),
                HTTPError(url, 503, "fixture-key", {}, None),
                None,
            ):
                with (
                    self.subTest(error=type(error)),
                    patch.dict("os.environ", {notify.URL: url}),
                    patch.object(notify, "build_opener") as build,
                    redirect_stderr(io.StringIO()) as logs,
                ):
                    response = MagicMock()
                    response.__enter__.return_value.read.return_value = (
                        b'{"errcode":300,"errmsg":"fixture-key"}'
                    )
                    build.return_value.open.return_value = response
                    build.return_value.open.side_effect = error
                    self.assertEqual(0, notify.main(["--report", str(path)]))
                    self.assertEqual(1, build.return_value.open.call_count)
                    self.assertIn("::warning::", logs.getvalue())
                    self.assertNotIn("fixture-key", logs.getvalue())

    def test_one_successful_post(self):
        with (
            patch.dict("os.environ", {notify.URL: "https://example.test/hooks"}),
            patch.object(notify, "build_opener") as build,
        ):
            opener = build.return_value
            opener.open.return_value.__enter__.return_value.read.return_value = (
                b'{"errcode":0}'
            )
            self.assertTrue(
                notify.deliver(
                    "https://example.test/hooks", "", {"msgtype": "markdown"}
                )
            )
            self.assertEqual(1, opener.open.call_count)
            self.assertEqual("POST", opener.open.call_args.args[0].get_method())
            self.assertEqual(8, opener.open.call_args.kwargs["timeout"])

    def test_retry_uses_the_attempt_that_executed_each_job(self):
        prior = {
            "name": "prior",
            "id": 101,
            "run_attempt": 1,
            "conclusion": "success",
            "started_at": "2023-01-02T01:00:00Z",
            "completed_at": "2023-01-02T01:30:00Z",
        }
        retry = dict(prior, name="retry", id=102)
        retried = dict(
            retry,
            id=202,
            run_attempt=2,
            conclusion="failure",
            started_at="2023-01-02T03:00:00Z",
            completed_at="2023-01-02T03:00:30Z",
        )
        current = [
            {"jobs": [retried]},
            {"jobs": [dict(prior, id=201, run_attempt=2)]},
        ]
        old = [{"jobs": [retry, prior]}]

        def github_api(command, **_):
            endpoint = command[4]
            if endpoint.endswith("/attempts/2"):
                return b'{"run_started_at":"2023-01-02T03:00:00Z"}'
            if "/attempts/1/jobs?" in endpoint:
                return json.dumps(old)
            if "/attempts/2/jobs?" in endpoint:
                return json.dumps(current)
            raise AssertionError(endpoint)

        with (
            patch.object(notify.subprocess, "check_output", side_effect=github_api),
            patch.object(notify.time, "time", return_value=1672628460),
        ):
            jobs, elapsed = notify.run_jobs({"retry", "prior"})
        self.assertEqual(
            {
                "retry": notify.JobExecution("failure", 2, 202, 30),
                "prior": notify.JobExecution("success", 1, 101, 1800),
            },
            jobs,
        )
        self.assertEqual(60, elapsed)

        def original_evidence(attempt):
            if attempt != 1:
                raise FileNotFoundError
            return "pass", "unknown", None, None

        self.assertEqual(
            "pass",
            notify.model_result("prior", jobs["prior"], original_evidence)["status"],
        )
        self.assertEqual(
            "missing evidence",
            notify.model_result("retry", jobs["retry"], original_evidence)["phase"],
        )
        results = [
            notify.model_result(model, jobs[model], original_evidence)
            for model in ("prior", "retry")
        ]
        roster = '{"models":{"prior":[{"user_id":"prior-owner"}],"retry":[{"user_id":"retry-owner"}]}}'
        payload = notify.make_payload({"results": results}, roster, "mon")
        self.assertEqual(["retry-owner"], payload["at"]["atUserIds"])
        self.assertIn("/actions/runs/123/job/202", payload["markdown"]["text"])

    def test_missing_evidence_and_conflicting_job_result_fail_closed(self):
        def missing(_attempt):
            raise FileNotFoundError

        result = notify.model_result(
            "atlas", notify.JobExecution("success", 2, 201, None), missing
        )
        self.assertEqual(
            ("fail", "missing evidence"), (result["status"], result["phase"])
        )
        result = notify.model_result(
            "atlas",
            notify.JobExecution("failure", 2, 201, 30),
            lambda _: ("pass", "unknown", None, None),
        )
        self.assertEqual("fail", result["status"])
        self.assertEqual(201, result["job_id"])
        self.assertEqual(30, result["job_elapsed_s"])

    def test_targets_json_routes_single_target_and_does_not_fallback_on_failure(self):
        targets = {
            "default": {
                "webhook_url": "https://example.com/robot/send?access_token=default-tok",
                "signing_secret": "SEC-default",
            },
            "routes": {
                "v0.34.0": {
                    "webhook_url": "https://example.com/robot/send?access_token=v034-tok",
                    "signing_secret": "SEC-v034",
                }
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.json"
            path.write_text('{"results":[{"model":"atlas","status":"pass"}]}')
            with (
                patch.dict(
                    "os.environ",
                    {
                        notify.TARGETS: json.dumps(targets),
                        notify.URL: "https://example.com/robot/send?access_token=legacy-tok",
                        notify.SECRET: "SEC-legacy",
                        "NOTIFY_REF": "releases/v0.34.0",
                    },
                ),
                patch.object(notify, "build_opener") as build,
            ):
                opener = build.return_value
                opener.open.return_value.__enter__.return_value.read.return_value = (
                    b'{"errcode":0}'
                )
                self.assertEqual(0, notify.main(["--report", str(path)]))
                self.assertEqual(1, opener.open.call_count)
                req = opener.open.call_args.args[0]
                parsed = urlsplit(req.full_url)
                qs = parse_qs(parsed.query)
                self.assertEqual(["v034-tok"], qs["access_token"])
                expected_signed = notify.signed_url(
                    targets["routes"]["v0.34.0"]["webhook_url"],
                    "SEC-v034",
                    int(qs["timestamp"][0]),
                )
                self.assertEqual(expected_signed, req.full_url)
                body = json.loads(req.data.decode())
                self.assertTrue(
                    body["markdown"]["title"].startswith("[vllm-sail | v0.34.0] ")
                )

            with (
                patch.dict(
                    "os.environ",
                    {
                        notify.TARGETS: json.dumps(targets),
                        notify.URL: "https://example.com/robot/send?access_token=legacy-tok",
                        notify.SECRET: "SEC-legacy",
                        "NOTIFY_REF": "releases/v0.34.0",
                    },
                ),
                patch.object(notify, "build_opener") as build,
                redirect_stderr(io.StringIO()) as logs,
            ):
                build.return_value.open.side_effect = HTTPError(
                    "https://example.com/robot/send?access_token=v034-tok",
                    503,
                    "v034-tok",
                    {},
                    None,
                )
                self.assertEqual(0, notify.main(["--report", str(path)]))
                self.assertEqual(1, build.return_value.open.call_count)
                self.assertIn("::warning::", logs.getvalue())
                self.assertNotIn("v034-tok", logs.getvalue())
                self.assertNotIn("default-tok", logs.getvalue())

    def test_targets_json_unregistered_version_uses_default_then_legacy_then_skips(
        self,
    ):
        targets_with_default = {
            "default": {
                "webhook_url": "https://example.com/robot/send?access_token=default-tok",
                "signing_secret": "SEC-default",
            },
            "routes": {
                "v0.34.0": {
                    "webhook_url": "https://example.com/robot/send?access_token=v034-tok",
                }
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.json"
            path.write_text('{"results":[{"model":"atlas","status":"pass"}]}')
            with (
                patch.dict(
                    "os.environ",
                    {
                        notify.TARGETS: json.dumps(targets_with_default),
                        notify.URL: "https://example.com/robot/send?access_token=legacy-tok",
                        "NOTIFY_REF": "releases/v0.35.0",
                    },
                ),
                patch.object(notify, "build_opener") as build,
            ):
                opener = build.return_value
                opener.open.return_value.__enter__.return_value.read.return_value = (
                    b'{"errcode":0}'
                )
                self.assertEqual(0, notify.main(["--report", str(path)]))
                self.assertEqual(1, opener.open.call_count)
                req = opener.open.call_args.args[0]
                self.assertEqual(
                    ["default-tok"],
                    parse_qs(urlsplit(req.full_url).query)["access_token"],
                )
                body = json.loads(req.data.decode())
                self.assertTrue(
                    body["markdown"]["title"].startswith("[vllm-sail | v0.35.0] ")
                )

            routes_only = {
                "routes": {
                    "v0.34.0": {
                        "webhook_url": "https://example.com/robot/send?access_token=v034-tok",
                    }
                }
            }
            with (
                patch.dict(
                    "os.environ",
                    {
                        notify.TARGETS: json.dumps(routes_only),
                        notify.URL: "https://example.com/robot/send?access_token=legacy-tok",
                        "NOTIFY_REF": "releases/v0.35.0",
                    },
                ),
                patch.object(notify, "build_opener") as build,
            ):
                opener = build.return_value
                opener.open.return_value.__enter__.return_value.read.return_value = (
                    b'{"errcode":0}'
                )
                self.assertEqual(0, notify.main(["--report", str(path)]))
                self.assertEqual(1, opener.open.call_count)
                req = opener.open.call_args.args[0]
                self.assertEqual(
                    ["legacy-tok"],
                    parse_qs(urlsplit(req.full_url).query)["access_token"],
                )

            with (
                patch.dict(
                    "os.environ",
                    {
                        notify.TARGETS: json.dumps(routes_only),
                        "NOTIFY_REF": "releases/v0.35.0",
                    },
                ),
                patch.object(notify, "build_opener") as build,
                redirect_stderr(io.StringIO()) as logs,
            ):
                self.assertEqual(0, notify.main(["--report", "absent.json"]))
                self.assertEqual(1, notify.main(["--smoke-test"]))
                self.assertEqual(0, build.return_value.open.call_count)
                self.assertIn("::warning::", logs.getvalue())

    def test_targets_json_invalid_fails_closed_without_fallback_or_secret_leak(self):
        secret_marker = "secret-marker-do-not-leak"
        invalid_payloads = [
            "{broken-json",
            "[]",
            "{}",
            '{"routes":{}}',
            json.dumps(
                {
                    "default": {"webhook_url": f"https://example.com/{secret_marker}"},
                    "extra": {},
                }
            ),
            json.dumps(
                {
                    "routes": {
                        "releases/v0.34.0": {
                            "webhook_url": f"https://example.com/{secret_marker}"
                        }
                    }
                }
            ),
            json.dumps(
                {
                    "default": {
                        "webhook_url": f"http://example.com/{secret_marker}",
                        "signing_secret": secret_marker,
                    }
                }
            ),
            json.dumps(
                {
                    "default": {
                        "webhook_url": f"https://example.com/{secret_marker}#frag",
                    }
                }
            ),
            json.dumps(
                {
                    "default": {
                        "webhook_url": f"https://user@example.com/{secret_marker}",
                    }
                }
            ),
            json.dumps(
                {
                    "default": {
                        "webhook_url": f"https://example.com/{secret_marker}",
                        "unknown": 1,
                    }
                }
            ),
            json.dumps(
                {
                    "default": {
                        "webhook_url": "https://example.com/robot/send",
                        "signing_secret": 123,
                    }
                }
            ),
            "{"
            + f'"default":{{"webhook_url":"https://example.com/{secret_marker}"}}'
            + " " * (64 * 1024)
            + "}",
            " ",
            " " * 65537,
            "\t" * 65537,
            "\u2003",
            "\u2000" * 21846,
            json.dumps(
                {
                    "default": {
                        "webhook_url": f"https://example.com/{secret_marker}",
                    },
                    "routes": {
                        "v0.35.0": {
                            "webhook_url": f"https://example.com:notaport/{secret_marker}",
                        }
                    },
                }
            ),
            json.dumps(
                {
                    "default": {
                        "webhook_url": f"https://example.com/{secret_marker}",
                    },
                    "routes": {
                        "v0.35.0": {
                            "webhook_url": f"https://example.com:65536/{secret_marker}",
                        }
                    },
                }
            ),
            json.dumps(
                {
                    "default": {
                        "webhook_url": f"https://example.com/{secret_marker}",
                    },
                    "routes": {
                        "v0.35.0": {
                            "webhook_url": f"https://example.com:0/{secret_marker}",
                        }
                    },
                }
            ),
            json.dumps(
                {
                    "default": {
                        "webhook_url": f"https://example.com/{secret_marker}",
                    },
                    "routes": {
                        "v0.35.0": {
                            "webhook_url": f"https://example.com:/{secret_marker}",
                        }
                    },
                }
            ),
            (
                '{"routes":{"v0.34.0":{"webhook_url":"https://example.com/'
                + secret_marker
                + '-1"}},"routes":{"main":{"webhook_url":"https://example.com/'
                + secret_marker
                + '-2"}}}'
            ),
            (
                '{"default":{"webhook_url":"https://example.com/'
                + secret_marker
                + '-1"},"default":{"webhook_url":"https://example.com/'
                + secret_marker
                + '-2"}}'
            ),
            (
                '{"routes":{"v0.34.0":{"webhook_url":"https://example.com/'
                + secret_marker
                + '-1"},"v0.34.0":{"webhook_url":"https://example.com/'
                + secret_marker
                + '-2"}}}'
            ),
            (
                '{"default":{"webhook_url":"https://example.com/'
                + secret_marker
                + '-1","webhook_url":"https://example.com/'
                + secret_marker
                + '-2"}}'
            ),
            (
                '{"routes":{"v0.34.0":{"webhook_url":"https://example.com/'
                + secret_marker
                + '","signing_secret":"s1","signing_secret":"s2"}}}'
            ),
            (
                '{"routes":{"v0.34.0":{"webhook_url":"https://example.com/'
                + secret_marker
                + '-1"}},"\\u0072outes":{"main":{"webhook_url":"https://example.com/'
                + secret_marker
                + '-2"}}}'
            ),
        ]
        for raw in invalid_payloads:
            with (
                self.subTest(raw=raw[:40]),
                patch.dict(
                    "os.environ",
                    {
                        notify.TARGETS: raw,
                        notify.URL: "https://example.com/robot/send?access_token=legacy-tok",
                    },
                ),
                patch.object(notify, "build_opener") as build,
                redirect_stderr(io.StringIO()) as logs,
            ):
                self.assertEqual(0, notify.main(["--report", "absent.json"]))
                self.assertEqual(1, notify.main(["--smoke-test"]))
                self.assertEqual(0, build.return_value.open.call_count)
                self.assertIn("::warning::", logs.getvalue())
                self.assertNotIn(secret_marker, logs.getvalue())

        duplicate_routes = (
            '{"routes":{"v0.34.0":{"webhook_url":"https://example.com/'
            + secret_marker
            + '-v034"}},"routes":{"main":{"webhook_url":"https://example.com/'
            + secret_marker
            + '-main"}}}'
        )
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(
                "os.environ",
                {
                    notify.TARGETS: duplicate_routes,
                    notify.URL: "https://example.com/robot/send?access_token=legacy-tok",
                    "NOTIFY_REF": "releases/v0.34.0",
                },
            ),
            patch.object(notify, "build_opener") as build,
            redirect_stderr(io.StringIO()) as logs,
        ):
            self.assertEqual(0, notify.main(["--nightly", tmp]))
            self.assertEqual(0, build.return_value.open.call_count)
            self.assertIn("::warning::", logs.getvalue())
            self.assertNotIn(secret_marker, logs.getvalue())

        base_json = json.dumps(
            {
                "default": {"webhook_url": "https://example.com:8443/robot/send"},
                "routes": {"v0.35.0": {"webhook_url": "https://[::1]:8443/robot/send"}},
            }
        )
        exact_limit = base_json[:-1] + " " * (64 * 1024 - len(base_json)) + "}"
        self.assertEqual(64 * 1024, len(exact_limit.encode("utf-8")))
        with (
            patch.dict("os.environ", {notify.TARGETS: exact_limit}),
            patch.object(notify, "build_opener") as build,
        ):
            build.return_value.open.return_value.__enter__.return_value.read.return_value = b'{"errcode":0}'
            self.assertEqual(0, notify.main(["--smoke-test"]))
            self.assertEqual(1, build.return_value.open.call_count)

    def test_run_jobs_strips_targets_and_notification_secrets(self):
        captured_envs = []

        def fake_check_output(command, **kwargs):
            captured_envs.append(kwargs["env"])
            endpoint = command[4]
            if endpoint.endswith("/attempts/2"):
                return b'{"run_started_at":"2023-01-02T03:00:00Z"}'
            raise AssertionError(endpoint)

        with (
            patch.dict(
                "os.environ",
                {
                    notify.URL: "https://example.com/u",
                    notify.SECRET: "s",
                    notify.ROSTER: "{}",
                    notify.TARGETS: '{"default":{"webhook_url":"https://example.com/t"}}',
                    "KEEP_ME": "1",
                },
            ),
            patch.object(
                notify.subprocess, "check_output", side_effect=fake_check_output
            ),
        ):
            _, _ = notify.run_jobs(set())
        self.assertEqual(1, len(captured_envs))
        for forbidden in (notify.URL, notify.SECRET, notify.ROSTER, notify.TARGETS):
            self.assertNotIn(forbidden, captured_envs[0])
        self.assertEqual("1", captured_envs[0]["KEEP_ME"])

    def test_normalize_version_and_dynamic_version_titles(self):
        cases = [
            ("", "main", "", "main"),
            ("", "refs/heads/main", "", "main"),
            ("", "releases/v0.35.0", "", "v0.35.0"),
            ("", "refs/heads/releases/v0.35.0", "", "v0.35.0"),
            ("", "release/v1.1.0", "", "v1.1.0"),
            ("", "refs/heads/release/v1.1.0", "", "v1.1.0"),
            ("", "yuhe/v1.0.0", "", "v1.0.0"),
            ("", "refs/heads/yuhe/v1.0.0", "", "v1.0.0"),
            ("v1.2.3-rc1", "", "", "v1.2.3-rc1"),
            ("", "v1.2.3-rc1", "", ""),
            ("", "v0.33.0", "main", "main"),
            ("", "v0.33.0", "v0.34.0", "v0.34.0"),
            ("", "29ea3c73" + "0" * 32, "main", "main"),
            ("", "29ea3c73" + "0" * 32, "v0.34.0", "v0.34.0"),
            ("v0.34.0", "releases/v0.35.0", "main", "v0.34.0"),
            ("", "a" * 40, "v0.34.0", "v0.34.0"),
            ("", "releases/main", "", ""),
            ("", "yuhe/main", "", ""),
            ("", "refs/heads/v0.34.0", "", ""),
            ("", "refs/tags/v0.34.0", "", ""),
            ("", "refs/heads/Main", "", ""),
            ("bad/ref", "releases/v0.34.0", "main", ""),
        ]
        for explicit, ref, fallback, expected in cases:
            with self.subTest(explicit=explicit, ref=ref, fallback=fallback):
                self.assertEqual(
                    expected, notify.normalize_version(explicit, ref, fallback)
                )

        report = {"results": [{"model": "atlas", "status": "pass"}]}
        for version, expected_prefix in (
            ("v0.35.0", "[vllm-sail | v0.35.0] "),
            ("v1.1.0-rc1", "[vllm-sail | v1.1.0-rc1] "),
            ("bad/version", "[example/framework] "),
        ):
            payload = notify.make_payload(report, "", "mon", version=version)
            self.assertTrue(payload["markdown"]["title"].startswith(expected_prefix))

    def test_bare_tag_override_matches_sha_runtime_route(self):
        report = {"results": [{"model": "atlas", "status": "pass"}]}
        for runtime_version in ("main", "v0.34.0"):
            with (
                self.subTest(runtime_version=runtime_version),
                tempfile.TemporaryDirectory() as tmp,
            ):
                path = Path(tmp) / "report.json"
                path.write_text(json.dumps(report))
                targets_with_default = {
                    "default": {
                        "webhook_url": "https://example.com/robot/send?access_token=default-tok",
                    },
                    "routes": {
                        runtime_version: {
                            "webhook_url": (
                                "https://example.com/robot/send?access_token="
                                f"{runtime_version}-tok"
                            ),
                        }
                    },
                }
                routes_only = {"routes": targets_with_default["routes"]}
                for targets in (targets_with_default, routes_only):
                    for notify_ref in ("v0.33.0", "29ea3c73" + "0" * 32):
                        with (
                            patch.dict(
                                "os.environ",
                                {
                                    notify.TARGETS: json.dumps(targets),
                                    "NOTIFY_REF": notify_ref,
                                    "NOTIFY_NIGHTLY_VERSION": runtime_version,
                                },
                            ),
                            patch.object(notify, "build_opener") as build,
                        ):
                            opener = build.return_value
                            opener.open.return_value.__enter__.return_value.read.return_value = b'{"errcode":0}'
                            self.assertEqual(0, notify.main(["--report", str(path)]))
                            self.assertEqual(1, opener.open.call_count)
                            req = opener.open.call_args.args[0]
                            self.assertEqual(
                                [f"{runtime_version}-tok"],
                                parse_qs(urlsplit(req.full_url).query)["access_token"],
                            )
                            body = json.loads(req.data.decode())
                            self.assertEqual(
                                f"[vllm-sail | {runtime_version}] PPU Nightly 晨报",
                                body["markdown"]["title"],
                            )

        explicit_targets = {
            "default": {
                "webhook_url": "https://example.com/robot/send?access_token=default-tok",
            },
            "routes": {
                "v0.33.0": {
                    "webhook_url": "https://example.com/robot/send?access_token=v033-tok",
                }
            },
        }
        with (
            patch.dict(
                "os.environ",
                {
                    notify.TARGETS: json.dumps(explicit_targets),
                    "NOTIFY_REF": "main",
                    "NOTIFY_NIGHTLY_VERSION": "main",
                },
            ),
            patch.object(notify, "build_opener") as build,
        ):
            opener = build.return_value
            opener.open.return_value.__enter__.return_value.read.return_value = (
                b'{"errcode":0}'
            )
            self.assertEqual(0, notify.main(["--smoke-test", "--version", "v0.33.0"]))
            req = opener.open.call_args.args[0]
            self.assertEqual(
                ["v033-tok"], parse_qs(urlsplit(req.full_url).query)["access_token"]
            )
            body = json.loads(req.data.decode())
            self.assertEqual("[vllm-sail | v0.33.0] PPU CI", body["markdown"]["title"])

    def test_cli_version_precedence_and_smoke_test_version_flag(self):
        targets = {
            "default": {
                "webhook_url": "https://example.com/robot/send?access_token=default-tok"
            },
            "routes": {
                "v0.34.0": {
                    "webhook_url": "https://example.com/robot/send?access_token=v034-tok"
                },
                "v0.35.0": {
                    "webhook_url": "https://example.com/robot/send?access_token=v035-tok"
                },
            },
        }
        with (
            patch.dict(
                "os.environ",
                {
                    notify.TARGETS: json.dumps(targets),
                    "NOTIFY_REF": "releases/v0.35.0",
                    "NOTIFY_NIGHTLY_VERSION": "main",
                },
            ),
            patch.object(notify, "build_opener") as build,
        ):
            opener = build.return_value
            opener.open.return_value.__enter__.return_value.read.return_value = (
                b'{"errcode":0}'
            )
            self.assertEqual(0, notify.main(["--smoke-test", "--version", "v0.34.0"]))
            req = opener.open.call_args.args[0]
            self.assertEqual(
                ["v034-tok"], parse_qs(urlsplit(req.full_url).query)["access_token"]
            )
            body = json.loads(req.data.decode())
            self.assertEqual("[vllm-sail | v0.34.0] PPU CI", body["markdown"]["title"])

            opener.open.reset_mock()
            with patch.dict(
                "os.environ", {"NOTIFY_REF": "", "NOTIFY_NIGHTLY_VERSION": ""}
            ):
                self.assertEqual(0, notify.main(["--smoke-test"]))
                req2 = opener.open.call_args.args[0]
                self.assertEqual(
                    ["default-tok"],
                    parse_qs(urlsplit(req2.full_url).query)["access_token"],
                )
                body2 = json.loads(req2.data.decode())
                self.assertEqual("PPU CI", body2["markdown"]["title"])

            opener.open.reset_mock()
            with redirect_stderr(io.StringIO()) as logs:
                self.assertEqual(
                    1, notify.main(["--smoke-test", "--version", "invalid/ver"])
                )
                self.assertEqual(0, opener.open.call_count)
                self.assertIn("::warning::", logs.getvalue())

    def test_run_jobs_retries_transient_gh_api_502_and_recovers(self):
        job_row = {
            "name": "atlas",
            "id": 301,
            "run_attempt": 1,
            "conclusion": "success",
            "started_at": "2023-01-02T01:00:00Z",
            "completed_at": "2023-01-02T01:10:00Z",
        }
        calls = {"attempt": 0, "jobs": 0}

        def flaky_gh_api(command, **_):
            endpoint = command[4]
            if endpoint.endswith("/attempts/1"):
                calls["attempt"] += 1
                if calls["attempt"] == 1:
                    raise subprocess.CalledProcessError(
                        1,
                        command,
                        stderr=b"gh: HTTP 502: Bad Gateway (https://api.github.com/repos/example/framework/actions/runs/123/attempts/1)\n",
                    )
                return b'{"run_started_at":"2023-01-02T01:00:00Z"}'
            if "/attempts/1/jobs?" in endpoint:
                calls["jobs"] += 1
                if calls["jobs"] == 1:
                    raise subprocess.CalledProcessError(
                        1,
                        command,
                        output=b'[{"jobs":[{"name":"HTTP 404 check"}]}]',
                        stderr=b"gh: HTTP 502: Bad Gateway (https://api.github.com/repos/example/framework/actions/runs/123/attempts/1/jobs?page=2)\n",
                    )
                if calls["jobs"] == 2:
                    raise subprocess.TimeoutExpired(command, 20)
                if calls["jobs"] == 3:
                    return b'[{"jobs":'
                return json.dumps([{"jobs": [job_row]}]).encode("utf-8")
            raise AssertionError(endpoint)

        with (
            patch.dict("os.environ", {"GITHUB_RUN_ATTEMPT": "1"}),
            patch.object(notify.subprocess, "check_output", side_effect=flaky_gh_api),
            patch.object(notify.time, "sleep") as mock_sleep,
            patch.object(notify.time, "time", return_value=1672621800),
            redirect_stderr(io.StringIO()) as stderr_buf,
        ):
            jobs, elapsed = notify.run_jobs({"atlas"})

        self.assertEqual(
            {"atlas": notify.JobExecution("success", 1, 301, 600)},
            jobs,
        )
        self.assertEqual(600, elapsed)
        self.assertEqual({"attempt": 2, "jobs": 4}, calls)
        self.assertEqual(
            [1.0, 1.0, 2.0, 4.0],
            [call.args[0] for call in mock_sleep.call_args_list],
        )
        self.assertEqual("", stderr_buf.getvalue())

    def test_run_jobs_exhausted_502_and_permanent_4xx_fail_closed_without_leak(self):
        secret_in_err = "ghp_sensitive_error_token_do_not_echo"
        persistent_502 = subprocess.CalledProcessError(
            1,
            ["gh", "api"],
            stderr=f"gh: HTTP 502: Bad Gateway ({secret_in_err})\n".encode(),
        )
        with (
            patch.dict("os.environ", {"GITHUB_RUN_ATTEMPT": "1"}),
            patch.object(
                notify.subprocess, "check_output", side_effect=persistent_502
            ) as mock_exec,
            patch.object(notify.time, "sleep") as mock_sleep,
            redirect_stderr(io.StringIO()) as stderr_buf,
        ):
            jobs, elapsed = notify.run_jobs({"atlas"})
        self.assertEqual({}, jobs)
        self.assertIsNone(elapsed)
        self.assertEqual(len(notify.GH_API_BACKOFF_SECONDS) + 1, mock_exec.call_count)
        self.assertEqual(
            list(notify.GH_API_BACKOFF_SECONDS),
            [call.args[0] for call in mock_sleep.call_args_list],
        )
        self.assertIn(
            "::warning::GitHub job metadata is incomplete.", stderr_buf.getvalue()
        )
        self.assertNotIn(secret_in_err, stderr_buf.getvalue())

        for permanent_err in (
            subprocess.CalledProcessError(
                1, ["gh", "api"], stderr=b"gh: HTTP 404: Not Found\n"
            ),
            subprocess.CalledProcessError(
                1, ["gh", "api"], stderr=b"gh: HTTP 401: Bad credentials\n"
            ),
            subprocess.CalledProcessError(
                1,
                ["gh", "api"],
                stderr=b"gh: HTTP 403: Resource not accessible by integration\n",
            ),
            FileNotFoundError("gh"),
        ):
            with (
                self.subTest(err=repr(permanent_err)),
                patch.dict("os.environ", {"GITHUB_RUN_ATTEMPT": "1"}),
                patch.object(
                    notify.subprocess, "check_output", side_effect=permanent_err
                ) as mock_exec,
                patch.object(notify.time, "sleep") as mock_sleep,
                redirect_stderr(io.StringIO()) as stderr_buf,
            ):
                jobs, _ = notify.run_jobs({"atlas"})
            self.assertEqual({}, jobs)
            self.assertEqual(1, mock_exec.call_count)
            self.assertEqual(0, mock_sleep.call_count)
            self.assertIn(
                "::warning::GitHub job metadata is incomplete.", stderr_buf.getvalue()
            )


def test_nightly_joins_reusable_jobs_and_public_recipe_summaries(tmp_path, monkeypatch):
    import ppu_notify_nightly as nightly

    for key, value in {
        "GITHUB_REPOSITORY": "example/framework",
        "GITHUB_RUN_ID": "123",
        "NOTIFY_SELECT_RESULT": "success",
        "NOTIFY_BUILD_RESULT": "success",
        "NOTIFY_RECIPE_RESULT": "failure",
        "NOTIFY_RECIPE_MATRIX": '{"include":[{"key":"atlas"}]}',
        "NOTIFY_RECIPE_810E_MATRIX": '{"include":[{"key":"borealis"}]}',
    }.items():
        monkeypatch.setenv(key, value)

    for model, attempt, status in (("atlas", 1, "pass"), ("borealis", 2, "fail")):
        artifact = tmp_path / f"ppu-recipe-model_sanity-{model}-123-{attempt}"
        artifact.mkdir()
        (artifact / "summary.json").write_text(
            json.dumps(
                {
                    "model_key": model,
                    "status": status,
                    "failure_reason": "gsm8k_gate_failed"
                    if status == "fail"
                    else "not_applicable",
                    "gsm8k": {"gate": status, "score": 0.9, "golden_score": 0.96},
                    "micro_e2e": status,
                }
            )
        )

    prefix = "Recipe model sanity & micro-E2E / Model sanity & micro-E2E "
    jobs = {
        prefix + "atlas": notify.JobExecution("success", 1, 101, 1800),
        "Recipe model sanity & micro-E2E (810E) / Model sanity & micro-E2E borealis": (
            notify.JobExecution("failure", 2, 202, 30)
        ),
    }
    with patch.object(nightly, "run_jobs", return_value=(jobs, 60)):
        report = nightly.collect(tmp_path)
    assert [row["status"] for row in report["results"]] == ["pass", "fail"]
    assert report["results"][1]["phase"] == "gsm8k_score vs golden"
    for row, job in zip(report["results"], jobs.values(), strict=True):
        assert row["score"] == 0.9
        assert row["golden_score"] == 0.96
        assert row["job_id"] == job.job_id
        assert row["job_elapsed_s"] == job.elapsed_s

    monkeypatch.setenv("NOTIFY_SELECT_RESULT", "failure")
    with patch.object(nightly, "run_jobs", return_value=({}, 60)):
        report = nightly.collect(tmp_path)
    assert [row["phase"] for row in report["results"]] == ["selection"]
    monkeypatch.setenv("NOTIFY_SELECT_RESULT", "success")

    monkeypatch.setenv("NOTIFY_BUILD_RESULT", "failure")
    with patch.object(nightly, "run_jobs", return_value=({}, 60)):
        report = nightly.collect(tmp_path)
    assert [row["phase"] for row in report["results"]] == ["build", "build"]

    monkeypatch.setenv("NOTIFY_BUILD_RESULT", "skipped")
    monkeypatch.setenv("NOTIFY_SKIP_BUILD", "true")
    monkeypatch.setenv("NOTIFY_IMAGE_RESULT", "success")
    with patch.object(nightly, "run_jobs", return_value=(jobs, 60)):
        report = nightly.collect(tmp_path)
    assert [row["status"] for row in report["results"]] == ["pass", "fail"]

    monkeypatch.setenv("NOTIFY_IMAGE_RESULT", "failure")
    with patch.object(nightly, "run_jobs", return_value=({}, 60)):
        report = nightly.collect(tmp_path)
    assert [row["phase"] for row in report["results"]] == [
        "runtime_setup",
        "runtime_setup",
    ]


if __name__ == "__main__":
    unittest.main()


def test_nightly_version_prefix_is_allowlisted(monkeypatch):
    monkeypatch.setenv("GITHUB_REPOSITORY", "example/vllm-sail")
    monkeypatch.setenv("GITHUB_RUN_ID", "123")
    monkeypatch.setenv("GITHUB_EVENT_NAME", "workflow_dispatch")
    monkeypatch.setenv("GITHUB_REF_NAME", "main")
    for version in ("main", "v0.34.0", "masked.example/private"):
        payload = notify.make_payload(
            {"results": [{"model": "glm-5.3", "status": "pass"}]},
            "",
            "Monday",
            version=version,
        )
        markdown = payload["markdown"]
        if version in ("main", "v0.34.0"):
            prefix = f"[vllm-sail | {version}]"
            assert markdown["title"].startswith(prefix)
            assert markdown["text"].startswith(f"### {prefix}")
        else:
            assert "masked.example" not in str(markdown)


def test_reuse_summary_requires_matching_job_and_module_results(tmp_path):
    import ppu_notify_nightly as nightly

    job = notify.JobExecution("success", 2, 31, 100)
    path = tmp_path / "reuse-summary-1-2" / "reuse-summary.json"
    path.parent.mkdir()

    def collect(outcome="success"):
        return nightly.reuse_results(tmp_path, "1", job, outcome)

    assert collect()[0]["status"] == "fail"
    module = {"files": 1, "passed": 3, "failed_files": [], "seconds": 3.7}

    def save():
        path.write_text(json.dumps({"modules": {"spec_decode": module}, "errors": []}))

    save()
    assert collect()[0]["model"] == "reuse-spec_decode"
    assert collect()[0]["status"] == "pass"
    assert collect("failure")[-1]["status"] == "fail"
    module["failed_files"] = ["tests/test_failure.py"]
    save()
    assert collect()[0]["status"] == "fail"
