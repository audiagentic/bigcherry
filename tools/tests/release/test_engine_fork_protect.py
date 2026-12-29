"""The rules are judged against a stand-in for the host's read API."""
import unittest
import urllib.error

from bigcherry.release import engine_fork_protect as protect

PUSH = {"enable_push": True, "enable_push_whitelist": True, "push_whitelist_usernames": ["me"]}


class Host:
    def __init__(self):
        self.push, self.rules_status = True, None
        self.branches = [dict(PUSH, rule_name="main"), dict(PUSH, rule_name="bc/*")]
        self.tags = [{"name_pattern": p, "whitelist_usernames": ["me"]} for p in ("v*", "bc-radiance-*")]

    def __call__(self, path):
        if path == "/user":
            return {"login": "me"}
        if path.endswith("_protections"):
            if self.rules_status:
                raise urllib.error.HTTPError(path, self.rules_status, "no", {}, None)
            return self.branches if path.endswith("branch_protections") else self.tags
        return {"permissions": {"push": self.push}}


def errors(host):
    return protect.check(host, "/repos/me/fork", "me")["errors"]


class Check(unittest.TestCase):
    def test_rules_that_protect_and_let_the_publisher_push(self):
        self.assertEqual(errors(Host()), [])

    def test_each_thing_that_would_be_wrong(self):
        host = Host()
        host.branches = [dict(PUSH, rule_name="main", enable_push=False)]
        host.tags = [{"name_pattern": "v*", "whitelist_usernames": ["someone"]}]
        self.assertEqual(errors(host), [
            "branch main: its rule lets nobody push",
            "branch bc/v2.14.0 is not protected: force push and deletion are possible",
            "tag v2.14.0: me may not create it",
            "tag bc-radiance-2130.9.0 is not protected",
        ])

    def test_a_token_that_cannot_push_is_an_error(self):
        host = Host()
        host.push = False
        self.assertEqual(errors(host), ["the token cannot push to the fork"])

    def test_rules_the_token_may_not_read_are_a_warning_and_other_answers_an_error(self):
        host = Host()
        for code in (401, 403):
            host.rules_status = code
            result = protect.check(host, "/repos/me/fork", "me")
            self.assertEqual(result["errors"], [])
            self.assertIn("not checked", result["warning"])
        host.rules_status = 500
        self.assertEqual(errors(host), ["the host answered 500"])

    def test_the_report_names_rules_and_no_account(self):
        result = protect.check(Host(), "/repos/me/fork", "me")
        self.assertEqual((result["branch rules"], result["tag rules"]), (["main", "bc/*"], ["v*", "bc-radiance-*"]))
        self.assertNotIn("me", [value for values in result.values() for value in values])

    def test_only_the_fork_hosts_address_is_accepted(self):
        self.assertEqual(protect.address_parts("https://git.stilldeadco.de/me/fork")[2], "me")
        with self.assertRaises(ValueError):
            protect.address_parts("https://example.org/me/fork")
