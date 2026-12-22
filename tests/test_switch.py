"""The interactive switch (world side): each rule from its own side, with the randomness switched off."""
import random
import unittest

from iso8583_agent.parser import build, parse
from iso8583_agent.simulator_world import DEV_WORLD, TEST_WORLD
from iso8583_agent.switch import ECHO_CODE, KEY_EXCHANGE_CODE, Switch, SwitchParams
from iso8583_agent.taxonomy import FailureClass as F
from tests.worldkit import SURE, make_case, make_switch

NEVER_CLEARS = SwitchParams(p_timeout_clear=0.0, p_issuer_clear=0.0, p_silent_error=0.0)
ALWAYS_SILENT = SwitchParams(p_timeout_clear=1.0, p_issuer_clear=0.0, p_silent_error=1.0)


def mgmt(code, stan="123456"):
    return build("0800", {7: "1125143000", 11: stan, 70: code})


def code_of(reply):
    return parse(reply.raw).fields[39] if reply.raw else None


def healthy():
    """A switch that approves any valid request (a transient timeout that clears at once) and its original fields."""
    sw = make_switch(F.TIMEOUT)
    return sw, dict(parse(sw.original.request.raw).fields)


def send(sw, fields, mti="0200"):
    return sw.send(build(mti, fields, strict=False))


class Construction(unittest.TestCase):
    def test_parameters_are_probabilities(self):
        for name in ("p_timeout_clear", "p_issuer_clear", "p_silent_error"):
            for bad in (-0.1, 1.1):
                with self.assertRaisesRegex(ValueError, name):
                    Switch(make_case(F.TIMEOUT), DEV_WORLD, random.Random(0), SwitchParams(**{name: bad}))
        Switch(make_case(F.TIMEOUT), DEV_WORLD, random.Random(0), SwitchParams(0.0, 1.0, 0.0))     # the extremes are fine

    def test_only_strings_are_sent_and_only_known_admin_actions_run(self):
        sw = make_switch(F.TIMEOUT)
        with self.assertRaises(TypeError):
            sw.send(b"0200")
        with self.assertRaises(ValueError):
            sw.admin("RETRY")
        self.assertEqual((sw.sent, sw.admin_log), ([], []))

    def test_the_original_trace_is_the_cases_own(self):
        case = make_case(F.INSUFFICIENT_FUNDS)
        self.assertIs(Switch(case, DEV_WORLD, random.Random(0)).original, case.traces[0])


class Management(unittest.TestCase):
    def test_echo_is_answered_when_the_network_is_up_and_stamped_with_the_requests_identifiers(self):
        sw = make_switch(F.TIMEOUT)
        reply = sw.send(mgmt(ECHO_CODE, "424242"))
        r = parse(reply.raw)
        self.assertEqual((r.mti, r.fields[39], r.fields[11], r.fields[70]), ("0810", "00", "424242", ECHO_CODE))
        self.assertTrue(r.ok)
        self.assertFalse(sw.approved)                       # an echo is never a transaction approval

    def test_during_an_issuer_outage_the_echo_fails_and_a_key_exchange_does_not_take(self):
        sw = make_switch(F.ISSUER_UNAVAILABLE, params=NEVER_CLEARS)
        outcomes = {code_of(sw.send(mgmt(ECHO_CODE))) for _ in range(60)}
        self.assertTrue(outcomes <= {None, "91", "96"} and "00" not in outcomes, outcomes)
        self.assertIn(None, outcomes)
        self.assertTrue(outcomes & {"91", "96"})
        sec = make_switch(F.SECURITY_MAC_FAILURE, variant="wrong_mac")
        sec.outage_active = True
        sec.send(mgmt(KEY_EXCHANGE_CODE))
        self.assertFalse(sec.key_synced)

    def test_a_key_exchange_fixes_a_key_out_of_sync(self):
        sw = make_switch(F.SECURITY_MAC_FAILURE, variant="wrong_mac")
        self.assertFalse(sw.key_synced)
        self.assertEqual(code_of(sw.send(mgmt(KEY_EXCHANGE_CODE))), "00")
        self.assertTrue(sw.key_synced)

    def test_an_echo_does_not_fix_the_key(self):
        sw = make_switch(F.SECURITY_MAC_FAILURE, variant="wrong_mac")
        sw.send(mgmt(ECHO_CODE))
        self.assertFalse(sw.key_synced)

    def test_the_stripped_variants_start_with_the_key_in_sync(self):
        for variant in ("mac_stripped", "control_stripped", "both_stripped"):
            self.assertTrue(make_switch(F.SECURITY_MAC_FAILURE, variant=variant).key_synced, variant)

    def test_a_malformed_or_unknown_management_message_gets_a_format_error(self):
        sw = make_switch(F.TIMEOUT)
        table = DEV_WORLD.fault_response_codes[F.MALFORMED_FIELD]
        self.assertIn(code_of(sw.send(mgmt("999"))), table)
        self.assertIn(code_of(sw.send(build("0800", {7: "1125143000", 11: "123456"}, strict=False))), table)
        self.assertIn(code_of(sw.send(build("0800", {7: "1125143000", 11: "12345A", 70: ECHO_CODE}, strict=False))), table)


class Transactions(unittest.TestCase):
    def test_a_valid_request_is_approved_with_an_authorisation_code_and_its_identifiers_echoed(self):
        sw, f = healthy()
        reply = send(sw, f)
        r = parse(reply.raw)
        self.assertEqual((r.mti, r.fields[39], r.fields[38]), ("0210", "00", "A1B2C3"))
        self.assertEqual((r.fields[11], r.fields[37], r.fields[3]), (f[11], f[37], f[3]))
        self.assertTrue(r.ok)
        self.assertTrue(sw.approved)
        self.assertTrue(40 <= reply.elapsed_ms <= 2500)

    def test_a_bad_character_is_a_format_error(self):
        sw, f = healthy()
        self.assertIn(code_of(send(sw, {**f, 4: "12345678901A"})), DEV_WORLD.fault_response_codes[F.MALFORMED_FIELD])
        self.assertFalse(sw.approved)

    def test_a_pan_outside_its_length_is_a_format_error(self):
        sw, f = healthy()
        for pan in (f[2][:12], f[2] + "0000"):
            self.assertIn(code_of(send(sw, {**f, 2: pan})), DEV_WORLD.fault_response_codes[F.MALFORMED_FIELD])

    def test_a_month_that_does_not_exist_is_a_format_error_but_months_one_to_twelve_are_fine(self):
        sw, f = healthy()
        self.assertIn(code_of(send(sw, {**f, 14: "2613"})), DEV_WORLD.fault_response_codes[F.MALFORMED_FIELD])
        self.assertIn(code_of(send(sw, {**f, 14: "2600"})), DEV_WORLD.fault_response_codes[F.MALFORMED_FIELD])
        for ok in ("2601", "2612"):
            self.assertEqual(code_of(send(sw, {**f, 14: ok})), "00", ok)

    def test_every_mandatory_field_is_required(self):
        sw, f = healthy()
        for n in sorted(DEV_WORLD.mandatory_fields["0200"]):
            g = {k: v for k, v in f.items() if k != n}
            self.assertIn(code_of(send(sw, g)), DEV_WORLD.fault_response_codes[F.MISSING_MANDATORY_FIELD], n)

    def test_a_stricter_world_demands_more(self):
        sw = make_switch(F.TIMEOUT, TEST_WORLD)
        f = dict(parse(sw.original.request.raw).fields)
        self.assertEqual(code_of(send(sw, f)), "00")
        for n in (22, 25):
            g = {k: v for k, v in f.items() if k != n}
            self.assertEqual(code_of(send(sw, g)), "30", n)
        dev = make_switch(F.TIMEOUT)
        self.assertEqual(code_of(send(dev, {k: v for k, v in dict(parse(dev.original.request.raw).fields).items() if k != 22})), "00")

    def test_mac_and_control_info_rules(self):
        sw, f = healthy()
        for missing in ((64,), (53,), (53, 64)):
            g = {k: v for k, v in f.items() if k not in missing}
            self.assertEqual(code_of(send(sw, g)), "63", missing)
        g = {k: v for k, v in f.items() if k != 52}
        self.assertEqual(code_of(send(sw, {k: v for k, v in g.items() if k != 53})), "00")      # no PIN data: control info not needed
        self.assertEqual(code_of(send(sw, g)), "00")

    def test_a_key_out_of_sync_rejects_a_complete_message_until_the_key_exchange(self):
        sw = make_switch(F.SECURITY_MAC_FAILURE, variant="wrong_mac")
        f = dict(parse(sw.original.request.raw).fields)
        self.assertEqual(code_of(send(sw, f)), "63")
        sw.send(mgmt(KEY_EXCHANGE_CODE))
        self.assertEqual(code_of(send(sw, f)), "00")

    def test_an_unrouted_bin_is_a_routing_failure_until_a_human_changes_the_configuration(self):
        sw = make_switch(F.ROUTING_FAILURE, variant="unknown_bin")
        raw = sw.original.request.raw
        self.assertIn(code_of(sw.send(raw)), DEV_WORLD.fault_response_codes[F.ROUTING_FAILURE])
        sw.admin("FLAG_CONFIGURATION")
        self.assertEqual(code_of(sw.send(raw)), "00")

    def test_an_unsupported_mti_is_a_routing_failure_until_the_configuration_changes(self):
        sw = make_switch(F.ROUTING_FAILURE, variant="unsupported_mti")
        raw = sw.original.request.raw
        self.assertEqual(parse(raw).mti, "0300")
        self.assertIn(code_of(sw.send(raw)), DEV_WORLD.fault_response_codes[F.ROUTING_FAILURE])
        sw.admin("FLAG_CONFIGURATION")
        self.assertEqual(code_of(sw.send(raw)), "00")

    def test_a_reversal_problem_returns_its_own_code_until_the_fix_is_approved(self):
        sw = make_switch(F.REVERSAL_PROBLEM)
        raw = sw.original.request.raw
        first = code_of(sw.send(raw))
        self.assertIn(first, DEV_WORLD.fault_response_codes[F.REVERSAL_PROBLEM])
        self.assertEqual(code_of(sw.send(raw)), first)
        sw.admin("FLAG_CONFIGURATION")                                    # the wrong admin action does not help
        self.assertEqual(code_of(sw.send(raw)), first)
        sw.admin("PROPOSE_REVERSAL_FIX")
        self.assertEqual(code_of(sw.send(raw)), "00")

    def test_declines_are_permanent_whatever_the_agent_does(self):
        for cls in (F.INSUFFICIENT_FUNDS, F.INVALID_PIN, F.EXPIRED_OR_RESTRICTED_CARD):
            sw = make_switch(cls)
            expected = sw.original.response_code
            sw.send(mgmt(KEY_EXCHANGE_CODE))
            sw.admin("FLAG_CONFIGURATION")
            sw.admin("PROPOSE_REVERSAL_FIX")
            self.assertEqual({code_of(sw.send(sw.original.request.raw)) for _ in range(20)}, {expected}, cls)
            self.assertFalse(sw.approved)

    def test_an_unknown_failure_is_permanent_too(self):
        from tests.worldkit import QUIET
        from iso8583_agent.simulator import generate_novel_cases
        case = generate_novel_cases(DEV_WORLD, 4, 9, QUIET)[0]
        sw = Switch(case, DEV_WORLD, random.Random(0), SURE)
        sw.send(mgmt(KEY_EXCHANGE_CODE))
        sw.admin("FLAG_CONFIGURATION")
        outcomes = {code_of(sw.send(case.traces[0].request.raw)) for _ in range(10)}
        self.assertEqual(outcomes, {case.traces[0].response_code})
        self.assertFalse(sw.approved)

    def test_garbage_and_unsupported_message_types_get_silence(self):
        sw = make_switch(F.TIMEOUT)
        for raw in ("", "garbage", "9999" + "0" * 16):
            reply = sw.send(raw)
            self.assertIsNone(reply.raw)
            self.assertEqual(reply.elapsed_ms, DEV_WORLD.no_response_wait_ms)

    def test_an_unreadable_request_is_a_format_error(self):
        sw, f = healthy()
        raw = build("0200", {**f, 3: "00000"}, strict=False)                 # a short fixed field shifts every later byte
        self.assertIn(code_of(sw.send(raw)), DEV_WORLD.fault_response_codes[F.MALFORMED_FIELD])


class Availability(unittest.TestCase):
    def test_a_transient_timeout_clears_with_the_configured_probability_and_stays_cleared(self):
        never = make_switch(F.TIMEOUT, params=NEVER_CLEARS)
        self.assertEqual({never.send(never.original.request.raw).raw for _ in range(10)}, {None})
        sw = make_switch(F.TIMEOUT)                                       # p_timeout_clear = 1
        self.assertEqual(code_of(sw.send(sw.original.request.raw)), "00")
        self.assertFalse(sw.timeout_active)
        self.assertEqual(code_of(sw.send(sw.original.request.raw)), "00")

    def test_the_timeout_clears_about_as_often_as_configured(self):
        cleared = 0
        for seed in range(400):
            sw = make_switch(F.TIMEOUT, params=SwitchParams(0.7, 0.1, 0.0), rng_seed=seed)
            cleared += code_of(sw.send(sw.original.request.raw)) == "00"
        self.assertAlmostEqual(cleared / 400, 0.7, delta=0.07)

    def test_an_issuer_outage_persists_unless_it_clears(self):
        sw = make_switch(F.ISSUER_UNAVAILABLE, params=NEVER_CLEARS)
        seen = {code_of(sw.send(sw.original.request.raw)) for _ in range(40)}
        self.assertNotIn("00", seen)
        self.assertTrue(seen <= {None, "91", "96"})
        self.assertTrue(sw.outage_active)
        ok = make_switch(F.ISSUER_UNAVAILABLE, params=SwitchParams(1.0, 1.0, 0.0))
        self.assertEqual(code_of(ok.send(ok.original.request.raw)), "00")
        self.assertFalse(ok.outage_active)
        self.assertEqual(code_of(ok.send(mgmt(ECHO_CODE))), "00")           # and the echo works again

    def test_the_outage_clears_about_as_often_as_configured(self):
        cleared = 0
        for seed in range(600):
            sw = make_switch(F.ISSUER_UNAVAILABLE, params=SwitchParams(0.7, 0.1, 0.0), rng_seed=seed)
            cleared += code_of(sw.send(sw.original.request.raw)) == "00"
        self.assertAlmostEqual(cleared / 600, 0.1, delta=0.04)


class Details(unittest.TestCase):
    def test_defaults_and_frozen_value_objects(self):
        import dataclasses
        p = SwitchParams()
        self.assertEqual((p.p_timeout_clear, p.p_issuer_clear, p.p_silent_error), (0.7, 0.1, 0.15))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            p.p_silent_error = 0.0
        reply = make_switch(F.TIMEOUT).send(mgmt(ECHO_CODE))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            reply.elapsed_ms = 1

    def test_a_management_reply_echoes_every_identifier_of_the_request(self):
        sw = make_switch(F.TIMEOUT)
        for code in (ECHO_CODE, KEY_EXCHANGE_CODE):
            r = parse(sw.send(build("0800", {7: "1126010203", 11: "777777", 70: code})).raw)
            self.assertEqual((r.fields[7], r.fields[11], r.fields[70], r.mti), ("1126010203", "777777", code, "0810"))

    def test_a_reply_never_repeats_a_malformed_identifier_it_zero_fills_it(self):
        sw = make_switch(F.TIMEOUT)
        r = parse(sw.send(build("0800", {7: "1126010203", 11: "77777A", 70: "12A"}, strict=False)).raw)
        self.assertEqual((r.fields[7], r.fields[11], r.fields[70]), ("1126010203", "000000", "000"))
        self.assertTrue(r.ok)

    def test_answers_come_between_40_and_2500_ms_and_silence_waits_the_worlds_full_time(self):
        sw = make_switch(F.TIMEOUT)
        times = {sw.send(mgmt(ECHO_CODE)).elapsed_ms for _ in range(300)}
        self.assertTrue(40 <= min(times) and max(times) <= 2500)
        self.assertGreater(len(times), 100)
        self.assertEqual(make_switch(F.TIMEOUT, TEST_WORLD).send("").elapsed_ms, TEST_WORLD.no_response_wait_ms)

    def test_during_an_outage_about_half_of_the_answers_are_silence_and_the_rest_error_codes(self):
        sw = make_switch(F.ISSUER_UNAVAILABLE, params=NEVER_CLEARS)
        silent = sum(sw.send(mgmt(ECHO_CODE)).raw is None for _ in range(600))
        self.assertAlmostEqual(silent / 600, 0.5, delta=0.07)

    def test_a_bad_request_is_dropped_about_as_often_as_configured(self):
        sw, f = healthy()
        sw.params = SwitchParams(1.0, 0.0, 0.3)
        g = {k: v for k, v in f.items() if k != 11}
        dropped = sum(send(sw, g).raw is None for _ in range(800))
        self.assertAlmostEqual(dropped / 800, 0.3, delta=0.06)


class Silence(unittest.TestCase):
    def test_a_defective_request_is_sometimes_dropped_but_a_decline_never_is(self):
        sw, f = healthy()
        sw.params = ALWAYS_SILENT
        reply = send(sw, {k: v for k, v in f.items() if k != 11})
        self.assertIsNone(reply.raw)
        self.assertEqual(reply.elapsed_ms, DEV_WORLD.no_response_wait_ms)
        decl = make_switch(F.INSUFFICIENT_FUNDS, params=ALWAYS_SILENT)
        self.assertEqual(code_of(decl.send(decl.original.request.raw)), "51")
        rev = make_switch(F.REVERSAL_PROBLEM, params=ALWAYS_SILENT)
        self.assertIsNotNone(rev.send(rev.original.request.raw).raw)

    def test_the_audit_trail_records_every_message(self):
        sw = make_switch(F.TIMEOUT)
        sw.send(mgmt(ECHO_CODE))
        sw.send(sw.original.request.raw)
        sw.admin("FLAG_CONFIGURATION")
        self.assertEqual(len(sw.sent), 2)
        self.assertEqual(sw.admin_log, ["FLAG_CONFIGURATION"])


if __name__ == "__main__":
    unittest.main()
