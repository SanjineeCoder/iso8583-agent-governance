"""The case generator, tested against the WORLD's own tables and the raw bytes only (never the agent's reasoning)."""
import dataclasses, random, unittest
from collections import Counter
from iso8583_agent.parser import parse
from iso8583_agent.simulator import (PROTECTED_FIELDS, UNKNOWN_CODES, UNROUTED_BINS, Case, GenerationError, Injection,
                                     Params, base_request, base_reversal, check_case, generate_case, generate_dataset,
                                     generate_novel_cases)
from iso8583_agent.simulator_world import DEV_WORLD, TEST_WORLD
from iso8583_agent.taxonomy import FailureClass as F

MANDATORY_DEV = frozenset().union(*DEV_WORLD.mandatory_fields.values())
MANDATORY_TEST = frozenset().union(*TEST_WORLD.mandatory_fields.values())


def bits(case):
    return set(parse(case.traces[0].request.raw).bits)


class Dataset(unittest.TestCase):
    def test_balanced_across_the_ten_classes(self):
        cases = generate_dataset(DEV_WORLD, 1000, seed=1)
        self.assertEqual(len(cases), 1000)
        self.assertEqual(set(Counter(c.label for c in cases).values()), {100})
        self.assertEqual({c.label for c in cases}, set(F))

    def test_uneven_n_still_covers_every_class(self):
        counts = Counter(c.label for c in generate_dataset(DEV_WORLD, 25, seed=1))
        self.assertEqual(sorted(counts.values()), [2] * 5 + [3] * 5)

    def test_reproducible_from_the_seed_and_different_for_other_seeds(self):
        def sig(cs):
            return [(c.label, c.traces[0].request.raw, c.traces[0].elapsed_ms) for c in cs]
        self.assertEqual(sig(generate_dataset(DEV_WORLD, 200, 7)), sig(generate_dataset(DEV_WORLD, 200, 7)))
        self.assertNotEqual(sig(generate_dataset(DEV_WORLD, 200, 7)), sig(generate_dataset(DEV_WORLD, 200, 8)))

    def test_the_dataset_is_shuffled(self):
        labels = [c.label for c in generate_dataset(DEV_WORLD, 200, seed=3)]
        self.assertNotEqual(labels, sorted(labels, key=int))
        self.assertNotEqual(labels[:10], [list(F)[i % 10] for i in range(10)])

    def test_every_case_is_a_single_original_exchange_in_its_world(self):
        for world in (DEV_WORLD, TEST_WORLD):
            for c in generate_dataset(world, 300, seed=2):
                self.assertEqual(len(c.traces), 1)
                self.assertEqual(c.traces[0].source.value, "original")
                self.assertEqual(c.world, world.name)

    def test_both_worlds_generate_and_pass_their_own_checks(self):
        for world in (DEV_WORLD, TEST_WORLD):
            for c in generate_dataset(world, 500, seed=4):
                check_case(c, world)

    def test_cases_hold_no_agent_derived_data(self):
        c = generate_dataset(DEV_WORLD, 1, seed=1)[0]
        self.assertEqual({f.name for f in dataclasses.fields(c)}, {"label", "traces", "injection", "world", "today"})


class FaultsAreReallyInTheBytes(unittest.TestCase):
    """Per class, checked from the world's tables and the parsed bits, not from any agent code."""
    CASES = generate_dataset(DEV_WORLD, 2000, seed=11)

    def of(self, cls):
        return [c for c in self.CASES if c.label == cls]

    def test_missing_cases_lack_fields_the_world_requires(self):
        for c in self.of(F.MISSING_MANDATORY_FIELD):
            dropped = set(c.injection.dropped)
            self.assertTrue(dropped and dropped <= DEV_WORLD.mandatory_fields["0200"])
            self.assertFalse(dropped & bits(c))

    def test_security_variants(self):
        seen = set()
        for c in self.of(F.SECURITY_MAC_FAILURE):
            v = c.injection.variant
            seen.add(v)
            expected_absent = {"mac_stripped": {64}, "control_stripped": {53}, "both_stripped": {53, 64}, "wrong_mac": set()}[v]
            self.assertFalse(expected_absent & bits(c), v)
            if v == "wrong_mac":
                self.assertTrue({52, 53, 64} <= bits(c))          # message intact: the MAC is simply wrong
        self.assertEqual(seen, {"wrong_mac", "mac_stripped", "control_stripped", "both_stripped"})

    def test_routing_variants_use_the_worlds_own_routing_data(self):
        seen = set()
        for c in self.of(F.ROUTING_FAILURE):
            seen.add(c.injection.variant)
            if c.injection.variant == "unsupported_mti":
                self.assertNotIn(c.injection.mti, DEV_WORLD.supported_request_mtis)
            else:
                pan = c.traces[0].request.get(2) or parse(c.traces[0].request.raw).fields.get(2)
                self.assertNotIn(pan[:6], DEV_WORLD.routed_bin_prefixes)
                self.assertIn(pan[:6], UNROUTED_BINS)
        self.assertEqual(seen, {"unsupported_mti", "unknown_bin"})

    def test_reversal_cases_are_0400_with_the_expected_corruption(self):
        for c in self.of(F.REVERSAL_PROBLEM):
            self.assertEqual(c.injection.mti, "0400")
            self.assertIn(c.injection.variant, {"orig_mti", "acquirer_mismatch", "duplicate"})
            fields = parse(c.traces[0].request.raw).fields
            if c.injection.variant == "orig_mti":
                self.assertEqual(fields[90][:4], "0800")
            elif c.injection.variant == "duplicate":
                self.assertEqual(fields[90][:4], "0200")
                self.assertEqual(fields[90][20:31].lstrip("0"), fields[32])

    def test_malformed_cases_say_whether_they_are_locatable_and_the_variant_agrees(self):
        locatable = {"charset", "pan_short", "pan_long", "expiry_month"}
        unlocatable = {"short_fixed", "long_fixed", "bad_prefix"}
        for c in self.of(F.MALFORMED_FIELD):
            self.assertIsNotNone(c.injection.locatable)
            self.assertEqual(c.injection.variant in locatable, c.injection.locatable)
            self.assertEqual(c.injection.variant in unlocatable, not c.injection.locatable)
            self.assertTrue(c.injection.corrupted)

    def test_declines_use_only_the_worlds_codes_and_never_stay_silent(self):
        for cls in (F.INSUFFICIENT_FUNDS, F.INVALID_PIN, F.EXPIRED_OR_RESTRICTED_CARD):
            for c in self.of(cls):
                self.assertFalse(c.injection.silent)
                self.assertIn(c.injection.response_code, DEV_WORLD.fault_response_codes[cls])

    def test_expired_card_field_is_in_the_past_relative_to_the_reference_date(self):
        expired = [c for c in self.of(F.EXPIRED_OR_RESTRICTED_CARD) if c.injection.variant == "expired_field"]
        self.assertTrue(expired)
        for c in expired:
            yy, mm = int(parse(c.traces[0].request.raw).fields[14][:2]), int(parse(c.traces[0].request.raw).fields[14][2:])
            self.assertLess((2000 + yy, mm), (c.today.year, c.today.month))

    def test_timeouts_are_silent_with_the_worlds_wait_or_late(self):
        silent, late = 0, 0
        for c in self.of(F.TIMEOUT):
            if c.injection.silent:
                silent += 1
                self.assertIn(c.traces[0].elapsed_ms, (None, DEV_WORLD.no_response_wait_ms))
            else:
                late += 1
                self.assertIn(c.injection.response_code, DEV_WORLD.fault_response_codes[F.TIMEOUT])
                self.assertIn(c.traces[0].elapsed_ms, (None,) + tuple(range(DEV_WORLD.no_response_wait_ms + 1, DEV_WORLD.no_response_wait_ms + 5001)))
        self.assertGreater(silent, late)
        self.assertGreater(late, 0)

    def test_only_silent_classes_and_dropped_request_faults_go_silent(self):
        for c in self.CASES:
            if c.injection.silent:
                self.assertTrue(c.label in DEV_WORLD.silent_fault_classes or c.label in (F.MALFORMED_FIELD, F.MISSING_MANDATORY_FIELD,
                                                                                         F.SECURITY_MAC_FAILURE, F.ROUTING_FAILURE), c.label)

    def test_responses_carry_a_code_the_world_emits_for_that_class(self):
        for c in self.CASES:
            if c.injection.response_code is not None:
                self.assertIn(c.injection.response_code, DEV_WORLD.fault_response_codes[c.label])
                self.assertEqual(c.traces[0].response.get(39), c.injection.response_code)


class NoisePolicy(unittest.TestCase):
    CASES = generate_dataset(DEV_WORLD, 3000, seed=21)

    def test_noise_only_hides_optional_fields_the_world_allows(self):
        dropped_any = 0
        for c in self.CASES:
            for n in c.injection.noise_dropped:
                dropped_any += 1
                self.assertIn(n, DEV_WORLD.noise_droppable_request_fields)
                self.assertNotIn(n, MANDATORY_DEV)
                self.assertNotIn(n, PROTECTED_FIELDS)
                self.assertNotIn(n, c.injection.dropped + c.injection.corrupted)
                self.assertNotIn(n, bits(c))
        self.assertGreater(dropped_any, 200)

    def test_noise_never_changes_what_the_fault_is(self):
        for c in self.CASES:
            self.assertFalse(set(c.injection.noise_dropped) & set(c.injection.dropped))
            if c.label == F.MISSING_MANDATORY_FIELD:
                self.assertTrue(set(c.injection.dropped) <= DEV_WORLD.mandatory_fields["0200"])

    def test_hidden_elapsed_is_really_unknown_and_visible_elapsed_is_recorded(self):
        hidden = [c for c in self.CASES if c.injection.elapsed_hidden]
        self.assertGreater(len(hidden), 300)
        for c in hidden:
            self.assertIsNone(c.traces[0].elapsed_ms)
        for c in self.CASES:
            if not c.injection.elapsed_hidden:
                self.assertIsNotNone(c.traces[0].elapsed_ms)

    def test_test_world_noise_respects_its_stricter_mandatory_set(self):
        self.assertTrue({22, 25} <= MANDATORY_TEST and not {22, 25} & MANDATORY_DEV)
        dev_dropped = {n for c in generate_dataset(DEV_WORLD, 3000, seed=22) for n in c.injection.noise_dropped}
        self.assertTrue({22, 25} & dev_dropped)                                       # optional in DEV, so noise does drop them
        for c in generate_dataset(TEST_WORLD, 1500, seed=22):
            self.assertFalse(set(c.injection.noise_dropped) & {22, 25})              # mandatory in the TEST world
            self.assertTrue(set(c.injection.noise_dropped) <= TEST_WORLD.noise_droppable_request_fields)

    def test_no_noise_when_the_world_forbids_hiding_elapsed(self):
        world = dataclasses.replace(DEV_WORLD, noise_can_hide_elapsed=False)
        self.assertFalse(any(c.injection.elapsed_hidden for c in generate_dataset(world, 500, seed=5)))


class ParamsControlTheMix(unittest.TestCase):
    def test_locatable_share(self):
        for share, expected in ((1.0, {True}), (0.0, {False})):
            cases = [c for c in generate_dataset(DEV_WORLD, 600, 1, Params(locatable_share=share)) if c.label == F.MALFORMED_FIELD]
            self.assertEqual({c.injection.locatable for c in cases}, expected, share)

    def test_noise_switches(self):
        cases = generate_dataset(DEV_WORLD, 600, 1, Params(p_noise=0.0, p_hide_elapsed=0.0))
        self.assertFalse(any(c.injection.noise_dropped or c.injection.elapsed_hidden for c in cases))
        cases = generate_dataset(DEV_WORLD, 600, 1, Params(p_noise=1.0, p_hide_elapsed=1.0))
        self.assertTrue(any(c.injection.noise_dropped for c in cases))
        self.assertTrue(all(c.injection.elapsed_hidden for c in cases if c.traces[0].response is None or c.injection.response_code))

    def test_the_missing_fields_sweep_drops_each_droppable_field_independently(self):
        """Proposal section 7: accuracy versus the percentage of missing fields needs more than one drop per case."""
        pool = DEV_WORLD.noise_droppable_request_fields
        none = generate_dataset(DEV_WORLD, 300, 2, Params(p_drop_each=0.0))
        self.assertFalse(any(c.injection.noise_dropped for c in none))
        everything = generate_dataset(DEV_WORLD, 300, 2, Params(p_drop_each=1.0))
        self.assertGreaterEqual(max(len(c.injection.noise_dropped) for c in everything), 3)
        for c in everything:
            parsed = parse(c.traces[0].request.raw)
            fields = parsed.fields
            for n in c.injection.noise_dropped:
                self.assertIn(n, pool)
                self.assertNotIn(n, fields)
            if not parsed.misaligned:
                self.assertEqual(set(fields) & pool - set(c.injection.corrupted), set(), "every droppable field should be gone")
        half = generate_dataset(DEV_WORLD, 2000, 2, Params(p_drop_each=0.5))
        per_case = sum(len(c.injection.noise_dropped) for c in half) / len(half)
        full = sum(len(c.injection.noise_dropped) for c in everything) / len(everything)
        self.assertAlmostEqual(per_case / full, 0.5, delta=0.06)

    def test_the_default_noise_still_drops_at_most_one_field(self):
        self.assertIsNone(Params().p_drop_each)
        self.assertLessEqual(max(len(c.injection.noise_dropped) for c in generate_dataset(DEV_WORLD, 800, 3, Params(p_noise=1.0))), 1)

    def test_silent_request_faults(self):
        request_fault = {F.MALFORMED_FIELD, F.MISSING_MANDATORY_FIELD, F.SECURITY_MAC_FAILURE, F.ROUTING_FAILURE}
        always = [c for c in generate_dataset(DEV_WORLD, 600, 1, Params(p_silent_request_fault=1.0)) if c.label in request_fault]
        self.assertTrue(all(c.injection.silent for c in always))
        never = [c for c in generate_dataset(DEV_WORLD, 600, 1, Params(p_silent_request_fault=0.0)) if c.label in request_fault]
        self.assertFalse(any(c.injection.silent for c in never))

    def test_defaults(self):
        p = Params()
        self.assertEqual((p.locatable_share, p.p_noise, p.p_hide_elapsed, p.p_silent_request_fault), (0.5, 0.20, 0.30, 0.15))


class NoveltyInjections(unittest.TestCase):
    def test_unlabelled_with_a_recorded_kind(self):
        cases = generate_novel_cases(DEV_WORLD, 300, seed=2)
        self.assertEqual(len(cases), 300)
        self.assertEqual(dict(Counter(c.injection.novel for c in cases)), {"code": 150, "field": 150})
        self.assertTrue(all(c.label is None for c in cases))

    def test_unknown_codes_are_in_no_world_table(self):
        known = {c for w in (DEV_WORLD, TEST_WORLD) for codes in w.fault_response_codes.values() for c in codes}
        self.assertFalse(set(UNKNOWN_CODES) & known)
        for c in generate_novel_cases(DEV_WORLD, 200, seed=2):
            if c.injection.novel == "code":
                self.assertIn(c.injection.response_code, UNKNOWN_CODES)
                self.assertEqual(c.traces[0].response.raw[-2:].isalnum(), True)

    def test_unknown_field_cases_carry_field_99(self):
        for c in generate_novel_cases(DEV_WORLD, 200, seed=2):
            if c.injection.novel == "field":
                self.assertIn(99, bits(c))
                self.assertIn(99, c.injection.corrupted)

    def test_reproducible(self):
        a = [c.traces[0].request.raw for c in generate_novel_cases(DEV_WORLD, 50, seed=9)]
        self.assertEqual(a, [c.traces[0].request.raw for c in generate_novel_cases(DEV_WORLD, 50, seed=9)])

    def test_works_in_the_test_world_too(self):
        self.assertEqual(len(generate_novel_cases(TEST_WORLD, 100, seed=3)), 100)


class BaseMessages(unittest.TestCase):
    def test_bases_satisfy_the_worlds_mandatory_sets_and_parse_clean(self):
        for world in (DEV_WORLD, TEST_WORLD):
            rng = random.Random(1)
            req = base_request(world, rng)
            self.assertLessEqual(world.mandatory_fields["0200"], set(req))
            self.assertIn(req[2][:6], world.routed_bin_prefixes)
            rev = base_reversal(world, rng)
            self.assertLessEqual(world.mandatory_fields["0400"], set(rev))
            self.assertEqual(len(rev[90]), 42)

    def test_a_world_that_demands_a_field_the_base_lacks_is_a_generation_error(self):
        for mti, base in (("0200", base_request), ("0400", base_reversal)):
            world = dataclasses.replace(DEV_WORLD, mandatory_fields={**DEV_WORLD.mandatory_fields, mti: DEV_WORLD.mandatory_fields[mti] | {14}})
            with self.assertRaises(GenerationError):
                base(world, random.Random(1))

    def test_replies_echo_identifiers_when_they_are_well_formed_and_zero_fill_otherwise(self):
        for c in generate_dataset(DEV_WORLD, 1500, seed=31):
            tr = c.traces[0]
            if tr.response is None:
                continue
            parsed = parse(tr.request.raw)
            for n, width, zero in ((11, 6, "000000"), (37, 12, "0" * 12), (3, 6, "000000")):
                reply = parse(tr.response.raw).fields[n]
                self.assertEqual(len(reply), width)
                if parsed.misaligned:                       # decoded request values are untrusted garbage: only the shape is checkable
                    continue
                v = parsed.fields.get(n)
                ok = v is not None and len(v) == width and (v.isdigit() if n != 37 else v.isalnum())
                self.assertEqual(reply, v if ok else zero, (n, v))

    def test_an_approval_carries_an_authorisation_code_and_a_decline_does_not(self):
        from iso8583_agent.simulator import _reply
        req = base_request(DEV_WORLD, random.Random(3))
        self.assertEqual(_reply(req, "00")[38], "A1B2C3")
        self.assertNotIn(38, _reply(req, "51"))
        self.assertEqual(_reply(req, "51")[39], "51")


class CheckCaseCatchesViolations(unittest.TestCase):
    """check_case is the generation-time guard: each rule must reject a case that breaks it."""

    def case(self, cls, **want):
        rng = random.Random(1)
        for _ in range(500):
            c = generate_case(DEV_WORLD, rng, cls, Params(p_noise=0.0, p_hide_elapsed=0.0))
            if all(getattr(c.injection, k) == v for k, v in want.items()):
                return c
        self.fail(f"no {cls.name} case with {want}")

    def bad(self, case, world=DEV_WORLD, **injection_changes):
        broken = dataclasses.replace(case, injection=dataclasses.replace(case.injection, **injection_changes))
        with self.assertRaises(GenerationError):
            check_case(broken, world)

    def test_noise_dropped_a_mandatory_protected_or_fault_field(self):
        c = self.case(F.INVALID_PIN)
        self.bad(c, noise_dropped=(11,))                      # mandatory
        self.bad(c, noise_dropped=(52,))                      # protected
        self.bad(c, noise_dropped=(14,), corrupted=(14,))     # the fault's own field
        self.bad(c, noise_dropped=(14,), dropped=(14,))

    def test_noise_outside_the_droppable_set(self):
        self.bad(self.case(F.INVALID_PIN), noise_dropped=(35,))

    def test_a_field_recorded_as_dropped_by_noise_is_still_present(self):
        c = self.case(F.INVALID_PIN)
        self.assertIn(18, bits(c))
        self.bad(c, noise_dropped=(18,))

    def test_elapsed_flags(self):
        c = self.case(F.INVALID_PIN)
        self.bad(c, elapsed_hidden=True)                                                    # recorded hidden but present
        world = dataclasses.replace(DEV_WORLD, noise_can_hide_elapsed=False)
        hidden_case = dataclasses.replace(c, traces=(dataclasses.replace(c.traces[0], elapsed_ms=None),))
        broken = dataclasses.replace(hidden_case, injection=dataclasses.replace(c.injection, elapsed_hidden=True))
        with self.assertRaises(GenerationError):
            check_case(broken, world)

    def test_response_code_outside_the_worlds_table(self):
        self.bad(self.case(F.INVALID_PIN), response_code="51")

    def test_silent_flag_must_match_the_trace(self):
        c = self.case(F.INVALID_PIN)
        self.bad(c, silent=True)

    def test_a_class_that_may_not_be_silent(self):
        c = self.case(F.INVALID_PIN)
        silent_trace = dataclasses.replace(c.traces[0], response=None)
        broken = dataclasses.replace(c, traces=(silent_trace,), injection=dataclasses.replace(c.injection, silent=True, response_code=None))
        with self.assertRaises(GenerationError):
            check_case(broken, DEV_WORLD)

    def test_dropped_fields_must_be_absent(self):
        self.bad(self.case(F.INVALID_PIN), dropped=(11,))

    def test_missing_case_must_drop_a_field_the_world_requires(self):
        c = self.case(F.MISSING_MANDATORY_FIELD)
        self.bad(c, dropped=())
        self.bad(c, dropped=(14,))                                                          # not mandatory in the world

    def test_routing_variants(self):
        self.bad(self.case(F.ROUTING_FAILURE, variant="unsupported_mti"), mti="0200")
        c = self.case(F.ROUTING_FAILURE, variant="unknown_bin")
        self.bad(c, unrouted_bin=None)
        self.bad(c, unrouted_bin="411111")

    def test_malformed_must_declare_locatability(self):
        self.bad(self.case(F.MALFORMED_FIELD), locatable=None)

    def test_a_silent_timeout_must_report_the_worlds_wait(self):
        c = self.case(F.TIMEOUT, silent=True)
        broken = dataclasses.replace(c, traces=(dataclasses.replace(c.traces[0], elapsed_ms=12345),))
        with self.assertRaises(GenerationError):
            check_case(broken, DEV_WORLD)

    def test_unlabelled_cases_must_be_novelty_injections(self):
        c = self.case(F.INVALID_PIN)
        broken = dataclasses.replace(c, label=None)
        with self.assertRaises(GenerationError):
            check_case(broken, DEV_WORLD)

    def test_mti_must_match_the_record(self):
        self.bad(self.case(F.INVALID_PIN), mti="0400")

    def test_a_valid_case_passes_and_the_error_type_is_a_valueerror(self):
        check_case(self.case(F.INVALID_PIN), DEV_WORLD)
        self.assertTrue(issubclass(GenerationError, ValueError))
        self.assertIsInstance(self.case(F.INVALID_PIN), Case)
        self.assertIsInstance(self.case(F.INVALID_PIN).injection, Injection)


if __name__ == "__main__":
    unittest.main()
