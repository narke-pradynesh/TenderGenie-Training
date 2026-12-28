from rewards import valid_json, no_repetition, fields_correct


EXPECTED = {
    "tender_number": "GEM/2026/B/1234567",
    "bid_end_date": "27-11-2026 09:00:00",
    "emd_amount": "Not Required",
    "organisation": "Indian Air Force",
}


def test_valid_json():
    assert valid_json(
        '{"tender_number": "GEM/2026/B/1234567"}'
    ) == 1.0

    assert valid_json(
        '{"tender_number": "GEM/2026/B/1234567", "emd_amount": "Not Required"}'
    ) == 1.0

    assert valid_json(
        '```json\n{"organisation": "Indian Air Force"}\n```'
    ) == 1.0

    assert valid_json(
        'This is not JSON'
    ) == 0.0

    assert valid_json(
        '{"tender_number": "GEM/2026/B/1234567"'
    ) == 0.0

    assert valid_json(
        '{"tender_number": "GEM/2026/B/1234567"}'
        '{"tender_number": "GEM/2026/B/1234567"}'
    ) == 0.0


def test_no_repetition():
    assert no_repetition(
        '{"tender_number": "GEM/2026/B/1234567"}'
    ) == 1.0

    assert no_repetition(
        '{"tender_number": "GEM/2026/B/1234567", "organisation": "Indian Air Force"}'
    ) == 1.0

    assert no_repetition(
        '{"tender_number": "GEM/2026/B/1234567"}\n'
        '{"organisation": "Indian Air Force"}'
    ) == 1.0

    assert no_repetition(
        '{"tender_number": "GEM/2026/B/1234567"}\n'
        '{"tender_number": "GEM/2026/B/1234567"}'
    ) == 0.0

    assert no_repetition(
        "Tender information Tender information"
    ) == 1.0

    assert no_repetition(
        "Tender number is GEM/2026/B/1234567\n"
        "Tender number is GEM/2026/B/1234567"
    ) == 0.0


def test_fields_correct():
    assert fields_correct(
        '{"tender_number": "GEM/2026/B/1234567", '
        '"bid_end_date": "27-11-2026 09:00:00", '
        '"emd_amount": "Not Required", '
        '"organisation": "Indian Air Force"}',
        EXPECTED,
    ) == 1.0

    assert fields_correct(
        '{"tender_number": "GEM/2026/B/1234567", '
        '"bid_end_date": "27-11-2026 09:00:00", '
        '"emd_amount": "Not Required", '
        '"organisation": "Wrong Organisation"}',
        EXPECTED,
    ) == 0.75

    assert fields_correct(
        '{"tender_number": "WRONG", '
        '"bid_end_date": "27-11-2026 09:00:00", '
        '"emd_amount": "Not Required", '
        '"organisation": "Indian Air Force"}',
        EXPECTED,
    ) == 0.75

    assert fields_correct(
        '{"tender_number": "WRONG", '
        '"bid_end_date": "WRONG", '
        '"emd_amount": "WRONG", '
        '"organisation": "WRONG"}',
        EXPECTED,
    ) == 0.0

    assert fields_correct(
        'This is not valid JSON',
        EXPECTED,
    ) == 0.0

    assert fields_correct(
        '{"tender_number": "GEM/2026/B/1234567", '
        '"bid_end_date": "27-11-2026 09:00:00", '
        '"emd_amount": "Not Required", '
        '"organisation": "Indian Air Force"}'
        '{"tender_number": "GEM/2026/B/1234567", '
        '"bid_end_date": "27-11-2026 09:00:00", '
        '"emd_amount": "Not Required", '
        '"organisation": "Indian Air Force"}',
        EXPECTED,
    ) == 0.0


if __name__ == "__main__":
    test_valid_json()
    test_no_repetition()
    test_fields_correct()
    print("All reward tests passed.")