from __future__ import annotations

import hashlib
import hmac

from spva_ag.audit.v2_sample_audit_core import canonical_scalar

TEST_KEY = bytes.fromhex(
    "000102030405060708090a0b0c0d0e0f"
    "101112131415161718191a1b1c1d1e1f"
)


def fingerprint(pairs: list[tuple[float, float]]) -> str:
    payload = [
        [canonical_scalar(float(wavelength)), canonical_scalar(float(value))]
        for wavelength, value in sorted(pairs)
    ]
    return hmac.new(
        TEST_KEY,
        canonical_scalar(payload).encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()


def test_public_hmac_vectors() -> None:
    assert fingerprint([(275.0, 1.0)]) == (
        "0d613228d399ed44c190dd258cb16632"
        "dc61d3c91b30ecf1857889e1250db6b6"
    )
    expected = (
        "03fe0e3d75b9862a08bef6c5ae774698"
        "9bf3a1b6995df71eead6ba74e0cd8b82"
    )
    assert fingerprint([(276.0, 2.0), (275.0, 1.0)]) == expected
    assert fingerprint([(275.0, 1.0), (276.0, 2.0)]) == expected
    assert fingerprint([(275.0, 1.0), (276.0, 2.5)]) == (
        "8c7e609a8feb9b4053772646930c4c8c"
        "51d07206acf61bddf5630b720e7f2558"
    )
